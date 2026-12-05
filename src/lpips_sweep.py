"""Compare LPIPS triangle approximations across generation and triangle budgets."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait
from datetime import datetime, timezone
import importlib.metadata
import json
from multiprocessing import get_context
from pathlib import Path
import platform

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import digest, make_figures, run_one, write_csv, write_json
from sample import ROOT_DIR


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--generations", nargs="+", type=int, default=[100, 200])
    p.add_argument("--shapes", nargs="+", type=int, default=[50, 100])
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("--images", nargs="+", default=["img/pearl_earring.jpg", "img/scream.jpg"])
    p.add_argument("--population", type=int, default=50)
    p.add_argument("--elite-count", type=int, default=10)
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--height", type=int, default=100)
    p.add_argument("--device", choices=["cpu", "cuda", "auto"], default="cuda")
    p.add_argument("--lpips-net", choices=["alex", "vgg", "squeeze"], default="alex")
    p.add_argument("--lpips-batch-size", type=int, default=50)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--population-ms", type=float, help="Measured render+score ms for one candidate population, for estimates only")
    p.add_argument("--output", help="New directory, or the original directory when --resume is used")
    p.add_argument("--resume", action="store_true", help="Reuse completed runs; restart interrupted runs from their seed")
    p.add_argument("--plan-only", action="store_true", help="Show conditions and estimated times without running GA")
    a = p.parse_args(argv)
    for name in ("generations", "shapes", "seeds"):
        values = getattr(a, name)
        if not values or len(values) != len(set(values)):
            p.error(f"{name} must be nonempty and contain no duplicates")
    if min(a.generations + a.shapes + [a.population, a.lpips_batch_size, a.torch_threads]) < 1:
        p.error("Counts must be positive")
    if not 1 <= a.elite_count < min(a.population, min(a.generations)):
        p.error("Require 1 <= elite-count < population and every generation budget")
    if min(a.width, a.height) < 64:
        p.error("LPIPS image dimensions must be >= 64")
    if any(not 0 <= seed < 2**32 for seed in a.seeds):
        p.error("Seeds must be in [0, 2**32)")
    if a.population_ms is not None and (not np.isfinite(a.population_ms) or a.population_ms <= 0):
        p.error("population-ms must be finite and positive")
    if a.resume and not a.output:
        p.error("--resume requires --output")
    a.images = [(Path(ROOT_DIR) / path).resolve() for path in a.images]
    if len({path.stem for path in a.images}) != len(a.images):
        p.error("Image file stems must be unique")
    for path in a.images:
        if not path.is_file() or cv2.imread(str(path)) is None:
            p.error(f"Image is missing or unreadable: {path}")
    return a


def plan(args):
    rows = []
    for generations in args.generations:
        for shapes in args.shapes:
            count = len(args.images) * len(args.seeds)
            seconds = (generations * shapes * args.population_ms / 1000
                       if args.population_ms is not None else None)
            rows.append({"generations": generations, "shapes": shapes, "runs": count,
                         "candidate_evaluations_per_run": generations * shapes * args.population,
                         "estimated_minutes_per_run": seconds / 60 if seconds is not None else None,
                         "estimated_total_minutes": seconds * count / 60 if seconds is not None else None})
    return rows


def collect_reports(output, results, args):
    """Keep each generation/shape budget separate when averaging over seeds."""
    if not results:
        return
    results = sorted(results, key=lambda r: (r["max_generations"], r["shapes"], r["image"], r["seed"]))
    write_csv(output / "summary.csv", results)
    groups = []
    images = [{"id": p.stem, "path": str(p)} for p in args.images]
    for generations in args.generations:
        for shapes in args.shapes:
            subset = [r for r in results if r["max_generations"] == generations and r["shapes"] == shapes]
            for image in images:
                group = [r for r in subset if r["image"] == image["id"]]
                if not group:
                    continue
                row = {"image": image["id"], "loss": "lpips", "generations": generations,
                       "shapes": shapes, "n": len(group), "planned_seeds": len(args.seeds),
                       "seconds_mean": float(np.mean([r["seconds"] for r in group]))}
                for label in ("best", "final"):
                    for metric in ("lpips", "rmse", "mse", "mae"):
                        values = np.array([r[f"{label}_{metric}"] for r in group])
                        for stat, value in (("mean", values.mean()),
                                            ("std", values.std(ddof=1) if len(values) > 1 else 0.0),
                                            ("min", values.min()), ("max", values.max())):
                            row[f"{label}_{metric}_{stat}"] = float(value)
                groups.append(row)
    write_csv(output / "aggregate.csv", groups)


def draw_reports(output, results, args, budget=None):
    """Render completed groups and a matrix of mean best-observed LPIPS."""
    for generations in args.generations:
        for shapes in args.shapes:
            if budget is not None and budget != (generations, shapes):
                continue
            subset = [r for r in results if r["max_generations"] == generations and r["shapes"] == shapes]
            images = [p for p in args.images if sum(r["image"] == p.stem for r in subset) == len(args.seeds)]
            if not images:
                continue
            destination = output / "figures" / f"g_{generations}_shapes_{shapes}"
            destination.mkdir(parents=True, exist_ok=True)
            manifest = {"losses": ["lpips"], "seeds": args.seeds,
                        "images": [{"id": p.stem, "path": str(p)} for p in images],
                        "caption": f"{generations} generations / {shapes} triangles",
                        "config": {"width": args.width, "height": args.height}}
            make_figures(destination, subset, manifest, artifact_root=output)
    for image in args.images:
        matrix = np.full((len(args.shapes), len(args.generations)), np.nan)
        for row, shapes in enumerate(args.shapes):
            for col, generations in enumerate(args.generations):
                group = [r for r in results if r["image"] == image.stem and
                         r["max_generations"] == generations and r["shapes"] == shapes]
                if len(group) == len(args.seeds):
                    matrix[row, col] = np.mean([r["best_lpips"] for r in group])
        if np.isnan(matrix).all():
            continue
        fig, ax = plt.subplots(figsize=(max(5, 1.8 * len(args.generations)), max(4, 1.2 * len(args.shapes))))
        chart = ax.imshow(np.ma.masked_invalid(matrix), cmap="viridis_r", aspect="auto")
        ax.set(xticks=range(len(args.generations)), xticklabels=args.generations,
               yticks=range(len(args.shapes)), yticklabels=args.shapes,
               xlabel="Generation budget", ylabel="Triangle count",
               title=f"{image.stem}\nMean best LPIPS ({len(args.seeds)} seeds; lower is closer)")
        for (row, col), value in np.ndenumerate(matrix):
            ax.text(col, row, f"{value:.4f}" if np.isfinite(value) else "pending",
                    ha="center", va="center", bbox={"facecolor": "white", "alpha": 0.8, "edgecolor": "none"})
        fig.colorbar(chart, ax=ax, label="LPIPS")
        fig.tight_layout()
        fig.savefig(output / f"lpips_grid_{image.stem}.png", dpi=140)
        plt.close(fig)


def finished_run(output, name):
    base = output / "runs" / name
    candidates = [base / "result.json", *sorted(base.glob("attempt_*/result.json"))]
    for path in candidates:
        if not path.is_file():
            continue
        result = json.loads(path.read_text(encoding="utf-8"))
        run_dir = output / "runs" / result["run"]
        if all((run_dir / filename).is_file() for filename in
               ("best.json", "best.png", "final.json", "final.png", "history.json")):
            return result
    return None


def unused_attempt(output, name):
    if not (output / "runs" / name).exists() and not (output / "raw" / name).exists():
        return name
    attempt = 2
    while (output / "runs" / name / f"attempt_{attempt}").exists() or (output / "raw" / name / f"attempt_{attempt}").exists():
        attempt += 1
    return f"{name}/attempt_{attempt}"


def main(argv=None):
    args = parse_args(argv)
    rows = plan(args)
    print("LPIPS generation/triangle sweep (one worker)", flush=True)
    for row in rows:
        estimate = f" / estimated total {row['estimated_total_minutes']:.1f} min" if args.population_ms is not None else ""
        print(f"g={row['generations']} / triangles={row['shapes']} / {row['runs']} runs{estimate}", flush=True)
    total = sum(row["runs"] for row in rows)
    if args.population_ms is not None:
        print(f"TOTAL: {total} runs / {sum(r['estimated_total_minutes'] for r in rows):.1f} min (estimate, excluding GA bookkeeping and I/O)", flush=True)
    if args.plan_only:
        return rows
    output = (Path(ROOT_DIR) / (args.output or f"Out/lpips_sweeps/{datetime.now().strftime('%Y%m%d_%H%M%S')}" )).resolve()
    images = [{"id": p.stem, "path": str(p), "sha256": digest(p)} for p in args.images]
    files = [Path(__file__), Path(__file__).with_name("experiment.py"),
             Path(__file__).with_name("sample.py"), Path(__file__).with_name("lpips_loss.py")]
    packages = {p: importlib.metadata.version(p) for p in ("torch", "torchvision", "lpips", "numpy", "matplotlib", "pandas", "tqdm")}
    packages["opencv"] = cv2.__version__
    fixed = {name: getattr(args, name) for name in ("population", "elite_count", "width", "height", "device",
                                                  "lpips_net", "lpips_batch_size", "torch_threads")}
    spec = {"generations": args.generations, "shapes": args.shapes, "seeds": args.seeds,
            "images": [{"id": im["id"], "sha256": im["sha256"]} for im in images],
            "fixed": fixed, "source_sha256": {p.name: digest(p) for p in files}, "packages": packages}
    if args.resume:
        manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
        if manifest["spec"] != spec:
            raise ValueError("Resume requires the same conditions, images, source and package versions; use a new output for changes")
        manifest.setdefault("resumed_utc", []).append(datetime.now(timezone.utc).isoformat())
    else:
        output.mkdir(parents=True, exist_ok=False)
        manifest = {"status": "running", "started_utc": datetime.now(timezone.utc).isoformat(),
                    "python": platform.python_version(), "spec": spec, "images": images, "plan": rows,
                    "notes": ["LPIPS v0.1 only; every budget is an independent seeded start.",
                              "Changing generation budget changes the GA crossover/mutation schedule.",
                              "Resume skips complete runs and restarts interrupted runs in a new attempt directory.",
                              "Best means the observed minimum, not a proven global optimum."]}
        (output / "source").mkdir()
        for path in files:
            (output / "source" / path.name).write_bytes(path.read_bytes())
        write_csv(output / "plan.csv", rows)
    manifest["status"] = "running"
    write_json(output / "manifest.json", manifest)
    results, errors = [], []
    print(f"Output: {output}", flush=True)
    with ProcessPoolExecutor(max_workers=1, mp_context=get_context("spawn")) as pool:
        for condition in rows:
            for image in images:
                for seed in args.seeds:
                    generations, shapes = condition["generations"], condition["shapes"]
                    name = f"g_{generations}/shapes_{shapes}/{image['id']}/lpips/seed_{seed}"
                    existing = finished_run(output, name) if args.resume else None
                    if existing is not None:
                        result = existing
                        print(f"Reuse: {name}", flush=True)
                    else:
                        actual_name = unused_attempt(output, name)
                        task = dict(fixed, output=str(output), name=actual_name, image=image["path"],
                                    image_id=image["id"], loss="lpips", seed=seed, generations=generations,
                                    shapes=shapes, perceptual_metrics=True)
                        print(f"Start [{len(results) + len(errors) + 1}/{total}]: {actual_name}", flush=True)
                        future = pool.submit(run_one, task)
                        while not wait([future], timeout=30)[0]:
                            count = output / "raw" / actual_name / "1/count.txt"
                            generation = count.read_text().strip() if count.is_file() else "initializing"
                            print(f"  {actual_name}: generation {generation}/{generations}", flush=True)
                        try:
                            result = future.result()
                        except Exception as exc:
                            errors.append({"condition": name, "run": actual_name, "error": repr(exc)})
                            write_json(output / "progress.json", {"completed": results, "errors": errors, "total": total})
                            print(f"FAILED: {name}: {exc}", flush=True)
                            continue
                    result.update(max_generations=generations, shapes=shapes, population=args.population,
                                  elite_count=args.elite_count)
                    write_json(output / "runs" / result["run"] / "result.json", result)
                    results.append(result)
                    write_json(output / "progress.json", {"completed": results, "errors": errors, "total": total})
                    collect_reports(output, results, args)
                    print(f"[{len(results) + len(errors)}/{total}] best LPIPS={result['best_lpips']:.5f} / {result['seconds']:.1f}s", flush=True)
            draw_reports(output, results, args, budget=(condition["generations"], condition["shapes"]))
    manifest["status"] = "failed" if errors else "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "manifest.json", manifest)
    if errors:
        raise RuntimeError(f"{len(errors)} runs failed; see progress.json. Use --resume with unchanged settings to retry")
    print(f"Complete: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
