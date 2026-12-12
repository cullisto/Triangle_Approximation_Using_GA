"""Run matched-seed experiments with selectable GA operators (improved or the original legacy ones)."""

import argparse
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
import contextlib
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import subprocess
import time
import traceback

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from sample import (LOSS_FUNCTIONS, OBJECTIVE_NAMES, OPERATOR_NAMES, PERCEPTUAL_OBJECTIVES, ROOT_DIR, SHAPE_MODES,
                    create_loss, triangleGA)


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def render(genes, width, height, shape_mode="triangle"):
    ga = object.__new__(triangleGA)
    ga.w_aim, ga.h_aim, ga.ShapeMode = width, height, shape_mode
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    for gene in genes:
        image = ga.make_triangle(image, gene)
    return image


def save_image(path, rgb):
    if not cv2.imwrite(str(path), cv2.cvtColor(np.clip(rgb, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)):
        raise OSError(f"Could not save {path}")


def run_one(task):
    """Each task runs in its own process; both RNGs are reset before initialization."""
    started = time.perf_counter()
    run_dir = Path(task["output"]) / "runs" / task["name"]
    run_dir.mkdir(parents=True, exist_ok=False)
    with (run_dir / "run.log").open("w", encoding="utf-8") as log:
        with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
            try:
                settings = [task["name"], task["generations"], task["population"],
                            task["elite_count"], 6, 3, task["width"], task["height"],
                            task["image"], task["shapes"], False]
                # The GA creates its own directory and uses count.txt on subsequent runs.
                # Keep the log outside that directory until initialization has finished.
                ga_root = Path(task["output"]) / "raw"
                perceptual = None
                if task.get("perceptual_metrics") or task["loss"] in PERCEPTUAL_OBJECTIVES:
                    perceptual = create_loss("lpips", device=task.get("device", "auto"),
                                             net=task.get("lpips_net", "alex"),
                                             batch_size=task.get("lpips_batch_size", 50),
                                             threads=task.get("torch_threads", 4))
                objective = perceptual if task["loss"] == "lpips" else task["loss"]
                if task["loss"] == "hybrid":
                    objective = create_loss("hybrid", mix_lambda=task.get("mix_lambda", 0.5), perceptual=perceptual)
                ga = triangleGA(settings, loss=objective, seed=task["seed"],
                                output_root=str(ga_root), operators=task.get("operators", "improved"),
                                shape_mode=task.get("shape_mode", "triangle"))
                ga.Start_GA()
                records = sorted((ga_root / task["name"] / "1").glob("*.json"),
                                 key=lambda p: int(p.stem))
                history = []
                best_path, best_value = None, float("inf")
                for path in records:
                    data = json.loads(path.read_text())
                    history.append({"generation": int(path.stem), "objective": data["diff"]})
                    if data["diff"] < best_value:
                        best_path, best_value = path, data["diff"]
                target = cv2.resize(cv2.cvtColor(cv2.imread(task["image"]), cv2.COLOR_BGR2RGB),
                                    (task["width"], task["height"]))
                result = {"image": task["image_id"], "loss": task["loss"], "seed": task["seed"],
                          "operators": ga.Operators, "shape_mode": ga.ShapeMode,
                          "run": task["name"], "generations": len(records)}
                for label, path in (("best", best_path), ("final", records[-1])):
                    data = json.loads(path.read_text())
                    approx = render(data["genes"], task["width"], task["height"], data.get("shape_mode", "triangle"))
                    metrics = {name: func(target, approx) for name, func in LOSS_FUNCTIONS.items()}
                    metrics["rmse_normalized"] = metrics["rmse"] / 255.0
                    if perceptual is not None:
                        metrics["lpips"] = perceptual(target, approx)
                    if task.get("hybrid_metrics") or task["loss"] == "hybrid":
                        weight = task.get("mix_lambda", 0.5)
                        metrics["hybrid"] = (1 - weight) * metrics["rmse_normalized"] + weight * metrics["lpips"]
                    tolerance = 2e-6 if task["loss"] in PERCEPTUAL_OBJECTIVES else 1e-12
                    if not np.isclose(metrics[task["loss"]], data["diff"], rtol=tolerance, atol=tolerance):
                        raise AssertionError("Saved genes do not reproduce their objective")
                    result[f"{label}_generation"] = int(path.stem)
                    result[f"{label}_rectangle_share"] = float(np.mean([ga.shape_of(g) == "rectangle" for g in data["genes"]]))
                    result[f"{label}_gene_sha256"] = hashlib.sha256(
                        json.dumps(data["genes"], separators=(",", ":")).encode()).hexdigest()
                    for metric, value in metrics.items():
                        result[f"{label}_{metric}"] = value
                    save_image(run_dir / f"{label}.png", approx)
                    write_json(run_dir / f"{label}.json", data)
                result["seconds"] = time.perf_counter() - started
                if perceptual is not None:
                    result["lpips_metadata"] = perceptual.metadata
                if task.get("hybrid_metrics") or task["loss"] == "hybrid":
                    result["lambda"] = task.get("mix_lambda", 0.5) if task["loss"] == "hybrid" else None
                write_json(run_dir / "history.json", history)
                write_json(run_dir / "result.json", result)
                return result
            except Exception:
                traceback.print_exc()
                raise


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summarize(output, results, manifest):
    results = sorted(results, key=lambda r: (r["image"], manifest["losses"].index(r["loss"]), r["seed"]))
    write_csv(output / "summary.csv", results)
    aggregate = []
    metrics = [*LOSS_FUNCTIONS, "lpips"] if all("best_lpips" in r for r in results) else list(LOSS_FUNCTIONS)
    metrics += [name for name in ("rmse_normalized", "hybrid") if all(f"best_{name}" in r for r in results)]
    for image in manifest["images"]:
        for loss in manifest["losses"]:
            group = [r for r in results if r["image"] == image["id"] and r["loss"] == loss]
            row = {"image": image["id"], "loss": loss, "n": len(group)}
            for label in ("best", "final"):
                for metric in metrics:
                    values = np.array([r[f"{label}_{metric}"] for r in group])
                    for stat, value in (("mean", values.mean()),
                                        ("std", values.std(ddof=1) if len(values) > 1 else 0.0),
                                        ("min", values.min()), ("max", values.max())):
                        row[f"{label}_{metric}_{stat}"] = float(value)
            aggregate.append(row)
    write_csv(output / "aggregate.csv", aggregate)
    checks = []
    for image in manifest["images"]:
        for seed in manifest["seeds"]:
            pair = {r["loss"]: r for r in results if r["image"] == image["id"] and r["seed"] == seed}
            if "rmse" in pair and "mse" in pair:
                a, b = pair["rmse"], pair["mse"]
                ah = json.loads((output / "runs" / a["run"] / "history.json").read_text())
                bh = json.loads((output / "runs" / b["run"] / "history.json").read_text())
                # Check every generation, since an identical final image alone is insufficient.
                identical_genes = all(
                    json.loads((output / "raw" / a["run"] / "1" / f"{i}.json").read_text())["genes"] ==
                    json.loads((output / "raw" / b["run"] / "1" / f"{i}.json").read_text())["genes"]
                    for i in range(1, manifest["config"]["generations"] + 1))
                checks.append({"image": image["id"], "seed": seed,
                               "all_generation_genes_identical": identical_genes,
                               "best_genes_identical": a["best_gene_sha256"] == b["best_gene_sha256"],
                               "objective_relation_holds": bool(np.allclose(
                                   np.square([v["objective"] for v in ah]),
                                   [v["objective"] for v in bh], rtol=1e-12, atol=1e-12))})
    write_json(output / "rmse_mse_checks.json", checks)


def make_figures(output, results, manifest, artifact_root=None):
    artifact_root = output if artifact_root is None else Path(artifact_root)
    series = manifest.get("series", [{"loss": loss, "label": loss.upper()} for loss in manifest["losses"]])

    def matches(result, descriptor):
        return result["loss"] == descriptor["loss"] and ("lambda" not in descriptor or result.get("lambda") == descriptor["lambda"])
    for image in manifest["images"]:
        target = cv2.resize(cv2.cvtColor(cv2.imread(image["path"]), cv2.COLOR_BGR2RGB),
                            (manifest["config"]["width"], manifest["config"]["height"]))
        save_image(output / f"target_{image['id']}.png", target)
        for label in ("best", "final"):
            fig, axes = plt.subplots(len(series), len(manifest["seeds"]) + 1,
                                     figsize=(3 * (len(manifest["seeds"]) + 1), 3.8 * len(series) + 0.7),
                                     squeeze=False)
            for row, descriptor in enumerate(series):
                loss, label_text = descriptor["loss"], descriptor["label"]
                axes[row, 0].imshow(target, interpolation="nearest")
                axes[row, 0].set_title(f"Target / {label_text}")
                axes[row, 0].axis("off")
                for col, seed in enumerate(manifest["seeds"], 1):
                    result = next(r for r in results if r["image"] == image["id"] and matches(r, descriptor) and r["seed"] == seed)
                    rgb = cv2.cvtColor(cv2.imread(str(artifact_root / "runs" / result["run"] / f"{label}.png")), cv2.COLOR_BGR2RGB)
                    axes[row, col].imshow(rgb, interpolation="nearest")
                    axes[row, col].set_title(f"{label_text} / seed {seed} / gen {result[f'{label}_generation']}\n"
                                             f"RMSE {result[f'{label}_rmse']:.2f} | MAE {result[f'{label}_mae']:.2f}"
                                             + (f"\nLPIPS {result[f'{label}_lpips']:.4f}" if f"{label}_lpips" in result else "")
                                             + (f" | L {result[f'{label}_hybrid']:.4f}" if f"{label}_hybrid" in result else ""), fontsize=10)
                    axes[row, col].axis("off")
            caption = "\n" + manifest["caption"] if manifest.get("caption") else ""
            fig.suptitle(f"{image['id']} / {label} solutions{caption}", fontsize=15,
                         y=1 - 0.15 / fig.get_figheight())
            header_inches = 1.55 if manifest.get("caption") else 1.2
            fig.subplots_adjust(top=1 - header_inches / fig.get_figheight(), bottom=0.025, left=0.015, right=0.985,
                                hspace=0.40, wspace=0.08)
            fig.savefig(output / f"comparison_{image['id']}_{label}.png", dpi=120)
            plt.close(fig)
        fig, axes = plt.subplots(1, len(series), figsize=(5 * len(series), 4), squeeze=False)
        for ax, descriptor in zip(axes[0], series):
            loss = descriptor["loss"]
            for result in results:
                if result["image"] != image["id"] or not matches(result, descriptor):
                    continue
                history = json.loads((artifact_root / "runs" / result["run"] / "history.json").read_text())
                generations = [r["generation"] for r in history]
                values = [r["objective"] for r in history]
                line, = ax.plot(generations, np.minimum.accumulate(values), label=f"seed {result['seed']}")
                ax.plot(generations, values, color=line.get_color(), alpha=0.18, linewidth=0.8)
            ax.set(xlabel="Generation", ylabel=loss.upper(), title=descriptor["label"])
            ax.grid(alpha=0.25)
            ax.legend()
        caption = "\n" + manifest["caption"] if manifest.get("caption") else ""
        fig.suptitle(f"{image['id']}\nBest so far (solid), current generation (faint){caption}", fontsize=11)
        fig.tight_layout()
        fig.savefig(output / f"convergence_{image['id']}.png", dpi=140)
        plt.close(fig)


def refresh_reports(output):
    """Regenerate derived artifacts; retain the original computation's source snapshot."""
    output = Path(output).resolve()
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    if manifest["status"] != "complete":
        raise ValueError("Only completed experiments can be reported again")
    progress = json.loads((output / "progress.json").read_text(encoding="utf-8"))
    results = progress["completed"]
    if progress["errors"] or len(results) != progress["total"]:
        raise ValueError("Experiment results are incomplete")
    summarize(output, results, manifest)
    make_figures(output, results, manifest)
    source_files = [Path(__file__), Path(__file__).with_name("sample.py")]
    if any(loss in PERCEPTUAL_OBJECTIVES for loss in manifest["losses"]):
        source_files.append(Path(__file__).with_name("lpips_loss.py"))
    if "hybrid" in manifest["losses"]:
        source_files.append(Path(__file__).with_name("hybrid_loss.py"))
    sources = {p.name: digest(p) for p in source_files}
    (output / "report_source").mkdir(exist_ok=True)
    for name in sources:
        (output / "report_source" / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    manifest["report_generation"] = {"generated_utc": datetime.now(timezone.utc).isoformat(),
                                     "source_sha256": sources}
    write_json(output / "manifest.json", manifest)
    print(f"Reports refreshed: {output}", flush=True)
    return output


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--images", nargs="+", default=["img/pearl_earring.jpg", "img/scream.jpg"])
    p.add_argument("--losses", nargs="+", choices=OBJECTIVE_NAMES, default=list(LOSS_FUNCTIONS))
    p.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    p.add_argument("--lpips-net", choices=["alex", "vgg", "squeeze"], default="alex")
    p.add_argument("--lpips-batch-size", type=int, default=50)
    p.add_argument("--torch-threads", type=int, default=4)
    p.add_argument("--mix-lambda", type=float, default=0.5)
    p.add_argument("--operators", choices=OPERATOR_NAMES, default="improved",
                   help="GA crossover/mutation: improved (elite parents, Gaussian mutation) or legacy (original)")
    p.add_argument("--shape-mode", choices=SHAPE_MODES, default="triangle",
                   help="Primitive: triangle, axis-aligned rectangle, or mixed (an extra gene chooses per shape)")
    p.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    p.add_argument("-g", "--generations", type=int, default=100)
    p.add_argument("-p", "--population", type=int, default=50)
    p.add_argument("-e", "--elite-count", type=int, default=10)
    p.add_argument("-s", "--shapes", type=int, default=100)
    p.add_argument("--width", type=int, default=100)
    p.add_argument("--height", type=int, default=100)
    p.add_argument("--workers", type=int, help="Default: 1 when LPIPS is selected, otherwise 3")
    p.add_argument("--output", help="New output directory; existing directories are never overwritten")
    p.add_argument("--report-only", help="Regenerate CSVs and figures from a completed experiment directory")
    a = p.parse_args(argv)
    if a.report_only:
        return a
    if a.workers is None:
        a.workers = 1 if any(loss in PERCEPTUAL_OBJECTIVES for loss in a.losses) else 3
    if min(a.generations, a.population, a.shapes, a.width, a.height, a.workers) < 1:
        p.error("Counts and dimensions must be positive")
    if not 1 <= a.elite_count < min(a.population, a.generations):
        p.error("Require 1 <= elite-count < min(population, generations)")
    if any(not 0 <= seed < 2**32 for seed in a.seeds):
        p.error("Seeds must be in [0, 2**32)")
    if a.lpips_batch_size < 1 or a.torch_threads < 1:
        p.error("LPIPS batch size and threads must be positive")
    if not np.isfinite(a.mix_lambda) or not 0 <= a.mix_lambda <= 1:
        p.error("mix-lambda must be finite and in [0, 1]")
    if any(loss in PERCEPTUAL_OBJECTIVES for loss in a.losses) and min(a.width, a.height) < 64:
        p.error("LPIPS requires image dimensions >= 64 in these experiments")
    if len(set(a.seeds)) != len(a.seeds) or len(set(a.losses)) != len(a.losses):
        p.error("Duplicate seeds/losses are not allowed")
    a.images = [(Path(ROOT_DIR) / path).resolve() for path in a.images]
    if len({path.stem for path in a.images}) != len(a.images):
        p.error("Image file stems must be unique")
    for path in a.images:
        if not path.is_file() or cv2.imread(str(path)) is None:
            p.error(f"Image is missing or unreadable: {path}")
    return a


def main(argv=None):
    args = parse_args(argv)
    if args.report_only:
        return refresh_reports(Path(ROOT_DIR) / args.report_only)
    output = Path(ROOT_DIR) / (args.output or f"Out/experiments/{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = {key: getattr(args, key) for key in ("generations", "population", "elite_count", "shapes", "width", "height",
                                                  "operators", "shape_mode")}
    config.update(device=args.device, lpips_net=args.lpips_net, lpips_batch_size=args.lpips_batch_size,
                  torch_threads=args.torch_threads, mix_lambda=args.mix_lambda,
                  hybrid_metrics="hybrid" in args.losses,
                  perceptual_metrics=any(loss in PERCEPTUAL_OBJECTIVES for loss in args.losses))
    manifest = {"started_utc": datetime.now(timezone.utc).isoformat(), "status": "running",
                "config": config, "losses": args.losses, "seeds": args.seeds, "workers": args.workers,
                "images": [{"id": p.stem, "path": str(p), "sha256": digest(p)} for p in args.images],
                "python": platform.python_version(), "platform": platform.platform(),
                "packages": {name: importlib.metadata.version(name) for name in ("numpy", "opencv-python", "matplotlib", "pandas", "tqdm")},
                "source_sha256": {p.name: digest(p) for p in (Path(__file__), Path(__file__).with_name("sample.py"))},
                "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, capture_output=True, text=True).stdout.strip(),
                "notes": [f"GA operators: {args.operators}; best means observed minimum, not proven global minimum.",
                          "Independent starts with matched seeds; no previous results are loaded.",
                          "Best and final solutions are evaluated with all three metrics.",
                          "MSE and RMSE induce the same ranking; compare their matched-seed trajectories.",
                          "No human ratings have been collected."]}
    write_json(output / "manifest.json", manifest)
    if any(loss in PERCEPTUAL_OBJECTIVES for loss in args.losses):
        manifest["packages"].update({p: importlib.metadata.version(p) for p in ("torch", "torchvision", "lpips")})
        manifest["source_sha256"]["lpips_loss.py"] = digest(Path(__file__).with_name("lpips_loss.py"))
        if "hybrid" in args.losses:
            manifest["source_sha256"]["hybrid_loss.py"] = digest(Path(__file__).with_name("hybrid_loss.py"))
        manifest["notes"].append("All objectives' best/final solutions are also scored by the same frozen LPIPS model.")
        write_json(output / "manifest.json", manifest)
    # Save exact source, including local changes, for later reproduction.
    (output / "source").mkdir()
    for name in manifest["source_sha256"]:
        (output / "source" / name).write_bytes(Path(__file__).with_name(name).read_bytes())
    tasks = [dict(config, output=str(output), image=image["path"], image_id=image["id"], loss=loss, seed=seed,
                  name=f"{image['id']}/{loss}/seed_{seed}")
             for image in manifest["images"] for loss in args.losses for seed in args.seeds]
    results, errors = [], []
    print(f"Output: {output}\nExperiments: {len(tasks)} / workers: {args.workers}", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        pending = {pool.submit(run_one, task): task for task in tasks}
        while pending:
            done, _ = wait(pending, timeout=30, return_when=FIRST_COMPLETED)
            if not done:
                print(f"Running: {len(results)}/{len(tasks)} completed, {len(errors)} failed", flush=True)
            for future in done:
                task = pending.pop(future)
                try:
                    result = future.result()
                    results.append(result)
                    print(f"[{len(results) + len(errors)}/{len(tasks)}] {result['run']} "
                          f"best {result['loss']}={result['best_' + result['loss']]:.4f} "
                          f"({result['seconds']:.1f}s)", flush=True)
                except Exception as exc:
                    errors.append({"run": task["name"], "error": repr(exc)})
                    print(f"FAILED: {task['name']}: {exc}", flush=True)
                write_json(output / "progress.json", {"completed": results, "errors": errors, "total": len(tasks)})
    if errors:
        manifest["status"] = "failed"
    else:
        summarize(output, results, manifest)
        make_figures(output, results, manifest)
        manifest["status"] = "complete"
    manifest["finished_utc"] = datetime.now(timezone.utc).isoformat()
    write_json(output / "manifest.json", manifest)
    if errors:
        raise RuntimeError(f"{len(errors)} experiments failed; see progress.json and run.log")
    print(f"Complete: {output}", flush=True)
    return output


if __name__ == "__main__":
    main()
