"""Error versus number of triangles, L(n), from completed experiment directories.

The GA chooses triangles one layer at a time and each layer only sees the layers before it,
so the first n triangles of a solution are themselves an n-triangle approximation.
For every run this script re-renders the best solution triangle by triangle and records
RMSE and MAE after each triangle (n = 0 is the gray canvas).

It also picks the triangle count that minimizes L(n) + c * n for given penalties c
(error units per triangle): adding a triangle pays off only while it lowers the error by more than c.

Runs made with --shape-mode rectangle or mixed are re-rendered with their own shapes;
curves are grouped by shape mode and budget.
"""

import argparse
import csv
from datetime import datetime
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import save_image, write_csv, write_json
from sample import LOSS_FUNCTIONS, ROOT_DIR, triangleGA

METRICS = ("rmse", "mae")
DEFAULT_PENALTIES = (0.1, 0.05, 0.02, 0.01)
STRIP_COUNTS = (10, 25, 50, 100, 150, 200)


def prefix_curve(genes, target, width, height, shape_mode="triangle"):
    """Metrics after each shape; index n is the image with the first n shapes."""
    ga = object.__new__(triangleGA)
    ga.w_aim, ga.h_aim, ga.ShapeMode = width, height, shape_mode
    image = np.full((height, width, 3), 128, dtype=np.uint8)
    rows, images = [], [image]
    for n in range(len(genes) + 1):
        if n:
            image = ga.make_triangle(image, genes[n - 1])
            images.append(image)
        rows.append({metric: LOSS_FUNCTIONS[metric](target, image) for metric in METRICS})
    return rows, images


def penalized_count(values, penalty):
    """Smallest n minimizing values[n] + penalty * n, and whether it is the last available n."""
    scores = np.asarray(values, dtype=np.float64) + penalty * np.arange(len(values))
    best = int(np.argmin(scores))
    return best, best == len(values) - 1


def load_runs(directory):
    directory = Path(directory)
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("status") != "complete":
        raise ValueError(f"Experiment is not complete: {directory}")
    config = manifest["config"]
    width, height = config["width"], config["height"]
    images = {image["id"]: image["path"] for image in manifest["images"]}
    with (directory / "summary.csv").open(encoding="utf-8-sig") as fp:
        summary = list(csv.DictReader(fp))
    targets = {}
    for row in summary:
        if row["loss"] not in METRICS:
            continue
        if row["image"] not in targets:
            target = cv2.imread(images[row["image"]])
            if target is None:
                raise FileNotFoundError(images[row["image"]])
            targets[row["image"]] = cv2.resize(cv2.cvtColor(target, cv2.COLOR_BGR2RGB), (width, height))
        best = json.loads((directory / "runs" / row["run"] / "best.json").read_text(encoding="utf-8"))
        yield {"experiment": directory.name, "image": row["image"], "loss": row["loss"],
               "seed": int(row["seed"]), "budget": len(best["genes"]), "operators": row.get("operators", ""),
               "shape_mode": best.get("shape_mode", "triangle"),
               "genes": best["genes"], "target": targets[row["image"]], "width": width, "height": height,
               "expected": float(row[f"best_{row['loss']}"])}


def plot_curves(output, image, rows, penalties):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    for column, loss in enumerate(METRICS):
        subset = [r for r in rows if r["image"] == image and r["loss"] == loss]
        window = 10
        if not subset:
            axes[0, column].set_title(f"{image} / no {loss.upper()} runs")
            axes[0, column].axis("off")
            axes[1, column].axis("off")
            continue
        for budget, mode in sorted({(r["budget"], r["shape_mode"]) for r in subset}):
            group = [r for r in subset if r["budget"] == budget and r["shape_mode"] == mode]
            runs = sorted({(r["experiment"], r["seed"]) for r in group})
            curves = np.array([[r[loss] for r in group if (r["experiment"], r["seed"]) == run] for run in runs])
            n = np.arange(curves.shape[1])
            mean = curves.mean(axis=0)
            line, = axes[0, column].plot(n, mean, label=f"{mode} x {budget} (n={len(runs)} runs)")
            axes[0, column].fill_between(n, curves.min(axis=0), curves.max(axis=0), color=line.get_color(), alpha=0.2)
            gain = -np.diff(mean)
            window = min(10, len(gain))
            smooth = np.convolve(gain, np.ones(window) / window, mode="valid")
            smooth = np.where(smooth > 0, smooth, np.nan)   # log axis: hide stretches where the error did not drop
            axes[1, column].plot(np.arange(1, len(smooth) + 1) + window // 2, smooth, color=line.get_color(),
                                 label=f"{mode} x {budget}")
        for penalty in penalties:
            axes[1, column].axhline(penalty, color="gray", linewidth=0.8, linestyle=":")
            axes[1, column].text(1, penalty, f" c={penalty:g}", va="bottom", fontsize=8, color="gray")
        axes[0, column].set(title=f"{image} / optimized for {loss.upper()}", xlabel="shapes n",
                            ylabel=f"{loss.upper()} after n triangles")
        axes[1, column].set(title=f"error decrease per shape ({window}-shape moving average)",
                            xlabel="shapes n", ylabel=f"-dL/dn ({loss.upper()} per shape)", yscale="log")
        axes[0, column].grid(alpha=0.3)
        axes[1, column].grid(alpha=0.3, which="both")
        axes[0, column].legend()
    fig.suptitle("Shaded: min-max over seeds. Dotted: penalties c in L(n) + c*n")
    fig.savefig(output / f"curve_{image}.png", dpi=130)
    plt.close(fig)


def plot_strip(output, run, images):
    counts = [n for n in STRIP_COUNTS if n < run["budget"]] + [run["budget"]]   # always end with the full solution
    fig, axes = plt.subplots(1, len(counts) + 1, figsize=(2.6 * (len(counts) + 1), 2.6 * run["height"] / run["width"] + 0.8),
                             constrained_layout=True)
    axes[0].imshow(run["target"])
    axes[0].set_title("target")
    for ax, n in zip(axes[1:], counts):
        ax.imshow(np.clip(images[n], 0, 255).astype(np.uint8))
        ax.set_title(f"n={n}\n{run['loss'].upper()} {LOSS_FUNCTIONS[run['loss']](run['target'], images[n]):.2f}")
    for ax in axes:
        ax.axis("off")
    fig.suptitle(f"{run['image']} / {run['loss'].upper()} / {run['shape_mode']} x {run['budget']} / seed {run['seed']}")
    prefix = "" if run["shape_mode"] == "triangle" else f"{run['shape_mode']}_"
    name = f"strip_{run['image']}_{run['loss']}_{prefix}{run['budget']}_seed{run['seed']}"
    fig.savefig(output / f"{name}.png", dpi=130)
    plt.close(fig)
    for n in counts:
        save_image(output / "images" / f"{name}_n{n}.png", images[n])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("experiments", nargs="+", help="Completed experiment.py output directories")
    p.add_argument("--penalties", nargs="+", type=float, default=list(DEFAULT_PENALTIES),
                   help="Per-triangle penalties c (error units) for argmin L(n) + c*n")
    p.add_argument("--strip-seed", type=int, default=0, help="Seed whose images are shown at several n")
    p.add_argument("--output", help="New output directory (default: Out/analysis/shape_curve_<time>)")
    a = p.parse_args(argv)
    if any(not np.isfinite(c) or c < 0 for c in a.penalties):
        p.error("Penalties must be finite and non-negative")
    a.experiments = [(Path(ROOT_DIR) / path).resolve() for path in a.experiments]
    for path in a.experiments:
        if not (path / "manifest.json").is_file():
            p.error(f"Not an experiment directory: {path}")
    return a


def main(argv=None):
    args = parse_args(argv)
    output = (Path(ROOT_DIR) / (args.output or f"Out/analysis/shape_curve_{datetime.now().strftime('%Y%m%d_%H%M%S')}")).resolve()
    output.mkdir(parents=True, exist_ok=False)
    (output / "images").mkdir()
    curve_rows, choice_rows = [], []
    for directory in args.experiments:
        for run in load_runs(directory):
            rows, images = prefix_curve(run["genes"], run["target"], run["width"], run["height"], run["shape_mode"])
            if not np.isclose(rows[-1][run["loss"]], run["expected"], rtol=1e-9, atol=1e-9):
                raise AssertionError(f"Re-rendered best solution does not match summary.csv: {run['experiment']} {run['image']}")
            key = {name: run[name] for name in ("experiment", "image", "loss", "seed", "budget", "operators",
                                                       "shape_mode")}
            for n, metrics in enumerate(rows):
                curve_rows.append({**key, "n": n, **metrics})
            for penalty in args.penalties:
                count, at_budget = penalized_count([m[run["loss"]] for m in rows], penalty)
                choice_rows.append({**key, "penalty": penalty, "n_star": count, "reached_budget": at_budget,
                                    "objective_value": rows[count][run["loss"]],
                                    "objective_value_at_budget": rows[-1][run["loss"]]})
            if run["seed"] == args.strip_seed:
                plot_strip(output, run, images)
    write_csv(output / "curves.csv", curve_rows)
    write_csv(output / "penalized_counts.csv", choice_rows)
    for image in sorted({r["image"] for r in curve_rows}):
        plot_curves(output, image, curve_rows, args.penalties)
    write_json(output / "manifest.json", {
        "experiments": [str(path) for path in args.experiments], "penalties": args.penalties,
        "strip_seed": args.strip_seed, "metrics": list(METRICS),
        "notes": ["Curves re-render each run's best solution; n=0 is the gray canvas.",
                  "The first n triangles of a longer run are an n-triangle approximation because the GA "
                  "chooses layers in order, but they were optimized with a different generation/RNG history "
                  "than a run whose budget is n.",
                  "n_star minimizes L(n) + penalty*n over 0..budget; reached_budget=True means adding more "
                  "triangles may still pay off."]})
    print(f"Saved: {output}")
    return output


if __name__ == "__main__":
    main()
