"""Analyse IEC logs: what predicts a person's choices, and does LPIPS or RMSE predict them?

Every generation turns into paired comparisons "chosen > not chosen" (shown together).
For each picture the script computes features: the style values, the base (lambda, shape mode)
and image measures (RMSE and LPIPS to the target, edge density, colorfulness, brightness).

* agreement: share of pairs in which the chosen picture is closer to the target (lower RMSE /
  lower LPIPS). 0.5 means the measure says nothing about the choice.
* preference model: Bradley-Terry, P(a chosen over b) = sigmoid(w . (x_a - x_b)), on standardized
  features with L2 regularization. The weights w are that person's preference.
  Accuracy is measured on held-out generations, on the other image (trained on one picture,
  tested on the other) and on other participants (does one person's model fit another?).

Pairs from one generation share pictures, so p-values treat them as independent and are optimistic.
"""

import argparse
import csv
import json
from pathlib import Path

import cv2
import numpy as np

import iec

STYLE_FEATURES = list(iec.STYLE_NAMES)
BASE_FEATURES = ["lambda", "rectangle", "mixed"]
IMAGE_FEATURES = ["rmse", "lpips", "edge_density", "colorfulness", "brightness"]
FEATURES = STYLE_FEATURES + BASE_FEATURES + IMAGE_FEATURES
METRICS = ("rmse", "lpips")   # lower = closer to the target


def picture_features(picture, target):
    gray = cv2.cvtColor(picture, cv2.COLOR_RGB2GRAY)
    rgb = picture.astype(float)
    rg, yb = rgb[..., 0] - rgb[..., 1], 0.5 * (rgb[..., 0] + rgb[..., 1]) - rgb[..., 2]
    return {"rmse": float(np.sqrt(np.mean((rgb - target.astype(float)) ** 2))),
            "edge_density": float(np.mean(cv2.Canny(gray, 50, 150) > 0)),
            # Hasler and Suesstrunk (2003)
            "colorfulness": float(np.hypot(rg.std(), yb.std()) + 0.3 * np.hypot(rg.mean(), yb.mean())),
            "brightness": float(gray.mean() / 255)}


class FeatureTable:
    """Features of every distinct picture (image, base, style) that was shown."""

    def __init__(self, bases, lpips=None):
        self.bases, self.lpips, self.rows, self.targets = bases, lpips, {}, {}

    @staticmethod
    def params(shown):
        """Parameter values as shown: logs record them, so logs made with other ranges still read correctly."""
        return shown.get("params") or iec.decode_style(shown["style"])

    def key(self, image_id, shown):
        return image_id, shown["base"], tuple(sorted(self.params(shown).items()))

    def add(self, image_id, shown):
        key = self.key(image_id, shown)
        if key in self.rows:
            return self.rows[key]
        image = self.bases["images"][image_id]
        base = image["bases"][shown["base"]]
        if image_id not in self.targets:
            self.targets[image_id] = iec.load_target(image)
        params = self.params(shown)
        picture = iec.render(base["genes"], base["shape_mode"], image["width"], image["height"], params)
        row = {**params, "lambda": base["lambda"],
               "rectangle": float(base["shape_mode"] == "rectangle"), "mixed": float(base["shape_mode"] == "mixed"),
               **picture_features(picture, self.targets[image_id]), "lpips": np.nan,
               "image": image_id, "base_id": base["id"]}
        row["_picture"] = picture
        self.rows[key] = row
        return row

    def fill_lpips(self):
        if self.lpips is None:
            return
        for image_id, target in self.targets.items():
            keys = [k for k in self.rows if k[0] == image_id and np.isnan(self.rows[k]["lpips"])]
            if keys:
                scores = self.lpips.batch(target, np.stack([self.rows[k]["_picture"] for k in keys]))
                for k, score in zip(keys, scores):
                    self.rows[k]["lpips"] = float(score)


def load_logs(paths):
    files = []
    for path in map(Path, paths):
        files += sorted(path.glob("*.json")) if path.is_dir() else [path]
    logs = []
    for file in files:
        log = json.loads(file.read_text(encoding="utf-8"))
        if log.get("format") != 1 or "rounds" not in log:
            raise ValueError(f"{file}: not an IEC log")
        log["_file"] = file.name
        logs.append(log)
    if not logs:
        raise ValueError("no IEC logs found")
    names = [log["participant"] for log in logs]
    if len(names) != len(set(names)):
        raise ValueError(f"participant names must be unique across logs: {names}")
    return logs


def build_pairs(logs, table):
    pairs = []
    for log in logs:
        for round_ in log["rounds"]:
            rows = {shown["id"]: table.add(round_["image"], shown) for shown in round_["shown"]}
            chosen = set(round_["selected"])
            for winner in round_["selected"]:
                for loser in (i for i in rows if i not in chosen):
                    pairs.append({"participant": log["participant"], "image": round_["image"],
                                  "generation": round_["generation"], "winner": rows[winner], "loser": rows[loser]})
    table.fill_lpips()
    return pairs


def design(pairs, features):
    return np.array([[p["winner"][f] - p["loser"][f] for f in features] for p in pairs], dtype=float)


def fit_preference(pairs, features, scale, l2=1.0, iterations=50):
    """Bradley-Terry weights on standardized feature differences (no intercept)."""
    x = design(pairs, features) / scale
    x, y = np.vstack([x, -x]), np.r_[np.ones(len(x)), np.zeros(len(x))]
    w = np.zeros(x.shape[1])
    for _ in range(iterations):
        p = 1 / (1 + np.exp(-x @ w))
        gradient = x.T @ (p - y) + l2 * w
        hessian = (x * (p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        step = np.linalg.solve(hessian, gradient)
        w -= step
        if np.abs(step).max() < 1e-10:
            break
    return w


def accuracy(pairs, features, scale, w):
    if not pairs:
        return np.nan
    margin = design(pairs, features) / scale @ w
    return float(np.mean((margin > 0) + 0.5 * (margin == 0)))


def agreement(pairs, metric):
    """Share of pairs where the chosen picture has the lower metric (ties left out)."""
    from scipy.stats import binomtest
    diff = np.array([p["winner"][metric] - p["loser"][metric] for p in pairs], dtype=float)
    diff = diff[np.isfinite(diff) & (diff != 0)]
    if len(diff) == 0:
        return {"pairs": 0, "agreement": np.nan, "p_value": np.nan}
    hits = int(np.sum(diff < 0))
    return {"pairs": len(diff), "agreement": hits / len(diff), "p_value": binomtest(hits, len(diff)).pvalue}


def analyse(logs, bases, lpips=None, l2=1.0):
    table = FeatureTable(bases, lpips)
    pairs = build_pairs(logs, table)
    features = [f for f in FEATURES if all(np.isfinite(r[f]) for r in table.rows.values())]
    values = np.array([[r[f] for f in features] for r in table.rows.values()])
    scale = values.std(axis=0)
    features = [f for f, s in zip(features, scale) if s > 0]
    scale = scale[scale > 0]
    participants = [log["participant"] for log in logs]
    images = list(dict.fromkeys(p["image"] for p in pairs))
    evaluation, coefficients = [], []

    def subset(participant=None, image=None, generation=None, exclude_generation=None):
        return [p for p in pairs if (participant is None or p["participant"] == participant)
                and (image is None or p["image"] == image)
                and (generation is None or p["generation"] == generation[1] and p["image"] == generation[0])
                and (exclude_generation is None or (p["image"], p["generation"]) != exclude_generation)]

    for participant in participants:
        own = subset(participant)
        w = fit_preference(own, features, scale, l2)
        coefficients.append({"participant": participant, **dict(zip(features, w))})
        rounds = sorted({(p["image"], p["generation"]) for p in own})
        held_out = [accuracy(subset(participant, generation=r), features, scale,
                             fit_preference(subset(participant, exclude_generation=r), features, scale, l2)) * len(subset(participant, generation=r))
                    for r in rounds]
        row = {"participant": participant, "pairs": len(own), "fit_accuracy": accuracy(own, features, scale, w),
               "held_out_generation_accuracy": float(np.sum(held_out) / len(own)) if own else np.nan}
        for train in images:
            for test in images:
                if train != test and subset(participant, train) and subset(participant, test):
                    row[f"train_{train}_test_{test}_accuracy"] = accuracy(
                        subset(participant, test), features, scale, fit_preference(subset(participant, train), features, scale, l2))
        for other in participants:
            if other != participant:
                row[f"model_of_{other}_accuracy"] = accuracy(own, features, scale, fit_preference(subset(other), features, scale, l2))
        for metric in METRICS:
            if metric in features:
                result = agreement(own, metric)
                row.update({f"{metric}_pairs": result["pairs"], f"{metric}_agreement": result["agreement"],
                            f"{metric}_p_value": result["p_value"]})
        evaluation.append(row)
    return {"pairs": pairs, "table": table, "features": features, "scale": scale,
            "coefficients": coefficients, "evaluation": evaluation}


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open("w", newline="", encoding="utf-8-sig") as fp:
        writer = csv.DictWriter(fp, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def plot_coefficients(path, result):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    features, rows = result["features"], result["coefficients"]
    fig, ax = plt.subplots(figsize=(max(7, 0.7 * len(features)), 4), constrained_layout=True)
    width = 0.8 / len(rows)
    for i, row in enumerate(rows):
        ax.bar(np.arange(len(features)) + (i - (len(rows) - 1) / 2) * width, [row[f] for f in features], width,
               label=row["participant"])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(np.arange(len(features)), features, rotation=45, ha="right")
    ax.set(ylabel="weight per 1 SD (positive = preferred more)", title="Preference model (Bradley-Terry)")
    ax.legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_favorites(path, logs, bases):
    """Each participant's choices in the last generation of each image, next to the target."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    images = list(dict.fromkeys(image for log in logs for image in log["image_order"]))
    columns = 1 + max(log["max_selected"] for log in logs)
    fig, axes = plt.subplots(len(logs) * len(images), columns, figsize=(2 * columns, 2 * len(logs) * len(images)),
                             squeeze=False, constrained_layout=True)
    for ax in axes.flat:
        ax.axis("off")
    for i, log in enumerate(logs):
        for j, image_id in enumerate(images):
            row = axes[i * len(images) + j]
            row[0].imshow(iec.load_target(bases["images"][image_id]))
            row[0].set_title(f"{log['participant']} / {image_id}", fontsize=8)
            rounds = [r for r in log["rounds"] if r["image"] == image_id]
            if not rounds:
                continue
            last = rounds[-1]
            shown = {s["id"]: s for s in last["shown"]}
            for k, chosen in enumerate(last["selected"]):
                s = shown[chosen]
                row[k + 1].imshow(iec.render_individual(bases, image_id, iec.Individual(s["id"], s["base"], s["style"], "")))
                row[k + 1].set_title(f"{s['base_id']}", fontsize=7)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def simulate_log(bases, participant, image_order, weights, seed, noise=0.5, picks=2, generations=10):
    """A virtual participant who picks the pictures with the highest weights . features (+ noise)."""
    rng = np.random.default_rng(seed + 1)
    session = iec.Session(bases, participant, image_order, seed=seed, generations=generations)
    table = FeatureTable(bases)
    while not session.finished:
        shown = [{"id": i.id, "base": i.base, "style": i.style} for i in session.displayed()]
        utility = [sum(w * table.add(session.image_id, s)[f] for f, w in weights.items()) for s in shown]
        utility = np.array(utility) + rng.normal(0, noise, len(shown))
        session.choose([int(i) for i in np.argsort(utility)[::-1][:picks]])
    return session.log


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("logs", nargs="+", help="IEC log files or folders of them")
    parser.add_argument("--bases", default=str(iec.ROOT_DIR / "data/iec_bases.json"))
    parser.add_argument("--output", required=True)
    parser.add_argument("--no-lpips", action="store_true", help="skip LPIPS (needs torch and lpips otherwise)")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--l2", type=float, default=1.0, help="L2 regularization of the preference model")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.output)
    if output.exists():
        raise SystemExit(f"{output} already exists; choose a new folder")
    bases = iec.load_bases(args.bases)
    logs = load_logs(args.logs)
    for log in logs:
        if log.get("bases_sha256") != bases.get("sha256"):
            print(f"Warning: {log['_file']} was recorded with different bases")
    lpips = None
    if not args.no_lpips:
        from lpips_loss import LPIPSLoss
        lpips = LPIPSLoss(device=args.device)
    result = analyse(logs, bases, lpips, args.l2)
    output.mkdir(parents=True)
    write_csv(output / "pictures.csv", [{k: v for k, v in r.items() if k != "_picture"} for r in result["table"].rows.values()])
    write_csv(output / "pairs.csv", [{"participant": p["participant"], "image": p["image"], "generation": p["generation"],
                                      **{f"diff_{f}": p["winner"][f] - p["loser"][f] for f in result["features"]}}
                                     for p in result["pairs"]])
    write_csv(output / "coefficients.csv", result["coefficients"])
    write_csv(output / "evaluation.csv", result["evaluation"])
    plot_coefficients(output / "coefficients.png", result)
    plot_favorites(output / "favorites.png", logs, bases)
    (output / "manifest.json").write_text(json.dumps({
        "logs": [log["_file"] for log in logs], "bases_sha256": bases.get("sha256"), "features": result["features"],
        "l2": args.l2, "lpips": lpips.metadata if lpips is not None and hasattr(lpips, "metadata") else None,
        "notes": ["Pairs within a generation share pictures; p-values assume independence and are optimistic."]},
        ensure_ascii=False, indent=2), encoding="utf-8")
    for row in result["evaluation"]:
        print(json.dumps(row, ensure_ascii=False))
    print("Saved:", output)
    return output


if __name__ == "__main__":
    main()
