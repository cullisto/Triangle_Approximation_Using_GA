"""Interactive evolution (IEC) of the style of finished triangle approximations.

The GA has already fitted the shapes ("bases": finished solutions for several objectives and
shape modes). A person does not evolve the 900-dimensional shape genes directly; they evolve a
small style genome that is applied when a base is drawn:

    base            which finished solution to draw (lambda / shape mode / seed)
    shape_fraction  draw only the first n shapes (the layers form an n-shape approximation)
    alpha           opacity of each shape (the GA used 0.5)
    saturation      color saturation of the finished picture
    contrast        contrast of the finished picture around 128
    shrink          shrink each shape around its center (gaps appear between shapes)
    background      gray level of the empty canvas (the GA used 128)

With the default style the picture is exactly the GA's own rendering (`experiment.render`).
Redrawing needs no search, so a generation of 9 pictures is ready at once.

Subcommand `export` collects bases from completed experiment folders into one JSON file.
"""

import argparse
import csv
import hashlib
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import time

import cv2
import numpy as np

ROOT_DIR = Path(__file__).resolve().parents[1]
SHAPE_TYPE_GENE = 9

# name, low, high, default (the GA's own rendering)
# Ranges are kept narrow enough that a picture stays recognisable: drawn uniformly over wider ranges
# (0.1-1, 0.2-0.9, 0-2, 0.5-1.5, 0.4-1, 0-255) the median RMSE was 2.4-2.7x the GA solution's.
STYLE_PARAMS = (
    ("shape_fraction", 0.5, 1.0, 1.0),
    ("alpha", 0.35, 0.75, 0.5),
    ("saturation", 0.5, 1.5, 1.0),
    ("contrast", 0.8, 1.2, 1.0),
    ("shrink", 0.85, 1.0, 1.0),
    ("background", 64.0, 192.0, 128.0),
)
STYLE_NAMES = tuple(name for name, *_ in STYLE_PARAMS)
DEFAULT_STYLE = {name: default for name, _, _, default in STYLE_PARAMS}
DEFAULT_UNIT = np.array([(default - low) / (high - low) for _, low, high, default in STYLE_PARAMS])
INITIAL_SIGMA = 0.25   # spread (in the unit genome) of new styles around DEFAULT_UNIT


def round_half_up(values):
    return np.floor(np.asarray(values, dtype=float) + 0.5)


def decode_style(unit):
    """Map a style genome in [0, 1]^6 to parameter values."""
    if len(unit) != len(STYLE_PARAMS):
        raise ValueError(f"style genome needs {len(STYLE_PARAMS)} values")
    return {name: low + float(np.clip(u, 0.0, 1.0)) * (high - low) for (name, low, high, _), u in zip(STYLE_PARAMS, unit)}


def encode_style(style):
    return [(style[name] - low) / (high - low) for name, low, high, _ in STYLE_PARAMS]


def draw_shape(canvas, gene, width, height, shape, alpha, shrink):
    """One shape over an int canvas, as `triangleGA.make_triangle` does when alpha=0.5 and shrink=1."""
    points = np.array([gene[0] * width, gene[1] * height, (gene[2] - 0.5) * width,
                       (gene[3] - 0.5) * height, (gene[4] - 0.5) * width, (gene[5] - 0.5) * height])
    color = tuple(int(c) for c in (np.array(gene[6:9]) * 256).astype(int))
    tmp = canvas.astype(np.uint8)
    if shape == "rectangle":
        x, y = points[0], points[1]
        half_w, half_h = abs(points[2]) * shrink, abs(points[3]) * shrink
        cv2.rectangle(tmp, (int(x - half_w), int(y - half_h)), (int(x + half_w), int(y + half_h)), color, -1)
    else:
        p = points.astype(int)
        vertices = np.array([[p[0], p[1]], [p[0] + p[2], p[1] + p[3]], [p[0] + p[4], p[1] + p[5]]])
        if shrink != 1.0:
            center = vertices.mean(axis=0)
            vertices = round_half_up(center + shrink * (vertices - center)).astype(int)
        cv2.fillConvexPoly(tmp, points=vertices, color=color)
    return (alpha * tmp + (1 - alpha) * canvas).astype(int)


def render(genes, shape_mode, width, height, style=None):
    """RGB uint8 picture of a base drawn with a style (parameter values, not the unit genome)."""
    style = {**DEFAULT_STYLE, **(style or {})}
    count = max(1, int(round_half_up(style["shape_fraction"] * len(genes))))
    canvas = np.full((height, width, 3), int(round_half_up(style["background"])), dtype=int)
    for gene in genes[:count]:
        shape = shape_mode
        if shape_mode == "mixed":
            shape = "triangle" if gene[SHAPE_TYPE_GENE] < 0.5 else "rectangle"
        canvas = draw_shape(canvas, gene, width, height, shape, style["alpha"], style["shrink"])
    image = canvas.astype(float)
    if style["saturation"] != 1.0:
        luminance = image @ np.array([0.299, 0.587, 0.114])
        image = luminance[..., None] + style["saturation"] * (image - luminance[..., None])
    if style["contrast"] != 1.0:
        image = 128 + style["contrast"] * (image - 128)
    return np.clip(round_half_up(image), 0, 255).astype(np.uint8)


def load_bases(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if data.get("format") != 1:
        raise ValueError(f"{path}: unknown bases format")
    return data


def load_target(image, root=ROOT_DIR):
    bgr = cv2.imread(str(Path(root) / image["path"]))
    if bgr is None:
        raise FileNotFoundError(Path(root) / image["path"])
    return cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), (image["width"], image["height"]))


def render_individual(bases, image_id, individual):
    image = bases["images"][image_id]
    base = image["bases"][individual.base]
    return render(base["genes"], base["shape_mode"], image["width"], image["height"], decode_style(individual.style))


@dataclass
class Individual:
    id: int
    base: int
    style: list
    origin: str
    parents: list = field(default_factory=list)


class Evolution:
    """Elitist GA driven by a person's choice of 1..max_selected favorites per generation."""

    def __init__(self, base_count, rng, population=9, max_selected=3, immigrants=1,
                 sigma_start=0.15, sigma_end=0.05, mutation_rate=0.5, base_mutation_rate=0.15, generations=10,
                 initial_sigma=INITIAL_SIGMA):
        if population < max_selected + immigrants + 1:
            raise ValueError("population too small for the elites and immigrants")
        self.base_count, self.rng, self.population = base_count, rng, population
        self.max_selected, self.immigrants, self.generations = max_selected, immigrants, generations
        self.sigma_start, self.sigma_end = sigma_start, sigma_end
        self.mutation_rate, self.base_mutation_rate = mutation_rate, base_mutation_rate
        self.initial_sigma = initial_sigma
        self.next_id = 0

    def new(self, base, style, origin, parents=()):
        individual = Individual(self.next_id, int(base), [float(v) for v in style], origin, list(parents))
        self.next_id += 1
        return individual

    def random_individual(self, origin, base=None):
        """A new style near the GA's own (the default), so that new pictures start recognisable."""
        base = self.rng.integers(self.base_count) if base is None else base
        style = np.clip(self.rng.normal(DEFAULT_UNIT, self.initial_sigma), 0.0, 1.0)
        return self.new(base, style, origin)

    def initial(self):
        bases = self.rng.permutation(self.base_count)[:self.population]
        bases = np.resize(bases, self.population)   # repeats bases only when there are fewer than the population
        return [self.random_individual("random", base) for base in bases]

    def sigma(self, generation):
        progress = min(1.0, generation / max(1, self.generations - 1))
        return self.sigma_start + (self.sigma_end - self.sigma_start) * progress

    def child(self, parents, generation):
        a, b = (parents[i] for i in self.rng.integers(len(parents), size=2))
        base = a.base if self.rng.random() < 0.5 else b.base
        if self.rng.random() < self.base_mutation_rate:
            base = self.rng.integers(self.base_count)
        style = np.where(self.rng.random(len(STYLE_PARAMS)) < 0.5, a.style, b.style)
        mutate = self.rng.random(len(STYLE_PARAMS)) < self.mutation_rate
        style = np.clip(style + mutate * self.rng.normal(0.0, self.sigma(generation), len(STYLE_PARAMS)), 0.0, 1.0)
        return self.new(base, style, "child", sorted({a.id, b.id}))

    def next(self, population, selected_ids, generation):
        """Population for `generation` (the next one) from the people's favorites of the previous one."""
        chosen = [individual for individual in population if individual.id in set(selected_ids)]
        if not 1 <= len(chosen) <= self.max_selected or len(chosen) != len(selected_ids):
            raise ValueError(f"select 1 to {self.max_selected} shown pictures")
        elites = [Individual(**{**asdict(i), "origin": "elite", "parents": [i.id]}) for i in chosen]
        immigrants = [self.random_individual("immigrant") for _ in range(self.immigrants)]
        children = [self.child(chosen, generation) for _ in range(self.population - len(elites) - len(immigrants))]
        return elites + immigrants + children


class Session:
    """One participant: every image in order, `generations` choices per image, everything logged."""

    def __init__(self, bases, participant, image_order, seed=None, population=9, generations=10, max_selected=3,
                 instruction="", show_target=True):
        unknown = [image for image in image_order if image not in bases["images"]]
        if unknown or not image_order:
            raise ValueError(f"unknown images: {unknown}")
        self.seed = int(np.random.SeedSequence().entropy % 2**32) if seed is None else int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.bases, self.image_order = bases, list(image_order)
        self.population_size, self.generations, self.max_selected = population, generations, max_selected
        self.log = {"format": 1, "participant": participant, "seed": self.seed, "image_order": self.image_order,
                    "population": population, "generations": generations, "max_selected": max_selected,
                    "instruction": instruction, "show_target": show_target,
                    "style_params": [list(p) for p in STYLE_PARAMS], "initial_sigma": INITIAL_SIGMA,
                    "bases_sha256": bases.get("sha256"),
                    "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "finished": None, "rounds": []}
        self.image_index, self.generation = 0, 0
        self.start_image()

    def start_image(self):
        count = len(self.bases["images"][self.image_id]["bases"])
        self.evolution = Evolution(count, self.rng, self.population_size, self.max_selected, generations=self.generations)
        self.generation = 0
        self.show(self.evolution.initial())

    def show(self, population):
        self.population = population
        self.order = [int(i) for i in self.rng.permutation(len(population))]   # display position -> individual
        self.shown_at = time.perf_counter()

    @property
    def image_id(self):
        return self.image_order[self.image_index]

    @property
    def finished(self):
        return self.log["finished"] is not None

    def displayed(self):
        return [self.population[i] for i in self.order]

    def picture(self, individual):
        return render_individual(self.bases, self.image_id, individual)

    def choose(self, positions):
        """Record the favorites (display positions) and move to the next generation or image."""
        if self.finished:
            raise RuntimeError("session already finished")
        shown = self.displayed()
        if len(set(positions)) != len(positions) or not all(0 <= p < len(shown) for p in positions):
            raise ValueError("invalid positions")
        selected = [shown[p].id for p in positions]
        if not 1 <= len(selected) <= self.max_selected:
            raise ValueError(f"select 1 to {self.max_selected} pictures")
        bases = self.bases["images"][self.image_id]["bases"]
        self.log["rounds"].append({
            "image": self.image_id, "generation": self.generation,
            "seconds": round(time.perf_counter() - self.shown_at, 3), "selected": selected,
            "shown": [{**asdict(individual), "position": position, "base_id": bases[individual.base]["id"],
                       "params": decode_style(individual.style)} for position, individual in enumerate(shown)]})
        if self.generation + 1 < self.generations:
            self.generation += 1
            self.show(self.evolution.next(self.population, selected, self.generation))
        elif self.image_index + 1 < len(self.image_order):
            self.image_index += 1
            self.start_image()
        else:
            self.log["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        safe = "".join(c if c.isalnum() or c in "-_" else "_" for c in self.log["participant"]) or "anonymous"
        path = directory / f"iec_{safe}_{time.strftime('%Y%m%d_%H%M%S')}.json"
        path.write_text(json.dumps(self.log, ensure_ascii=False, indent=1), encoding="utf-8")
        return path


def export_bases(images, sweeps, experiments, output, lambda_below=None):
    """Collect best solutions of completed lambda sweeps and experiments into one bases file.

    lambda_below: leave out solutions whose lambda is lambda_below or more (too distorted to offer).
    """
    collected = {image: {"bases": []} for image in images}

    def add(root, row, objective, lam):
        if row["image"] not in collected or (lambda_below is not None and lam >= lambda_below):
            return
        best = json.loads((root / "runs" / row["run"] / "best.json").read_text(encoding="utf-8"))
        entry = collected[row["image"]]
        size = (best["w_aim"], best["h_aim"])
        if entry.setdefault("size", size) != size:
            raise ValueError(f"{row['image']}: bases have different sizes {entry['size']} and {size}")
        entry.setdefault("path", f"img/{Path(best['image_path'].replace(chr(92), '/')).name}")
        mode = best.get("shape_mode", "triangle")
        label = f"lambda{lam:g}" if mode == "triangle" else mode
        entry["bases"].append({"id": f"{label}_seed{best['seed']}", "objective": objective, "lambda": lam,
                               "shape_mode": mode, "seed": best["seed"], "source": str(root.name + "/" + row["run"]),
                               "genes": best["genes"]})

    for directory in map(Path, sweeps):
        for row in csv.DictReader((directory / "summary.csv").open(encoding="utf-8-sig")):
            add(directory, row, "hybrid", float(row["lambda"]))
    for directory in map(Path, experiments):
        for row in csv.DictReader((directory / "summary.csv").open(encoding="utf-8-sig")):
            if row["loss"] == "rmse":
                add(directory, row, "rmse", 0.0)
    result = {"format": 1, "lambda_below": lambda_below, "images": {}}
    for image, entry in collected.items():
        if not entry["bases"]:
            raise ValueError(f"no bases found for {image}")
        ids = [b["id"] for b in entry["bases"]]
        if len(ids) != len(set(ids)):
            raise ValueError(f"{image}: duplicate bases {ids}")
        entry["bases"].sort(key=lambda b: (b["shape_mode"] != "triangle", b["shape_mode"], b["lambda"], b["seed"]))
        result["images"][image] = {"path": entry["path"], "width": entry["size"][0], "height": entry["size"][1],
                                   "bases": entry["bases"]}
    text = json.dumps(result, ensure_ascii=False, separators=(",", ":"))
    result["sha256"] = hashlib.sha256(text.encode("utf-8")).hexdigest()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    export = sub.add_parser("export", help="collect bases from completed experiment folders")
    export.add_argument("--images", nargs="+", required=True, help="image ids, e.g. pearl_earring scream")
    export.add_argument("--sweeps", nargs="*", default=[], help="lpips_sweep output folders (hybrid lambda sweeps)")
    export.add_argument("--experiments", nargs="*", default=[], help="experiment.py output folders (RMSE runs are used)")
    export.add_argument("--lambda-below", type=float, default=0.25,
                        help="leave out solutions with lambda >= this (default 0.25: they are too distorted)")
    export.add_argument("--output", default=str(ROOT_DIR / "data/iec_bases.json"))
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.command == "export":
        result = export_bases(args.images, args.sweeps, args.experiments, args.output, args.lambda_below)
        for image, entry in result["images"].items():
            print(f"{image}: {len(entry['bases'])} bases ({entry['width']}x{entry['height']})")
        print("Saved:", args.output)


if __name__ == "__main__":
    main()
