"""Measure the LPIPS workload used by the current triangle GA on CPU or CUDA."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import platform
import statistics
import time

import cv2
import numpy as np

from lpips_loss import LPIPSLoss
from sample import ROOT_DIR, triangleGA


def measure(function, loss, warmup, repeats):
    for _ in range(warmup):
        function()
    loss.synchronize()
    times = []
    for _ in range(repeats):
        loss.synchronize()
        started = time.perf_counter()
        function()
        loss.synchronize()
        times.append(time.perf_counter() - started)
    return {"median_ms": statistics.median(times) * 1000,
            "min_ms": min(times) * 1000, "max_ms": max(times) * 1000, "samples": len(times)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda", "auto"], default="auto")
    parser.add_argument("--net", choices=["alex", "vgg", "squeeze"], default="alex")
    parser.add_argument("--batch-sizes", nargs="+", type=int, default=[1, 10, 50])
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--population", type=int, default=50)
    parser.add_argument("--shapes", type=int, default=100)
    parser.add_argument("--generations", type=int, default=100)
    parser.add_argument("--width", type=int, default=100)
    parser.add_argument("--height", type=int, default=100)
    parser.add_argument("--image", default="img/pearl_earring.jpg")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--output", help="New JSON file (never overwrites an existing result)")
    args = parser.parse_args(argv)
    if min(args.batch_sizes + [args.threads, args.repeats, args.population, args.shapes, args.generations]) < 1:
        parser.error("Counts must be positive")
    if min(args.width, args.height) < 64 or args.warmup < 0:
        parser.error("Use dimensions >= 64 and nonnegative warmup")
    output = Path(ROOT_DIR) / (args.output or f"Out/benchmarks/lpips_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json")
    if output.exists():
        raise FileExistsError(output)
    target = cv2.imread(str(Path(ROOT_DIR) / args.image))
    if target is None:
        parser.error("Cannot read reference image")
    target = cv2.resize(cv2.cvtColor(target, cv2.COLOR_BGR2RGB), (args.width, args.height))
    # Use the real renderer and int64 prefix dtype used after the first triangle.
    ga = object.__new__(triangleGA)
    ga.w_aim, ga.h_aim = args.width, args.height
    base = np.full((args.height, args.width, 3), 128, dtype=np.int64)
    genes = np.random.default_rng(args.seed).random((args.population, 9)).tolist()

    def render_population():
        return np.stack([ga.make_triangle(base, gene) for gene in genes])

    candidates = render_population()
    started = time.perf_counter()
    loss = LPIPSLoss(device=args.device, net=args.net, threads=args.threads)
    initialization = time.perf_counter() - started
    loss.prepare(target)
    # Validate the cache implementation against the unmodified official forward.
    n_check = min(3, len(candidates))
    with loss.torch.inference_mode():
        expected = loss.model(loss.reference_tensor.expand(n_check, -1, -1, -1),
                              loss.tensor(candidates[:n_check])).flatten().cpu().numpy()
    actual = loss.batch(target, candidates[:n_check])
    if not np.allclose(expected, actual, atol=2e-6, rtol=2e-5):
        raise AssertionError(f"Cached LPIPS differs from official forward: {expected} vs {actual}")
    torch = loss.torch
    report = {"created_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
              "platform": platform.platform(), "processor": platform.processor(), "cpu_count": os.cpu_count(),
              "cuda_available_in_this_build": torch.cuda.is_available(), "torch_cuda_build": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(loss.device) if loss.device.type == "cuda" else None,
              "loss": loss.metadata, "config": vars(args), "model_initialization_seconds": initialization,
              "official_forward_max_abs_error": float(np.max(np.abs(actual - expected))),
              "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in
                                (Path(__file__), Path(__file__).with_name("lpips_loss.py"), Path(__file__).with_name("sample.py"))},
              "notes": ["Warm steady-state measurements; downloads, initialization and reference setup excluded.",
                        "End-to-end population timing includes real triangle rendering, host/device conversion, scoring and CPU results.",
                        "100-generation estimates omit crossover, mutation, logging, best-image scoring and file output.",
                        "A population is 50 candidates at one triangle position, not 50 complete 100-triangle solutions.",
                        "Times are estimates from representative populations, not a full GA run."], "measurements": []}
    for batch_size in args.batch_sizes:
        loss.batch_size = batch_size
        label = f"batch_{batch_size}"
        if loss.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(loss.device)
        scoring = measure(lambda: loss.batch(target, candidates), loss, args.warmup, args.repeats)
        pipeline = measure(lambda: loss.batch(target, render_population()), loss, args.warmup, args.repeats)
        populations = args.shapes * args.generations
        row = {"mode": label, "batch_size": batch_size, "population": args.population,
               "scoring": scoring, "render_and_score": pipeline,
               "amortized_scoring_ms_per_candidate": scoring["median_ms"] / args.population,
               "estimated_scoring_seconds": scoring["median_ms"] / 1000 * populations,
               "estimated_render_and_score_seconds": pipeline["median_ms"] / 1000 * populations,
               "peak_cuda_allocated_mb": torch.cuda.max_memory_allocated(loss.device) / 1024**2 if loss.device.type == "cuda" else None}
        report["measurements"].append(row)
        print(f"{label}: {args.population} candidates {scoring['median_ms']:.2f} ms; "
              f"render+score {pipeline['median_ms']:.2f} ms; "
              f"{args.generations} gen estimate {row['estimated_render_and_score_seconds']/60:.2f} min", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved: {output}", flush=True)
    return report


if __name__ == "__main__":
    main()
