import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiment
import sample
import shape_curve


def bare_ga(mode, width=40, height=30):
    ga = object.__new__(sample.triangleGA)
    ga.w_aim, ga.h_aim, ga.ShapeMode = width, height, mode
    return ga


GRAY = np.full((30, 40, 3), 128, dtype=np.uint8)
# 中心(20, 15)、半幅 0.25*40=10、半高さ 0.2*30=6、色(255, 0, 0)
RECT_GENES = [0.5, 0.5, 0.75, 0.3, 0.9, 0.1, 255 / 256, 0.0, 0.0]


class RenderTests(unittest.TestCase):
    def test_rectangle_is_axis_aligned_box(self):
        image = bare_ga("rectangle").make_triangle(GRAY, RECT_GENES)
        changed = np.argwhere((image != 128).any(axis=2))
        self.assertEqual(changed.min(axis=0).tolist(), [15 - 6, 20 - 10])
        self.assertEqual(changed.max(axis=0).tolist(), [15 + 6, 20 + 10])
        self.assertEqual(len(changed), (2 * 6 + 1) * (2 * 10 + 1))   # completely filled
        self.assertEqual(image[15, 20].tolist(), [191, 64, 64])      # 0.5 * color + 0.5 * gray

    def test_mixed_gene_selects_the_shape(self):
        rng = np.random.default_rng(0)
        for _ in range(20):
            genes = rng.random(9).tolist()
            triangle = bare_ga("triangle").make_triangle(GRAY, genes)
            rectangle = bare_ga("rectangle").make_triangle(GRAY, genes)
            np.testing.assert_array_equal(bare_ga("mixed").make_triangle(GRAY, genes + [0.2]), triangle)
            np.testing.assert_array_equal(bare_ga("mixed").make_triangle(GRAY, genes + [0.7]), rectangle)
        self.assertEqual(bare_ga("mixed").shape_of(RECT_GENES + [0.5]), "rectangle")
        self.assertEqual(bare_ga("triangle").shape_of(RECT_GENES), "triangle")

    def test_genes_dimension_and_validation(self):
        image = str(Path(sample.ROOT_DIR) / "img/pearl_earring.jpg")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            for mode, dimension in (("triangle", 9), ("rectangle", 9), ("mixed", 10)):
                ga = sample.triangleGA([mode, 3, 5, 1, 6, 3, 16, 16, image, 3, False], output_root=tmp, shape_mode=mode)
                self.assertEqual(ga.GenesDimension, dimension)
            with self.assertRaises(ValueError):
                sample.triangleGA(["bad", 3, 5, 1, 6, 3, 16, 16, image, 3, False], output_root=tmp, shape_mode="circle")
        for parse in (sample.parse_args, experiment.parse_args):
            with self.subTest(parse=parse.__module__), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse(["--shape-mode", "circle"])


class RunTests(unittest.TestCase):
    def task(self, output, name, mode, seed=2):
        return dict(output=str(output), name=name, image_id="pearl_earring", loss="rmse", seed=seed,
                    image=str(Path(sample.ROOT_DIR) / "img/pearl_earring.jpg"), generations=4,
                    population=6, elite_count=2, shapes=6, width=16, height=16, shape_mode=mode)

    def test_runs_reproduce_and_record_the_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = {mode: experiment.run_one(self.task(tmp, mode, mode)) for mode in sample.SHAPE_MODES}
            again = experiment.run_one(self.task(tmp, "mixed_again", "mixed"))
            self.assertEqual(results["mixed"]["best_gene_sha256"], again["best_gene_sha256"])
            self.assertEqual(results["triangle"]["best_rectangle_share"], 0.0)
            self.assertEqual(results["rectangle"]["best_rectangle_share"], 1.0)
            self.assertTrue(0.0 <= results["mixed"]["best_rectangle_share"] <= 1.0)
            for mode, result in results.items():
                self.assertEqual(result["shape_mode"], mode)
                saved = json.loads((Path(tmp) / f"raw/{mode}/1/4.json").read_text())
                self.assertEqual(saved["shape_mode"], mode)
                self.assertEqual(len(saved["genes"][0]), 10 if mode == "mixed" else 9)

    def test_resume_requires_the_same_mode(self):
        image = str(Path(sample.ROOT_DIR) / "img/pearl_earring.jpg")
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            settings = ["resume", 3, 5, 1, 6, 3, 16, 16, image, 3, False]
            sample.triangleGA(settings, seed=1, output_root=tmp, shape_mode="mixed").Start_GA()
            settings[-1] = True
            sample.triangleGA(settings, seed=1, output_root=tmp, shape_mode="mixed").Start_GA()
            with self.assertRaises(ValueError):
                sample.triangleGA(settings, seed=1, output_root=tmp, shape_mode="triangle")

    def test_shape_curve_uses_each_runs_mode(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "mixed"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main(["--output", str(out), "--images", "img/pearl_earring.jpg", "--losses", "rmse",
                                 "--seeds", "0", "--generations", "3", "--population", "4", "--elite-count", "1",
                                 "--shapes", "8", "--width", "12", "--height", "12", "--workers", "1",
                                 "--shape-mode", "mixed"])
                analysis = shape_curve.main([str(out), "--output", str(Path(tmp) / "analysis")])
            manifest = json.loads((out / "manifest.json").read_text())
            self.assertEqual(manifest["config"]["shape_mode"], "mixed")
            with (analysis / "curves.csv").open(encoding="utf-8-sig") as fp:
                self.assertEqual({row["shape_mode"] for row in csv.DictReader(fp)}, {"mixed"})
            self.assertTrue((analysis / "strip_pearl_earring_rmse_mixed_8_seed0.png").is_file())


if __name__ == "__main__":
    unittest.main()
