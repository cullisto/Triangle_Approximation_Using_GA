import contextlib
import csv
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import experiment
import shape_curve


class PenaltyTests(unittest.TestCase):
    def test_penalized_count(self):
        values = [10.0, 6.0, 4.0, 3.5, 3.4]   # decreases 4, 2, 0.5, 0.1
        self.assertEqual(shape_curve.penalized_count(values, 0.0), (4, True))
        self.assertEqual(shape_curve.penalized_count(values, 0.3), (3, False))
        self.assertEqual(shape_curve.penalized_count(values, 1.0), (2, False))
        self.assertEqual(shape_curve.penalized_count(values, 5.0), (0, False))


class ShapeCurveTests(unittest.TestCase):
    @staticmethod
    def target():
        image = cv2.imread(str(Path(experiment.ROOT_DIR) / "img/pearl_earring.jpg"))
        return cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (12, 12)).astype(np.float64)

    def test_curves_match_saved_solutions(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = Path(tmp) / "experiment"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main(["--output", str(runs), "--images", "img/pearl_earring.jpg", "--losses", "rmse", "mae",
                                 "--seeds", "0", "1", "--generations", "3", "--population", "4", "--elite-count", "1",
                                 "--shapes", "12", "--width", "12", "--height", "12", "--workers", "2"])
                output = shape_curve.main([str(runs), "--penalties", "0", "0.5", "100",
                                           "--output", str(Path(tmp) / "analysis")])
            with (output / "curves.csv").open(encoding="utf-8-sig") as fp:
                curves = list(csv.DictReader(fp))
            self.assertEqual(len(curves), 2 * 2 * 13)   # losses x seeds x (0..12 triangles)
            with (runs / "summary.csv").open(encoding="utf-8-sig") as fp:
                summary = list(csv.DictReader(fp))
            for row in summary:
                last = next(c for c in curves if c["loss"] == row["loss"] and c["seed"] == row["seed"] and c["n"] == "12")
                self.assertAlmostEqual(float(last[row["loss"]]), float(row[f"best_{row['loss']}"]))
            # n=0 is the plain gray canvas the GA starts from
            first = next(c for c in curves if c["n"] == "0")
            self.assertAlmostEqual(float(first["mae"]), float(np.mean(np.abs(self.target() - 128.0))))
            with (output / "penalized_counts.csv").open(encoding="utf-8-sig") as fp:
                choices = list(csv.DictReader(fp))
            self.assertEqual(len(choices), 2 * 2 * 3)
            for loss in ("rmse", "mae"):
                for seed in ("0", "1"):
                    counts = [int(c["n_star"]) for c in choices if c["loss"] == loss and c["seed"] == seed]
                    self.assertEqual(counts, sorted(counts, reverse=True))   # larger penalty, fewer triangles
                    self.assertEqual(counts[-1], 0)
            self.assertTrue((output / "curve_pearl_earring.png").stat().st_size > 0)
            self.assertTrue((output / "strip_pearl_earring_rmse_12_seed0.png").is_file())
            self.assertTrue((output / "images" / "strip_pearl_earring_mae_12_seed0_n10.png").is_file())
            self.assertIn("penalties", json.loads((output / "manifest.json").read_text(encoding="utf-8")))
            with self.assertRaises(FileExistsError), contextlib.redirect_stdout(io.StringIO()):
                shape_curve.main([str(runs), "--output", str(output)])

    def test_rejects_bad_arguments(self):
        for args in (["Out/does_not_exist"], ["--penalties", "-1", "Out"]):
            with self.subTest(args=args), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    shape_curve.parse_args(args)


if __name__ == "__main__":
    unittest.main()
