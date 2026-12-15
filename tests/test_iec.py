import ast
import base64
import contextlib
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import experiment
import iec
import iec_analysis

BASES = iec.load_bases(ROOT / "data/iec_bases.json")

try:
    import iec_ui
except ImportError:   # ipywidgets is optional (pip install -e .[iec])
    iec_ui = None


def random_genes(rng, count, dimension):
    return np.minimum(rng.random((count, dimension)), np.nextafter(1, 0)).tolist()


class RenderTests(unittest.TestCase):
    def test_default_style_is_the_gas_own_rendering(self):
        rng = np.random.default_rng(0)
        for mode, dimension in (("triangle", 9), ("rectangle", 9), ("mixed", 10)):
            genes = random_genes(rng, 30, dimension)
            expected = np.clip(experiment.render(genes, 40, 30, mode), 0, 255).astype(np.uint8)
            np.testing.assert_array_equal(iec.render(genes, mode, 40, 30), expected)
            np.testing.assert_array_equal(iec.render(genes, mode, 40, 30, iec.decode_style(iec.encode_style(iec.DEFAULT_STYLE))),
                                          expected)

    def test_bundled_bases_leave_out_distorted_lambdas(self):
        self.assertEqual(BASES["lambda_below"], 0.25)
        for image in BASES["images"].values():
            self.assertEqual(len(image["bases"]), 18)
            self.assertTrue(all(base["lambda"] < 0.25 for base in image["bases"]))

    def test_bundled_bases_reproduce_the_experiments(self):
        for image_id, image in BASES["images"].items():
            for base in image["bases"][::5]:
                with self.subTest(image=image_id, base=base["id"]):
                    expected = experiment.render(base["genes"], image["width"], image["height"], base["shape_mode"])
                    np.testing.assert_array_equal(iec.render(base["genes"], base["shape_mode"], image["width"], image["height"]),
                                                  np.clip(expected, 0, 255).astype(np.uint8))

    def test_style_parameters(self):
        genes = random_genes(np.random.default_rng(1), 20, 9)
        full = iec.render(genes, "triangle", 30, 30)
        np.testing.assert_array_equal(iec.render(genes, "triangle", 30, 30, {"shape_fraction": 0.25}),
                                      iec.render(genes[:5], "triangle", 30, 30))
        self.assertFalse(np.array_equal(iec.render(genes, "triangle", 30, 30, {"shrink": 0.5}), full))
        empty = iec.render([[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0, 0, 0]], "triangle", 10, 10, {"background": 200.0})
        self.assertLessEqual(int((empty != 200).any(axis=2).sum()), 1)   # a degenerate triangle covers one pixel
        gray = iec.render(genes, "triangle", 30, 30, {"saturation": 0.0})
        self.assertLessEqual(np.abs(gray.astype(int) - gray.mean(axis=2, keepdims=True)).max(), 1)
        flat = iec.render(genes, "triangle", 30, 30, {"contrast": 0.5})
        self.assertLess(flat.astype(float).std(), full.astype(float).std())

    def test_style_genome_mapping(self):
        unit = np.linspace(0, 1, len(iec.STYLE_PARAMS))
        np.testing.assert_allclose(iec.encode_style(iec.decode_style(unit)), unit)
        self.assertEqual(iec.decode_style([-1, 2, 0, 0, 0, 0])["shape_fraction"], 0.5)
        self.assertAlmostEqual(iec.decode_style([0, 2, 0, 0, 0, 0])["alpha"], 0.75)
        self.assertEqual(iec.decode_style(iec.DEFAULT_UNIT), iec.DEFAULT_STYLE)
        with self.assertRaises(ValueError):
            iec.decode_style([0.5])


class EvolutionTests(unittest.TestCase):
    def test_next_generation_keeps_favorites(self):
        evolution = iec.Evolution(21, np.random.default_rng(0))
        population = evolution.initial()
        self.assertEqual(len({i.base for i in population}), 9)
        chosen = [population[2].id, population[7].id]
        following = evolution.next(population, chosen, 1)
        self.assertEqual(len(following), 9)
        self.assertEqual([i.id for i in following if i.origin == "elite"], chosen)
        self.assertEqual(sum(i.origin == "immigrant" for i in following), 1)
        for child in (i for i in following if i.origin == "child"):
            self.assertTrue(set(child.parents) <= set(chosen))
            self.assertTrue(all(0 <= v <= 1 for v in child.style))
            self.assertTrue(0 <= child.base < 21)
        for wrong in ([], [population[0].id] * 2, [i.id for i in population[:4]], [999]):
            with self.assertRaises(ValueError):
                evolution.next(population, wrong, 1)
        self.assertGreater(evolution.sigma(0), evolution.sigma(9))

    def test_new_styles_stay_recognisable(self):
        """First generations and immigrants start near the GA's own style, so most pictures keep the original."""
        evolution = iec.Evolution(18, np.random.default_rng(0))
        image = BASES["images"]["pearl_earring"]
        target = iec.load_target(image).astype(float)
        rmse = lambda picture: np.sqrt(np.mean((picture.astype(float) - target) ** 2))
        ratios = []
        for _ in range(8):
            for individual in evolution.initial():
                default = iec.Individual(0, individual.base, list(iec.DEFAULT_UNIT), "")
                ratios.append(rmse(iec.render_individual(BASES, "pearl_earring", individual))
                              / rmse(iec.render_individual(BASES, "pearl_earring", default)))
        self.assertLess(np.median(ratios), 1.3)
        self.assertLess(np.mean(np.array(ratios) > 1.5), 0.15)


class SessionTests(unittest.TestCase):
    def test_full_session_is_logged_and_reproducible(self):
        def run(seed):
            session = iec.Session(BASES, "a b/c", ["scream", "pearl_earring"], seed=seed, generations=3)
            pictures = []
            while not session.finished:
                pictures.append(session.picture(session.displayed()[0]).sum())
                session.choose([0, 8])
            return session, pictures

        session, pictures = run(5)
        self.assertEqual(run(5)[1], pictures)
        log = session.log
        self.assertEqual([(r["image"], r["generation"]) for r in log["rounds"]],
                         [("scream", 0), ("scream", 1), ("scream", 2), ("pearl_earring", 0), ("pearl_earring", 1), ("pearl_earring", 2)])
        for round_ in log["rounds"]:
            self.assertEqual([s["position"] for s in round_["shown"]], list(range(9)))
            self.assertEqual(round_["selected"], [round_["shown"][0]["id"], round_["shown"][8]["id"]])
        self.assertEqual(log["bases_sha256"], BASES["sha256"])
        with self.assertRaises(RuntimeError):
            session.choose([0])
        with tempfile.TemporaryDirectory() as tmp:
            path = session.save(tmp)
            self.assertTrue(path.name.startswith("iec_a_b_c_"))
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["rounds"], log["rounds"])

    def test_invalid_choices(self):
        session = iec.Session(BASES, "x", ["scream"], seed=1)
        for wrong in ([], [0, 0], [9], [0, 1, 2, 3]):
            with self.assertRaises(ValueError):
                session.choose(wrong)
        with self.assertRaises(ValueError):
            iec.Session(BASES, "x", ["unknown"])


class ExportTests(unittest.TestCase):
    def test_export_from_experiment_folders(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "exp"
            with contextlib.redirect_stdout(io.StringIO()):
                experiment.main(["--output", str(out), "--images", "img/pearl_earring.jpg", "--losses", "rmse", "mae",
                                 "--seeds", "0", "1", "--generations", "2", "--population", "4", "--elite-count", "1",
                                 "--shapes", "5", "--width", "12", "--height", "10", "--workers", "1", "--shape-mode", "mixed"])
            result = iec.export_bases(["pearl_earring"], [], [out], Path(tmp) / "bases.json")
            image = result["images"]["pearl_earring"]
            self.assertEqual((image["path"], image["width"], image["height"]), ("img/pearl_earring.jpg", 12, 10))
            self.assertEqual([b["id"] for b in image["bases"]], ["mixed_seed0", "mixed_seed1"])   # MAE runs are skipped
            saved = iec.load_bases(Path(tmp) / "bases.json")
            best = json.loads((out / "runs/pearl_earring/rmse/seed_1/best.png").with_suffix(".json").read_text())
            np.testing.assert_array_equal(iec.render_individual(saved, "pearl_earring", iec.Individual(0, 1, iec.encode_style(iec.DEFAULT_STYLE), "")),
                                          np.clip(experiment.render(best["genes"], 12, 10, "mixed"), 0, 255).astype(np.uint8))
            with self.assertRaises(ValueError):
                iec.export_bases(["scream"], [], [out], Path(tmp) / "none.json")
            with self.assertRaises(ValueError):   # RMSE runs count as lambda 0, so nothing is left
                iec.export_bases(["pearl_earring"], [], [out], Path(tmp) / "none.json", lambda_below=0.0)


class AnalysisTests(unittest.TestCase):
    def test_recovers_a_known_preference(self):
        logs = [iec_analysis.simulate_log(BASES, "likes_color", ["pearl_earring", "scream"], {"saturation": 3.0}, seed=1, noise=0.3),
                iec_analysis.simulate_log(BASES, "likes_likeness", ["scream", "pearl_earring"], {"rmse": -0.3}, seed=2, noise=0.3)]
        result = iec_analysis.analyse(logs, BASES)
        weights = {row["participant"]: row for row in result["coefficients"]}
        color = {f: abs(v) for f, v in weights["likes_color"].items() if f != "participant"}
        self.assertEqual(max(color, key=color.get), "saturation")
        self.assertGreater(weights["likes_color"]["saturation"], 0)
        self.assertLess(weights["likes_likeness"]["rmse"], 0)
        evaluation = {row["participant"]: row for row in result["evaluation"]}
        self.assertGreater(evaluation["likes_likeness"]["rmse_agreement"], 0.7)
        self.assertGreater(evaluation["likes_color"]["held_out_generation_accuracy"], 0.6)
        self.assertNotIn("lpips", result["features"])      # no LPIPS model given

    def test_logs_are_read_by_their_recorded_values(self):
        """A log made with other ranges is drawn and analysed with the values it recorded."""
        log = iec_analysis.simulate_log(BASES, "someone", ["scream"], {"saturation": 1.0}, seed=3, generations=2)
        shown = log["rounds"][0]["shown"][0]
        shown["params"] = {**shown["params"], "saturation": 0.0}   # outside today's range
        row = iec_analysis.FeatureTable(BASES).add("scream", shown)
        self.assertEqual(row["saturation"], 0.0)
        gray = row["_picture"].astype(int)
        self.assertLessEqual(np.abs(gray - gray.mean(axis=2, keepdims=True)).max(), 1)

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            logs = Path(tmp) / "logs"
            logs.mkdir()
            for name, seed in (("p1", 1), ("p2", 2)):
                log = iec_analysis.simulate_log(BASES, name, ["scream"], {"shrink": 2.0}, seed=seed, generations=3)
                (logs / f"{name}.json").write_text(json.dumps(log), encoding="utf-8")
            with contextlib.redirect_stdout(io.StringIO()):
                output = iec_analysis.main([str(logs), "--output", str(Path(tmp) / "analysis"), "--no-lpips"])
            for name in ("pictures.csv", "pairs.csv", "coefficients.csv", "evaluation.csv", "coefficients.png",
                         "favorites.png", "manifest.json"):
                self.assertTrue((output / name).is_file(), name)
            with self.assertRaises(SystemExit):
                iec_analysis.main([str(logs), "--output", str(output), "--no-lpips"])
            (logs / "p3.json").write_text((logs / "p1.json").read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(ValueError):   # the same participant twice
                iec_analysis.load_logs([logs])


@unittest.skipIf(iec_ui is None, "ipywidgets is not installed")
class NotebookTests(unittest.TestCase):
    def test_app_and_participant_notebook(self):
        notebook = json.loads((ROOT / "notebooks/iec_colab.ipynb").read_text(encoding="utf-8"))
        cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
        constants = {}
        for statement in ast.parse(cells[1]).body:
            if isinstance(statement, ast.Assign) and statement.targets[0].id in ("sources", "images", "bases_gzip", "bundled_sha256"):
                constants[statement.targets[0].id] = ast.literal_eval(statement.value)
        for path, text in constants["sources"].items():
            self.assertEqual(text, (ROOT / path).read_text(encoding="utf-8"))
        for path, data in constants["images"].items():
            self.assertEqual(base64.b64decode(data), (ROOT / path).read_bytes())
        bases = gzip.decompress(base64.b64decode(constants["bases_gzip"]))
        self.assertEqual(bases, (ROOT / "data/iec_bases.json").read_bytes())
        self.assertEqual(constants["bundled_sha256"]["data/iec_bases.json"], hashlib.sha256(bases).hexdigest())
        self.assertNotIn("accelerator", notebook["metadata"])

        cwd, path = os.getcwd(), list(sys.path)
        with tempfile.TemporaryDirectory() as tmp:
            os.chdir(tmp)
            try:
                namespace = {}
                with contextlib.redirect_stdout(io.StringIO()):
                    for source in cells:
                        exec(compile(source, "cell", "exec"), namespace)
                app = namespace["app"]
                self.assertEqual(sorted(app.image_order), ["pearl_earring", "scream"])
                app.name.value = "tester"
                app.start_button.click()
                for step in range(20):
                    self.assertTrue(app.next_button.disabled)
                    app.toggles[step % 9].value = True
                    app.next_button.click()
                self.assertTrue(app.session.finished)
                log = json.loads(Path(app.saved_path).read_text(encoding="utf-8"))
                self.assertEqual(len(log["rounds"]), 20)
                with contextlib.redirect_stdout(io.StringIO()) as out:
                    exec(compile(cells[-1], "cell", "exec"), namespace)
                self.assertIn("記録", out.getvalue())
            finally:
                os.chdir(cwd)
                sys.path[:] = path


if __name__ == "__main__":
    unittest.main()
