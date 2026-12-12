import contextlib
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


def bare_ga(population=6, elite=2, shapes=2, generation=1, max_generation=10):
    """GAの状態だけを持つインスタンス（画像の読み込みや出力をしない）。"""
    ga = object.__new__(sample.triangleGA)
    ga.Population, ga.EliteCount, ga.ShapeNum = population, elite, shapes
    ga.GenesDimension = 9
    ga.generation, ga.MaxGeneration = generation, max_generation
    ga.Operators = "improved"
    return ga


class ImprovedOperatorTests(unittest.TestCase):
    def setUp(self):
        np.random.seed(0)

    def test_parents_are_the_ranked_elites_of_each_layer(self):
        ga = bare_ga()
        ga.MutationRate = 0.0
        ga.ImmigrantRate = 0.0
        # 個体iの遺伝子はすべて i/10。層ごとに上位2個体を変える
        ga.genes_set = [[[i / 10] * 9 for i in range(6)] for _ in range(2)]
        evaluated = [[[0.1, 4], [0.2, 1], [0.3, 0], [0.4, 2], [0.5, 3], [0.6, 5]],
                     [[0.1, 5], [0.2, 3], [0.3, 0], [0.4, 1], [0.5, 2], [0.6, 4]]]
        children = ga.breed(evaluated)
        for layer, parents in ((0, {0.4, 0.1}), (1, {0.5, 0.3})):
            self.assertEqual(len(children[layer]), 4)
            values = {round(v, 12) for child in children[layer] for v in child}
            self.assertLessEqual(values, parents)

    def test_mutation_is_a_small_local_step_within_range(self):
        ga = bare_ga()
        ga.MutationRate = 1.0
        genes = np.full((200, 9), 0.5)
        mutated = ga.gaussian_mutation(genes, 0.01)
        self.assertLess(np.abs(mutated - genes).max(), 0.1)
        self.assertGreater(np.abs(mutated - genes).max(), 0.0)
        edge = ga.gaussian_mutation(np.array([[0.0] * 9, [0.999999] * 9]), 0.5)
        self.assertTrue(((edge >= 0) & (edge < 1)).all())

    def test_sigma_shrinks_over_generations(self):
        sigmas = [bare_ga(generation=g, max_generation=10).mutation_sigma() for g in range(1, 11)]
        self.assertTrue(all(a > b for a, b in zip(sigmas, sigmas[1:])))
        self.assertAlmostEqual(sigmas[-1], sample.triangleGA.SigmaEnd)
        self.assertLessEqual(sigmas[0], sample.triangleGA.SigmaStart)

    def test_immigrant_count_and_population_size(self):
        ga = bare_ga(population=50, elite=10, shapes=3)
        ga.genes_set = [np.random.random((50, 9)).tolist() for _ in range(3)]
        evaluated = [[[0.0, i] for i in range(50)] for _ in range(3)]
        children = ga.breed(evaluated)
        self.assertEqual([len(layer) for layer in children], [40, 40, 40])
        self.assertEqual(int(40 * ga.ImmigrantRate), 4)

    def test_previous_solution_is_kept_when_resuming(self):
        ga = bare_ga()
        ga.genes_set = [[[0.5] * 9 for _ in range(6)] for _ in range(2)]
        ga.perturb_previous()
        for layer in ga.genes_set:
            self.assertEqual(layer[0], [0.5] * 9)
            self.assertTrue(any(gene != [0.5] * 9 for gene in layer[1:]))


class OperatorChoiceTests(unittest.TestCase):
    def task(self, output, name, operators):
        return dict(output=str(output), name=name, image_id="pearl_earring", loss="rmse", seed=3,
                    image=str(Path(sample.ROOT_DIR) / "img/pearl_earring.jpg"), generations=4,
                    population=6, elite_count=2, shapes=3, width=16, height=16, operators=operators)

    def test_both_operators_are_reproducible_and_recorded(self):
        with tempfile.TemporaryDirectory() as tmp:
            runs = {name: experiment.run_one(self.task(tmp, name, operators))
                    for name, operators in (("improved", "improved"), ("improved_again", "improved"),
                                            ("legacy", "legacy"), ("legacy_again", "legacy"))}
            self.assertEqual(runs["improved"]["final_gene_sha256"], runs["improved_again"]["final_gene_sha256"])
            self.assertEqual(runs["legacy"]["final_gene_sha256"], runs["legacy_again"]["final_gene_sha256"])
            self.assertNotEqual(runs["improved"]["final_gene_sha256"], runs["legacy"]["final_gene_sha256"])
            for name in ("improved", "legacy"):
                self.assertEqual(runs[name]["operators"], name)
                saved = json.loads((Path(tmp) / f"raw/{name}/1/4.json").read_text())
                self.assertEqual(saved["operators"], name)

    def test_legacy_resume_still_runs(self):
        with tempfile.TemporaryDirectory() as tmp:
            settings = ["resume", 3, 5, 1, 6, 3, 16, 16, str(Path(sample.ROOT_DIR) / "img/pearl_earring.jpg"), 3, False]
            with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                sample.triangleGA(settings, seed=1, output_root=tmp, operators="legacy").Start_GA()
                settings[-1] = True
                sample.triangleGA(settings, seed=1, output_root=tmp, operators="legacy").Start_GA()
            self.assertEqual(json.loads((Path(tmp) / "resume/2/3.json").read_text())["TotalGen"], 6)

    def test_unknown_operator_is_rejected(self):
        with self.assertRaises(ValueError):
            sample.triangleGA(["x", 3, 5, 1, 6, 3, 16, 16, "img/pearl_earring.jpg", 3, False],
                              operators="other", output_root=tempfile.gettempdir())
        for parse in (sample.parse_args, experiment.parse_args):
            with self.subTest(parse=parse.__module__), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit):
                    parse(["--operators", "other"])


if __name__ == "__main__":
    unittest.main()
