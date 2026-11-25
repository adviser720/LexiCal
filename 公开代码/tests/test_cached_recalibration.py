import copy
import json
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_fusion as evaluation
import recalibrate_cached_fusion as recalibration


class CachedRecalibrationTests(unittest.TestCase):
    def setUp(self):
        self.groups = {"q": [("d_1", 1, 3.0), ("d_2", 0, 0.0), ("d_3", 1, 1.0)]}
        self.scores = {
            "bm25": {"q": {"d_1": 1, "d_2": 0, "d_3": 0.5}},
            "charge": {"q": {"d_1": 0, "d_2": 1, "d_3": 0}},
            "lse": {"q": {"d_1": 0.2, "d_2": 0.1, "d_3": 1}},
        }

    def test_default_grid_sizes(self):
        self.assertEqual(21, len(list(recalibration.weight_grid(("bm25", "charge"), 0.05))))
        self.assertEqual(231, len(list(recalibration.weight_grid(recalibration.EXPERTS, 0.05))))

    def test_no_test_grid_and_no_test_based_reselection(self):
        methods, selection = recalibration.calibrate(self.scores, self.groups, 0.5)
        self.assertEqual("bm25", selection["method"])
        val_only = copy.deepcopy(methods)
        for method in methods.values():
            for row in method.get("validation_grid", []):
                self.assertNotIn("test_metrics", row)
        test_groups = {"test": [("d_1", 0, 0.0), ("d_2", 1, 3.0), ("d_3", 0, 0.0)]}
        test_scores = {name: {"test": value["q"]} for name, value in self.scores.items()}
        with patch.object(recalibration, "measure", wraps=recalibration.measure) as measured:
            recalibration.evaluate_frozen_choices(methods, test_scores, test_groups)
            self.assertEqual(6, measured.call_count)
        for name in methods:
            for key in val_only[name]:
                self.assertEqual(val_only[name][key], methods[name][key])
        self.assertEqual("bm25", selection["method"])
        self.assertGreater(
            methods["charge_jaccard"]["test_metrics"]["ndcg@10"],
            methods["bm25"]["test_metrics"]["ndcg@10"],
        )

    def test_measure_uses_same_protocol_as_aggregate_evaluator(self):
        actual, _ = recalibration.measure(self.scores["bm25"], self.groups)
        expected = evaluation.evaluate_score_maps(self.scores["bm25"], self.groups, ["q"])
        self.assertEqual(expected, actual)

    def test_validation_best_matches_entire_grid(self):
        methods, _ = recalibration.calibrate(self.scores, self.groups, 0.5)
        for name in recalibration.FUSIONS:
            result = methods[name]
            self.assertEqual(
                max(row["val_metrics"]["ndcg@10"] for row in result["validation_grid"]),
                result["best_val_metric_value"],
            )

    def test_coverage_and_nonfinite_scores_fail(self):
        for kind in ("query", "candidate", "nan", "string"):
            scores = copy.deepcopy(self.scores)
            if kind == "query":
                scores["bm25"]["unexpected"] = {}
            elif kind == "candidate":
                del scores["charge"]["q"]["d_1"]
            else:
                scores["lse"]["q"]["d_1"] = math.nan if kind == "nan" else "0.5"
            with self.assertRaises(ValueError):
                recalibration.validate_scores(scores, self.groups)

    def test_split_overlap_fails(self):
        with self.assertRaises(ValueError):
            recalibration.validate_split_ids({"splits": {}}, {"val": self.groups, "test": self.groups})
        cache = {"splits": {"train": {name: {"q": {}} for name in recalibration.EXPERTS}}}
        with self.assertRaises(ValueError):
            recalibration.validate_split_ids(cache, {"val": self.groups, "test": {"other": []}})

    def test_bad_steps_fail(self):
        for step in (0, -1, 2, math.nan, math.inf):
            with self.assertRaises(ValueError):
                recalibration.calibrate(self.scores, self.groups, step)

    def test_pair_validation_and_duplicate_json_keys(self):
        row = {"case_id_a": "q", "case_id_b": "d_1", "label": 1, "relevance": 3}
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "pairs.jsonl"
            path.write_text(json.dumps(row) + "\n", encoding="utf-8")
            self.assertEqual({"q": [("d_1", 1, 3.0)]}, recalibration.load_pairs(path))
            path.write_text((json.dumps(row) + "\n") * 2, encoding="utf-8")
            with self.assertRaises(ValueError):
                recalibration.load_pairs(path)
            for update in ({"label": 0}, {"relevance": 4}, {"label": 1.5}):
                invalid = {**row, **update}
                path.write_text(json.dumps(invalid), encoding="utf-8")
                with self.assertRaises(ValueError):
                    recalibration.load_pairs(path)
        with self.assertRaises(ValueError):
            recalibration.unique_object([("a", 1), ("a", 2)])


if __name__ == "__main__":
    unittest.main()
