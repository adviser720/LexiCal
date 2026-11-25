import itertools
import math
import sys
import unittest
from pathlib import Path


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import eval_fusion as evaluation


class ScoreTieTests(unittest.TestCase):
    def setUp(self):
        self.items = [("d_10", 0, 0.0), ("d_2", 1, 3.0), ("d_3", 1, 1.0)]
        self.scores = {cid: 0.5 for cid, _, _ in self.items}

    def ranked_ids(self, items, scores=None):
        rows = evaluation.rank_scored_candidates(
            self.scores if scores is None else scores, items
        )
        return [row[1] for row in rows]

    def test_ties_use_numeric_ids_not_labels(self):
        self.assertEqual(["d_2", "d_3", "d_10"], self.ranked_ids(self.items))
        changed = [(cid, 1 - label, 0.0 if rel else 3.0) for cid, label, rel in self.items]
        self.assertEqual(self.ranked_ids(self.items), self.ranked_ids(changed))

    def test_pair_file_order_cannot_change_metrics(self):
        expected = evaluation.compute_ranking_metrics([0.5] * 3, [1, 1, 0], [3, 1, 0])
        for items in itertools.permutations(self.items):
            groups = {"q": list(items)}
            actual = evaluation.evaluate_score_maps({"q": self.scores}, groups, ["q"])
            for metric, value in expected.items():
                self.assertAlmostEqual(value, actual[metric])

    def test_aggregate_matches_per_query_and_case_display(self):
        groups = {"q": self.items, "r": [("d_2", 0, 0), ("d_10", 1, 2)]}
        scores = {"q": self.scores, "r": {"d_2": 1.0, "d_10": 0.5}}
        each = evaluation.evaluate_score_maps_per_query(scores, groups, list(groups))
        aggregate = evaluation.evaluate_score_maps(scores, groups, list(groups))
        for metric in each["q"]:
            if metric != "candidate_count":
                self.assertAlmostEqual(
                    (each["q"][metric] + each["r"][metric]) / 2, aggregate[metric]
                )
        displayed = evaluation.rank_query_items("q", groups, scores, {}, topk=3)
        self.assertEqual(["d_2", "d_3", "d_10"], [row["case_id"] for row in displayed])
        self.assertAlmostEqual(3.0 / 2 + 2.0 / 2, aggregate["avg_candidates_per_query"])

    def test_unequal_scores_keep_score_order(self):
        scores = {"d_10": 0.9, "d_2": 0.1, "d_3": 0.4}
        self.assertEqual(["d_10", "d_3", "d_2"], self.ranked_ids(self.items, scores))

    def test_ids_have_a_total_label_independent_order(self):
        ids = ["z", "d_10", "a", "d_2", "d_02"]
        items = [(cid, 0, 0) for cid in ids]
        self.assertEqual(
            ["d_02", "d_2", "d_10", "a", "z"],
            self.ranked_ids(items, {cid: 0 for cid in ids}),
        )

    def test_missing_scores_keep_existing_sentinel_and_id_order(self):
        self.assertEqual(["d_2", "d_3", "d_10"], self.ranked_ids(self.items, {}))

    def test_nonfinite_scores_fail_explicitly(self):
        for value in (math.nan, math.inf, -math.inf):
            with self.assertRaises(ValueError):
                evaluation.rank_scored_candidates({"d_2": value}, self.items)

    def test_near_ties_are_not_rounded_into_ties(self):
        scores = {"d_10": 0.5 + 1e-14, "d_2": 0.5, "d_3": 0.1}
        self.assertEqual(["d_10", "d_2", "d_3"], self.ranked_ids(self.items, scores))


if __name__ == "__main__":
    unittest.main()
