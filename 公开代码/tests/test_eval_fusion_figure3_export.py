import sys
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import eval_fusion


class Figure3FusionExportTests(unittest.TestCase):
    def test_three_way_curve_can_store_validation_metric_per_query(self):
        query_groups = {
            "q1": [("d1", 1, 3.0), ("d2", 0, 0.0)],
            "q2": [("d3", 1, 2.0), ("d4", 0, 0.0)],
        }
        valid_queries = ["q1", "q2"]
        lexical = {
            "q1": {"d1": 0.9, "d2": 0.1},
            "q2": {"d3": 0.2, "d4": 0.8},
        }
        explicit = {
            "q1": {"d1": 1.0, "d2": 0.0},
            "q2": {"d3": 0.7, "d4": 0.3},
        }
        lse = {
            "q1": {"d1": 0.8, "d2": 0.2},
            "q2": {"d3": 0.9, "d4": 0.1},
        }

        result = eval_fusion.sweep_three_way_fusion(
            lexical,
            explicit,
            lse,
            query_groups,
            valid_queries,
            lexical,
            explicit,
            lse,
            query_groups,
            valid_queries,
            "ndcg@10",
            0.5,
            ("bm25", "charge_jaccard", "lse"),
            store_val_per_query_metrics=True,
        )

        self.assertTrue(result["weight_curve"])
        for candidate in result["weight_curve"]:
            self.assertEqual(
                set(candidate["val_per_query_metric"]),
                {"q1", "q2"},
            )
            self.assertTrue(
                all(
                    isinstance(value, float)
                    for value in candidate["val_per_query_metric"].values()
                )
            )


if __name__ == "__main__":
    unittest.main()
