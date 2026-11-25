"""Small data-only release tests; no GPU or model downloads."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import analyze_release
import analysis_statistics
import run_experiment


class ReleaseTests(unittest.TestCase):
    def test_release_hashes_and_syntax(self):
        subprocess.run([sys.executable, str(ROOT / "verify_release.py")],
                       cwd=ROOT, check=True, capture_output=True)

    def test_dispatch_entries_resolve(self):
        entries = run_experiment.entries()
        self.assertEqual(len(entries), 13)
        for entry in entries.values():
            self.assertTrue((ROOT / entry["script"]).is_file())

    def test_seed_summary_matches_numerical_reference(self):
        reference = json.loads((ROOT / "results/numerical_reference.json").read_text(encoding="utf-8"))
        grouped = analyze_release.load_rows(ROOT / "results/query_metrics.csv")
        rows = {(r["dataset"], r["method"]): r for r in analyze_release.aggregate(grouped)}
        for expected in reference["seed_aggregates"]:
            actual = rows[expected["dataset"], expected["method"]]
            for metric in analyze_release.METRICS:
                for name in ("mean", "sample_sd"):
                    a, b = actual["metrics"][metric][name], expected["metrics"][metric][name]
                    if b is None:
                        self.assertIsNone(a)
                    else:
                        self.assertAlmostEqual(a, b, places=12)

    def test_unique_query_counts_are_not_tripled(self):
        rows = analyze_release.load_rows(ROOT / "results/query_metrics.csv")
        for dataset, count in (("LeCaRD", 107), ("LeCaRDv2", 160)):
            queries = set.union(*(set(values) for (d, _, _), values in rows.items()
                                  if d == dataset))
            self.assertEqual(len(queries), count)

    def test_full_main_table_matches_query_metrics(self):
        grouped = analyze_release.load_rows(ROOT / "results/query_metrics.csv")
        tables = json.loads((ROOT / "results/paper_tables.json").read_text(encoding="utf-8"))
        analyze_release.verify_tables(analyze_release.aggregate(grouped), tables)

    def test_recorded_timing_arithmetic(self):
        tables = json.loads((ROOT / "results/paper_tables.json").read_text(encoding="utf-8"))
        timings = json.loads((ROOT / "results/timing_measurements.json").read_text(encoding="utf-8"))
        self.assertEqual(len(analyze_release.replay_timing(timings, tables)), 6)

    def test_holm_validity_and_order(self):
        self.assertEqual(analysis_statistics.holm_adjust([.02, .001, .04]), [.04, .003, .04])
        for invalid in ([float("nan")], [-1], [2]):
            with self.assertRaises(ValueError):
                analysis_statistics.holm_adjust(invalid)

    def test_paired_zero_effect(self):
        row = analysis_statistics.paired_analysis([.2, .4], [.2, .4], [1, 2], 5, 5, 42)
        self.assertEqual(row["p_raw"], 1.0)
        self.assertEqual(row["conditional_ci95"], [0, 0])

    def test_paired_query_shape_validation(self):
        with self.assertRaises(ValueError):
            analysis_statistics.paired_analysis([.2], [.3, .4], [1], 5, 5, 42)

    def test_author_citation_and_no_placeholder_url(self):
        text = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
        for name in ("Jianyi", "Hongbin", "Shuru", "Zhi"):
            self.assertIn(name, text)
        self.assertNotIn("YOUR_USERNAME", (ROOT / "README.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
