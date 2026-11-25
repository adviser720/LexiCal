"""Portable numerical replay from exported, fixed per-query metrics."""

import argparse
from collections import defaultdict
import csv
import json
import math
from pathlib import Path
import statistics

import numpy as np

from analysis_statistics import paired_analysis, holm_adjust


ROOT = Path(__file__).resolve().parent
METRICS = ("map", "ndcg@10", "ndcg@20", "ndcg@30")


def load_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    grouped = defaultdict(dict)
    for row in rows:
        key = row["dataset"], int(row["seed"]), row["method"]
        qid = row["query_id"]
        if qid in grouped[key]:
            raise ValueError(f"Duplicate query metric: {key}/{qid}")
        values = {metric: float(row[metric]) for metric in METRICS}
        if not all(math.isfinite(v) and 0 <= v <= 1 for v in values.values()):
            raise ValueError("Invalid query metric")
        grouped[key][qid] = {"fold": int(row["fold"]), **values}
    return grouped


def mean_metric(rows, metric):
    folds = defaultdict(list)
    for row in rows.values():
        folds[row["fold"]].append(row[metric])
    return statistics.mean(statistics.mean(values) for values in folds.values())


def aggregate(grouped):
    by_method = defaultdict(dict)
    for (dataset, seed, method), rows in grouped.items():
        by_method[dataset, method][seed] = {
            metric: mean_metric(rows, metric) for metric in METRICS
        }
    result = []
    for (dataset, method), seeds in sorted(by_method.items()):
        result.append({
            "dataset": dataset, "method": method, "seeds": sorted(seeds),
            "metrics": {
                metric: {
                    "mean": statistics.mean(row[metric] for row in seeds.values()),
                    "sample_sd": (statistics.stdev(row[metric] for row in seeds.values())
                                  if len(seeds) > 1 else None),
                    "seed_values": {str(seed): seeds[seed][metric] for seed in sorted(seeds)},
                } for metric in METRICS
            },
        })
    return result


def main_comparison(grouped, dataset, draws, query_ids):
    baseline, target = (("selected_lexical", "lexical_calibrated") if dataset == "LeCaRD"
                        else ("bm25", "validation_selected_pipeline"))
    seeds = (42, 43, 44) if dataset == "LeCaRD" else (42,)
    first = grouped[dataset, seeds[0], baseline]
    folds = [first[qid]["fold"] for qid in query_ids]
    expected = 107 if dataset == "LeCaRD" else 160
    if len(query_ids) != expected:
        raise ValueError(f"Expected {expected} unique {dataset} queries")
    for seed in seeds:
        for method in (baseline, target):
            rows = grouped[dataset, seed, method]
            if set(rows) != set(query_ids) or [rows[q]["fold"] for q in query_ids] != folds:
                raise ValueError("Unmatched query roles")
    tests = []
    for metric in METRICS:
        a = np.asarray([[grouped[dataset, s, baseline][q][metric] for q in query_ids]
                        for s in seeds]).mean(axis=0)
        b = np.asarray([[grouped[dataset, s, target][q][metric] for q in query_ids]
                        for s in seeds]).mean(axis=0)
        tests.append({"metric": metric, **paired_analysis(a, b, folds, draws, draws, 42)})
    # LeCaRD main family: 4 metrics. V2 original family: 3 calibrated families
    # against BM25 and their equal-weight versions, 4 metrics, total 24.
    if dataset == "LeCaRD":
        adjusted = holm_adjust([row["p_raw"] for row in tests])
        for row, value in zip(tests, adjusted):
            row["p_holm"] = value
    return {"dataset": dataset, "baseline": baseline, "target": target,
            "unique_queries": expected, "tests": tests}


def close(a, b, label):
    if not math.isclose(a, b, rel_tol=1e-11, abs_tol=1e-12):
        raise ValueError(f"Numerical reference differs: {label}: {a} != {b}")


def verify_tables(aggregates, tables):
    by_key = {(row["dataset"], row["method"]): row for row in aggregates}
    for expected in tables["main_results"]:
        actual = by_key[expected["dataset"], expected["source_key"]]
        for metric in METRICS:
            close(actual["metrics"][metric]["mean"], expected["metrics"][metric]["mean"],
                  "paper main table")
            sd = expected["metrics"][metric]["seed_sample_sd"]
            if sd is not None:
                close(actual["metrics"][metric]["sample_sd"], sd, "paper main table seed SD")


def replay_timing(timings, tables):
    names = {
        ("LeCaRD", "TF-IDF"): "selected_lexical",
        ("LeCaRD", "TF-IDF + Charge"): "selected_lexical_plus_charge",
        ("LeCaRD", "LexiCal (with LSE)"): "lexical_calibrated",
        ("LeCaRDv2", "BM25"): "bm25",
        ("LeCaRDv2", "Charge-Jaccard"): "charge_jaccard",
        ("LeCaRDv2", "LexiCal (BM25 + Charge)"): "validation_selected_pipeline",
    }
    result = []
    for table_row in tables["online_cost"]:
        dataset, label = table_row["dataset"], table_row["method"]
        method = names[dataset, label]
        groups = timings["datasets"][dataset]
        means, sds, query_count, pair_count = [], [], 0, 0
        for group in groups:
            measurements = group["measurements"][method]
            if len(measurements) != 3:
                raise ValueError("Expected three technical timing repeats per fold")
            seconds = [measurement["seconds"] for measurement in measurements]
            means.append(statistics.mean(seconds))
            sds.append(statistics.stdev(seconds))
            if len({(r["query_count"], r["pair_count"]) for r in measurements}) != 1:
                raise ValueError("Changed timing evaluation unit")
            query_count += measurements[0]["query_count"]
            pair_count += measurements[0]["pair_count"]
        batch_seconds = sum(means)
        close(batch_seconds, table_row["batch_seconds"], "timing seconds")
        close(1000 * batch_seconds / query_count, table_row["batch_ms_per_query"],
              "amortized timing per query")
        close(pair_count / batch_seconds, table_row["pairs_per_second"], "timing throughput")
        expected_sds = (table_row["fold_repeat_sample_sd_seconds"] if dataset == "LeCaRD"
                        else [table_row["batch_seconds_sample_sd"]])
        for actual, expected in zip(sds, expected_sds):
            close(actual, expected, "technical-repeat timing SD")
        result.append({"dataset": dataset, "method": method, "batch_seconds": batch_seconds,
                       "query_count": query_count, "pair_count": pair_count,
                       "technical_repeat_sds": sds})
    return result


def replay(csv_path, reference, draws=20000):
    grouped = load_rows(csv_path)
    rows = aggregate(grouped)
    by_key = {(row["dataset"], row["method"]): row for row in rows}
    for expected in reference["seed_aggregates"]:
        actual = by_key[expected["dataset"], expected["method"]]
        if actual["seeds"] != expected["seeds"]:
            raise ValueError("Seed coverage changed")
        for metric in METRICS:
            for key in ("mean", "sample_sd"):
                a, b = actual["metrics"][metric][key], expected["metrics"][metric][key]
                if a is None or b is None:
                    if a is not b:
                        raise ValueError("Uncertainty type differs")
                else:
                    close(a, b, f"{expected['method']}/{metric}/{key}")
    comparisons = [main_comparison(grouped, dataset, draws, reference["query_order"][dataset])
                   for dataset in ("LeCaRD", "LeCaRDv2")]
    if draws == 20000:
        for comparison in comparisons:
            expected = reference["main_tests"][comparison["dataset"]]
            for test in comparison["tests"]:
                close(test["p_raw"], expected[test["metric"]]["p_raw"], "paired p-value")
                for actual, saved in zip(test["conditional_ci95"],
                                         expected[test["metric"]]["conditional_ci95"]):
                    close(actual, saved, "paired bootstrap interval")
                if comparison["dataset"] == "LeCaRD":
                    close(test["p_holm"], expected[test["metric"]]["p_holm"], "Holm p-value")
        # V2 Holm needs the entire original 24-test family, not just the four main rows.
        family = reference["v2_holm_family"]
        adjusted = holm_adjust([row["p_raw"] for row in family])
        for row, value in zip(family, adjusted):
            close(value, row["p_holm"], "V2 24-comparison Holm family")
        for test in comparisons[1]["tests"]:
            test["p_holm"] = reference["main_tests"]["LeCaRDv2"][test["metric"]]["p_holm"]
    return {
        "numerical_reference_matched": True, "resampling_draws": draws,
        "seed_aggregates": rows, "main_comparisons": comparisons,
        "v2_holm_policy": "All 24 saved raw p-values are adjusted; four principal raw tests replayed.",
        "training_performed": False, "checkpoint_verified": False,
        "ranking_scores_recomputed": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics_csv", type=Path, default=ROOT / "results/query_metrics.csv")
    parser.add_argument("--reference", type=Path, default=ROOT / "results/numerical_reference.json")
    parser.add_argument("--paper_tables", type=Path, default=ROOT / "results/paper_tables.json")
    parser.add_argument("--timing_measurements", type=Path, default=ROOT / "results/timing_measurements.json")
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.output_dir.exists():
        raise ValueError("Choose a new output directory; existing results are never overwritten")
    result = replay(args.metrics_csv,
                    json.loads(args.reference.read_text(encoding="utf-8")))
    tables = json.loads(args.paper_tables.read_text(encoding="utf-8"))
    verify_tables(result["seed_aggregates"], tables)
    result["recorded_timing_replay"] = replay_timing(
        json.loads(args.timing_measurements.read_text(encoding="utf-8")), tables)
    result["main_tables_and_recorded_timing_arithmetic_matched"] = True
    args.output_dir.mkdir(parents=True)
    (args.output_dir / "replay.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("Numerical replay PASSED: means, seed SDs, main paired tests and Holm references MATCH.")
    print("All main table rows and recorded technical timing arithmetic MATCH.")
    print("No training, checkpoint validation, or new ranking inference performed.")


if __name__ == "__main__":
    main()
