"""Verify paired out-of-fold summaries without tuning or selecting on test data."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "公开代码"))
import run_lecard_nested_cv as cv


METRICS = cv.calibration.MAIN_METRICS
COMPARISONS = (
    "model", "selected_lexical", "selected_lexical_plus_lse",
    "selected_lexical_three_way", "lexical_calibrated",
)


def close(actual, expected, label):
    if not math.isfinite(actual) or not math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12):
        raise ValueError(f"Summary arithmetic mismatch: {label}")


def audit_summary(summary):
    if (summary["complete"] is not True or summary["completed_folds"] != 5
            or summary["query_count"] != 107 or len(summary["folds"]) != 5):
        raise ValueError("Expected five completed folds covering 107 queries")
    folds = {fold["provenance"]["fold_index"]: fold for fold in summary["folds"]}
    if set(folds) != set(range(1, 6)):
        raise ValueError("Invalid or duplicate fold IDs")
    ids = [qid for fold in folds.values() for qid in fold["test_query_ids"]]
    if len(ids) != 107 or len(set(ids)) != 107:
        raise ValueError("Duplicate or missing outer-test queries")
    methods = set(summary["summary"])
    for fold in folds.values():
        if fold["provenance"]["run_id"] != summary["run_id"]:
            raise ValueError("Fold belongs to another run")
        if fold["training"]["provenance"] != fold["provenance"]:
            raise ValueError("Training/result provenance mismatch")
        if fold["training"]["checkpoint_sha256"] != fold["artifact_sha256"]["model/best.pt"]:
            raise ValueError("Training/result checkpoint hash mismatch")
        if set(fold["methods"]) != methods:
            raise ValueError("Method coverage differs between folds")
    for method in methods:
        pooled = summary["out_of_fold_per_query_metrics"][method]
        if set(pooled) != set(ids):
            raise ValueError("Pooled query coverage mismatch")
        for metric in METRICS:
            fold_means = []
            for index, fold in folds.items():
                block = fold["methods"][method]
                rows = block["test_per_query_metrics"]
                if set(rows) != set(fold["test_query_ids"]):
                    raise ValueError("Fold query coverage mismatch")
                for qid, row in rows.items():
                    close(row[metric], pooled[qid][metric], f"{method}/{qid}/{metric}")
                mean = statistics.mean(row[metric] for row in rows.values())
                close(block["test_metrics"][metric], mean, f"{method}/fold{index}/{metric}")
                fold_means.append(mean)
            reported = summary["summary"][method][metric]
            close(reported["fold_mean"], statistics.mean(fold_means), f"{method}/{metric}/mean")
            close(reported["fold_std"], statistics.stdev(fold_means), f"{method}/{metric}/SD")
            close(reported["pooled_query_mean"],
                  statistics.mean(row[metric] for row in pooled.values()),
                  f"{method}/{metric}/pooled")
    return folds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full_summary", type=Path, required=True)
    parser.add_argument("--none_summary", type=Path, required=True)
    parser.add_argument("--none_manifest", type=Path, required=True)
    parser.add_argument("--full_plan", type=Path, required=True)
    parser.add_argument("--release_dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite an existing audit")
    full = cv.calibration.read_json(args.full_summary)
    none = cv.calibration.read_json(args.none_summary)
    manifest = cv.calibration.read_json(args.none_manifest)
    plan = cv.calibration.read_json(args.full_plan)
    if manifest["run_id"] != cv.object_hash({k: v for k, v in manifest.items() if k != "run_id"}):
        raise ValueError("Manifest content hash mismatch")
    if none["run_id"] != manifest["run_id"] or none["node_interaction"] != "none":
        raise ValueError("Incorrect ablation identity")
    if manifest["settings"]["node_interaction"] != "none":
        raise ValueError("Incorrect ablation setting")
    if plan["folds"] != manifest["folds"]:
        raise ValueError("Four-role fold plans differ")
    for name, expected in manifest["code_sha256"].items():
        if cv.calibration.sha256(args.release_dir / name) != expected:
            raise ValueError(f"Deployed runtime differs from tested release: {name}")
    baseline_settings = plan["settings"]
    for key, expected in baseline_settings.items():
        if key not in ("model_name", "node_interaction") and manifest["settings"][key] != expected:
            raise ValueError(f"Experimental setting changed: {key}")
    a, b = audit_summary(full), audit_summary(none)
    fold_report = []
    for index in range(1, 6):
        if a[index]["provenance"]["split_manifest_sha256"] != b[index]["provenance"]["split_manifest_sha256"]:
            raise ValueError(f"Materialized training/scoring data differ: fold {index}")
        if a[index]["test_query_ids"] != b[index]["test_query_ids"]:
            raise ValueError(f"Test query IDs differ: fold {index}")
        if b[index]["training"]["node_interaction"] != "none":
            raise ValueError("Incorrect training architecture")
        fold_report.append({
            "fold_index": index,
            "full_best_epoch": a[index]["training"]["best_epoch"],
            "none_best_epoch": b[index]["training"]["best_epoch"],
            "full_lse_ndcg10": a[index]["methods"]["model"]["test_metrics"]["ndcg@10"],
            "none_lse_ndcg10": b[index]["methods"]["model"]["test_metrics"]["ndcg@10"],
            "none_parameter_counts": b[index]["training"]["parameter_counts"],
        })
    comparisons = {}
    for method in COMPARISONS:
        comparisons[method] = {}
        for metric in METRICS:
            first, second = full["summary"][method][metric], none["summary"][method][metric]
            differences = [
                full["out_of_fold_per_query_metrics"][method][qid][metric]
                - none["out_of_fold_per_query_metrics"][method][qid][metric]
                for qid in full["out_of_fold_per_query_metrics"][method]
            ]
            comparisons[method][metric] = {
                "full": first, "none": second,
                "full_minus_none_fold_mean": first["fold_mean"] - second["fold_mean"],
                "paired_query_mean_difference": statistics.mean(differences),
                "full_wins": sum(value > 1e-12 for value in differences),
                "ties": sum(abs(value) <= 1e-12 for value in differences),
                "none_wins": sum(value < -1e-12 for value in differences),
            }
            if method == "selected_lexical" and any(abs(value) > 1e-12 for value in differences):
                raise ValueError("Unchanged lexical baseline differs")
    report = {
        "checks_passed": True, "query_count": 107,
        "scope": "Arithmetic and recorded provenance audit; raw checkpoints and ablation score caches not supplied",
        "uncertainty": "Sample SD across outer folds, not training-seed SD",
        "inference": "Descriptive paired comparison only; no significance or equivalence test performed",
        "inputs_sha256": {name: cv.calibration.sha256(path) for name, path in (
            ("full_summary", args.full_summary), ("none_summary", args.none_summary),
            ("none_manifest", args.none_manifest), ("full_plan", args.full_plan),
        )},
        "folds": fold_report, "comparisons": comparisons,
    }
    cv.save_json(args.output, report)
    print("PASS: both summaries reproduced; 107 paired queries and identical materialized fold data.")
    for method in COMPARISONS:
        rows = comparisons[method]
        print(f"{method}: " + "; ".join(
            f"{metric} full={rows[metric]['full']['fold_mean']:.6f}, "
            f"none={rows[metric]['none']['fold_mean']:.6f}" for metric in ("map", "ndcg@10")))
    print(f"Audit: {args.output}")


if __name__ == "__main__":
    main()
