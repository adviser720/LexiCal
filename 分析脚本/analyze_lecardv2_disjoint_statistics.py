"""Conditional paired tests for the locked LeCaRDv2 disjoint-validation run."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

# Resolve shared runtime names to the audited release before importing statistics.
import audit_lecardv2_disjoint_validation as audit
import analyze_ablation_statistics as shared


cv, calibration = audit.cv, audit.calibration
read, require = audit.read, audit.require
FAMILIES = tuple(audit.runner.FUSIONS)
METRICS = tuple(audit.METRICS)
BASELINES = ("equal_weight", "bm25")
REPETITIONS, SEED = 20000, 42
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_disjoint_statistics_20261116"


def analysis_plan():
    return {
        "experiment": "LeCaRDv2 disjoint early-stop/calibration validation roles",
        "families": {name: list(audit.runner.FUSIONS[name]) for name in FAMILIES},
        "baselines": list(BASELINES), "metrics": list(METRICS), "test_count": 24,
        "role_query_counts": {"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
        "target": "Original calibration-only weights, frozen before original test scoring",
        "equal_weights": "Exact arithmetic 1/2 or 1/3, with the same per-query minmax scores",
        "metric_protocol": {
            "map": "Relevance > 0", "ndcg_gain": "2**relevance - 1",
            "ties": audit.runner.evaluation.SCORE_TIE_POLICY,
            "aggregation": "Arithmetic mean over the same 160 test queries",
        },
        "test": "Two-sided paired query sign-flip randomization",
        "statistic": "Mean target-minus-baseline query metric",
        "permutations": REPETITIONS, "resampling_seed": SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "multiplicity": "Holm across all 24 listed contrasts; identical contrasts flagged, "
                        "not interpreted as independent evidence",
        "alpha": 0.05, "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired query resampling; unadjusted linear 2.5/97.5 percentile intervals",
        "plan_timing": "Saved before this p-value computation, after descriptive results "
                       "were known; exploratory follow-up, not preregistered",
        "training_performed": False, "recalibration_performed": False,
        "test_selection_performed": False, "server_access_performed": False,
        "limitations": [
            "Conditional on fixed predictions and weights and query-level exchangeability.",
            "Intervals exclude training, checkpoint selection, and calibration uncertainty.",
            "One training seed and one split; no independent confirmation set.",
            "Holm does not correct all prior adaptive study decisions.",
            "No rejection does not establish equivalence or noninferiority.",
            "Weight-choice contrasts do not establish architectural or algorithmic novelty.",
            "Candidate-pool ranking, not full-corpus first-stage retrieval.",
            "Checkpoint bytes and original case/pretrained-model bytes are unavailable locally.",
        ],
    }


def verify_inputs(source, data_root, proof_path):
    records, groups, epochs, hashes, paths, source_hashes = audit.audit_inputs(source, data_root)
    proof = read(proof_path)
    require(proof["audit_passed"] is True
            and proof["early_stop_and_calibration_query_roles_verified_disjoint"] is True
            and proof["frozen_test_metrics_reproduced"] is True
            and proof["equal_weight_metrics_reproduced"] is True
            and proof["independent_main_metric_checks_passed"] is True,
            "Required prior metric/provenance audit did not pass")
    require(proof["run_id"] == records["manifest.json"]["run_id"]
            and hashes == proof["input_sha256"]
            and source_hashes == proof["original_source_sha256"],
            "Inputs changed since the prior audit")
    for path, digest in proof["code_sha256"].items():
        require(calibration.sha256(Path(path)) == digest, f"Audited code changed: {path}")
    require(shared.cv is cv and Path(cv.__file__).resolve()
            == audit.RELEASE / "run_lecard_nested_cv.py", "Wrong runtime module imported")
    result = records["result.json"]
    choices = {
        name: {
            "experts": list(audit.runner.FUSIONS[name]),
            "weights": result["methods"][name]["cache_weights"],
            "equal_weights": result["equal_weight_families"][name]["weights"],
        } for name in FAMILIES
    }
    audit.compare_tree({name: item["weights"] for name, item in choices.items()},
                       proof["calibration_weights"], "Frozen audited choices")
    paths = {**paths, "prior_audit": proof_path}
    hashes = {**hashes, "prior_audit": calibration.sha256(proof_path)}
    return result, choices, hashes, paths, source_hashes, epochs


def metric_vectors(result, choices, plan):
    require(plan == analysis_plan(), "Changed fixed analysis plan")
    queries = result["test_query_ids"]
    require(len(queries) == len(set(queries)) == 160
            and tuple(choices) == FAMILIES, "Incorrect paired query/family coverage")
    vectors, summary = {}, {}
    for family in FAMILIES:
        target = result["methods"][family]
        equal = result["equal_weight_families"][family]
        require(choices[family]["weights"] == target["cache_weights"]
                and choices[family]["equal_weights"] == equal["weights"],
                "Frozen choices changed")
        vectors[family], summary[family] = {}, {}
        for arm, record in (("calibrated", target), ("equal_weight", equal),
                            ("bm25", result["methods"]["bm25"])):
            require(set(record["test_per_query_metrics"]) == set(queries),
                    f"Missing or extra query: {family}/{arm}")
            vectors[family][arm], summary[family][arm] = {}, {}
            for metric in METRICS:
                values = [record["test_per_query_metrics"][q][metric] for q in queries]
                require(all(type(v) in (int, float) and np.isfinite(v) and 0 <= v <= 1
                            for v in values), "Invalid query metric")
                mean = statistics.mean(values)
                audit.close(mean, record["test_metrics"][metric], f"{family}/{arm}/{metric}")
                vectors[family][arm][metric] = values
                summary[family][arm][metric] = mean
    return queries, vectors, summary


def compute_report(result, choices, plan):
    queries, vectors, summary = metric_vectors(result, choices, plan)
    tests, seen = [], {}
    for family in FAMILIES:
        for baseline in BASELINES:
            for metric in METRICS:
                a, b = vectors[family][baseline][metric], vectors[family]["calibrated"][metric]
                key = (tuple(a), tuple(b))
                contrast_id = f"{family}/{baseline}/{metric}"
                duplicate = seen.get(key)
                if duplicate is None:
                    raw = shared.paired_analysis(a, b, [1] * len(queries),
                                                 REPETITIONS, REPETITIONS, SEED)
                    seen[key] = (contrast_id, raw)
                else:
                    raw = duplicate[1]
                row = {k: v for k, v in raw.items() if k not in (
                    "baseline_fold_mean", "target_fold_mean", "delta_fold_mean", "fold_differences")}
                baseline_mean, target_mean = raw["baseline_fold_mean"], raw["target_fold_mean"]
                delta = raw["delta_fold_mean"]
                audit.close(baseline_mean, summary[family][baseline][metric], "Baseline query mean")
                audit.close(target_mean, summary[family]["calibrated"][metric], "Target query mean")
                row.update(
                    id=contrast_id, family=family, metric=metric, baseline=baseline,
                    target="calibrated", baseline_query_mean=baseline_mean,
                    target_query_mean=target_mean, delta_query_mean=delta,
                    relative_change_percent=(100 * delta / baseline_mean if baseline_mean else None),
                    identical_contrast_to=duplicate[0] if duplicate else None,
                )
                tests.append(row)
                print(f"Computed {len(tests)}/24: {contrast_id}", flush=True)
    require(len(tests) == plan["test_count"], "Incorrect Holm comparison family")
    for row, adjusted in zip(tests, shared.holm_adjust([row["p_raw"] for row in tests])):
        reject = adjusted < plan["alpha"]
        row.update(
            p_holm=adjusted, reject_after_holm=reject,
            decision=("calibrated_higher" if reject and row["delta_query_mean"] > 0
                      else "calibrated_lower" if reject else "not_rejected"),
        )
    pair, three = FAMILIES[0], FAMILIES[2]
    same = vectors[pair]["calibrated"] == vectors[three]["calibrated"]
    require(same and choices[three]["weights"]["lse"] == 0,
            "Audited zero-LSE/identical-metric result changed")
    return {
        "query_ids": queries, "summary": summary, "tests": tests,
        "three_way_excludes_lse": True, "three_way_matches_charge_pair_main_metrics": same,
        "distinct_paired_vector_comparison_count": len(seen),
    }


def verify_barrier(output, choices, plan_hash):
    marker = read(output / "selection_complete.json")
    require(marker["analysis_plan_sha256"] == plan_hash
            and calibration.sha256(output / "analysis_plan.json") == plan_hash
            and marker["frozen_choices_sha256"] == calibration.sha256(output / "frozen_choices.json")
            and read(output / "frozen_choices.json") == choices
            and marker["fixed_choices_verified_before_pvalues"] is True,
            "Analysis plan or frozen choice barrier changed")


def write_csv(output, report):
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["family", "arm", *METRICS])
        writer.writeheader()
        for family, arms in report["summary"].items():
            for arm, metrics in arms.items():
                writer.writerow({"family": family, "arm": arm, **metrics})
    columns = [
        "family", "baseline", "metric", "baseline_query_mean", "target_query_mean",
        "delta_query_mean", "relative_change_percent", "ci95_lower", "ci95_upper",
        "p_raw", "p_holm", "decision", "target_wins", "ties", "baseline_wins",
        "identical_contrast_to",
    ]
    with (output / "paired_tests.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in report["tests"]:
            writer.writerow({
                **{k: row[k] for k in columns if k not in ("ci95_lower", "ci95_upper")},
                "ci95_lower": row["conditional_ci95"][0],
                "ci95_upper": row["conditional_ci95"][1],
            })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=audit.DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=audit.RESULTS)
    parser.add_argument("--prior_audit", type=Path, default=audit.DEFAULT_OUTPUT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis directory")
    start = time.perf_counter()
    result, choices, hashes, paths, source_hashes, epochs = verify_inputs(
        args.source_dir, args.data_root, args.prior_audit)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan = analysis_plan()
    cv.save_json(args.output_dir / "analysis_plan.json", plan)
    plan_hash = calibration.sha256(args.output_dir / "analysis_plan.json")
    cv.save_json(args.output_dir / "frozen_choices.json", choices)
    cv.save_json(args.output_dir / "selection_complete.json", {
        "analysis_plan_sha256": plan_hash,
        "frozen_choices_sha256": calibration.sha256(args.output_dir / "frozen_choices.json"),
        "fixed_choices_verified_before_pvalues": True,
    })
    verify_barrier(args.output_dir, choices, plan_hash)
    report = compute_report(result, choices, read(args.output_dir / "analysis_plan.json"))
    verify_barrier(args.output_dir, choices, plan_hash)
    require(hashes == {name: calibration.sha256(path) for name, path in paths.items()},
            "Source artifacts changed during computation")
    current = audit.audit_inputs(args.source_dir, args.data_root)
    require(current[3] == {name: hashes[name] for name in audit.FILES}
            and current[5] == source_hashes, "Original inputs changed during computation")
    modules = (sys.modules[__name__], audit, audit.runner, cv, calibration,
               audit.runner.evaluation, shared, sys.modules[shared.paired_randomization_pvalue.__module__])
    report.update(
        complete=True, analysis_plan=plan, analysis_plan_sha256=plan_hash,
        frozen_choices=choices, run_id=result["run_id"] if "run_id" in result
        else result["provenance"]["run_id"],
        input_sha256=hashes, input_paths={name: str(path.resolve()) for name, path in paths.items()},
        original_source_sha256=source_hashes, original_artifacts_unchanged=True,
        code_sha256={str(Path(m.__file__).resolve()): calibration.sha256(Path(m.__file__))
                     for m in modules},
        software={"python": platform.python_version(), "numpy": np.__version__},
        role_query_counts=plan["role_query_counts"], epoch_checks=epochs,
        checkpoint_bytes_verified=False, server_access_performed=False,
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_csv(args.output_dir, report)
    outputs = ("analysis_plan.json", "frozen_choices.json", "selection_complete.json",
               "analysis.json", "comparison.csv", "paired_tests.csv")
    cv.save_json(args.output_dir / "complete.json", {
        "complete": True, "original_artifacts_unchanged": True,
        "analysis_plan_sha256": plan_hash,
        "output_sha256": {name: calibration.sha256(args.output_dir / name) for name in outputs},
    })
    print(f"Saved: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
