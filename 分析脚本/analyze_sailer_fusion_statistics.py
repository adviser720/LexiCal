"""Conditional paired-query tests for all three frozen SAILER fusion families."""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import eval_sailer_evidence_fusion as fusion


audit, cv, read, require = fusion.audit, fusion.cv, fusion.read, fusion.require
shared = fusion.sources.shared
METRICS, FAMILIES = fusion.METRICS, fusion.FAMILIES
REPETITIONS, SEED = 20000, 42
DEFAULT_INPUT = fusion.RESULTS / "lecard_sailer_evidence_fusion_20261115"
DEFAULT_OUTPUT = fusion.RESULTS / "lecard_sailer_fusion_statistics_20261115"


def analysis_plan():
    return {
        "baseline": "sailer",
        "targets": list(FAMILIES),
        "metrics": list(METRICS),
        "test_count": 12,
        "selection": "All three fusion families and all four metrics; defined after "
                     "descriptive results but before this p-value computation. Exploratory, "
                     "not preregistered; no independent confirmation set.",
        "test": "Two-sided paired query sign-flip randomization",
        "statistic": "Fusion minus SAILER, equal-fold mean; query weight 1/(5 * fold size)",
        "permutations": REPETITIONS,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "resampling_seed": SEED,
        "multiplicity": "Holm across all 12 comparisons together, not separately per method "
                        "or metric and not across every analysis in the paper.",
        "alpha": 0.05,
        "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired query resampling within each fixed test fold; unadjusted "
                     "2.5/97.5 percentile intervals with linear interpolation.",
        "query_count": 107,
        "fold_sizes": [22, 22, 21, 21, 21],
        "refit_or_recalibrate": False,
        "limitations": [
            "Tests assume query-level exchangeability conditional on the fitted models "
            "and selected weights; they do not account for fitting dependence induced "
            "by overlapping outer-fold training/calibration sets.",
            "Intervals capture conditional query resampling, not retraining, seed, "
            "checkpoint-selection or fusion-calibration uncertainty.",
            "Unadjusted bootstrap intervals and multiplicity-adjusted tests have "
            "different coverage/error criteria; decisions use Holm-adjusted p-values.",
            "Failure to reject does not establish equivalence or absence of an effect.",
            "A significant contrast and a nonsignificant contrast are not evidence "
            "that the two fusion methods significantly differ from each other.",
            "SAILER is frozen zero-shot; adding target-trained LSE/charge metadata "
            "is not a matched-information architecture ablation.",
            "The experiment and analysis were motivated by already inspected baseline "
            "results. No SOTA, causal-mechanism or unseen-query utility claim follows.",
            "Candidate-pool ranking only; public SAILER pretraining overlap is not "
            "independently excluded.",
        ],
    }


def validate_summary(report, manifest, baseline):
    require(report["complete"] is True and report["audit_passed"] is True
            and report["completed_folds"] == 5 and report["query_count"] == 107,
            "Expected a complete audited five-fold extension")
    require(report["training_performed"] is False and report["model_inference_performed"] is False,
            "Extension training/inference record differs")
    require(list(report["summary"]) == list(fusion.LABELS)
            and list(report["out_of_fold_per_query_metrics"]) == list(fusion.LABELS),
            "Missing or unexpected fusion methods")
    require([f["fold_index"] for f in report["folds"]] == list(range(1, 6)),
            "Duplicate, missing or reordered folds")
    queries, fold_ids = [], []
    for result, locked in zip(report["folds"], manifest["folds"]):
        require(result["fold_index"] == locked["fold_index"]
                and result["test_query_ids"] == locked["roles"]["test"], "Changed test fold")
        require(list(result["methods"]) == list(fusion.LABELS), "Incomplete fold methods")
        queries.extend(result["test_query_ids"])
        fold_ids.extend([result["fold_index"]] * len(result["test_query_ids"]))
    require(len(queries) == len(set(queries)) == 107
            and [fold_ids.count(i) for i in range(1, 6)] == analysis_plan()["fold_sizes"],
            "Incomplete paired query coverage")
    for name in fusion.LABELS:
        pooled = report["out_of_fold_per_query_metrics"][name]
        require(set(pooled) == set(queries), "Pooled query coverage differs")
        for qid in queries:
            row = pooled[qid]
            reference = baseline["out_of_fold_per_query_metrics"][fusion.sources.BASELINE][qid]
            require(row["candidate_count"] == reference["candidate_count"],
                    "Paired candidate count differs")
            require(all(type(row[m]) in (int, float) and np.isfinite(row[m])
                        and 0 <= row[m] <= 1 for m in METRICS), "Invalid paired query metrics")
        for metric in METRICS:
            means = []
            for fold in report["folds"]:
                mean = statistics.mean(pooled[q][metric] for q in fold["test_query_ids"])
                audit.close(mean, fold["methods"][name]["test_metrics"][metric], "fold metric")
                means.append(mean)
            audit.compare_tree(report["summary"][name][metric], {
                "fold_mean": statistics.mean(means), "fold_std": statistics.stdev(means),
                "pooled_query_mean": statistics.mean(row[metric] for row in pooled.values()),
            }, f"{name}/{metric}/summary")
    audit.compare_tree(report["summary"]["sailer"], baseline["summary"][fusion.sources.BASELINE],
                       "unchanged SAILER summary")
    audit.compare_tree(report["out_of_fold_per_query_metrics"]["sailer"],
                       baseline["out_of_fold_per_query_metrics"][fusion.sources.BASELINE],
                       "unchanged SAILER queries")
    return queries, fold_ids


def read_inputs(input_dir, source_root):
    report = read(input_dir / "summary.json")
    marker = read(input_dir / "complete.json")
    hashes = {}

    def verify(name, expected):
        digest = cv.calibration.sha256(input_dir / name)
        require(digest == expected, f"Changed extension artifact: {name}")
        hashes[f"extension/{name}"] = digest

    verify("summary.json", marker["summary_sha256"])
    verify("experiment_plan.json", marker["experiment_plan_sha256"])
    verify("table.tex", marker["table_sha256"])
    verify("calibration_complete.json", report["calibration_barrier_sha256"])
    hashes["extension/complete.json"] = cv.calibration.sha256(input_dir / "complete.json")
    require(report["experiment_plan_sha256"] == marker["experiment_plan_sha256"],
            "Experiment plan hashes differ")
    modules = (fusion, fusion.sources, audit, cv, cv.calibration, cv.evaluation)
    expected_code = {str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in modules}
    require(report["code_sha256"] == expected_code, "Extension runtime changed since evaluation")
    target, baseline, queries, fold_ids, source_hashes, proof = fusion.sources.read_inputs(
        source_root / "summary.json", source_root / "lecard_sailer_20261114_r2",
        source_root / "lecard_sailer_audit_20261115/audit.json")
    manifest = read(source_root / "lecard_sailer_20261114_r2/manifest.json")
    cache = read(source_root / "lecard_sailer_20261114_r2/score_cache.json")
    bundles = fusion.read_evidence(target, manifest, cache,
                                   source_root / "lecard_cv_calibration", source_hashes)
    plan = read(input_dir / "experiment_plan.json")
    expected_plan = fusion.experiment_plan()
    expected_plan.update(input_sha256=source_hashes,
                         source_run_ids={"sailer": baseline["run_id"], "lse": target["run_id"]})
    require(plan == report["experiment_plan"] == expected_plan, "Source experiment plan differs")
    require(report["all_source_files_byte_verified"] == proof["all_source_files_byte_verified"],
            "Source verification boundary changed")
    barrier = read(input_dir / "calibration_complete.json")
    require(barrier["plan_sha256"] == report["experiment_plan_sha256"]
            and barrier["all_calibration_completed_before_extension_test"] is True
            and set(barrier["sha256"]) == {f"fold_{i}_calibration.json" for i in range(1, 6)},
            "Invalid calibration barrier")
    require([f["fold_index"] for f in report["folds"]] == list(range(1, 6)),
            "Missing or duplicated fold artifacts")
    for bundle, compact in zip(bundles, report["folds"]):
        index = bundle["fold_index"]
        cname, tname = f"fold_{index}_calibration.json", f"fold_{index}_test.json"
        verify(cname, barrier["sha256"][cname])
        verify(tname, compact["test_artifact_sha256"])
        chosen, tested = read(input_dir / cname), read(input_dir / tname)
        require(chosen["fold_index"] == tested["fold_index"] == compact["fold_index"] == index,
                "Fold artifact index differs")
        require(chosen["plan_sha256"] == report["experiment_plan_sha256"]
                and chosen["lse_provenance"] == bundle["lse_provenance"]
                and chosen["lse_checkpoint_sha256"] == bundle["lse_checkpoint_sha256"],
                "Frozen evidence/model identity differs")
        require(chosen["selection"]["calibration_query_ids"] == bundle["roles"]["calibration"]
                and tested["test_query_ids"] == compact["test_query_ids"] == bundle["roles"]["test"],
                "Frozen calibration/test query roles differ")
        require(tested["selection_sha256"] == barrier["sha256"][cname], "Frozen weights changed")
        split = bundle["test"]
        reproduced = fusion.evaluate_frozen(chosen["selection"], split["scores"], split["groups"])
        audit.compare_tree(tested["methods"], reproduced, f"fold{index}/frozen results")
        for name, values in reproduced.items():
            audit.compare_tree(compact["methods"][name], {
                "weights": chosen["selection"]["methods"][name].get("weights"),
                "test_metrics": values["test_metrics"]}, f"fold{index}/{name}")
            for qid, row in values["test_per_query_metrics"].items():
                audit.compare_tree(report["out_of_fold_per_query_metrics"][name][qid], row,
                                   f"{name}/{qid}")
    verified_queries, verified_folds = validate_summary(report, manifest, baseline)
    require((queries, fold_ids) == (verified_queries, verified_folds), "Query pairing changed")
    hashes.update({f"source/{key}": value for key, value in source_hashes.items()})
    return report, queries, fold_ids, hashes


def compute_report(extension, queries, fold_ids, plan):
    require(plan == analysis_plan(), "Analysis plan differs from the fixed 12-comparison plan")
    require(len(queries) == len(set(queries)) == plan["query_count"]
            and len(fold_ids) == len(queries)
            and [fold_ids.count(i) for i in range(1, 6)] == plan["fold_sizes"],
            "Invalid paired query/fold coverage")
    require(list(extension["out_of_fold_per_query_metrics"]) == list(fusion.LABELS)
            and all(set(rows) == set(queries)
                    for rows in extension["out_of_fold_per_query_metrics"].values()),
            "Missing paired method/query")
    paired = {q: {
        "fold": fold_ids[i],
        **{name: {m: extension["out_of_fold_per_query_metrics"][name][q][m] for m in METRICS}
           for name in fusion.LABELS},
    } for i, q in enumerate(queries)}
    tests = []
    for name in FAMILIES:
        for metric in METRICS:
            a = [paired[q]["sailer"][metric] for q in queries]
            b = [paired[q][name][metric] for q in queries]
            row = shared.paired_analysis(a, b, fold_ids, REPETITIONS, REPETITIONS, SEED)
            audit.close(row["baseline_fold_mean"], extension["summary"]["sailer"][metric]["fold_mean"],
                        f"{name}/{metric}/baseline")
            audit.close(row["target_fold_mean"], extension["summary"][name][metric]["fold_mean"],
                        f"{name}/{metric}/target")
            row.update(baseline="sailer", target=name, metric=metric,
                       relative_change_percent=100 * row["delta_fold_mean"] / row["baseline_fold_mean"])
            tests.append(row)
    require(len(tests) == plan["test_count"], "Wrong multiplicity family")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
        row["decision"] = (
            "higher_after_holm" if row["reject_after_holm"] and row["delta_fold_mean"] > 0
            else "lower_after_holm" if row["reject_after_holm"] else "not_rejected"
        )
    return {
        "analysis_plan": plan, "query_ids": queries, "query_fold_ids": fold_ids,
        "paired_query_metrics": paired, "descriptive_table": extension["summary"], "tests": tests,
        "software": {"python": platform.python_version(), "numpy": np.__version__},
    }


def write_table(output, report):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Paired tests of label evidence on SAILER.}",
        r"\label{tab:sailer_fusion_tests}", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\",
    ]
    for name in FAMILIES:
        lines.extend([r"\midrule", rf"\multicolumn{{4}}{{@{{}}l}}{{{fusion.LABELS[name]} vs.\ SAILER}} \\"])
        for row in report["tests"]:
            if row["target"] != name:
                continue
            lo, hi = row["conditional_ci95"]
            lines.append(
                f"{row['metric'].upper()} & ${row['delta_fold_mean']:+.4f}$ & "
                f"$[{lo:+.4f},{hi:+.4f}]$ & ${row['p_holm']:.4f}$" + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"$\Delta$: fusion minus SAILER (equal-fold mean). Two-sided paired query "
        r"randomization uses 20,000 permutations; Holm correction covers all "
        r"12 comparisons. CIs are unadjusted paired within-fold bootstrap intervals "
        r"(20,000 resamples), conditional on fitted models and frozen weights.",
        r"\end{minipage}",
        r"\Description{All three SAILER fusion families and all four metrics are "
        r"compared on 107 paired queries. Intervals exclude retraining and "
        r"recalibration uncertainty and overlapping-fold fitting dependence.}",
        r"\end{table}",
    ])
    (output / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--source_root", type=Path, default=fusion.RESULTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    start = time.perf_counter()
    extension, queries, fold_ids, hashes = read_inputs(args.input_dir, args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "analysis_plan.json"
    cv.save_json(path, analysis_plan())
    plan_hash = cv.calibration.sha256(path)
    report = compute_report(extension, queries, fold_ids, read(path))
    require(cv.calibration.sha256(path) == plan_hash, "Analysis plan changed during computation")
    report.update(
        complete=True, audit_passed=True, analysis_plan_sha256=plan_hash,
        input_sha256=hashes,
        input_paths={"input_dir": str(args.input_dir.resolve()), "source_root": str(args.source_root.resolve())},
        all_source_files_byte_verified=extension["all_source_files_byte_verified"],
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], shared, fusion, fusion.sources.randomization)},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_table(args.output_dir, report)
    cv.save_json(args.output_dir / "complete.json", {
        "analysis_sha256": cv.calibration.sha256(args.output_dir / "analysis.json"),
        "analysis_plan_sha256": plan_hash,
        "table_sha256": cv.calibration.sha256(args.output_dir / "paired_tests.tex"),
    })
    for row in report["tests"]:
        print(f"{row['target']}/{row['metric']}: delta={row['delta_fold_mean']:+.9f}; "
              f"CI={row['conditional_ci95']}; p_raw={row['p_raw']:.9f}; "
              f"p_Holm={row['p_holm']:.9f}; {row['decision']}", flush=True)
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
