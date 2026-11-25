"""Compare fixed 50:50 SAILER/LSE fusion with already frozen calibration."""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import analyze_sailer_fusion_statistics as previous


fusion, shared = previous.fusion, previous.shared
audit, cv, read, require = previous.audit, previous.cv, previous.read, previous.require
METRICS = previous.METRICS
EXPERTS = ("sailer", "lse")
WEIGHTS = {"sailer": 0.5, "lse": 0.5}
METHODS = ("sailer", "equal_weight", "calibrated")
REPETITIONS, SEED = 20000, 42
DEFAULT_OUTPUT = fusion.RESULTS / "lecard_sailer_equal_weight_20261115"


def analysis_plan():
    return {
        "contrast": "Previously calibrated SAILER+LSE minus equal-weight SAILER+LSE",
        "methods": list(METHODS), "fixed_weights": dict(WEIGHTS),
        "source_method": "sailer_lse", "metrics": list(METRICS), "test_count": 4,
        "selection": "This follow-up was proposed after inspecting the SAILER+LSE "
                     "results and prior tests. The 50:50 comparator and all four metrics "
                     "are fixed before computing its test results. Not preregistered "
                     "or independently confirmatory.",
        "normalization": "Identical per-query minmax over the supplied candidate pool "
                         "for both experts in both arms; range <=1e-12 becomes zero.",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "calibrated_weights": "Reuse each fold's already saved SAILER+LSE weights, "
                              "selected on its original 10 calibration queries using "
                              "NDCG@10; no new grid search or checkpoint selection.",
        "equal_weight_selection": "None; 0.5 for each expert in all five folds.",
        "metric_protocol": {"map": "relevance > 0", "ndcg_gain": "2**relevance - 1"},
        "test": "Two-sided paired query sign-flip randomization",
        "statistic": "Calibrated minus equal weight; query weight 1/(5 * test fold size)",
        "query_count": 107, "fold_sizes": [22, 22, 21, 21, 21],
        "permutations": REPETITIONS, "resampling_seed": SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "multiplicity": "Holm across these four direct calibration-versus-equal-weight "
                        "contrasts; not across prior analyses or adaptive study decisions.",
        "alpha": 0.05, "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired query resampling within each fixed test fold; unadjusted "
                     "linear-interpolated 2.5/97.5 percentile intervals.",
        "descriptive_uncertainty": "Mean and sample SD of five fold means, not seed SD.",
        "training_performed": False, "recalibration_performed": False,
        "limitations": [
            "This isolates the chosen weight rule for one fixed expert pair; it does "
            "not test lexical-backbone selection or evidence-subset selection.",
            "Tests assume exchangeability conditional on fixed predictions and "
            "weights. Overlapping training/calibration folds create fitting dependence "
            "not captured by query-level resampling.",
            "Intervals do not capture retraining or recalibration uncertainty.",
            "SAILER+LSE was selected for this follow-up after inspecting its performance. "
            "Holm correction here does not undo that adaptive study selection.",
            "No difference established is not evidence of equivalence; any difference "
            "is specific to these data, models, and frozen calibration protocol.",
            "No first-stage retrieval, SOTA, or causal architecture claim is tested.",
        ],
    }


def read_inputs(input_dir, source_root):
    extension, queries, fold_ids, hashes = previous.read_inputs(input_dir, source_root)
    cache_path = source_root / "lecard_sailer_20261114_r2/score_cache.json"
    require(cv.calibration.sha256(cache_path) == hashes["source/sailer/score_cache.json"],
            "SAILER cache changed after audit")
    cache = read(cache_path)
    folds = []
    for compact in extension["folds"]:
        index, ids = compact["fold_index"], compact["test_query_ids"]
        path = source_root / f"lecard_cv_calibration/fold_{index}/test_scores.json"
        require(cv.calibration.sha256(path) == hashes[f"source/evidence/fold_{index}/test_scores.json"],
                "LSE cache changed after audit")
        evidence = read(path)
        path = input_dir / f"fold_{index}_calibration.json"
        require(cv.calibration.sha256(path) == hashes[f"extension/{path.name}"],
                "Calibration artifact changed after audit")
        chosen = read(path)
        groups = {q: [(r["candidate_id"], r["label"], r["relevance"])
                      for r in cache["qrels"][q]] for q in ids}
        scores = {
            "sailer": {q: cache["scores"][q] for q in ids},
            "lse": evidence["scores"]["lse"],
        }
        cv.validate_scores(scores, groups, EXPERTS)
        weights = chosen["selection"]["methods"]["sailer_lse"]["weights"]
        require(weights == compact["methods"]["sailer_lse"]["weights"],
                "Previously selected SAILER/LSE weights differ")
        require(not set(ids) & set(chosen["selection"]["calibration_query_ids"]),
                "Calibration/test overlap")
        folds.append({
            "fold_index": index, "groups": groups, "scores": scores,
            "calibrated_weights": weights,
            "calibration_query_ids": chosen["selection"]["calibration_query_ids"],
            "lse_checkpoint_sha256": chosen["lse_checkpoint_sha256"],
        })
    return extension, queries, fold_ids, hashes, folds


def evaluate_pair(scores, groups, calibrated_weights):
    require(list(scores) == list(EXPERTS), "Unexpected experts in the matched comparison")
    require(list(calibrated_weights) == list(EXPERTS)
            and calibrated_weights in list(cv.calibration.weight_grid(EXPERTS, 0.05)),
            "Unexpected frozen weight vector")
    cv.validate_scores(scores, groups, EXPERTS)
    norms = {e: cv.evaluation.minmax_normalize_scores(scores[e], groups) for e in EXPERTS}
    results = {}
    for name, weights in (("equal_weight", WEIGHTS), ("calibrated", calibrated_weights)):
        values = cv.calibration.fuse(norms, groups, weights)
        metrics, rows = cv.calibration.measure(values, groups)
        for qid, items in groups.items():
            for metric, value in audit.independent_metrics(values[qid], items).items():
                audit.close(rows[qid][metric], value, f"independent/{name}/{qid}/{metric}")
        results[name] = {"weights": dict(weights), "test_scores": values,
                         "test_metrics": metrics, "test_per_query_metrics": rows}
    return results


def compute_report(extension, queries, fold_ids, folds, plan):
    require(plan == analysis_plan(), "Changed fixed four-metric analysis plan")
    require(len(queries) == len(set(queries)) == 107 and len(fold_ids) == 107
            and [fold_ids.count(i) for i in range(1, 6)] == plan["fold_sizes"],
            "Incomplete paired query/fold coverage")
    require([f["fold_index"] for f in folds] == list(range(1, 6))
            and [q for f in folds for q in f["groups"]] == queries
            and [f["fold_index"] for f in folds for _ in f["groups"]] == fold_ids,
            "Fold data order differs from locked pairing")
    pooled = {
        "sailer": extension["out_of_fold_per_query_metrics"]["sailer"],
        "equal_weight": {}, "calibrated": {},
    }
    fold_results = []
    for fold in folds:
        require(not set(fold["groups"]) & set(fold["calibration_query_ids"]),
                "Calibration/test overlap")
        evaluated = evaluate_pair(fold["scores"], fold["groups"], fold["calibrated_weights"])
        for qid, row in evaluated["calibrated"]["test_per_query_metrics"].items():
            audit.compare_tree(row, extension["out_of_fold_per_query_metrics"]["sailer_lse"][qid],
                               f"unchanged calibrated/{qid}")
        for name, values in evaluated.items():
            require(not set(pooled[name]) & set(values["test_per_query_metrics"]), "Repeated test query")
            pooled[name].update(values["test_per_query_metrics"])
        fold_results.append({
            "fold_index": fold["fold_index"], "test_query_ids": list(fold["groups"]),
            "calibration_query_ids": fold["calibration_query_ids"],
            "lse_checkpoint_sha256": fold["lse_checkpoint_sha256"], "methods": evaluated,
        })
    require(all(set(rows) == set(queries) for rows in pooled.values()), "Paired query coverage differs")
    summary = {
        name: {m: {
            "fold_mean": statistics.mean(
                statistics.mean(rows[q][m] for q in f["groups"]) for f in folds),
            "fold_std": statistics.stdev(
                statistics.mean(rows[q][m] for q in f["groups"]) for f in folds),
            "pooled_query_mean": statistics.mean(rows[q][m] for q in queries),
        } for m in METRICS}
        for name, rows in pooled.items()
    }
    for name, source in (("sailer", "sailer"), ("calibrated", "sailer_lse")):
        audit.compare_tree(summary[name], extension["summary"][source], f"unchanged summary/{name}")
    tests = []
    for metric in METRICS:
        row = shared.paired_analysis(
            [pooled["equal_weight"][q][metric] for q in queries],
            [pooled["calibrated"][q][metric] for q in queries],
            fold_ids, REPETITIONS, REPETITIONS, SEED,
        )
        audit.close(row["baseline_fold_mean"], summary["equal_weight"][metric]["fold_mean"], metric)
        audit.close(row["target_fold_mean"], summary["calibrated"][metric]["fold_mean"], metric)
        row.update(metric=metric, baseline="equal_weight", target="calibrated",
                   relative_change_percent=100 * row["delta_fold_mean"] / row["baseline_fold_mean"])
        tests.append(row)
    require(len(tests) == plan["test_count"], "Wrong comparison family size")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
        row["decision"] = (
            "calibrated_higher" if row["reject_after_holm"] and row["delta_fold_mean"] > 0
            else "calibrated_lower" if row["reject_after_holm"] else "not_rejected")
    return {
        "analysis_plan": plan, "query_ids": queries, "query_fold_ids": fold_ids,
        "summary": summary, "out_of_fold_per_query_metrics": pooled,
        "folds": fold_results, "tests": tests,
    }


def write_tables(output, report):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Weight calibration for SAILER+LSE.}",
        r"\label{tab:sailer_equal_weight}", r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r"Method & MAP & N@10 & N@20 & N@30 \\", r"\midrule",
    ]
    labels = {"sailer": "SAILER", "equal_weight": "Equal weight", "calibrated": "Calibrated"}
    for name in METHODS:
        values = report["summary"][name]
        lines.append(labels[name] + " & " + " & ".join(
            f"${values[m]['fold_mean']:.4f}\\pm{values[m]['fold_std']:.4f}$"
            for m in METRICS) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"LeCaRD five-fold mean $\pm$ sample SD; N@k: NDCG@k. "
        r"Both fusion rows use the same SAILER/LSE scores and per-query minmax "
        r"normalization. Equal weight uses 0.5 per expert; calibrated reuses "
        r"previously selected validation weights.",
        r"\end{minipage}",
        r"\Description{One SAILER baseline and a controlled comparison of fixed "
        r"equal-weight and previously calibrated SAILER+LSE fusion.}",
        r"\end{table}",
    ])
    (output / "comparison_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Calibrated versus equal-weight fusion.}",
        r"\label{tab:sailer_equal_weight_tests}", r"\scriptsize",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\", r"\midrule",
    ]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        lines.append(
            f"{row['metric'].upper()} & ${row['delta_fold_mean']:+.4f}$ & "
            f"$[{lo:+.4f},{hi:+.4f}]$ & ${row['p_holm']:.4f}$" + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"$\Delta$: calibrated minus equal weight, using equal-fold means. "
        r"Two-sided paired query tests use 20,000 permutations and Holm correction "
        r"across these four comparisons. CIs are unadjusted paired within-fold "
        r"bootstrap intervals (20,000 resamples), conditional on fixed models and weights.",
        r"\end{minipage}",
        r"\Description{An exploratory follow-up on 107 paired queries. "
        r"Uncertainty excludes refitting, recalibration and overlapping-fold fitting dependence.}",
        r"\end{table}",
    ])
    (output / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=previous.DEFAULT_INPUT)
    parser.add_argument("--source_root", type=Path, default=fusion.RESULTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    start = time.perf_counter()
    extension, queries, fold_ids, hashes, folds = read_inputs(args.input_dir, args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan_path = args.output_dir / "analysis_plan.json"
    cv.save_json(plan_path, analysis_plan())
    plan_hash = cv.calibration.sha256(plan_path)
    report = compute_report(extension, queries, fold_ids, folds, read(plan_path))
    require(cv.calibration.sha256(plan_path) == plan_hash, "Analysis plan changed during computation")
    report.update(
        complete=True, audit_passed=True, input_sha256=hashes, analysis_plan_sha256=plan_hash,
        input_paths={"input_dir": str(args.input_dir.resolve()), "source_root": str(args.source_root.resolve())},
        all_source_files_byte_verified=extension["all_source_files_byte_verified"],
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], previous, shared, fusion,
                               fusion.sources.randomization)},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_tables(args.output_dir, report)
    cv.save_json(args.output_dir / "complete.json", {
        name: cv.calibration.sha256(args.output_dir / name)
        for name in ("analysis.json", "analysis_plan.json", "comparison_table.tex", "paired_tests.tex")
    })
    for name in METHODS:
        print(name + ": " + "; ".join(
            f"{m}={report['summary'][name][m]['fold_mean']:.9f} +/- "
            f"{report['summary'][name][m]['fold_std']:.9f}" for m in METRICS), flush=True)
    for row in report["tests"]:
        print(f"{row['metric']}: delta={row['delta_fold_mean']:+.9f}; "
              f"CI={row['conditional_ci95']}; p_raw={row['p_raw']:.9f}; "
              f"p_Holm={row['p_holm']:.9f}; {row['decision']}", flush=True)
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
