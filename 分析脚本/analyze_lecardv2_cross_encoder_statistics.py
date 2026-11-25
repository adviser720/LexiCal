"""Fixed-score exploratory paired comparisons on 160 LeCaRDv2 test queries."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import statistics

import numpy as np

import audit_lecardv2_cross_encoder as audit
import analyze_ablation_statistics as shared
import summarize_main_results as randomization


read, sha, require, save = audit.read, audit.sha, audit.require, audit.save
METRICS, TARGETS = audit.METRICS, audit.TARGETS
REPETITIONS, SEED = 20000, 42
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_cross_encoder_statistics_20261119"


def analysis_plan():
    return {
        "baseline": "cross_encoder", "targets": list(TARGETS), "metrics": list(METRICS),
        "test_count": 8, "unique_query_count": 160, "ce_training_seeds": [42],
        "statistic": "Unweighted mean of target-minus-CE paired query metrics",
        "test": "Two-sided paired query sign-flip randomization",
        "permutations": REPETITIONS, "resampling_seed": SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired resampling of 160 queries; linear 2.5/97.5 percentile intervals",
        "multiplicity": "Holm over these eight comparisons only; CI intervals are unadjusted",
        "alpha": .05, "training_or_recalibration_performed": False,
        "timing": "Saved before p-values, after descriptive and historical test results were known; "
                  "exploratory follow-up, not preregistered or independent confirmation",
        "seed_policy": "One CE seed. Three LSE seeds descriptive only; same 160 test queries, not n=480. "
                       "The BM25+Charge target is deterministic and does not use LSE.",
        "limitations": [
            "Conditional on fixed scores, initial models, selected epochs and calibration choices.",
            "Query intervals omit training, early stopping, calibration and model selection uncertainty.",
            "Related queries and shared candidates can induce dependencies not captured by resampling.",
            "Different input information, pretraining and architectures; not a node-interaction ablation.",
            "Initial server model bytes unavailable locally; copied best checkpoint bytes verified.",
            "No rejection does not establish equivalence or noninferiority.",
            "No inference about speed superiority or full-corpus retrieval.",
            "No manuscript changes or test-driven ranking/parameter selection.",
        ]}


def verify_audit(path):
    proof, marker = read(path), read(path.parent / "complete.json")
    require(marker["audit_complete"] is True and marker["audit_sha256"] == sha(path),
            "Audit completion marker differs")
    require(proof["audit_passed"] and proof["required_result_files_byte_verified"]
            and proof["copied_best_weights_byte_verified"] and proof["full_result_reconstructed"]
            and proof["independent_main_metric_checks_passed"]
            and proof["baseline_comparison"]["baseline_cache_metrics_recomputed"],
            "Required audit checks did not pass")
    for path_key, hash_key in (("input_paths", "input_sha256"),
                               ("original_source_paths", "original_source_sha256")):
        audit.verify_hashes({n: Path(p) for n, p in proof[path_key].items()}, proof[hash_key])
    audit.verify_hashes({p: Path(p) for p in proof["runtime_code_sha256"]},
                        proof["runtime_code_sha256"])
    require(sha(Path(audit.__file__)) == proof["audit_code_sha256"]
            and sha(Path(audit.metric_audit.__file__)) == proof["independent_metric_code_sha256"],
            "Audit/formula code changed")
    require(sha(audit.SEED_PROOF) == audit.SEED_PROOF_SHA
            == proof["baseline_comparison"]["three_seed_summary_sha256"], "Baseline summary changed")
    baseline = proof["baseline_comparison"]
    audit.verify_hashes({n: Path(p) for n, p in baseline["summary_input_paths"].items()},
                        baseline["summary_input_sha256"])
    return proof


def compute_report(proof, plan):
    require(plan == analysis_plan(), "Fixed comparison plan changed")
    queries = proof["test_query_ids"]
    require(len(queries) == len(set(queries)) == 160, "Expected 160 unique test queries")
    baseline = proof["independent_per_query_metrics"]["test"]
    require(set(baseline) == set(queries), "CE query coverage differs")
    tests = []
    for target in TARGETS:
        rows = proof["baseline_comparison"]["paired_baselines"][target]
        require(set(rows) == set(queries), "Target query coverage differs")
        for metric in METRICS:
            a = [baseline[q][metric] for q in queries]
            b = [rows[q][metric] for q in queries]
            result = shared.paired_analysis(a, b, [1] * 160, REPETITIONS, REPETITIONS, SEED)
            audit.metric_audit.close(result["baseline_fold_mean"], proof["test_metrics"][metric],
                                    "CE query mean")
            audit.metric_audit.close(result["target_fold_mean"],
                proof["baseline_comparison"]["summary"][target][metric]["mean"], "Target query mean")
            row = {k: v for k, v in result.items() if k not in (
                "fold_differences", "baseline_fold_mean", "target_fold_mean", "delta_fold_mean")}
            row.update(target=target, baseline="cross_encoder", metric=metric,
                       baseline_query_mean=statistics.mean(a), target_query_mean=statistics.mean(b),
                       delta_query_mean=result["delta_fold_mean"])
            tests.append(row)
            print(f"Computed {len(tests)}/8: {target}/{metric}", flush=True)
    require(len(tests) == plan["test_count"], "Comparison family differs")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
    return {"query_ids": queries, "unique_query_count": 160, "tests": tests,
            "cross_encoder_metrics": proof["test_metrics"],
            "three_seed_descriptive_summary": proof["baseline_comparison"]["summary"],
            "training_trajectory": proof["training_trajectory"],
            "recorded_environment": proof["recorded_environment"],
            "recorded_timings": proof["recorded_timings"], "timing_scope": proof["timing_scope"]}


def write_summary(output, report):
    lines = [
        "# LeCaRDv2 Cross-Encoder audit and paired comparisons", "",
        "Copied best weights, 27 input files, fixed roles, candidates/qrels, history, frozen "
        "coverage and independent main metrics passed. Initial server model bytes were not "
        "independently available; no local model loading, training or forward was performed.", "",
        "## Descriptive Results", "",
        "| Method | MAP | NDCG@10 | NDCG@20 | NDCG@30 |",
        "| --- | ---: | ---: | ---: | ---: |",
        "| Cross-Encoder (one seed42) | " + " | ".join(
            f"{report['cross_encoder_metrics'][m]:.6f}" for m in METRICS) + " |"]
    for name in ("bm25", "model", "fusion_bm25_model", TARGETS[1]):
        table = report["three_seed_descriptive_summary"][name]
        lines.append("| " + name + " | " + " | ".join(
            f"{table[m]['mean']:.6f} +/- {table[m]['sample_sd']:.6f}"
            if name in ("model", "fusion_bm25_model") else f"{table[m]['mean']:.6f}"
            for m in METRICS) + " |")
    lines += [
        "", "## Fixed Paired Comparisons", "",
        "Target minus CE; 20,000 two-sided sign flips, 20,000 paired query bootstraps; "
        "Holm across eight tests. Unadjusted conditional percentile 95% intervals.", "",
        "| Target | Metric | Delta | Conditional 95% CI | Raw p | Holm p | Wins/ties/losses |",
        "| --- | --- | ---: | --- | ---: | ---: | --- |"]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        lines.append(f"| {row['target']} | {row['metric']} | {row['delta_query_mean']:+.6f} | "
                     f"[{lo:+.6f}, {hi:+.6f}] | {row['p_raw']:.6f} | {row['p_holm']:.6f} | "
                     f"{row['target_wins']}/{row['ties']}/{row['baseline_wins']} |")
    train = report["recorded_timings"]["train_seconds"]
    score = report["recorded_timings"]["scoring_seconds"]
    lines += [
        "", "## Timing And Boundaries", "",
        f"Recorded training call: {train:.3f}s ({train / 60:.2f}min). "
        f"Early-stop score call: {score['early_stop']:.3f}s; test score call: {score['test']:.3f}s. "
        "These are scoped call timers, not total wall time or a controlled speed comparison.", "",
        "Best epoch2; stopped after epoch5 with three consecutive nonimprovements. "
        "This is completed training, not an unfinished eight-epoch run.", "",
        "Exploratory fixed-score evidence only. One CE seed and 160 queries; neither CE "
        "multi-seed stability nor n=480. BM25+Charge has LSE weight zero, so outperforming CE "
        "does not establish LSE or node-interaction contribution. No rejection is not equivalence.", "",
        "## Next Action", "",
        "No additional CE training or test-driven hyperparameter search is required for this "
        "fixed supervised baseline. Consolidate evidence-to-contribution mapping, retain historical "
        "negative controls and narrow unsupported robustness/mechanism claims before rewriting. "
        "No new CE fusion search, LSE seeds, manuscript text, tables or figures in this analysis."]
    with (output / "comparison.md").open("x", encoding="utf-8") as stream:
        stream.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior_audit", type=Path, default=audit.DEFAULT_OUTPUT / "audit.json")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    proof = verify_audit(args.prior_audit)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    path = args.output_dir / "analysis_plan.json"
    save(path, analysis_plan())
    plan_hash = sha(path)
    report = compute_report(proof, read(path))
    require(sha(path) == plan_hash, "Plan changed during computation")
    verify_audit(args.prior_audit)
    report.update(
        analysis_complete=True, prior_audit_sha256=sha(args.prior_audit),
        analysis_plan=analysis_plan(), analysis_plan_sha256=plan_hash,
        training_performed=False, recalibration_performed=False, test_selection_performed=False,
        software={"python": platform.python_version(), "numpy": np.__version__},
        code_sha256={str(p): sha(p) for p in (
            Path(__file__), Path(audit.__file__), Path(shared.__file__), Path(randomization.__file__))})
    save(args.output_dir / "analysis.json", report)
    write_summary(args.output_dir, report)
    save(args.output_dir / "complete.json", {
        "analysis_complete": True, "artifact_sha256": {n: sha(args.output_dir / n)
            for n in ("analysis_plan.json", "analysis.json", "comparison.md")}})
    for row in report["tests"]:
        print(f"{row['target']}/{row['metric']}: delta={row['delta_query_mean']:+.6f}; "
              f"Holm={row['p_holm']:.6f}")
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
