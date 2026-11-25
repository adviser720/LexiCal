"""Conditional four-metric tests of the fixed three-seed LeCaRD pipeline."""

from __future__ import annotations

import argparse
from pathlib import Path
import platform
import sys
import time

import numpy as np

import summarize_lecard_seed_repeats as seeds
import analyze_ablation_statistics as shared


read, sha, require, compare, save = (
    seeds.read, seeds.sha256, seeds.require, seeds.compare, seeds.cv.save_json,
)
SEEDS, METRICS = seeds.SEEDS, seeds.METRICS
BASELINE, TARGET = "selected_lexical", "lexical_calibrated"
REPETITIONS, RESAMPLING_SEED = 20000, 42
DEFAULT_PRIOR = seeds.DEFAULT_OUTPUT / "analysis.json"
DEFAULT_OUTPUT = seeds.RESULTS / "lecard_main_comparison_statistics_20261120"


def analysis_plan():
    return {
        "dataset": "LeCaRD", "baseline": BASELINE, "target": TARGET,
        "training_seeds": list(SEEDS), "split_seed": 42, "batch_size": 96,
        "metrics": list(METRICS), "test_count": 4,
        "unique_query_count": 107, "fold_sizes": [22, 22, 21, 21, 21],
        "statistic": "Target minus baseline, averaged across all three seeds and five equal-weight folds",
        "query_weight": "1/(5 * query_count_in_its_test_fold)",
        "seed_pairing": "One query retains all three seed results; average seeds before linear resampling",
        "test": "Two-sided paired query sign-flip randomization",
        "null_assumption": "Query difference vectors are sign-exchangeable conditional on fixed fitted runs",
        "permutations": REPETITIONS, "resampling_seed": RESAMPLING_SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired query resampling within each fixed test fold, shared across all three seeds",
        "interval": "Unadjusted conditional 95% percentile interval; linear 2.5/97.5 percentiles",
        "multiplicity": "Holm across these four metrics only; not across all prior study analyses",
        "alpha": 0.05,
        "timing": "Saved before new p-values after descriptive test results were known; exploratory follow-up",
        "selection": "Use all planned seeds and the existing final-pipeline alias; no best-seed/family selection",
        "training_performed": False, "recalibration_performed": False,
        "limitations": [
            "107 queries reused across three seeds, not 321 independent queries.",
            "Intervals condition on all fitted models, selected epochs, calibration choices and fixed folds.",
            "Query intervals omit refitting, recalibration, new training-seed and new split uncertainty.",
            "Overlapping fitting folds, related queries and shared candidates may induce unmodeled dependence.",
            "Three-seed SD is reported separately; it is not this query interval or an equivalence margin.",
            "Four-test Holm correction does not correct all historical/adaptive study decisions.",
            "A nonsignificant difference is not evidence of equivalence or noninferiority.",
            "Pipeline-versus-lexical comparison is not an isolated LSE or node-interaction ablation.",
            "This is supplied candidate-pool ranking, not a full-corpus retrieval or speed claim.",
        ],
    }


def paired_seed_analysis(baseline, target, fold_ids, permutations, bootstraps, seed):
    a, b = np.asarray(baseline, dtype=float), np.asarray(target, dtype=float)
    folds = np.asarray(fold_ids)
    require(a.ndim == 2 and a.shape[0] == 3 and b.shape == a.shape and a.shape[1] >= 2,
            "Expected exactly three seeds with matched query arrays")
    require(folds.shape == (a.shape[1],) and np.issubdtype(folds.dtype, np.integer)
            and bool((folds > 0).all()), "Invalid matched query fold IDs")
    require(bool(np.isfinite(a).all() and np.isfinite(b).all())
            and bool(((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)).all()),
            "Nonfinite or out-of-range paired query metrics")
    # Averaging first is exactly the common-query resampling of this linear statistic.
    row = shared.paired_analysis(a.mean(axis=0), b.mean(axis=0), folds,
                                 permutations, bootstraps, seed)
    groups = [np.flatnonzero(folds == fold) for fold in np.unique(folds)]
    weights = np.zeros(a.shape[1])
    for group in groups:
        weights[group] = 1 / (len(groups) * len(group))
    differences = b - a
    seed_deltas = differences @ weights
    row.update(
        seed_count=3, unique_query_count=int(a.shape[1]),
        seed_differences={str(s): float(value) for s, value in zip(SEEDS, seed_deltas)},
        seed_target_fold_means={str(s): float(value) for s, value in zip(SEEDS, b @ weights)},
        seed_baseline_fold_means={str(s): float(value) for s, value in zip(SEEDS, a @ weights)},
        positive_seed_count=int((seed_deltas > 1e-12).sum()),
        negative_seed_count=int((seed_deltas < -1e-12).sum()),
        tie_seed_count=int((np.abs(seed_deltas) <= 1e-12).sum()),
    )
    return row


def verify_sources(prior_path):
    prior, marker = read(prior_path), read(prior_path.parent / "complete.json")
    require(marker["complete"] is True and prior["planned_seeds_complete"] is True
            and marker["planned_training_seeds"] == prior["training_seeds"] == list(SEEDS),
            "Incomplete or incompatible three-seed summary")
    require(marker["artifact_sha256"]["analysis.json"] == sha(prior_path),
            "Three-seed summary hash differs")
    for name, digest in marker["artifact_sha256"].items():
        require(sha(prior_path.parent / name) == digest, f"Summary artifact changed: {name}")
    require(sha(Path(seeds.__file__)) == prior["summary_code_sha256"]
            == marker["summary_code_sha256"], "Three-seed summary code changed")
    for path, digest in prior["audit_core_code_sha256"].items():
        require(sha(Path(path)) == digest, f"Audit code changed: {path}")
    for label, digest in prior["input_sha256"].items():
        require(sha(Path(prior["input_paths"][label])) == digest,
                f"Three-seed input changed: {label}")
    summaries = {42: read(Path(prior["input_paths"]["seed42/summary"]))}
    proofs = {}
    for seed in (43, 44):
        source = Path(prior["input_paths"][f"seed{seed}/summary"]).parent
        proof_path = Path(prior["input_paths"][f"seed{seed}/audit"])
        require(proof_path.exists(), "Missing completed repeat audit")
        summaries[seed], proofs[seed] = seeds.load_audit(source, proof_path, seed)
    rebuilt = seeds.compute_summary(summaries)
    compare(rebuilt["summary"], prior["summary"], "Reconstructed seed means and SD")
    compare(rebuilt["differences_from_control"], prior["differences_from_control"],
            "Reconstructed control differences")
    compare(proofs[43]["recorded_pretrained_encoder"],
            proofs[44]["recorded_pretrained_encoder"], "Encoder identity records")
    paths = {"prior/analysis.json": prior_path,
             "prior/complete.json": prior_path.parent / "complete.json"}
    paths.update({f"prior/{label}": Path(path) for label, path in prior["input_paths"].items()})
    for seed, proof in proofs.items():
        paths.update({f"seed{seed}_audit/{label}": Path(path)
                      for label, path in proof["input_paths"].items()})
    hashes = {name: sha(path) for name, path in paths.items()}
    return prior, summaries, paths, hashes


def prepare_pairings(summaries):
    folds = seeds.repeat.arithmetic.audit_summary(summaries[42])
    queries = [qid for index in range(1, 6) for qid in folds[index]["test_query_ids"]]
    fold_ids = [index for index in range(1, 6) for _ in folds[index]["test_query_ids"]]
    require(len(queries) == len(set(queries)) == 107, "Expected 107 unique test queries")
    pairs = {metric: {
        arm: [[summaries[seed]["out_of_fold_per_query_metrics"][method][qid][metric]
               for qid in queries] for seed in SEEDS]
        for arm, method in (("baseline", BASELINE), ("target", TARGET))
    } for metric in METRICS}
    return {"query_ids": queries, "query_fold_ids": fold_ids, "pairs": pairs}


def compute_report(pairings, prior, plan):
    require(plan == analysis_plan(), "Fixed four-comparison plan changed")
    queries, folds = pairings["query_ids"], pairings["query_fold_ids"]
    require(len(queries) == len(set(queries)) == plan["unique_query_count"]
            and len(folds) == len(queries)
            and [folds.count(i) for i in range(1, 6)] == plan["fold_sizes"],
            "Incomplete or changed query/fold pairing")
    require(set(pairings["pairs"]) == set(METRICS), "Metric family differs")
    tests = []
    for metric in METRICS:
        paired = pairings["pairs"][metric]
        row = paired_seed_analysis(paired["baseline"], paired["target"], folds,
                                   plan["permutations"], plan["bootstrap_repetitions"],
                                   plan["resampling_seed"])
        compare(row["target_fold_mean"], prior["summary"][TARGET][metric]["mean"], "Target mean")
        compare(row["baseline_fold_mean"], prior["summary"][BASELINE][metric]["mean"], "Lexical mean")
        compare(row["delta_fold_mean"],
                prior["differences_from_control"][BASELINE][TARGET][metric]["mean"],
                "Three-seed main effect")
        for seed in SEEDS:
            compare(row["seed_differences"][str(seed)],
                    prior["differences_from_control"][BASELINE][TARGET][metric]["seed_values"][str(seed)],
                    "Per-seed effect")
        row.update(metric=metric, baseline=BASELINE, target=TARGET)
        tests.append(row)
        print(f"Computed {len(tests)}/4: {metric}", flush=True)
    require(len(tests) == plan["test_count"], "Multiplicity family differs")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
        row["decision"] = (
            "target_higher" if row["reject_after_holm"] and row["delta_fold_mean"] > 0
            else "target_lower" if row["reject_after_holm"] else "not_rejected"
        )
    return {
        "query_ids": queries, "query_fold_ids": folds,
        "paired_seed_query_metrics": pairings["pairs"], "tests": tests,
        "unique_query_count": 107, "training_seeds": list(SEEDS),
        "descriptive_seed_summary": {method: prior["summary"][method] for method in (BASELINE, TARGET)},
        "comparison_scope": "Final selected pipeline versus selected lexical; all planned seeds",
        "query_interval_scope": "Conditional on the three observed fitted runs and fixed folds",
    }


def write_tables(output, report):
    lines = [
        "# LeCaRD Main Paired Comparison", "",
        "Target: lexical_calibrated. Baseline: selected_lexical. All seeds 42/43/44 retained.",
        "Same 107 queries; one common sign or bootstrap index per query across all three seeds.",
        "Mean over seeds and five equal-weight folds; 20,000 two-sided sign flips and",
        "20,000 paired within-fold bootstrap resamples. Holm over four metrics.", "",
        "| Metric | Lexical | Pipeline | Delta | Conditional 95% CI | Raw p | Holm p | Decision |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | --- |",
    ]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        lines.append(
            f"| {row['metric']} | {row['baseline_fold_mean']:.6f} | {row['target_fold_mean']:.6f} | "
            f"{row['delta_fold_mean']:+.6f} | [{lo:+.6f}, {hi:+.6f}] | "
            f"{row['p_raw']:.6f} | {row['p_holm']:.6f} | {row['decision']} |"
        )
    lines.extend(["", "## Boundaries", "",
                  *("- " + text for text in report["analysis_plan"]["limitations"]), ""])
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")
    tex = [
        r"\begin{table}[t]", r"\centering", r"\scriptsize",
        r"\caption{Three-seed LeCaRD pipeline versus lexical ranking.}",
        r"\label{tab:lecard_main_paired}", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{@{}lrrr@{}}", r"\toprule",
        r"Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\", r"\midrule",
    ]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        tex.append(
            f"{row['metric'].upper()} & ${row['delta_fold_mean']:+.4f}$ & "
            f"$[{lo:+.4f},{hi:+.4f}]$ & ${row['p_holm']:.4f}$" + r" \\"
        )
    tex.extend([
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"$\Delta$: final pipeline minus selected lexical, averaged over training seeds "
        r"42/43/44 and five equal-weight folds. The same 107 queries are paired across "
        r"all seeds. Two-sided sign-flip randomization and within-fold paired query "
        r"bootstrap use 20,000 draws each. Holm covers four metrics. Unadjusted 95\% "
        r"percentile CIs condition on the fitted runs and exclude refitting and "
        r"overlapping-fold fitting dependence.",
        r"\end{minipage}",
        r"\Description{Exploratory conditional query-level comparison with all three "
        r"planned seeds, not 321 independent queries or a node-interaction ablation.}",
        r"\end{table}", "",
    ])
    (output / "paired_tests.tex").write_text("\n".join(tex), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior_summary", type=Path, default=DEFAULT_PRIOR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    started = time.perf_counter()
    prior, summaries, paths, hashes = verify_sources(args.prior_summary)
    pairings = prepare_pairings(summaries)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan_path = args.output_dir / "analysis_plan.json"
    save(plan_path, analysis_plan())
    plan_hash = sha(plan_path)
    report = compute_report(pairings, prior, read(plan_path))
    require(sha(plan_path) == plan_hash, "Plan changed during analysis")
    for label, path in paths.items():
        require(sha(path) == hashes[label], f"Input changed during analysis: {label}")
    report.update(
        analysis_complete=True, analysis_plan=analysis_plan(), analysis_plan_sha256=plan_hash,
        training_performed=False, recalibration_performed=False, test_selection_performed=False,
        input_sha256=hashes, input_paths={name: str(path.resolve()) for name, path in paths.items()},
        code_sha256={str(Path(module.__file__).resolve()): sha(Path(module.__file__))
                     for module in (sys.modules[__name__], seeds, shared,
                                    sys.modules[shared.paired_randomization_pvalue.__module__])},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - started,
    )
    save(args.output_dir / "analysis.json", report)
    write_tables(args.output_dir, report)
    save(args.output_dir / "complete.json", {
        "analysis_complete": True, "sources_unchanged": True,
        "training_performed": False, "test_selection_performed": False,
        "artifact_sha256": {name: sha(args.output_dir / name) for name in (
            "analysis_plan.json", "analysis.json", "comparison.md", "paired_tests.tex")},
    })
    for row in report["tests"]:
        print(f"{row['metric']}: delta={row['delta_fold_mean']:+.9f}; "
              f"CI={row['conditional_ci95']}; raw_p={row['p_raw']:.9f}; "
              f"Holm_p={row['p_holm']:.9f}; {row['decision']}", flush=True)
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
