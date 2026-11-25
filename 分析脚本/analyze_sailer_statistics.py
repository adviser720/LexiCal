"""Fixed-prediction, paired query comparison of LexiCal and zero-shot SAILER."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

import audit_sailer_results as audit
import analyze_ablation_statistics as shared
import summarize_main_results as randomization


cv, require, read = audit.cv, audit.require, audit.read
METRICS, TARGET, BASELINE = audit.METRICS, audit.TARGET, audit.runner.METHOD
REPETITIONS, SEED = 20000, 42


def analysis_plan():
    return {
        "target": f"LexiCal: {TARGET}", "baseline": f"SAILER (zero-shot): {BASELINE}",
        "metrics": list(METRICS), "test_count": 4,
        "selection": "One fixed method contrast and all four metrics, chosen after descriptive "
                     "results and before this p-value computation; not preregistered.",
        "test": "Two-sided paired query sign-flip randomization",
        "statistic": "LexiCal minus SAILER; equal-fold mean; query weight 1/(5 * fold query count)",
        "permutations": REPETITIONS, "resampling_seed": SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "multiplicity": "Holm across these four metrics, not across the entire paper",
        "alpha": 0.05, "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired query resampling within each of five fixed test folds; "
                     "unadjusted linear-interpolated 2.5/97.5 percentile intervals",
        "limitations": [
            "Conditional on fixed predictions and query-level exchangeability.",
            "Overlapping LexiCal training folds induce fitting dependence not captured here.",
            "LexiCal has one training seed; SAILER is one fixed zero-shot model. Neither "
            "test nor interval covers retraining uncertainty.",
            "Failure to reject does not establish equivalence or noninferiority.",
            "Public SAILER pretraining overlap is not independently excluded.",
            "This is a system comparison with different inputs and pretraining, not a "
            "controlled causal test of label-structure interactions.",
            "No queries, checkpoints, fusion configurations or training settings are changed.",
            "The prior audit did not byte-verify the regenerated local preparation report; "
            "actual case/pair files and effective folds were independently verified.",
        ],
    }


def validate_paired_summaries(target, baseline, documents):
    target_folds = audit.audit_summary(target)
    manifest, cache = documents["manifest.json"], documents["score_cache.json"]
    groups = {qid: [(r["candidate_id"], r["label"], r["relevance"]) for r in rows]
              for qid, rows in cache["qrels"].items()}
    identity = {"run_id": manifest["run_id"],
                "model_files_sha256": documents["model_record.json"]["files_sha256"],
                "raw_text_sha256": documents["data_preflight.json"]["raw_text_sha256"]}
    independent = audit.verify_cache(cache, identity, groups)
    audit.audit_metrics(baseline, manifest, cache, documents["model_record.json"], groups, independent)
    queries, fold_ids = [], []
    for fold in manifest["folds"]:
        index, query_ids = fold["fold_index"], fold["roles"]["test"]
        other = target_folds[index]
        require(other["provenance"]["split_manifest_sha256"]
                == manifest["reference_split_sha256"][str(index)]
                and other["test_query_ids"] == query_ids, "Paired effective fold data differ")
        require(other["provenance"]["training_seed"] == SEED, "Unexpected LexiCal training seed")
        for qid in query_ids:
            for row in (other["methods"][TARGET]["test_per_query_metrics"][qid],
                        baseline["out_of_fold_per_query_metrics"][BASELINE][qid]):
                require(row["candidate_count"] == len(groups[qid]), "Paired candidate count differs")
                require(all(type(row[m]) in (int, float) and np.isfinite(row[m])
                            and 0 <= row[m] <= 1 for m in METRICS), "Invalid paired query metric")
        queries.extend(query_ids)
        fold_ids.extend([index] * len(query_ids))
    require(len(queries) == len(set(queries)) == 107
            and set(queries) == set(target["out_of_fold_per_query_metrics"][TARGET]),
            "Incomplete paired query coverage")
    require([fold_ids.count(i) for i in range(1, 6)] == [22, 22, 21, 21, 21],
            "Unexpected fold sizes")
    return queries, fold_ids


def read_inputs(target_path, results_dir, audit_path):
    proof = read(audit_path)
    require(proof["audit_passed"] is True, "Prior result audit did not pass")
    require(proof["audit_code_sha256"] == cv.calibration.sha256(Path(audit.__file__)),
            "Audit code changed since source verification")
    hashes = {"lexical_summary": cv.calibration.sha256(target_path),
              "source_audit": cv.calibration.sha256(audit_path)}
    require(hashes["lexical_summary"] == proof["lexical_summary_sha256"],
            "LexiCal summary changed since audit")
    require(set(proof["input_sha256"]) == set(audit.FILES), "Incomplete prior source audit")
    for name in audit.FILES:
        hashes[f"sailer/{name}"] = cv.calibration.sha256(results_dir / name)
        require(hashes[f"sailer/{name}"] == proof["input_sha256"][name],
                f"SAILER file changed since audit: {name}")
    target = read(target_path)
    documents = {name: read(results_dir / name) for name in audit.FILES}
    baseline = documents["summary.json"]
    require(target["run_id"] == proof["lexical_run_id"]
            and baseline["run_id"] == proof["run_id"], "Prior audit run identities differ")
    audit.compare_tree(baseline["summary"][BASELINE], proof["recomputed_metrics"], "audited SAILER")
    audit.compare_tree(target["summary"][TARGET], proof["lexical_metrics"], "audited LexiCal")
    queries, fold_ids = validate_paired_summaries(target, baseline, documents)
    return target, baseline, queries, fold_ids, hashes, proof


def compute_report(target, baseline, queries, fold_ids, plan):
    require(plan == analysis_plan(), "Analysis plan differs from the fixed four-metric plan")
    paired = {
        qid: {"fold": fold_ids[index],
              "LexiCal": {m: target["out_of_fold_per_query_metrics"][TARGET][qid][m] for m in METRICS},
              "SAILER": {m: baseline["out_of_fold_per_query_metrics"][BASELINE][qid][m] for m in METRICS}}
        for index, qid in enumerate(queries)
    }
    tests = []
    for metric in METRICS:
        a = [paired[qid]["SAILER"][metric] for qid in queries]
        b = [paired[qid]["LexiCal"][metric] for qid in queries]
        row = shared.paired_analysis(a, b, fold_ids, REPETITIONS, REPETITIONS, SEED)
        row["metric"] = metric
        audit.close(row["baseline_fold_mean"], baseline["summary"][BASELINE][metric]["fold_mean"],
                    f"{metric}/SAILER mean")
        audit.close(row["target_fold_mean"], target["summary"][TARGET][metric]["fold_mean"],
                    f"{metric}/LexiCal mean")
        row["relative_change_percent"] = 100 * row["delta_fold_mean"] / row["baseline_fold_mean"]
        tests.append(row)
    adjusted = shared.holm_adjust([row["p_raw"] for row in tests])
    for row, pvalue in zip(tests, adjusted):
        row["p_holm"], row["reject_after_holm"] = pvalue, pvalue < plan["alpha"]
    return {
        "analysis_plan": plan,
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "query_ids": queries, "query_fold_ids": fold_ids,
        "descriptive_table": {"LexiCal": target["summary"][TARGET],
                              "SAILER (zero-shot)": baseline["summary"][BASELINE]},
        "paired_query_metrics": paired, "tests": tests,
    }


def write_table(output, report):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{LexiCal versus SAILER on LeCaRD.}",
        r"\label{tab:lecard_sailer_paired}", r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}", r"\begin{tabular}{@{}lrrr@{}}",
        r"\toprule", r"Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        lines.append(
            f"{row['metric'].upper()} & ${row['delta_fold_mean']:+.4f}$ & "
            f"$[{lo:+.4f}, {hi:+.4f}]$ & ${row['p_holm']:.4f}$" + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"$\Delta$: LexiCal minus zero-shot SAILER, using equal-fold means. "
        r"Two-sided paired query tests use 20,000 permutations and Holm correction "
        r"across four metrics. CIs are unadjusted paired within-fold bootstrap "
        r"intervals conditional on the fitted models.",
        r"\end{minipage}",
        r"\Description{Four paired comparisons on 107 fixed out-of-fold queries. "
        r"Negative differences favor SAILER. Intervals exclude retraining uncertainty "
        r"and fitting dependence from overlapping training folds.}",
        r"\end{table}",
    ]
    (output / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    values = report["descriptive_table"]["SAILER (zero-shot)"]
    row = "SAILER (zero-shot) & " + " & ".join(
        f"${values[m]['fold_mean']:.4f}\\pm{values[m]['fold_std']:.4f}$" for m in METRICS) + r" \\"
    (output / "sailer_table_row.tex").write_text(row + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical_summary", type=Path, required=True)
    parser.add_argument("--sailer_dir", type=Path, required=True)
    parser.add_argument("--source_audit", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    target, baseline, queries, fold_ids, hashes, proof = read_inputs(
        args.lexical_summary, args.sailer_dir, args.source_audit)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan_path = args.output_dir / "analysis_plan.json"
    cv.save_json(plan_path, analysis_plan())
    report = compute_report(target, baseline, queries, fold_ids, read(plan_path))
    report.update(
        audit_passed=True, all_source_files_byte_verified=proof["all_source_files_byte_verified"],
        input_sha256=hashes, analysis_plan_sha256=cv.calibration.sha256(plan_path),
        input_paths={"lexical_summary": str(args.lexical_summary.resolve()),
                     "sailer_dir": str(args.sailer_dir.resolve()),
                     "source_audit": str(args.source_audit.resolve())},
        code_sha256={path.name: cv.calibration.sha256(path) for path in (
            Path(__file__), Path(audit.__file__), Path(shared.__file__),
            Path(randomization.__file__), Path(audit.audit_summary.__code__.co_filename))},
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_table(args.output_dir, report)
    for row in report["tests"]:
        print(f"{row['metric']}: delta={row['delta_fold_mean']:+.9f}; "
              f"CI95={row['conditional_ci95']}; p={row['p_raw']:.9f}; "
              f"Holm={row['p_holm']:.9f}; "
              f"LexiCal wins/ties/losses={row['target_wins']}/{row['ties']}/{row['baseline_wins']}")
    print("Outputs:", args.output_dir)


if __name__ == "__main__":
    main()
