"""Conditional query-level tests for the four matched LeCaRD ablations."""

from __future__ import annotations

import argparse
import platform
from pathlib import Path

import numpy as np

from audit_node_interaction_summary import METRICS, audit_summary, close, cv
from summarize_main_results import paired_randomization_pvalue


RUNS = {
    "facts": ("lecard_flat_facts_20261114/summary.json", "Facts only (flat)"),
    "charged": ("lecard_flat_concat_20261113/summary.json", "Facts + charges (flat)"),
    "none": ("lecard_no_interaction_20261113/summary.json", "Nodes, no interaction"),
    "full": ("summary.json", "Full LSE"),
}
SETUPS = {
    "model": "Neural scoring",
    "selected_lexical_plus_lse": "TF--IDF + neural",
    "lexical_calibrated": "Calibrated fusion",
}
CONTRASTS = (
    ("label_input", "facts", "charged", "Added charge input"),
    ("node_interaction", "none", "full", "Added node interaction"),
)


def holm_adjust(pvalues):
    values = np.asarray(pvalues, dtype=float)
    if values.ndim != 1 or not np.isfinite(values).all() or ((values < 0) | (values > 1)).any():
        raise ValueError("Invalid p-values")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty_like(values)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, min(1.0, (len(values) - rank) * values[index]))
        adjusted[index] = previous
    return adjusted.tolist()


def paired_analysis(baseline, target, fold_ids, permutations, bootstraps, seed):
    a, b = np.asarray(baseline, dtype=float), np.asarray(target, dtype=float)
    fold_ids = np.asarray(fold_ids)
    if (a.ndim != 1 or b.shape != a.shape or fold_ids.shape != a.shape or a.size < 2
            or not np.isfinite(a).all() or not np.isfinite(b).all()
            or ((a < 0) | (a > 1) | (b < 0) | (b > 1)).any()
            or permutations < 1 or bootstraps < 1):
        raise ValueError("Expected finite, matched query metrics and positive resampling counts")
    groups = [np.flatnonzero(fold_ids == fold) for fold in np.unique(fold_ids)]
    weights = np.empty(a.size)
    for group in groups:
        weights[group] = 1.0 / (len(groups) * group.size)
    differences = b - a
    # The existing routine averages its input. Scale to the table's equal-fold mean.
    scaled = (a.size * weights * differences).tolist()
    pvalue = paired_randomization_pvalue(
        [0.0] * a.size, scaled, iterations=permutations, seed=seed)
    rng = np.random.default_rng(seed)
    samples = np.zeros(bootstraps)
    for group in groups:
        indices = rng.integers(0, group.size, size=(bootstraps, group.size))
        samples += differences[group][indices].mean(axis=1) / len(groups)
    ci = np.quantile(samples, [0.025, 0.975], method="linear").tolist()
    return {
        "query_count": int(a.size),
        "baseline_fold_mean": float(weights @ a),
        "target_fold_mean": float(weights @ b),
        "delta_fold_mean": float(weights @ differences),
        "delta_pooled_query_mean": float(differences.mean()),
        "conditional_ci95": ci,
        "p_raw": pvalue,
        "target_wins": int((differences > 1e-12).sum()),
        "ties": int((np.abs(differences) <= 1e-12).sum()),
        "baseline_wins": int((differences < -1e-12).sum()),
        "fold_differences": [float(differences[group].mean()) for group in groups],
    }


def read_inputs(root):
    result_dir = root / "\u5f85\u6838\u67e5\u7ed3\u679c"
    summaries, folds, hashes = {}, {}, {}
    for name, (relative, _) in RUNS.items():
        path = result_dir / relative
        summaries[name] = cv.calibration.read_json(path)
        folds[name] = audit_summary(summaries[name])
        hashes[name] = cv.calibration.sha256(path)
    reference = folds["full"]
    for name, records in folds.items():
        for index in range(1, 6):
            if (records[index]["test_query_ids"] != reference[index]["test_query_ids"]
                    or records[index]["provenance"]["split_manifest_sha256"]
                    != reference[index]["provenance"]["split_manifest_sha256"]):
                raise ValueError(f"Mismatched paired fold data: {name}/{index}")
            if records[index]["provenance"]["training_seed"] != 42:
                raise ValueError("Expected the previously audited training seed 42")
    proofs = (
        ("lecard_no_interaction_20261113/comparison_audit.json",
         {"full_summary": "full", "none_summary": "none"}),
        ("lecard_flat_concat_20261113/comparison_audit.json",
         {"full_summary": "full", "none_summary": "none", "flat_summary": "charged"}),
        ("lecard_flat_facts_20261114/comparison_audit.json",
         {"charged/summary.json": "charged", "facts/summary.json": "facts"}),
    )
    for relative, keys in proofs:
        path = result_dir / relative
        proof = cv.calibration.read_json(path)
        if proof["checks_passed"] is not True:
            raise ValueError(f"Prior audit did not pass: {relative}")
        for key, name in keys.items():
            if proof["inputs_sha256"][key] != hashes[name]:
                raise ValueError(f"Summary changed since provenance audit: {name}")
        hashes[relative] = cv.calibration.sha256(path)
    return summaries, reference, hashes


def write_tables(output, report):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Input and interaction ablations on LeCaRD (five-fold mean $\pm$ s.d.).}",
        r"\label{tab:lecard_input_interaction_ablation}",
        r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcc}", r"\toprule",
        r"Neural variant & MAP & NDCG@10 \\",
    ]
    for setup, title in SETUPS.items():
        lines += [r"\midrule", rf"\multicolumn{{3}}{{l}}{{\textit{{{title}}}}} \\"]
        for name, (_, label) in RUNS.items():
            row = report["descriptive_table"][setup][name]
            values = [f"${row[metric]['fold_mean']:.4f}\\pm{row[metric]['fold_std']:.4f}$"
                      for metric in ("map", "ndcg@10")]
            lines.append(label + " & " + " & ".join(values) + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"Facts-only refers to the neural branch; lexical and explicit-charge branches "
        r"remain unchanged. All variants use training seed 42.",
        r"\end{minipage}",
        r"\Description{Mean and sample standard deviation across five outer folds, "
        r"with a single training seed. Facts-only refers to the neural branch; "
        r"lexical and explicit-charge branches remain unchanged.}",
        r"\end{table}",
    ]
    (output / "ablation_table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    lines = [
        r"\begin{table*}[t]", r"\centering",
        r"\caption{Conditional query-level ablation tests on LeCaRD.}",
        r"\label{tab:lecard_ablation_tests}",
        r"\footnotesize", r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{lllrrr}", r"\toprule",
        r"Contrast & Scoring setup & Metric & $\Delta$ & 95\% interval & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for row in report["tests"]:
        if row["metric"] not in ("map", "ndcg@10"):
            continue
        lo, hi = row["conditional_ci95"]
        lines.append(
            f"{row['contrast_label']} & {SETUPS[row['setup']]} & "
            f"{'MAP' if row['metric'] == 'map' else 'NDCG@10'} & "
            f"${row['delta_fold_mean']:+.4f}$ & $[{lo:+.4f}, {hi:+.4f}]$ & "
            f"${row['p_holm']:.6f}$" + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\textwidth}\scriptsize",
        r"Two-sided query-level randomization tests use 20,000 permutations, with Holm "
        r"correction over 24 comparisons. Intervals are unadjusted 95\% paired within-fold "
        r"bootstrap intervals conditional on fitted models. They do not capture training-seed "
        r"uncertainty or dependence from overlapping training folds.",
        r"\end{minipage}",
        r"\Description{Differences use the same equal-fold mean as the ablation table. "
        r"Two-sided paired query randomization uses 20,000 permutations; Holm correction "
        r"covers all 24 comparisons, including NDCG@20 and NDCG@30. "
        r"Intervals are unadjusted percentile intervals from paired resampling within folds, "
        r"conditional on the fitted models. These are not training-seed uncertainty estimates.}",
        r"\end{table*}",
    ]
    (output / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise ValueError("Refusing to overwrite an existing analysis directory")
    summaries, reference, hashes = read_inputs(args.root)
    queries = [qid for index in range(1, 6) for qid in reference[index]["test_query_ids"]]
    fold_ids = [index for index in range(1, 6) for _ in reference[index]["test_query_ids"]]
    report = {
        "analysis_plan": {
            "comparisons": [dict(zip(("id", "baseline", "target", "label"), row)) for row in CONTRASTS],
            "setups": SETUPS, "metrics": list(METRICS), "test_count": 24,
            "selection": "Defined before this p-value computation, after descriptive results were available; not preregistered",
            "test": "Two-sided paired query sign-flip randomization, using the existing repository helper",
            "statistic": "Equal-fold mean: each query has weight 1/(5 * queries_in_its_test_fold)",
            "permutations": 20000, "monte_carlo_correction": "(extreme+1)/(permutations+1)",
            "multiplicity": "Holm across both contrasts, all three setups and all four metrics",
            "alpha": 0.05, "resampling_seed": 42,
            "bootstrap": "20000 paired query resamples within each fold; unadjusted 2.5/97.5 percentiles",
            "ci_scope": "Conditional query-sampling uncertainty, not model-training uncertainty",
            "limitations": [
                "Query-level exchangeability is assumed for fixed observed predictions.",
                "Outer-fold training sets overlap; these tests do not account for fitting dependence.",
                "No repeated training seeds, retraining bootstrap, or independent confirmation set.",
                "Failure to reject is not equivalence; no interaction mechanism is established by p-values.",
                "For fusion, contrasts include each variant's separately calibrated configuration.",
                "Facts-only removes added neural charge metadata, not labels from the whole fusion system.",
            ],
        },
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "input_sha256": hashes,
        "code_sha256": {
            "analysis": cv.calibration.sha256(Path(__file__)),
            "randomization_helper_module": cv.calibration.sha256(
                Path(cv.__file__).parent / "summarize_main_results.py"),
        },
        "query_ids": queries, "query_fold_ids": fold_ids,
        "descriptive_table": {
            setup: {name: summary["summary"][setup] for name, summary in summaries.items()}
            for setup in SETUPS
        },
        "tests": [],
    }
    for contrast, baseline, target, label in CONTRASTS:
        for setup in SETUPS:
            for metric in METRICS:
                values = {
                    name: [summaries[name]["out_of_fold_per_query_metrics"][setup][qid][metric]
                           for qid in queries]
                    for name in (baseline, target)
                }
                row = paired_analysis(values[baseline], values[target], fold_ids, 20000, 20000, 42)
                expected = (summaries[target]["summary"][setup][metric]["fold_mean"]
                            - summaries[baseline]["summary"][setup][metric]["fold_mean"])
                close(row["delta_fold_mean"], expected, f"{contrast}/{setup}/{metric}")
                row.update(contrast=contrast, contrast_label=label, baseline=baseline,
                           target=target, setup=setup, metric=metric)
                report["tests"].append(row)
    if len(report["tests"]) != report["analysis_plan"]["test_count"]:
        raise ValueError("Unexpected test family size")
    adjusted = holm_adjust([row["p_raw"] for row in report["tests"]])
    for row, pvalue in zip(report["tests"], adjusted):
        row["p_holm"] = pvalue
        row["reject_after_holm"] = pvalue < 0.05
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv.save_json(args.output_dir / "analysis.json", report)
    write_tables(args.output_dir, report)
    for row in report["tests"]:
        if row["metric"] in ("map", "ndcg@10"):
            print(f"{row['contrast']} | {row['setup']} | {row['metric']} | "
                  f"delta={row['delta_fold_mean']:+.6f} | "
                  f"CI={row['conditional_ci95']} | p={row['p_raw']:.6f} | "
                  f"Holm={row['p_holm']:.6f}")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
