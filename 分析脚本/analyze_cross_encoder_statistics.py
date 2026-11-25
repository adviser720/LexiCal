"""Matched, conditional query-level comparison of LexiCal and Cross-Encoder."""

from __future__ import annotations

import argparse
import platform
import statistics
from pathlib import Path

import numpy as np

import analyze_ablation_statistics as shared
import summarize_main_results as randomization
from audit_node_interaction_summary import METRICS, audit_summary, close, cv


TARGET = "lexical_calibrated"
BASELINE = "cross_encoder"
REPETITIONS = 20000
SEED = 42


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_cross_encoder(summary, reference_folds):
    require(summary["complete"] is True and summary["completed_folds"] == 5
            and summary["query_count"] == 107 and len(summary["folds"]) == 5,
            "Expected five complete Cross-Encoder folds and 107 queries")
    require(summary["protocol"] == "cross_encoder_locked_outer_folds_v1",
            "Unexpected Cross-Encoder protocol")
    folds = {row["provenance"]["fold_index"]: row for row in summary["folds"]}
    require(set(folds) == set(range(1, 6)), "Missing or duplicate folds")
    queries = [qid for index in range(1, 6) for qid in folds[index]["test_query_ids"]]
    require(len(queries) == 107 and len(set(queries)) == 107,
            "Missing or duplicate out-of-fold queries")
    pooled = summary["out_of_fold_per_query_metrics"][BASELINE]
    require(set(pooled) == set(queries), "Pooled query coverage differs")
    settings = folds[1]["provenance"]["settings"]
    initial_hashes, model_hashes = set(), set()
    for index, fold in folds.items():
        reference = reference_folds[index]
        provenance = fold["provenance"]
        require(provenance["run_id"] == summary["run_id"]
                and provenance == fold["training"]["provenance"],
                "Training/result run identity mismatch")
        require(provenance["settings"] == settings and provenance["training_seed"] == 42,
                "Cross-Encoder training settings differ")
        require(provenance["split_manifest_sha256"]
                == reference["provenance"]["split_manifest_sha256"]
                and fold["test_query_ids"] == reference["test_query_ids"],
                f"Paired test split differs: fold {index}")
        require(reference["provenance"]["training_seed"] == 42,
                "Unexpected LexiCal training seed")
        initial_hashes.add(provenance["initial_model_sha256"])
        model_hashes.add(fold["artifact_sha256"]["best_model/model.safetensors"])
        block = fold["methods"][BASELINE]
        rows = block["test_per_query_metrics"]
        require(set(rows) == set(fold["test_query_ids"])
                and block["test_metrics"]["valid_query_count"] == len(rows),
                "Fold query coverage differs")
        for qid, row in rows.items():
            require(row == pooled[qid], "Fold/pooled query metrics differ")
            require(row["candidate_count"]
                    == reference["methods"][TARGET]["test_per_query_metrics"][qid]["candidate_count"],
                    "Paired candidate counts differ")
            require(all(np.isfinite(row[m]) and 0 <= row[m] <= 1 for m in METRICS),
                    "Nonfinite or out-of-range query metric")
        for metric in METRICS:
            close(block["test_metrics"][metric],
                  statistics.mean(row[metric] for row in rows.values()),
                  f"Cross-Encoder/fold{index}/{metric}")
    require(len(initial_hashes) == 1 and len(model_hashes) == 5
            and all(len(value) == 64 for value in initial_hashes | model_hashes),
            "Unexpected recorded model fingerprints")
    for metric in METRICS:
        values = [folds[i]["methods"][BASELINE]["test_metrics"][metric] for i in range(1, 6)]
        reported = summary["summary"][BASELINE][metric]
        close(reported["fold_mean"], statistics.mean(values), f"{metric}/mean")
        close(reported["fold_std"], statistics.stdev(values), f"{metric}/SD")
        close(reported["pooled_query_mean"],
              statistics.mean(row[metric] for row in pooled.values()), f"{metric}/pooled")
    return folds


def audit_history(fold, history):
    require(history["run_provenance"] == fold["provenance"], "History provenance differs")
    settings = fold["provenance"]["settings"]
    best, best_epoch, stale = float("-inf"), 0, 0
    for epoch, row in enumerate(history["history"], 1):
        require(row["epoch"] == epoch and np.isfinite(row["train_loss"])
                and row["val_metrics"]["valid_query_count"] == 10,
                "Invalid training history")
        value = row["val_metrics"]["ndcg@10"]
        require(np.isfinite(value) and 0 <= value <= 1, "Invalid validation metric")
        if value > best:
            best, best_epoch, stale = value, epoch, 0
        else:
            stale += 1
        require(not (stale >= settings["patience"] and epoch < len(history["history"])),
                "History continues beyond early stopping")
    count = len(history["history"])
    require(count == fold["training"]["epochs_run"] and 0 < count <= settings["epochs"]
            and (count == settings["epochs"] or stale == settings["patience"]),
            "Unexpected training termination")
    require(history["best_epoch"] == fold["training"]["best_epoch"] == best_epoch,
            "Best epoch differs")
    for value in (history["best_metric"], fold["training"]["best_metric"],
                  fold["early_stop_metrics"]["ndcg@10"]):
        close(value, best, "Best validation metric")


def read_inputs(target_path, baseline_path):
    target = cv.calibration.read_json(target_path)
    baseline = cv.calibration.read_json(baseline_path)
    reference_folds = audit_summary(target)
    folds = audit_cross_encoder(baseline, reference_folds)
    hashes = {
        "lexical_summary": cv.calibration.sha256(target_path),
        "cross_encoder_summary": cv.calibration.sha256(baseline_path),
    }
    for index, fold in folds.items():
        directory = baseline_path.parent / f"fold_{index}"
        result_path, history_path = directory / "result.json", directory / "history.json"
        require(cv.calibration.read_json(result_path) == fold,
                "Individual result differs from summary")
        history_hash = cv.calibration.sha256(history_path)
        require(history_hash == fold["artifact_sha256"]["history.json"]
                == fold["training"]["artifact_sha256"]["history.json"],
                "History fingerprint differs")
        audit_history(fold, cv.calibration.read_json(history_path))
        hashes[f"fold_{index}/result.json"] = cv.calibration.sha256(result_path)
        hashes[f"fold_{index}/history.json"] = history_hash
    return target, baseline, reference_folds, hashes


def write_table(output, report):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{LexiCal versus Cross-Encoder on LeCaRD.}",
        r"\label{tab:lecard_cross_encoder_paired}",
        r"\footnotesize", r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lrrr}", r"\toprule",
        r"Metric & $\Delta$ & 95\% CI & $p_{\mathrm{Holm}}$ \\",
        r"\midrule",
    ]
    for row in report["tests"]:
        lo, hi = row["conditional_ci95"]
        label = "MAP" if row["metric"] == "map" else row["metric"].upper()
        lines.append(
            f"{label} & ${row['delta_fold_mean']:+.4f}$ & "
            f"$[{lo:+.4f}, {hi:+.4f}]$ & ${row['p_holm']:.4f}$" + r" \\")
    lines += [
        r"\bottomrule", r"\end{tabular}",
        r"\par\smallskip\begin{minipage}{\columnwidth}\scriptsize",
        r"$\Delta$: LexiCal minus Cross-Encoder, using equal-fold means. "
        r"Two-sided paired query tests use 20,000 permutations and Holm correction "
        r"over four metrics. CIs are unadjusted paired within-fold bootstrap intervals "
        r"conditional on the fitted models, not retraining uncertainty.",
        r"\end{minipage}",
        r"\Description{Four paired comparisons on the same 107 out-of-fold queries. "
        r"Positive differences favor LexiCal. Intervals do not account for training-seed "
        r"variation or fitting dependence from overlapping training folds.}",
        r"\end{table}",
    ]
    (output / "paired_tests.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical_summary", type=Path, required=True)
    parser.add_argument("--cross_encoder_summary", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    target, baseline, folds, hashes = read_inputs(
        args.lexical_summary, args.cross_encoder_summary)
    queries = [qid for i in range(1, 6) for qid in folds[i]["test_query_ids"]]
    fold_ids = [i for i in range(1, 6) for _ in folds[i]["test_query_ids"]]
    report = {
        "analysis_plan": {
            "target": f"LexiCal: {TARGET}", "baseline": BASELINE,
            "metrics": list(METRICS), "test_count": 4,
            "selection": "One fixed method contrast and all four metrics, defined before "
                         "computing these p-values, after descriptive results; not preregistered",
            "test": "Two-sided paired query sign-flip randomization",
            "statistic": "LexiCal minus Cross-Encoder; equal-fold mean; "
                         "query weight 1/(5 * test_queries_in_fold)",
            "permutations": REPETITIONS, "resampling_seed": SEED,
            "monte_carlo_correction": "(extreme+1)/(permutations+1)",
            "multiplicity": "Holm across all four metrics in this contrast",
            "alpha": 0.05,
            "bootstrap": "20000 paired query resamples within each fold; "
                         "unadjusted 2.5/97.5 percentile intervals",
            "limitations": [
                "Conditional on fixed observed predictions and query-level exchangeability.",
                "Overlapping outer-fold training sets induce fitting dependence not modelled here.",
                "Only training seed 42; no retraining bootstrap or independent confirmation set.",
                "Failure to reject does not establish equivalence.",
                "Correction covers this four-test family, not all experiments in the paper.",
                "No optimization settings, checkpoints, fusion choices or queries are changed.",
                "Cross-Encoder is the audited generic text2vec-based baseline, not a recent "
                "legal-specific state-of-the-art model.",
                "Source audit verifies recorded metrics/provenance, not raw score or weight files.",
                "Cross-Encoder fold 2 selected the last allowed epoch; convergence is not established.",
            ],
        },
        "audit_passed": True,
        "software": {"python": platform.python_version(), "numpy": np.__version__},
        "input_paths": {
            "lexical_summary": str(args.lexical_summary.resolve()),
            "cross_encoder_summary": str(args.cross_encoder_summary.resolve()),
        },
        "input_sha256": hashes,
        "code_sha256": {
            path.name: cv.calibration.sha256(path) for path in (
                Path(__file__), Path(shared.__file__), Path(randomization.__file__),
                Path(shared.audit_summary.__code__.co_filename),
            )
        },
        "query_ids": queries, "query_fold_ids": fold_ids,
        "descriptive_table": {"LexiCal": target["summary"][TARGET],
                              "Cross-Encoder": baseline["summary"][BASELINE]},
        "paired_query_metrics": {
            qid: {
                "fold": fold_ids[index],
                "LexiCal": {m: target["out_of_fold_per_query_metrics"][TARGET][qid][m]
                            for m in METRICS},
                "Cross-Encoder": {m: baseline["out_of_fold_per_query_metrics"][BASELINE][qid][m]
                                  for m in METRICS},
            } for index, qid in enumerate(queries)
        },
        "tests": [],
    }
    for metric in METRICS:
        a = [report["paired_query_metrics"][qid]["Cross-Encoder"][metric] for qid in queries]
        b = [report["paired_query_metrics"][qid]["LexiCal"][metric] for qid in queries]
        row = shared.paired_analysis(a, b, fold_ids, REPETITIONS, REPETITIONS, SEED)
        row["metric"] = metric
        expected = (target["summary"][TARGET][metric]["fold_mean"]
                    - baseline["summary"][BASELINE][metric]["fold_mean"])
        close(row["delta_fold_mean"], expected, f"{metric}/paired delta")
        row["relative_change_percent"] = 100 * row["delta_fold_mean"] / row["baseline_fold_mean"]
        report["tests"].append(row)
    adjusted = shared.holm_adjust([row["p_raw"] for row in report["tests"]])
    for row, pvalue in zip(report["tests"], adjusted):
        row["p_holm"] = pvalue
        row["reject_after_holm"] = pvalue < 0.05
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv.save_json(args.output_dir / "analysis.json", report)
    write_table(args.output_dir, report)
    for row in report["tests"]:
        print(f"{row['metric']}: delta={row['delta_fold_mean']:+.6f}; "
              f"CI95={row['conditional_ci95']}; p={row['p_raw']:.6f}; "
              f"Holm={row['p_holm']:.6f}; "
              f"wins/ties/losses={row['target_wins']}/{row['ties']}/{row['baseline_wins']}")
    print(f"Outputs: {args.output_dir}")


if __name__ == "__main__":
    main()
