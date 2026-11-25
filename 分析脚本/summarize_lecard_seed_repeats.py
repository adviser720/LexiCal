"""Audit and summarize all planned LeCaRD seeds, retaining every scoring family."""

from __future__ import annotations

import argparse
from pathlib import Path
import statistics

import audit_lecard_seed_repeat as repeat


cv, read, sha256, require, compare = (
    repeat.cv, repeat.read, repeat.sha256, repeat.require, repeat.compare,
)
ROOT, RESULTS = repeat.ROOT, repeat.RESULTS
SEEDS = (42, 43, 44)
METRICS = repeat.METRICS
ALIASES = repeat.METHODS
METHODS = tuple(dict.fromkeys((*cv.SINGLES, *cv.FUSIONS, *ALIASES)))
DEFAULT_OUTPUT = RESULTS / "lecard_seed_repeats_analysis_20261120"


def summarize_values(values):
    require(len(values) == 3, "Expected all three planned seeds")
    return {
        "mean": statistics.mean(values), "sample_sd": statistics.stdev(values),
        "min": min(values), "max": max(values), "range": max(values) - min(values),
        "seed_values": {str(seed): value for seed, value in zip(SEEDS, values)},
    }


def compute_summary(summaries):
    require(set(summaries) == set(SEEDS), "Expected exactly seeds 42, 43 and 44")
    folds = {seed: repeat.arithmetic.audit_summary(summaries[seed]) for seed in SEEDS}
    methods = set(summaries[42]["summary"])
    require(methods == set(METHODS), "Scoring family coverage differs")
    checkpoints = []
    per_seed = {}
    for seed in SEEDS:
        summary = summaries[seed]
        require(set(summary["summary"]) == methods, "Methods differ across seeds")
        for index, fold in folds[seed].items():
            original = folds[42][index]
            require(fold["test_query_ids"] == original["test_query_ids"]
                    and fold["provenance"]["split_manifest_sha256"]
                    == original["provenance"]["split_manifest_sha256"],
                    "Fixed effective fold inputs differ across seeds")
            require(fold["provenance"]["training_seed"] == seed, "Wrong fold training seed")
            checkpoints.append(fold["training"]["checkpoint_sha256"])
            lexical, chosen = fold["lexical_backbone"], fold["selected_method"]
            require(lexical in ("bm25", "tfidf") and chosen in {
                lexical, "charge_jaccard", "model", f"fusion_{lexical}_charge_jaccard",
                f"fusion_{lexical}_model", f"fusion_{lexical}_charge_jaccard_model",
            }, "Selected family violates the frozen lexical-first policy")
            for alias, source in {
                "selected_lexical": lexical,
                "selected_lexical_plus_charge": f"fusion_{lexical}_charge_jaccard",
                "selected_lexical_plus_lse": f"fusion_{lexical}_model",
                "selected_lexical_three_way": f"fusion_{lexical}_charge_jaccard_model",
                "lexical_calibrated": chosen,
            }.items():
                block = fold["methods"][alias]
                require(block["selected_method"] == source, "Method alias source differs")
                compare(block["test_metrics"], fold["methods"][source]["test_metrics"],
                        "Alias test metrics")
                compare(block["test_per_query_metrics"],
                        fold["methods"][source]["test_per_query_metrics"], "Alias query metrics")
        per_seed[str(seed)] = {
            "run_id": summary["run_id"],
            "metrics": {method: {
                metric: summary["summary"][method][metric] for metric in METRICS
            } for method in METHODS},
            "folds": [{
                "fold_index": index, "test_query_ids": fold["test_query_ids"],
                "test_query_count": len(fold["test_query_ids"]),
                "lexical_backbone": fold["lexical_backbone"],
                "selected_method": fold["selected_method"],
                "best_epoch_zero_based": fold["training"]["best_epoch"],
                "checkpoint_sha256": fold["training"]["checkpoint_sha256"],
            } for index, fold in sorted(folds[seed].items())],
        }
    require(len(checkpoints) == len(set(checkpoints)) == 15,
            "Recorded checkpoint identities reused across seeds or folds")
    for seed in (43, 44):
        for method in ("bm25", "tfidf", "charge_jaccard", "selected_lexical",
                       "selected_lexical_plus_charge"):
            compare(summaries[seed]["out_of_fold_per_query_metrics"][method],
                    summaries[42]["out_of_fold_per_query_metrics"][method],
                    f"Untrained control/{seed}/{method}")
    table = {
        method: {
            metric: summarize_values([
                summaries[seed]["summary"][method][metric]["fold_mean"] for seed in SEEDS
            ]) for metric in METRICS
        } for method in METHODS
    }
    comparisons = {}
    for control in ("selected_lexical", "selected_lexical_plus_charge"):
        comparisons[control] = {}
        for method in METHODS:
            comparisons[control][method] = {}
            for metric in METRICS:
                differences = [
                    summaries[seed]["summary"][method][metric]["fold_mean"]
                    - summaries[seed]["summary"][control][metric]["fold_mean"]
                    for seed in SEEDS
                ]
                comparisons[control][method][metric] = {
                    **summarize_values(differences),
                    "positive_seed_count": sum(value > 1e-12 for value in differences),
                    "tie_seed_count": sum(abs(value) <= 1e-12 for value in differences),
                    "negative_seed_count": sum(value < -1e-12 for value in differences),
                }
    return {
        "complete": True, "planned_seeds_complete": True, "training_seeds": list(SEEDS),
        "seed_count": 3, "batch_size": 96, "split_seed": 42,
        "unique_test_query_count": 107, "test_query_count_per_seed": 107,
        "pair_count_per_seed": 10718, "outer_fold_sizes": [22, 22, 21, 21, 21],
        "aggregation": "Five equal-weight fold means within each seed, then all three seed means",
        "dispersion": "Sample SD (ddof=1) across three seed-level fold means; not fold SD or a CI",
        "selection": "Each seed/fold selects epochs and fusion independently on fixed disjoint roles",
        "summary": table, "per_seed": per_seed, "differences_from_control": comparisons,
        "training_performed": False, "test_selection_performed": False,
        "statistical_tests_performed": False, "server_access_performed": False,
        "manuscript_revision_complete": False,
        "limitations": [
            "Three training seeds and one fixed query split, not three independent datasets.",
            "The same 107 test queries are reused; they are not 321 independent queries.",
            "Seed SD includes retraining and its downstream calibration, not pure optimizer noise.",
            "Descriptive seed SD and positive differences do not establish significance or equivalence.",
            "Zero SD of untrained lexical controls is not LSE training stability.",
            "Recorded positive LSE weights do not by themselves establish incremental benefit.",
            "Original seed42 pretrained-encoder bytes were not archived; seeds43/44 records agree.",
            "Missing task checkpoints cannot be loaded or independently rescored locally.",
            "Seed42 results were known before planning seeds43/44; no study-wide blinding is claimed.",
            "Finishing the seed experiment does not finish all reviewer requests or manuscript edits.",
        ],
    }


def load_audit(source, proof_path, seed):
    if not proof_path.exists():
        require(seed == 44, "The pre-existing seed43 audit is required")
        proof = repeat.run_audit(source, seed)
        # The inherited first limitation was written for the earlier seed43 snapshot.
        proof["limitations"][0] = (
            "This single-seed audit does not itself compute the three-seed summary."
        )
        proof["single_seed_audit_only"] = True
        proof["audit_report_writer_sha256"] = sha256(Path(__file__))
        cv.save_json(proof_path, proof)
    proof = read(proof_path)
    require(proof["audit_passed"] is True and proof["training_seed"] == seed
            and proof["full_calibration_grids_reproduced"] is True
            and proof["frozen_test_metrics_reproduced"] is True
            and proof["effective_seed42_input_bytes_verified"] is True,
            "Required repeat audit checks missing")
    for label, digest in proof["input_sha256"].items():
        require(sha256(Path(proof["input_paths"][label])) == digest,
                f"Input changed since audit: seed{seed}/{label}")
    for path, digest in proof["audit_code_sha256"].items():
        require(sha256(Path(path)) == digest, f"Audited code changed: {path}")
    summary_path = source / "summary.json"
    require(sha256(summary_path) == proof["input_sha256"]["repeat/summary.json"],
            "Audited summary path differs")
    summary = read(summary_path)
    require(summary["run_id"] == proof["run_id"], "Audited run identity differs")
    return summary, proof


def report_text(report):
    lines = [
        "# LeCaRD Three-Seed Summary", "",
        "All planned seeds: 42, 43, 44. Same 107 queries and fixed five outer folds.",
        "Values are mean +/- sample SD across seed-specific five-fold means.", "",
        "| Method | MAP | NDCG@10 | NDCG@20 | NDCG@30 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for method in ALIASES:
        rows = report["summary"][method]
        lines.append("| " + method + " | " + " | ".join(
            f"{rows[metric]['mean']:.6f} +/- {rows[metric]['sample_sd']:.6f}"
            for metric in METRICS) + " |")
    lines.extend([
        "", "## Per-Seed Selected Pipeline", "",
        "| Seed | MAP | NDCG@10 | NDCG@20 | NDCG@30 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for seed in SEEDS:
        metrics = report["per_seed"][str(seed)]["metrics"]["lexical_calibrated"]
        lines.append(f"| {seed} | " + " | ".join(
            f"{metrics[metric]['fold_mean']:.6f}" for metric in METRICS) + " |")
    lines.extend(["", "## Differences From Selected Lexical", "",
                  "| Method | Metric | Mean Difference | Positive/Tie/Negative Seeds |",
                  "| --- | --- | ---: | --- |"])
    for method in ALIASES:
        for metric in METRICS:
            row = report["differences_from_control"]["selected_lexical"][method][metric]
            lines.append(
                f"| {method} | {metric} | {row['mean']:+.6f} | "
                f"{row['positive_seed_count']}/{row['tie_seed_count']}/{row['negative_seed_count']} |"
            )
    lines.extend(["", "## Interpretation Boundaries", "",
                  *("- " + text for text in report["limitations"]), ""])
    return "\n".join(lines)


def run_summary(source43, source44, audit43, audit44, output):
    require(not output.exists(), "Refusing to overwrite an existing summary")
    summaries, proofs = {}, {}
    for seed, source, proof in ((43, source43, audit43), (44, source44, audit44)):
        summaries[seed], proofs[seed] = load_audit(source, proof, seed)
    compare(proofs[43]["recorded_pretrained_encoder"],
            proofs[44]["recorded_pretrained_encoder"], "Seed43/44 encoder-file records")
    paths = {
        "seed42/summary": RESULTS / "summary.json",
        "seed43/summary": source43 / "summary.json", "seed44/summary": source44 / "summary.json",
        "seed43/audit": audit43, "seed44/audit": audit44,
        "reference": repeat.RELEASE / "reference_split.json",
        "repeat_plan": ROOT / "docs" / "LexiCal_LeCaRD多种子补实验计划_20261119.md",
    }
    summaries[42] = read(paths["seed42/summary"])
    reference = read(paths["reference"])
    require(summaries[42]["run_id"] == reference["reference_run_id"], "Seed42 reference differs")
    repeat.arithmetic.audit_summary(summaries[42])
    for fold in summaries[42]["folds"]:
        index = fold["provenance"]["fold_index"]
        directory = RESULTS / "lecard_cv_calibration" / f"fold_{index}"
        records = {}
        for name in ("calibration_scores.json", "test_scores.json", "calibration.json"):
            paths[f"seed42/fold_{index}/{name}"] = directory / name
            records[name] = read(directory / name)
        role_groups = {
            role: cv.calibration.load_pairs(source44 / f"fold_{index}" / f"{role}_pairs.jsonl")
            for role in ("calibration", "test")
        }
        selection = cv.select_configuration(
            records["calibration_scores.json"]["scores"], role_groups["calibration"], 0.05, "ndcg@10"
        )
        compare(records["calibration.json"]["selection"], selection, "Seed42 full calibration grid")
        compare(fold["selected_method"], selection["selected_method"], "Seed42 selected family")
        compare(fold["methods"], cv.evaluate_frozen(
            selection, records["test_scores.json"]["scores"], role_groups["test"]),
            "Seed42 frozen test metrics")
        print(f"PASS seed42 fold {index}: calibration grids and all test methods", flush=True)
    hashes = {name: sha256(path) for name, path in paths.items()}
    require(hashes["seed42/summary"] == proofs[43]["input_sha256"]["seed42/summary.json"]
            == proofs[44]["input_sha256"]["seed42/summary.json"], "Seed42 summary bytes differ")
    output.mkdir(parents=True, exist_ok=False)
    cv.save_json(output / "analysis_plan.json", {
        "planned_training_seeds": list(SEEDS), "fixed_split_seed": 42,
        "methods": list(METHODS), "metrics": list(METRICS),
        "aggregation": "Five-fold equal-weight mean per seed, then three-seed mean/sample SD",
        "inference": "Descriptive only; no p-values, CIs, seed selection or recalibration experiment",
        "scope": "Three-seed reporting fixed in the pre-existing repeat plan",
        "inputs_sha256": hashes,
    })
    report = compute_summary(summaries)
    selection_counts = {}
    for seed in SEEDS:
        for fold in report["per_seed"][str(seed)]["folds"]:
            index = fold["fold_index"]
            source = RESULTS / "lecard_cv_calibration" if seed == 42 else (
                source43 if seed == 43 else source44)
            path = source / f"fold_{index}" / "calibration.json"
            paths[f"seed{seed}/fold_{index}/calibration.json"] = path
            hashes[f"seed{seed}/fold_{index}/calibration.json"] = sha256(path)
            selection = read(path)["selection"]
            compare(fold["selected_method"], selection["selected_method"], "Recorded choice")
            fold["selected_weights"] = selection["methods"][selection["selected_method"]].get("weights")
            fold["calibrated_family_weights"] = {
                method: selection["methods"][method]["weights"] for method in cv.FUSIONS
            }
            chosen = fold["selected_method"]
            selection_counts[chosen] = selection_counts.get(chosen, 0) + 1
    for name, path in paths.items():
        require(sha256(path) == hashes[name], f"Input changed during aggregation: {name}")
    report.update(
        encoder_records_seed43_seed44_identical=True,
        selection_counts_across_seed_folds=selection_counts,
        input_sha256=hashes, input_paths={name: str(path.resolve()) for name, path in paths.items()},
        summary_code_sha256=sha256(Path(__file__)),
        audit_core_code_sha256=proofs[43]["audit_code_sha256"],
    )
    cv.save_json(output / "analysis.json", report)
    (output / "comparison.md").write_text(report_text(report), encoding="utf-8")
    cv.save_json(output / "complete.json", {
        "complete": True, "planned_training_seeds": list(SEEDS), "sources_unchanged": True,
        "statistical_tests_performed": False, "training_performed": False,
        "artifact_sha256": {name: sha256(output / name) for name in (
            "analysis_plan.json", "analysis.json", "comparison.md")},
        "summary_code_sha256": report["summary_code_sha256"],
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source43", type=Path,
                        default=RESULTS / "lecard_fixed_split_seed43_20261119")
    parser.add_argument("--source44", type=Path,
                        default=RESULTS / "lecard_fixed_split_seed44_20261119")
    parser.add_argument("--audit43", type=Path,
                        default=RESULTS / "lecard_seed43_audit_20261120" / "audit.json")
    parser.add_argument("--audit44", type=Path,
                        default=RESULTS / "lecard_seed44_audit_20261120" / "audit.json")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_summary(args.source43, args.source44, args.audit43, args.audit44, args.output_dir)
    for method in ALIASES:
        print(method + ": " + "; ".join(
            f"{metric}={report['summary'][method][metric]['mean']:.6f}"
            f" +/- {report['summary'][method][metric]['sample_sd']:.6f}" for metric in METRICS
        ))
    print(f"All three planned seeds audited and summarized: {args.output_dir}")


if __name__ == "__main__":
    main()
