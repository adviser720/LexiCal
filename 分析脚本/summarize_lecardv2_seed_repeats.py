"""Summarize all three audited batch-96 seeds without selecting or retraining."""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
import statistics

import audit_lecardv2_seed_repeat as repeat


audit, repeats = repeat.audit, repeat.repeats
SEEDS = (42, 43, 44)
METHODS = (*audit.runner.SINGLES, *audit.runner.FUSIONS)
PIPELINE = "validation_selected_pipeline"
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_seed_repeats_analysis_20261118"
SOURCES = {
    42: audit.DEFAULT_SOURCE,
    43: repeat.DEFAULT_SOURCE,
    44: audit.RESULTS / "lecardv2_disjoint_seed44_20261116",
}
PROOFS = {
    42: audit.DEFAULT_OUTPUT,
    43: repeat.DEFAULT_OUTPUT,
    44: audit.RESULTS / "lecardv2_seed44_bs96_audit_20261118" / "audit.json",
}


def load_audited_run(source, proof_path, seed, plan, reference):
    paths = {name: source / name for name in audit.FILES}
    hashes = {name: audit.calibration.sha256(path) for name, path in paths.items()}
    proof = audit.read(proof_path)
    for key in ("audit_passed", "all_validation_grid_entries_reproduced",
                "frozen_test_metrics_reproduced", "equal_weight_metrics_reproduced",
                "independent_main_metric_checks_passed"):
        audit.require(proof[key] is True, f"Seed {seed}: required audit check missing: {key}")
    audit.require(
        hashes == proof["input_sha256"]
        and proof["original_source_sha256"] == plan["original_source_sha256"],
        f"Seed {seed}: inputs changed since audit",
    )
    for path, digest in proof["code_sha256"].items():
        audit.require(audit.calibration.sha256(Path(path)) == digest,
                      f"Seed {seed}: audited code changed: {path}")
    manifest = audit.read(paths["manifest.json"])
    repeats.validate_manifest(manifest, reference, seed)
    audit.require(
        manifest["run_id"] == plan["expected_run_ids"][str(seed)] == proof["run_id"],
        f"Seed {seed}: identity differs from fixed plan",
    )
    if seed != 42:
        audit.require(proof["repeated_seed_protocol_compatible"] is True
                      and proof["expected_run_id_matches_frozen_plan"] is True,
                      f"Seed {seed}: incompatible repeat")
    result = audit.read(paths["result.json"])
    audit.require(result["complete"] is True and set(result["methods"]) == set(METHODS)
                  and result["test_used_for_selection"] is False
                  and result["historical_lse_scores_used"] is False,
                  f"Seed {seed}: incomplete or changed method/selection policy")
    audit.require(result["test_query_ids"] == reference["fold"]["roles"]["test"],
                  f"Seed {seed}: test query identities differ")
    audit.require(result["selection"]["method"] == proof["selected_method"],
                  f"Seed {seed}: audited selected method differs")
    audit.compare_tree(
        {name: result["methods"][name]["cache_weights"] for name in audit.runner.FUSIONS},
        proof["calibration_weights"], f"Seed {seed}: audited weights",
    )
    return result, proof, paths


def validate_metrics(record, queries, label):
    audit.require(set(record["test_per_query_metrics"]) == set(queries),
                  f"Query coverage differs: {label}")
    metrics = {}
    for metric in audit.METRICS:
        values = [record["test_per_query_metrics"][q][metric] for q in queries]
        audit.require(all(type(value) in (int, float) and math.isfinite(value)
                          and 0 <= value <= 1 for value in values),
                      f"Invalid query metric: {label}/{metric}")
        metrics[metric] = statistics.mean(values)
        audit.close(metrics[metric], record["test_metrics"][metric],
                    f"Query mean: {label}/{metric}")
    return metrics


def summarize_values(values):
    audit.require(len(values) == 3, "Expected all three planned seeds")
    return {
        "mean": statistics.mean(values),
        "sample_sd": statistics.stdev(values),
        "min": min(values),
        "max": max(values),
        "range": max(values) - min(values),
        "seed_values": {str(seed): value for seed, value in zip(SEEDS, values)},
    }


def compute_summary(results):
    audit.require(set(results) == set(SEEDS), "Expected exactly seeds 42, 43 and 44")
    queries = results[42]["test_query_ids"]
    audit.require(len(queries) == len(set(queries)) == 160, "Expected 160 unique test queries")
    per_seed = {}
    for seed in SEEDS:
        result = results[seed]
        audit.require(result["test_query_ids"] == queries, "Test queries differ across seeds")
        selected = result["selection"]["method"]
        audit.require(selected in METHODS, "Selected method outside specified evidence families")
        metrics = {
            method: validate_metrics(result["methods"][method], queries, f"{seed}/{method}")
            for method in METHODS
        }
        metrics[PIPELINE] = dict(metrics[selected])
        equal = {
            method: validate_metrics(result["equal_weight_families"][method], queries,
                                     f"{seed}/equal/{method}")
            for method in audit.runner.FUSIONS
        }
        per_seed[str(seed)] = {
            "run_id": result["provenance"]["run_id"],
            "selected_method": selected,
            "checkpoint_sha256": result["training"]["checkpoint_sha256"],
            "best_epoch_zero_based": result["training"]["best_epoch"],
            "best_early_stop_ndcg10": result["training"]["best_metric_value"],
            "weights": {name: result["methods"][name]["cache_weights"]
                        for name in audit.runner.FUSIONS},
            "metrics": metrics,
            "equal_weight_metrics": equal,
        }
    summary = {
        method: {
            metric: summarize_values(
                [per_seed[str(seed)]["metrics"][method][metric] for seed in SEEDS]
            )
            for metric in audit.METRICS
        }
        for method in (*METHODS, PIPELINE)
    }
    equal_summary = {
        method: {
            metric: summarize_values(
                [per_seed[str(seed)]["equal_weight_metrics"][method][metric] for seed in SEEDS]
            )
            for metric in audit.METRICS
        }
        for method in audit.runner.FUSIONS
    }
    selection_counts = {
        method: sum(per_seed[str(seed)]["selected_method"] == method for seed in SEEDS)
        for method in METHODS
    }
    audit.require(len({row["checkpoint_sha256"] for row in per_seed.values()}) == 3,
                  "Recorded task checkpoint identities are not distinct across seeds")
    return {
        "complete": True,
        "training_seeds": list(SEEDS),
        "seed_count": 3,
        "batch_size": 96,
        "test_query_count_per_seed": 160,
        "unique_test_query_count": 160,
        "per_seed": per_seed,
        "summary": summary,
        "equal_weight_summary": equal_summary,
        "selection_counts": selection_counts,
        "planned_seeds_complete": True,
        "statistical_tests_performed": False,
        "training_performed": False,
        "test_selection_performed": False,
        "server_access_performed": False,
        "dispersion": "Sample SD (ddof=1) across three seed-specific test-query means; not a CI",
        "aggregation": "Arithmetic mean across all three planned seeds; no best-seed selection",
        "limitations": [
            "One fixed split and three seeds; no cross-split or cross-dataset inference.",
            "The same 160 test queries are reused; they are not 480 independent queries.",
            "Each seed selects its epoch and fusion weights independently on fixed roles.",
            "Zero SD of an untrained selected branch does not establish LSE training stability.",
            "Seed sample SD is descriptive; no equivalence or significance test is performed.",
            "Batch128 is excluded rather than pooled with the batch96 seed repeats.",
            "Checkpoint bytes are not local; only recorded distinct identities are verified.",
            "Seed42 results were already known before seeds43/44 were planned.",
        ],
    }


def write_tables(output, report):
    with (output / "summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=("family", "arm", "metric", "mean", "sample_sd", "min", "max", "range")
        )
        writer.writeheader()
        for arm, table in (("calibrated_or_single", report["summary"]),
                           ("exact_equal_weight", report["equal_weight_summary"])):
            for family, metrics in table.items():
                for metric, values in metrics.items():
                    writer.writerow({"family": family, "arm": arm, "metric": metric,
                                     **{key: values[key] for key in (
                                         "mean", "sample_sd", "min", "max", "range")}})
    with (output / "seed_metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=("seed", "selected_method", "family", "arm",
                                                    *audit.METRICS))
        writer.writeheader()
        for seed, row in report["per_seed"].items():
            for arm, table in (("calibrated_or_single", row["metrics"]),
                               ("exact_equal_weight", row["equal_weight_metrics"])):
                for family, metrics in table.items():
                    writer.writerow({"seed": seed, "selected_method": row["selected_method"],
                                     "family": family, "arm": arm, **metrics})


def run_summary(output):
    audit.require(not output.exists(), "Refusing to overwrite an existing summary")
    plan_dir = repeats.DEFAULT_OUTPUT
    paths = {f"plan/{name}": plan_dir / name for name in ("plan.json", "plan_complete.json")}
    paths.update({
        f"original/{name}": audit.RESULTS / name
        for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl")
    })
    paths["original/score_cache"] = audit.RESULTS / "lecardv2_expert_router_score_cache.json"
    paths["original/reference_split"] = audit.RELEASE / "reference_split.json"
    for seed in SEEDS:
        paths.update({f"seed{seed}/{name}": SOURCES[seed] / name for name in audit.FILES})
        paths[f"seed{seed}/audit.json"] = PROOFS[seed]
    hashes = {name: audit.calibration.sha256(path) for name, path in paths.items()}
    plan = audit.read(plan_dir / "plan.json")
    marker = audit.read(plan_dir / "plan_complete.json")
    audit.require(marker["plan_sha256"] == hashes["plan/plan.json"]
                  and marker["code_sha256"] == audit.calibration.sha256(Path(repeats.__file__)),
                  "Seed plan or preparation code changed")
    audit.require(all(hashes[f"original/{name}"] == digest
                      for name, digest in plan["original_source_sha256"].items()),
                  "Original data/cache/reference changed")
    audit.require(
        plan == repeats.prepare_plan(audit.DEFAULT_SOURCE, audit.RESULTS, audit.DEFAULT_OUTPUT),
        "Seed plan no longer matches audited reference",
    )
    reference = audit.read(SOURCES[42] / "manifest.json")
    results, proofs = {}, {}
    for seed in SEEDS:
        results[seed], proofs[seed], _ = load_audited_run(
            SOURCES[seed], PROOFS[seed], seed, plan, reference
        )
    report = compute_summary(results)
    report["epoch_checks"] = {str(seed): proofs[seed]["epoch_checks"] for seed in SEEDS}
    report["three_way_versus_charge_pair"] = {
        str(seed): proofs[seed]["three_way_versus_charge_pair"] for seed in SEEDS
    }
    audit.require(hashes == {name: audit.calibration.sha256(path) for name, path in paths.items()},
                  "Inputs changed during seed summary")
    report.update(
        input_sha256=hashes,
        input_paths={name: str(path.resolve()) for name, path in paths.items()},
        original_source_sha256=plan["original_source_sha256"],
        code_sha256={str(Path(module.__file__).resolve()):
                     audit.calibration.sha256(Path(module.__file__))
                     for module in (repeat, audit, repeats)},
        summary_code_sha256=audit.calibration.sha256(Path(__file__)),
    )
    output.mkdir(parents=True, exist_ok=False)
    audit.cv.save_json(output / "analysis.json", report)
    write_tables(output, report)
    audit.cv.save_json(output / "complete.json", {
        "complete": True,
        "planned_seeds": list(SEEDS),
        "sources_unchanged": True,
        "artifact_sha256": {name: audit.calibration.sha256(output / name)
                            for name in ("analysis.json", "summary.csv", "seed_metrics.csv")},
        "summary_code_sha256": report["summary_code_sha256"],
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    report = run_summary(args.output_dir)
    print("All three planned batch96 seeds verified; no best-seed selection.")
    print(f"Selected method counts: {report['selection_counts']}")
    for method, metrics in report["summary"].items():
        print(f"{method}: " + "; ".join(
            f"{metric}={row['mean']:.6f} +/- {row['sample_sd']:.6f}"
            for metric, row in metrics.items()
        ))
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
