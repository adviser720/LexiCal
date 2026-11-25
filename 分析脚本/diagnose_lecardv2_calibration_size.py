"""Validation-only holdout diagnosis of fixed LeCaRDv2 fusion families."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import platform
from pathlib import Path
import statistics
import sys
import time

import numpy as np

import analyze_lecardv2_equal_weight as comparison
import diagnose_calibration_size as diagnosis


cv, audit = comparison.cv, comparison.audit
read, require = comparison.read, comparison.require
FAMILIES, METRICS = comparison.FAMILIES, comparison.METRICS
N, SIZES, ROUNDS, SEED = 64, (16, 32, 48), 200, 42
DEFAULT_OUTPUT = comparison.RESULTS / "lecardv2_calibration_size_20261115"


def analysis_plan():
    return {
        "analysis": "Fixed-checkpoint LeCaRDv2 validation-size sensitivity",
        "validation_query_count": N, "selection_sizes": list(SIZES),
        "random_permutation_rounds": ROUNDS, "seed": SEED,
        "partitions_per_size": ROUNDS * 4,
        "partition_rule": "For each seeded permutation, use four cyclic starts spaced "
                          "16 queries apart. Select nested prefixes of length 16/32/48 "
                          "and assess on the complement. Preserve original query order "
                          "within every subset. Repeated partitions are allowed.",
        "heldout_occurrences_per_query": {
            str(size): ROUNDS * (N - size) // 16 for size in SIZES},
        "families": {
            family: {"source_method": f"fusion_bm25_{suffix}",
                     "experts": ["bm25", *extras]}
            for family, (suffix, extras, _) in FAMILIES.items()},
        "selection_metric": "ndcg@10", "weight_step": 0.05,
        "selection_ties": "First exact maximum in the original weight-grid order",
        "normalization": "Original per-query minmax; range <=1e-12 becomes zero",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "equal_fusion": "Exact arithmetic mean (1/2 or 1/3) of normalized scores",
        "lexical_backbone": "BM25 fixed; no backbone or expert-family selection",
        "full_64_reference": "Reproduce original full-validation weights and metrics. "
                             "In-sample reference only; no holdout for size 64.",
        "selection_barrier": "Save and hash all subset choices before computing "
                             "complementary holdout summaries",
        "metric_protocol": {"map": "relevance > 0", "ndcg_gain": "2**relevance - 1",
                            "aggregation": "Query mean; then balanced partition mean"},
        "optimism": "Selected-minus-equal gain on selection queries minus the gain "
                    "on complementary holdout queries",
        "weight_stability": "Agreement and L1 distance from full-64 weights; descriptive "
                            "weight distributions across partitions",
        "statistical_tests": "None. Overlapping partitions of the same 64 queries are "
                             "not independent experimental repetitions.",
        "intervals": "2.5/97.5 percentiles describe the partition distribution, not "
                     "confidence intervals; SD is across partitions, not training seeds",
        "new_training": False, "test_scores_evaluated": False,
        "test_metrics_used": False, "test_labels_used": False,
        "early_stop_and_calibration_independent": False,
        "limitations": [
            "The existing checkpoint was early-stopped on these same 64 validation "
            "queries. Heldout queries are excluded from subset weight selection, not "
            "from prior checkpoint selection. This is not independent whole-pipeline validation.",
            "One frozen model/cache and one validation population. No refitting or "
            "training-seed uncertainty, new dataset, or independent test evaluation.",
            "800 overlapping partitions per size do not increase the 64-query sample "
            "size. Cyclic rotations are dependent; no p-values from partition counts.",
            "Different calibration sizes have different complementary holdout sizes. "
            "Balanced marginal query coverage supports descriptive size comparisons, "
            "not a new independent learning curve or a causal sample-size conclusion.",
            "Full-64 weights and performance are in-sample reference only. Their "
            "performance is not an independent fourth holdout point.",
            "Original report/cache JSON containers include other splits. Only their "
            "validation scores, labels, grid records and provenance fields are used.",
            "Checkpoint audit supports historical correspondence, not a training-time "
            "byte-linked isolation proof. No new model is selected with these results.",
            "Exploratory follow-up after previously inspected results; not preregistered.",
            "This isolates weight selection within fixed expert families. It does not "
            "establish architectural novelty or full-corpus retrieval effectiveness.",
        ],
    }


def make_partitions(ids):
    require(len(ids) == len(set(ids)) == N, "Expected 64 distinct validation queries")
    rng = np.random.default_rng(SEED)
    result = {str(size): [] for size in SIZES}
    for round_index in range(ROUNDS):
        permutation = rng.permutation(N)
        for rotation in range(4):
            rotated = np.roll(permutation, -16 * rotation)
            for size in SIZES:
                selected = set(rotated[:size].tolist())
                result[str(size)].append({
                    "round_index": round_index, "rotation": rotation,
                    "selection_query_ids": [q for i, q in enumerate(ids) if i in selected],
                    "holdout_query_ids": [q for i, q in enumerate(ids) if i not in selected],
                })
    validate_partitions(result, ids)
    return result


def validate_partitions(partitions, ids):
    require(len(ids) == len(set(ids)) == N and set(partitions) == {str(s) for s in SIZES},
            "Invalid validation IDs or partition sizes")
    for size in SIZES:
        rows, counts = partitions[str(size)], Counter()
        require(len(rows) == ROUNDS * 4, "Incomplete balanced partition schedule")
        for index, row in enumerate(rows):
            selected, heldout = row["selection_query_ids"], row["holdout_query_ids"]
            require(row["round_index"] == index // 4 and row["rotation"] == index % 4,
                    "Changed partition order")
            require(len(selected) == len(set(selected)) == size
                    and len(heldout) == len(set(heldout)) == N - size
                    and not set(selected) & set(heldout)
                    and set(selected) | set(heldout) == set(ids), "Invalid partition")
            require(selected == [q for q in ids if q in set(selected)]
                    and heldout == [q for q in ids if q in set(heldout)],
                    "Changed subset query order")
            counts.update(heldout)
        require(set(counts) == set(ids)
                and set(counts.values()) == {ROUNDS * (N - size) // 16},
                "Unbalanced heldout query coverage")
    for index in range(ROUNDS * 4):
        require(set(partitions["16"][index]["selection_query_ids"])
                <= set(partitions["32"][index]["selection_query_ids"])
                <= set(partitions["48"][index]["selection_query_ids"]),
                "Calibration subsets must be nested within each partition schedule")


def read_validation_inputs(root):
    origin_dir = root / "lecardv2_model_origin_20261115"
    paths = {
        "source_report": root / comparison.SOURCE_REPORT,
        "score_cache": root / "lecardv2_expert_router_score_cache.json",
        "val_pairs": root / "val_pairs.jsonl",
        "origin_audit": origin_dir / "origin_audit.json",
        "checkpoint_audit": origin_dir / "checkpoint_audit.json",
    }
    hashes = {name: cv.calibration.sha256(path) for name, path in paths.items()}
    require(hashes["source_report"] == comparison.SOURCE_REPORT_SHA256,
            "Audited source report changed")
    source, cache = read(paths["source_report"]), read(paths["score_cache"])
    proof, origin = read(paths["checkpoint_audit"]), read(paths["origin_audit"])
    require(proof["local_checks_complete"] and proof["files_unchanged"]
            and proof["metadata_records_match"] and proof["metric_discrepancy_reconciled"]
            and proof["early_stop_and_calibration_share_validation_queries"]
            and not proof["early_stop_and_calibration_independent"]
            and origin["early_stop_and_calibration_share_declared_val_file"],
            "Missing or changed checkpoint/validation-role audit")
    require(hashes["origin_audit"] == proof["input_sha256"]["origin_audit.json"],
            "Original training-origin audit changed")
    for name in ("source_report", "score_cache", "val_pairs"):
        require(hashes[name] == proof["cache_inputs_sha256"][name],
                f"Checkpoint-audited source changed: {name}")
    for name in ("best.pt", "metrics.jsonl", "test_report.json"):
        path = origin_dir / "checkpoint_files" / name
        hashes[f"checkpoint/{name}"] = cv.calibration.sha256(path)
        paths[f"checkpoint/{name}"] = path
        require(hashes[f"checkpoint/{name}"] == proof["input_sha256"][name],
                f"Copied checkpoint artifact changed: {name}")
    recorded = source["metadata"]["sources"]
    require(source["mode"] == "cached_recalibration"
            and source["metadata"]["alpha_step"] == 0.05
            and source["metadata"]["tie_policy"] == cv.evaluation.SCORE_TIE_POLICY
            and source["selection"]["metric"] == "ndcg@10"
            and source["selection"]["uses_test_results"] is False,
            "Original selection or metric policy differs")
    for name in ("score_cache", "val_pairs"):
        require(hashes[name] == recorded[name]["sha256"], f"Original source changed: {name}")
    require(cv.calibration.sha256(Path(cv.calibration.__file__))
            == recorded["recalibration_script"]["sha256"],
            "Original calibration-helper identity differs")
    groups = cv.calibration.load_pairs(paths["val_pairs"])
    scores = cache["splits"]["val"]
    require(len(groups) == N and source["metadata"]["split_query_counts"]["val"] == N,
            "Expected original 64 validation queries")
    cv.calibration.validate_scores(scores, groups)
    summary = cv.calibration.split_summary(groups)
    summary["relevance_counts"] = {str(k): v for k, v in summary["relevance_counts"].items()}
    audit.compare_tree(summary, source["splits"]["val"], "original validation qrels")
    val_records = {
        family: {
            key: source[f"fusion_bm25_{suffix}"][key]
            for key in ("cache_weights", "val_metrics", "val_per_query_metrics", "validation_grid")}
        for family, (suffix, _, _) in FAMILIES.items()}
    provenance = {
        "declared_cache_model": cache["meta"],
        "copied_checkpoint_sha256": proof["input_sha256"]["best.pt"],
        "checkpoint_training_isolation_verified": False,
        "early_stop_and_calibration_independent": False,
        "runtime_evaluator_matches_recorded_bytes": (
            cv.calibration.sha256(Path(cv.evaluation.__file__)) == recorded["evaluator"]["sha256"]),
    }
    return scores, groups, val_records, hashes, paths, provenance


def compile_table(table, ids):
    require(ids and len(ids) == len(set(ids)), "Invalid table query IDs")
    require(table["grid"] and all(set(row["per_query"]) == set(ids) for row in table["grid"]),
            "Incomplete validation grid")
    return {
        "query_ids": list(ids), "query_indices": {q: i for i, q in enumerate(ids)},
        "ndcg10": np.array([[row["per_query"][q]["ndcg@10"] for q in ids]
                           for row in table["grid"]], dtype=np.float64),
    }


def pick_weights(table, selection_ids, compiled=None):
    """Only designated selection columns contribute to the optimization objective."""
    if compiled is None:
        compiled = compile_table(table, list(table["grid"][0]["per_query"]))
    require(selection_ids and len(selection_ids) == len(set(selection_ids))
            and set(selection_ids) <= set(compiled["query_indices"]), "Invalid selection IDs")
    columns = [compiled["query_indices"][q] for q in selection_ids]
    # Accumulate in query order, preserving the original Python sum's exact tie behavior.
    objectives = np.cumsum(compiled["ndcg10"][:, columns], axis=1)[:, -1] / len(columns)
    require(np.isfinite(objectives).all(), "Nonfinite selection objective")
    index = int(np.argmax(objectives))
    selected = table["grid"][index]
    return {
        "grid_index": index, "weights": dict(selected["weights"]),
        "selection_metrics": diagnosis.mean_rows(selected["per_query"], selection_ids),
        "exact_best_grid_tie_count": int(np.count_nonzero(objectives == objectives[index])),
    }


def build_family_table(scores, groups, family, original):
    _, extras, _ = FAMILIES[family]
    experts = ("bm25", *extras)
    cv.validate_scores(scores, groups, experts)
    norms = {e: cv.evaluation.minmax_normalize_scores(scores[e], groups) for e in experts}
    weights_grid = list(cv.calibration.weight_grid(experts, 0.05))
    require([r["weights"] for r in original["validation_grid"]] == weights_grid
            and len(weights_grid) == (21 if len(experts) == 2 else 231),
            "Original family grid differs")
    rows = []
    for weights, expected in zip(weights_grid, original["validation_grid"]):
        metrics, per_query = diagnosis.measure_main(cv.calibration.fuse(norms, groups, weights), groups)
        for metric in METRICS:
            audit.close(metrics[metric], expected["val_metrics"][metric], "Full-validation grid")
        rows.append({"weights": weights, "per_query": per_query})
    equal_metrics, equal_rows = diagnosis.measure_main(
        comparison.lexical.equal_fuse(norms, groups, experts), groups)
    table = {"experts": list(experts), "grid": rows, "equal_per_query": equal_rows}
    chosen = pick_weights(table, list(groups))
    require(chosen["weights"] == original["cache_weights"],
            "Original full-validation weight choice does not reproduce")
    for metric in METRICS:
        audit.close(chosen["selection_metrics"][metric], original["val_metrics"][metric],
                    "Original full-validation mean")
    audit.compare_tree(rows[chosen["grid_index"]]["per_query"],
                       {q: {m: original["val_per_query_metrics"][q][m] for m in METRICS}
                        for q in groups}, "Original selected validation rows")
    table["full_reference"] = {
        **chosen, "equal_metrics": equal_metrics,
        "gain": {m: chosen["selection_metrics"][m] - equal_metrics[m] for m in METRICS},
        "holdout_metrics": None, "scope": "Full-64 in-sample reference only",
    }
    return table


def freeze_choices(tables, partitions, ids, output, plan_hash):
    choices = {}
    compiled = {f: compile_table(table, ids) for f, table in tables.items()}
    for size in SIZES:
        rows = []
        for partition in partitions[str(size)]:
            selection_ids = partition["selection_query_ids"]
            families = {f: pick_weights(table, selection_ids, compiled[f])
                        for f, table in tables.items()}
            rows.append(families)
        choices[str(size)] = rows
    cv.save_json(output / "validation_tables.json", tables)
    cv.save_json(output / "subset_choices.json", choices)
    marker = {
        "plan_sha256": plan_hash, "all_choices_frozen_before_holdout_summary": True,
        "artifact_sha256": {
            name: cv.calibration.sha256(output / name)
            for name in ("analysis_plan.json", "partitions.json",
                         "validation_tables.json", "subset_choices.json")},
    }
    cv.save_json(output / "selection_complete.json", marker)
    return marker


def verify_barrier(output, marker):
    require(read(output / "selection_complete.json") == marker
            and marker["all_choices_frozen_before_holdout_summary"]
            and set(marker["artifact_sha256"]) == {
                "analysis_plan.json", "partitions.json", "validation_tables.json", "subset_choices.json"},
            "Incomplete selection barrier")
    for name, digest in marker["artifact_sha256"].items():
        require(cv.calibration.sha256(output / name) == digest, "Frozen selection artifact changed")
    require(marker["plan_sha256"] == marker["artifact_sha256"]["analysis_plan.json"]
            and read(output / "analysis_plan.json") == analysis_plan(), "Analysis plan changed")


def summarize_family(table, choices, partitions, family, ids, size):
    compiled, full = compile_table(table, ids), table["full_reference"]
    rows, query_gains = [], {q: {m: [] for m in METRICS} for q in ids}
    require(len(choices) == len(partitions) == ROUNDS * 4, "Incomplete subset choices")
    for index, (partition, families) in enumerate(zip(partitions, choices)):
        selected, heldout = partition["selection_query_ids"], partition["holdout_query_ids"]
        chosen = families[family]
        require(chosen == pick_weights(table, selected, compiled), "Frozen subset choice differs")
        candidate = table["grid"][chosen["grid_index"]]
        actual = diagnosis.mean_rows(candidate["per_query"], heldout)
        equal = diagnosis.mean_rows(table["equal_per_query"], heldout)
        eq_selection = diagnosis.mean_rows(table["equal_per_query"], selected)
        gain = {m: actual[m] - equal[m] for m in METRICS}
        rows.append({
            "partition_index": index, "weights": chosen["weights"],
            "grid_index": chosen["grid_index"],
            "selection_metrics": chosen["selection_metrics"], "equal_selection_metrics": eq_selection,
            "selection_gain": {m: chosen["selection_metrics"][m] - eq_selection[m] for m in METRICS},
            "holdout_metrics": actual, "equal_holdout_metrics": equal, "holdout_gain": gain,
            "exact_best_grid_tie_count": chosen["exact_best_grid_tie_count"],
        })
        for q in heldout:
            for metric in METRICS:
                query_gains[q][metric].append(
                    candidate["per_query"][q][metric] - table["equal_per_query"][q][metric])
    expected_count = ROUNDS * (N - size) // 16
    require(all(len(v) == expected_count for r in query_gains.values() for v in r.values()),
            "Unbalanced complementary holdout coverage")
    means = {
        key: {m: statistics.mean(row[key][m] for row in rows) for m in METRICS}
        for key in ("selection_metrics", "equal_selection_metrics", "selection_gain",
                    "holdout_metrics", "equal_holdout_metrics", "holdout_gain")}
    for metric in METRICS:
        audit.close(means["holdout_gain"][metric],
                    statistics.mean(statistics.mean(query_gains[q][metric]) for q in ids),
                    "Balanced query-mean holdout gain")
    weights = [r["weights"] for r in rows]
    frequencies = Counter(tuple(w[e] for e in table["experts"]) for w in weights)
    return {
        "selection_size": size, "holdout_size": N - size, "partition_count": len(rows),
        "unique_query_count": N, "heldout_occurrences_per_query": expected_count, **means,
        "selection_optimism": {
            m: means["selection_gain"][m] - means["holdout_gain"][m] for m in METRICS},
        "partition_gain_distribution": {
            m: {"std_across_partitions": statistics.stdev(row["holdout_gain"][m] for row in rows),
                "descriptive_percentiles_2_5_97_5": np.quantile(
                    [row["holdout_gain"][m] for row in rows], [0.025, 0.975],
                    method="linear").tolist(),
                "wins": sum(row["holdout_gain"][m] > 1e-12 for row in rows),
                "ties": sum(abs(row["holdout_gain"][m]) <= 1e-12 for row in rows),
                "losses": sum(row["holdout_gain"][m] < -1e-12 for row in rows)}
            for m in METRICS},
        "weight_stability": {
            "full_reference_match_rate": sum(w == full["weights"] for w in weights) / len(weights),
            "mean_l1_distance_from_full": statistics.mean(
                sum(abs(w[e] - full["weights"][e]) for e in table["experts"]) for w in weights),
            "unique_weight_vectors": len(frequencies),
            "multiple_best_grid_points_rate": sum(
                r["exact_best_grid_tie_count"] > 1 for r in rows) / len(rows),
            "weight_summary": {
                e: {"mean": statistics.mean(w[e] for w in weights),
                    "std_across_partitions": statistics.stdev(w[e] for w in weights),
                    "min": min(w[e] for w in weights), "max": max(w[e] for w in weights),
                    "zero_rate": sum(w[e] == 0 for w in weights) / len(weights)}
                for e in table["experts"]},
            "weight_frequencies": [
                {"weights": dict(zip(table["experts"], vector)), "count": count}
                for vector, count in frequencies.most_common()],
        },
        "heldout_query_mean_gain": {
            q: {m: statistics.mean(v) for m, v in values.items()} for q, values in query_gains.items()},
        "partitions": rows,
    }


def evaluate_holdouts(output, marker, ids):
    verify_barrier(output, marker)
    tables, choices = read(output / "validation_tables.json"), read(output / "subset_choices.json")
    partitions = read(output / "partitions.json")
    validate_partitions(partitions, ids)
    require(list(tables) == list(FAMILIES), "Changed fixed expert families")
    families = {}
    for family, table in tables.items():
        _, extras, _ = FAMILIES[family]
        require(table["experts"] == ["bm25", *extras], "Changed fixed expert set")
        families[family] = {
            "experts": table["experts"], "full_reference": table["full_reference"],
            "by_size": {
                str(size): summarize_family(table, choices[str(size)], partitions[str(size)],
                                            family, ids, size) for size in SIZES}}
    verify_barrier(output, marker)
    return {"families": families, "validation_query_ids": ids, "unique_validation_query_count": N,
            "total_partition_evaluations": len(SIZES) * ROUNDS * 4,
            "total_family_partition_evaluations": len(FAMILIES) * len(SIZES) * ROUNDS * 4}


def write_csv(output, report):
    columns = [
        "family", "selection_size", "holdout_size", "metric", "calibrated_holdout_mean",
        "equal_holdout_mean", "holdout_gain_mean", "selection_gain_mean", "optimism",
        "partition_gain_sd", "partition_gain_percentile_2_5", "partition_gain_percentile_97_5",
        "positive_gain_partition_rate", "full_weight_match_rate", "mean_weight_l1_distance",
    ]
    with (output / "summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for family, data in report["families"].items():
            for size, row in data["by_size"].items():
                for metric in METRICS:
                    spread, stability = row["partition_gain_distribution"][metric], row["weight_stability"]
                    writer.writerow({
                        "family": family, "selection_size": size, "holdout_size": row["holdout_size"],
                        "metric": metric, "calibrated_holdout_mean": row["holdout_metrics"][metric],
                        "equal_holdout_mean": row["equal_holdout_metrics"][metric],
                        "holdout_gain_mean": row["holdout_gain"][metric],
                        "selection_gain_mean": row["selection_gain"][metric],
                        "optimism": row["selection_optimism"][metric],
                        "partition_gain_sd": spread["std_across_partitions"],
                        "partition_gain_percentile_2_5": spread["descriptive_percentiles_2_5_97_5"][0],
                        "partition_gain_percentile_97_5": spread["descriptive_percentiles_2_5_97_5"][1],
                        "positive_gain_partition_rate": spread["wins"] / row["partition_count"],
                        "full_weight_match_rate": stability["full_reference_match_rate"],
                        "mean_weight_l1_distance": stability["mean_l1_distance_from_full"],
                    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, default=comparison.RESULTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing diagnostic")
    start = time.perf_counter()
    scores, groups, originals, hashes, paths, provenance = read_validation_inputs(args.source_root)
    ids = list(groups)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv.save_json(args.output_dir / "analysis_plan.json", analysis_plan())
    plan_hash = cv.calibration.sha256(args.output_dir / "analysis_plan.json")
    partitions = make_partitions(ids)
    cv.save_json(args.output_dir / "partitions.json", partitions)
    tables = {}
    for family in FAMILIES:
        tables[family] = build_family_table(scores, groups, family, originals[family])
        print(f"{family}: original full-64 grid and weights reproduced.", flush=True)
    marker = freeze_choices(tables, partitions, ids, args.output_dir, plan_hash)
    print("All 7,200 family/subset choices frozen; computing complementary holdouts.", flush=True)
    report = evaluate_holdouts(args.output_dir, marker, ids)
    require(hashes == {name: cv.calibration.sha256(path) for name, path in paths.items()},
            "Original input file changed during computation")
    report.update(
        complete=True, audit_passed=True, analysis_plan=analysis_plan(),
        analysis_plan_sha256=plan_hash, input_sha256=hashes,
        input_paths={name: str(path.resolve()) for name, path in paths.items()},
        checkpoint_provenance=provenance, validation_grids_reproduced=True,
        source_files_unchanged=True, test_scores_evaluated=False, test_labels_used=False,
        new_training=False, server_access_performed=False,
        selection_barrier_sha256=cv.calibration.sha256(args.output_dir / "selection_complete.json"),
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], comparison, diagnosis, comparison.lexical,
                               audit, cv, cv.calibration, cv.evaluation)},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_csv(args.output_dir, report)
    cv.save_json(args.output_dir / "complete.json", {
        name: cv.calibration.sha256(args.output_dir / name) for name in (
            "analysis_plan.json", "partitions.json", "validation_tables.json", "subset_choices.json",
            "selection_complete.json", "analysis.json", "summary.csv")})
    for family, data in report["families"].items():
        for size, row in data["by_size"].items():
            print(f"{family}/k={size}: select_delta_N10={row['selection_gain']['ndcg@10']:+.6f}; "
                  f"holdout_delta_N10={row['holdout_gain']['ndcg@10']:+.6f}; "
                  f"weight_match={row['weight_stability']['full_reference_match_rate']:.1%}",
                  flush=True)
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
