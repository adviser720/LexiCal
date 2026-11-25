"""Calibration-only exhaustive holdout diagnosis of frozen lexical expert families."""

from __future__ import annotations

import argparse
from collections import Counter
import itertools
import math
import platform
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import analyze_lexical_equal_weight as lexical


audit, cv, sources = lexical.audit, lexical.cv, lexical.sources
read, require = lexical.read, lexical.require
FAMILIES, METRICS = lexical.FAMILIES, lexical.METRICS
SIZES, N = (4, 6, 8), 10
DEFAULT_OUTPUT = lexical.evidence.RESULTS / "lecard_calibration_size_20261115"


def analysis_plan():
    return {
        "analysis": "Exhaustive calibration-subset weight-selection diagnosis",
        "source": "Original current LeCaRD LSE calibration score caches only",
        "families": list(FAMILIES), "metrics": list(METRICS),
        "selection_sizes": list(SIZES), "reference_size": N,
        "partitions_per_fold": {str(k): math.comb(N, k) for k in SIZES},
        "partition_rule": "Enumerate every k-element subset in the original calibration "
                          "query order; assess on its complement. No random draws.",
        "selection_metric": "ndcg@10", "weight_step": 0.05,
        "tie_rule": "First exact maximum in the original deterministic grid order",
        "equal_rule": "Arithmetic mean of per-query minmax normalized expert scores",
        "normalization": "Same original per-query minmax for both comparison rules; "
                         "score range <=1e-12 becomes zero",
        "lexical_policy": "Freeze each fold's original full-calibration-selected lexical "
                          "backbone and all three offered expert families. Weight selection "
                          "uses only the designated selection query IDs.",
        "reference_policy": "Original full-10 weights reproduced, reported in-sample "
                            "only. Size 10 has no independent calibration holdout.",
        "selection_barrier": "All subset choices saved and hashed before computing their "
                             "held-out performance summaries",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "metric_protocol": {"map": "relevance > 0", "ndcg_gain": "2**relevance - 1"},
        "summary_rule": "Mean across all partitions within each fold, then equal mean "
                        "across five folds; also retain per-query held-out averages",
        "weight_stability": "Exact agreement with full-10 weights, L1 distance, weight "
                            "frequencies, and descriptive weight distributions",
        "optimism": "Selected-minus-equal gain on selection queries minus that gain "
                    "on complementary held-out queries",
        "new_training": False, "outer_test_scores_read": False,
        "outer_test_metrics_used_for_analysis": False,
        "statistical_tests": "None. Repeated subsets and overlapping folds are not "
                             "independent experimental repetitions.",
        "limitations": [
            "This is a conditional weight-selection diagnostic. The frozen lexical "
            "backbone was originally selected using all 10 calibration queries, including "
            "the present holdouts. It is not a leakage-free evaluation of the whole "
            "backbone/subset/model-selection pipeline.",
            "Cached scores and LSE checkpoints are fixed. No training-seed, refitting "
            "or recalibration-population uncertainty is estimated.",
            "Partitions reuse the same 10 queries, and outer folds reuse queries. "
            "Thousands of subset evaluations do not increase the independent query count.",
            "Weight disagreement need not imply ranking disagreement, especially when "
            "multiple grid points have equal calibration objectives.",
            "Full-10 performance is in-sample only; it cannot be compared with smaller "
            "holdout results as if all four sizes had independent validation outcomes.",
            "Only sample sizes up to 10 are assessed. Any loss at small sizes does not "
            "prove that simply increasing the calibration set will solve it.",
            "Exploratory diagnosis following already inspected test results. No new "
            "method is selected or validated on the outer test queries.",
            "Source preparation-report byte verification remains limited as documented "
            "in the prior audit; actual source case/pair transfers are checked separately.",
        ],
    }


def make_partitions(ids):
    require(len(ids) == len(set(ids)) == N, "Expected 10 distinct calibration queries")
    result = {}
    for size in SIZES:
        rows = []
        for subset in itertools.combinations(range(N), size):
            selected = set(subset)
            rows.append({
                "selection_query_ids": [q for i, q in enumerate(ids) if i in selected],
                "holdout_query_ids": [q for i, q in enumerate(ids) if i not in selected],
            })
        require(len(rows) == math.comb(N, size), "Incomplete exhaustive partitions")
        result[str(size)] = rows
    return result


def mean_rows(rows, ids):
    require(ids and len(ids) == len(set(ids)) and set(ids) <= set(rows),
            "Invalid metric query subset")
    return {m: sum(rows[q][m] for q in ids) / len(ids) for m in METRICS}


def pick_weights(grid, selection_ids):
    """Holdout IDs and holdout metrics are never consulted by this selector."""
    require(grid and selection_ids, "Weight selection requires data")
    best_index, best_value = 0, None
    objectives = []
    for index, candidate in enumerate(grid):
        value = mean_rows(candidate["per_query"], selection_ids)["ndcg@10"]
        objectives.append(value)
        if best_value is None or value > best_value:
            best_index, best_value = index, value
    chosen = grid[best_index]
    return {
        "grid_index": best_index, "weights": dict(chosen["weights"]),
        "selection_metrics": mean_rows(chosen["per_query"], selection_ids),
        "exact_best_grid_tie_count": sum(value == best_value for value in objectives),
    }


def read_inputs(root):
    proof_path = root / "lecard_sailer_audit_20261115/audit.json"
    manifest_path = root / "lecard_sailer_20261114_r2/manifest.json"
    summary_path = root / "summary.json"
    proof, manifest, summary = read(proof_path), read(manifest_path), read(summary_path)
    require(proof["audit_passed"] is True
            and proof["audit_code_sha256"] == cv.calibration.sha256(Path(audit.__file__)),
            "Prior source audit/code mismatch")
    require(cv.calibration.sha256(summary_path) == proof["lexical_summary_sha256"]
            and cv.calibration.sha256(manifest_path) == proof["input_sha256"]["manifest.json"],
            "Audited summary or fold manifest changed")
    require(summary["run_id"] == proof["lexical_run_id"] and summary["complete"] is True
            and summary["completed_folds"] == 5 and summary["query_count"] == 107,
            "Expected original complete LeCaRD summary")
    require(manifest["run_id"] == proof["run_id"]
            and manifest["run_id"] == cv.object_hash({k: v for k, v in manifest.items() if k != "run_id"}),
            "Locked manifest content identity differs")
    hashes = {
        "source_audit": cv.calibration.sha256(proof_path),
        "lexical_summary": cv.calibration.sha256(summary_path),
        "fold_manifest": cv.calibration.sha256(manifest_path),
    }
    groups, transfers = {}, {}
    data_dir = root / "lecard_rank_splits_full_20261111"
    for name in ("cases.jsonl", "train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl"):
        path = data_dir / name
        transfers[name] = audit.verified_transfer(path, manifest["sources"][name]["sha256"])
        hashes[f"data/{name}"] = cv.calibration.sha256(path)
        if name != "cases.jsonl":
            loaded = cv.calibration.load_pairs(path)
            require(not set(groups) & set(loaded), "Query appears in multiple source pair files")
            groups.update(loaded)
    require(len(groups) == 107, "Source query coverage differs")
    cv.validate_folds(manifest["folds"], set(groups))
    records = {f["provenance"]["fold_index"]: f for f in summary["folds"]}
    require(set(records) == set(range(1, 6)) and len(summary["folds"]) == 5,
            "Duplicate or missing source fold")
    folds = []
    for locked in manifest["folds"]:
        index, roles = locked["fold_index"], locked["roles"]
        result = records[index]
        require(result["provenance"]["split_manifest_sha256"]
                == manifest["reference_split_sha256"][str(index)]
                == proof["effective_fold_sha256"][str(index)]
                and result["test_query_ids"] == roles["test"],
                "Recorded effective fold data differ from audited roles")
        documents = {}
        for name in ("calibration.json", "calibration_scores.json"):
            path = root / f"lecard_cv_calibration/fold_{index}" / name
            digest = cv.calibration.sha256(path)
            require(digest == result["artifact_sha256"][name], "Calibration artifact changed")
            hashes[f"fold_{index}/{name}"] = digest
            documents[name] = read(path)
        original, cache = documents["calibration.json"], documents["calibration_scores.json"]
        ids = list(cache["scores"]["bm25"])
        require(ids == roles["calibration"] and len(ids) == N, "Calibration role/order differs")
        require(not set(ids) & set(roles["train"] + roles["early_stop"] + roles["test"]),
                "Calibration queries overlap fitting/test roles")
        subset = {q: groups[q] for q in ids}
        lexical.evidence.validate_old_cache(cache, result, subset)
        require(original["identity"] == {
            **cache["identity"],
            "calibration_scores_sha256": hashes[f"fold_{index}/calibration_scores.json"],
        }, "Original calibration identity differs")
        selection, choices = original["selection"], {}
        require(selection["selected_method"] == result["selected_method"], "Original method choice differs")
        backbone = result["lexical_backbone"]
        for family, (suffix, extras, _) in FAMILIES.items():
            experts = (backbone, *extras)
            method = f"fusion_{backbone}_{suffix}"
            weights = lexical.verify_choice(selection, backbone, method, experts)
            choices[family] = {"experts": experts, "source_method": method, "weights": weights}
        folds.append({
            "fold_index": index, "calibration_query_ids": ids, "groups": subset,
            "scores": cache["scores"], "selection": selection, "choices": choices,
            "lexical_backbone": backbone, "lse_checkpoint_sha256": cache["identity"]["checkpoint_sha256"],
        })
    require([f["fold_index"] for f in folds] == list(range(1, 6)), "Unexpected fold order")
    return folds, hashes, transfers, proof


def measure_main(scores, groups):
    metrics, rows = cv.calibration.measure(scores, groups)
    compact = {}
    for q, items in groups.items():
        expected = audit.independent_metrics(scores[q], items)
        for m in METRICS:
            audit.close(rows[q][m], expected[m], f"independent calibration/{q}/{m}")
        compact[q] = {m: rows[q][m] for m in METRICS}
    return {m: metrics[m] for m in METRICS}, compact


def build_family_table(fold, family):
    choice, groups = fold["choices"][family], fold["groups"]
    experts, scores = choice["experts"], fold["scores"]
    cv.validate_scores(scores, groups, experts)
    norms = {e: cv.evaluation.minmax_normalize_scores(scores[e], groups) for e in experts}
    recorded = fold["selection"]["methods"][choice["source_method"]]
    grid = []
    for weights, expected in zip(cv.calibration.weight_grid(experts, 0.05), recorded["validation_grid"]):
        metrics, rows = measure_main(cv.calibration.fuse(norms, groups, weights), groups)
        require(weights == expected["weights"], "Unexpected original grid order")
        for metric in METRICS:
            audit.close(metrics[metric], expected["val_metrics"][metric], "Full-grid calibration reproduction")
        grid.append({"weights": weights, "per_query": rows})
    require(len(grid) == (21 if len(experts) == 2 else 231), "Truncated family grid")
    eq_metrics, eq_rows = measure_main(lexical.equal_fuse(norms, groups, experts), groups)
    full = pick_weights(grid, fold["calibration_query_ids"])
    require(full["weights"] == choice["weights"], "Full-10 weight choice does not reproduce")
    for m in METRICS:
        audit.close(full["selection_metrics"][m], recorded["val_metrics"][m], "Original full-10 metrics")
    return {
        "experts": list(experts), "source_method": choice["source_method"],
        "grid": grid, "equal_per_query": eq_rows, "full_reference": {
            **full, "equal_metrics": eq_metrics,
            "gain": {m: full["selection_metrics"][m] - eq_metrics[m] for m in METRICS},
            "holdout_metrics": None, "scope": "Full-10 in-sample reference only",
        },
    }


def freeze_choices(folds, partitions, output, plan_hash):
    artifacts = {}
    for fold in folds:
        index = fold["fold_index"]
        tables = {family: build_family_table(fold, family) for family in FAMILIES}
        choices = {}
        for size in SIZES:
            records = []
            for partition in partitions[str(index)][str(size)]:
                selected = partition["selection_query_ids"]
                families = {}
                for family, table in tables.items():
                    chosen = pick_weights(table["grid"], selected)
                    eq = mean_rows(table["equal_per_query"], selected)
                    chosen.update(equal_selection_metrics=eq,
                                  selection_gain={m: chosen["selection_metrics"][m] - eq[m] for m in METRICS})
                    families[family] = chosen
                records.append({**partition, "families": families})
            choices[str(size)] = records
        table_path, choice_path = output / f"fold_{index}_table.json", output / f"fold_{index}_choices.json"
        cv.save_json(table_path, {
            "fold_index": index, "plan_sha256": plan_hash,
            "calibration_query_ids": fold["calibration_query_ids"], "families": tables,
        })
        cv.save_json(choice_path, {
            "fold_index": index, "plan_sha256": plan_hash,
            "calibration_query_ids": fold["calibration_query_ids"],
            "lexical_backbone": fold["lexical_backbone"],
            "lse_checkpoint_sha256": fold["lse_checkpoint_sha256"], "choices": choices,
        })
        artifacts.update({p.name: cv.calibration.sha256(p) for p in (table_path, choice_path)})
        print(f"Fold {index}: full-10 choices reproduced; all 465 subset choices frozen.", flush=True)
    marker = {"plan_sha256": plan_hash, "all_choices_frozen_before_holdout_summary": True,
              "artifact_sha256": artifacts}
    cv.save_json(output / "selection_complete.json", marker)
    return marker


def summarize_family(table, records, family, ids, size):
    full = table["full_reference"]
    rows = []
    per_query = {q: {m: [] for m in METRICS} for q in ids}
    for record in records:
        selected, heldout = record["selection_query_ids"], record["holdout_query_ids"]
        require(len(selected) == size and len(heldout) == N - size
                and not set(selected) & set(heldout)
                and set(selected) | set(heldout) == set(ids), "Invalid calibration partition")
        chosen = record["families"][family]
        require(pick_weights(table["grid"], selected) == {
            k: chosen[k] for k in ("grid_index", "weights", "selection_metrics", "exact_best_grid_tie_count")
        }, "Frozen subset choice changed")
        candidate = table["grid"][chosen["grid_index"]]
        require(candidate["weights"] == chosen["weights"], "Frozen weights/table mismatch")
        actual = mean_rows(candidate["per_query"], heldout)
        equal = mean_rows(table["equal_per_query"], heldout)
        gain = {m: actual[m] - equal[m] for m in METRICS}
        eq_selection = mean_rows(table["equal_per_query"], selected)
        audit.compare_tree(chosen["equal_selection_metrics"], eq_selection, "Equal selection metrics")
        audit.compare_tree(chosen["selection_gain"], {
            m: chosen["selection_metrics"][m] - eq_selection[m] for m in METRICS}, "Selection gain")
        rows.append({
            "selection_query_ids": selected, "holdout_query_ids": heldout,
            "weights": chosen["weights"], "grid_index": chosen["grid_index"],
            "exact_best_grid_tie_count": chosen["exact_best_grid_tie_count"],
            "selection_metrics": chosen["selection_metrics"], "equal_selection_metrics": eq_selection,
            "selection_gain": chosen["selection_gain"],
            "holdout_metrics": actual, "equal_holdout_metrics": equal, "holdout_gain": gain,
        })
        for q in heldout:
            for m in METRICS:
                per_query[q][m].append(candidate["per_query"][q][m] - table["equal_per_query"][q][m])
    expected_count = math.comb(N - 1, size)
    require(len(rows) == math.comb(N, size) and all(
        len(values) == expected_count for metrics in per_query.values() for values in metrics.values()),
        "Incomplete exhaustive heldout coverage")
    metric_means = {
        name: {m: statistics.mean(r[name][m] for r in rows) for m in METRICS}
        for name in ("selection_metrics", "equal_selection_metrics", "selection_gain",
                     "holdout_metrics", "equal_holdout_metrics", "holdout_gain")
    }
    for m in METRICS:
        audit.close(statistics.mean(statistics.mean(per_query[q][m]) for q in ids),
                    metric_means["holdout_gain"][m], "Balanced query mean")
    weights = [r["weights"] for r in rows]
    count = Counter(tuple(w[e] for e in table["experts"]) for w in weights)
    return {
        "selection_size": size, "holdout_size": N - size, "partition_count": len(rows),
        "heldout_occurrences_per_query": expected_count,
        **metric_means,
        "selection_optimism": {m: metric_means["selection_gain"][m] - metric_means["holdout_gain"][m]
                               for m in METRICS},
        "holdout_partition_comparisons": {
            m: {"wins": sum(r["holdout_gain"][m] > 1e-12 for r in rows),
                "ties": sum(abs(r["holdout_gain"][m]) <= 1e-12 for r in rows),
                "losses": sum(r["holdout_gain"][m] < -1e-12 for r in rows)} for m in METRICS},
        "weight_stability": {
            "full_reference_match_rate": sum(w == full["weights"] for w in weights) / len(weights),
            "mean_l1_distance_from_full": statistics.mean(
                sum(abs(w[e] - full["weights"][e]) for e in table["experts"]) for w in weights),
            "unique_weight_vectors": len(count),
            "multiple_best_grid_points_rate": sum(r["exact_best_grid_tie_count"] > 1 for r in rows) / len(rows),
            "weight_summary": {
                e: {"mean": statistics.mean(w[e] for w in weights),
                    "std_across_subsets": statistics.stdev(w[e] for w in weights),
                    "min": min(w[e] for w in weights), "max": max(w[e] for w in weights),
                    "zero_rate": sum(w[e] == 0 for w in weights) / len(weights)}
                for e in table["experts"]},
            "weight_frequencies": [
                {"weights": dict(zip(table["experts"], vector)), "count": n}
                for vector, n in count.most_common()],
        },
        "heldout_query_mean_gain": {
            q: {m: statistics.mean(values) for m, values in metrics.items()}
            for q, metrics in per_query.items()},
        "partitions": rows,
    }


def evaluate_holdouts(folds, output, marker):
    require(read(output / "selection_complete.json") == marker
            and marker["all_choices_frozen_before_holdout_summary"] is True,
            "Selection completion barrier differs")
    expected = {f"fold_{i}_{kind}.json" for i in range(1, 6) for kind in ("table", "choices")}
    require(set(marker["artifact_sha256"]) == expected, "Incomplete selection barrier")
    for name, digest in marker["artifact_sha256"].items():
        require(cv.calibration.sha256(output / name) == digest, "Frozen choice/table artifact changed")
    reports = []
    for fold in folds:
        index, ids = fold["fold_index"], fold["calibration_query_ids"]
        table_record = read(output / f"fold_{index}_table.json")
        choices = read(output / f"fold_{index}_choices.json")
        require(table_record["fold_index"] == choices["fold_index"] == index
                and table_record["plan_sha256"] == choices["plan_sha256"] == marker["plan_sha256"]
                and table_record["calibration_query_ids"] == choices["calibration_query_ids"] == ids
                and choices["lse_checkpoint_sha256"] == fold["lse_checkpoint_sha256"]
                and choices["lexical_backbone"] == fold["lexical_backbone"], "Frozen fold identity differs")
        report = {
            "fold_index": index, "calibration_query_ids": ids,
            "lexical_backbone": fold["lexical_backbone"], "families": {},
        }
        for family, table in table_record["families"].items():
            require(family in FAMILIES and table["experts"] == list(fold["choices"][family]["experts"]),
                    "Frozen expert family differs")
            report["families"][family] = {
                "full_reference": table["full_reference"],
                "by_size": {str(k): summarize_family(table, choices["choices"][str(k)], family, ids, k)
                            for k in SIZES},
            }
        require(list(report["families"]) == list(FAMILIES), "Missing frozen family")
        path = output / f"fold_{index}_holdout.json"
        cv.save_json(path, report)
        reports.append(report)
        print(f"Fold {index}: all complementary holdout summaries verified.", flush=True)
    overall = {}
    for family in FAMILIES:
        by_size = {}
        for size in SIZES:
            rows = [f["families"][family]["by_size"][str(size)] for f in reports]
            by_size[str(size)] = {
                name: {m: statistics.mean(r[name][m] for r in rows) for m in METRICS}
                for name in ("selection_metrics", "equal_selection_metrics", "selection_gain",
                             "holdout_metrics", "equal_holdout_metrics", "holdout_gain", "selection_optimism")
            }
            by_size[str(size)].update(
                fold_count=5, partitions_per_fold=math.comb(N, size),
                full_weight_match_rate=statistics.mean(
                    r["weight_stability"]["full_reference_match_rate"] for r in rows),
                mean_weight_l1_distance=statistics.mean(
                    r["weight_stability"]["mean_l1_distance_from_full"] for r in rows),
                fraction_folds_positive_mean_holdout_gain={
                    m: sum(r["holdout_gain"][m] > 1e-12 for r in rows) / 5 for m in METRICS},
            )
        references = [f["families"][family]["full_reference"] for f in reports]
        overall[family] = {
            "by_size": by_size,
            "full_10_reference": {
                name: {m: statistics.mean(r[name][m] for r in references) for m in METRICS}
                for name in ("selection_metrics", "equal_metrics", "gain")},
        }
        overall[family]["full_10_reference"]["holdout_metrics"] = None
    ids = [q for f in folds for q in f["calibration_query_ids"]]
    return {
        "overall": overall, "folds": reports, "calibration_query_occurrences": len(ids),
        "unique_calibration_query_count": len(set(ids)),
        "total_partition_evaluations": 5 * sum(math.comb(N, k) for k in SIZES),
        "total_family_partition_evaluations": 5 * len(FAMILIES) * sum(math.comb(N, k) for k in SIZES),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, default=lexical.evidence.RESULTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing diagnostic")
    start = time.perf_counter()
    folds, hashes, transfers, proof = read_inputs(args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan_path = args.output_dir / "analysis_plan.json"
    cv.save_json(plan_path, analysis_plan())
    plan_hash = cv.calibration.sha256(plan_path)
    partitions = {str(f["fold_index"]): make_partitions(f["calibration_query_ids"]) for f in folds}
    cv.save_json(args.output_dir / "partitions.json", partitions)
    marker = freeze_choices(folds, partitions, args.output_dir, plan_hash)
    require(read(plan_path) == analysis_plan() and cv.calibration.sha256(plan_path) == plan_hash,
            "Diagnostic plan changed before holdout summaries")
    result = evaluate_holdouts(folds, args.output_dir, marker)
    result.update(
        complete=True, audit_passed=True, analysis_plan=analysis_plan(), analysis_plan_sha256=plan_hash,
        input_sha256=hashes, source_transfers=transfers,
        source_root=str(args.source_root.resolve()),
        all_source_files_byte_verified=proof["all_source_files_byte_verified"],
        partitions_sha256=cv.calibration.sha256(args.output_dir / "partitions.json"),
        selection_barrier_sha256=cv.calibration.sha256(args.output_dir / "selection_complete.json"),
        holdout_sha256={f"fold_{i}_holdout.json": cv.calibration.sha256(
            args.output_dir / f"fold_{i}_holdout.json") for i in range(1, 6)},
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], lexical, audit, cv, cv.calibration, cv.evaluation)},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", result)
    cv.save_json(args.output_dir / "complete.json", {
        name: cv.calibration.sha256(args.output_dir / name)
        for name in ("analysis_plan.json", "analysis.json", "partitions.json", "selection_complete.json")
    })
    for family in FAMILIES:
        for size in SIZES:
            row = result["overall"][family]["by_size"][str(size)]
            print(f"{family}/k={size}: select_delta_N10={row['selection_gain']['ndcg@10']:+.6f}; "
                  f"holdout_delta_N10={row['holdout_gain']['ndcg@10']:+.6f}; "
                  f"weight_match={row['full_weight_match_rate']:.1%}", flush=True)
    print(f"Elapsed: {result['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
