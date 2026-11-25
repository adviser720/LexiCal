"""Fixed-model calibration-size sensitivity for the audited disjoint-validation run."""

from __future__ import annotations

import argparse
from collections import Counter
import csv
import math
from pathlib import Path
import platform
import statistics
import sys
import time

import numpy as np

import analyze_lecardv2_disjoint_statistics as inputs
import diagnose_lecardv2_calibration_size as utilities


audit, cv, calibration = inputs.audit, inputs.cv, inputs.calibration
read, require = inputs.read, inputs.require
FAMILIES, METRICS = inputs.FAMILIES, inputs.METRICS
METHODS = tuple(calibration.SINGLES) + FAMILIES
N, SIZES, ROUNDS, SEED = 32, (8, 16, 24, 32), 200, 42
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_disjoint_calibration_size_20261116"


def analysis_plan():
    return {
        "analysis": "Fixed-model disjoint-validation calibration-size sensitivity",
        "calibration_population": N, "sizes": list(SIZES), "seed": SEED,
        "random_permutation_rounds": ROUNDS,
        "subsets_per_size": {"8": 800, "16": 800, "24": 800, "32": 1},
        "sampling": "Without replacement within subsets. Four cyclic rotations, spaced "
                    "8 queries apart, per random permutation; nested sizes 8/16/24. "
                    "Original query order retained. Size 32 is one deterministic reference.",
        "selection": "Original NDCG@10 objective, step 0.05, first exact maximum in "
                     "original grid and method order",
        "families": {name: list(calibration.FUSIONS[name]) for name in FAMILIES},
        "pipeline_methods": list(METHODS),
        "lexical_backbone": "BM25 fixed; no additional backbone or hyperparameter search",
        "normalization": "Original per-query minmax and exact score-tie policy",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "equal_weights": "Exact arithmetic 1/2 or 1/3 of normalized expert scores",
        "selection_barrier": "Hash all subset/family/pipeline choices before evaluating "
                             "complementary calibration holdouts or test predictions",
        "evaluations": [
            "Complementary calibration holdouts of size 24/16/8, excluded from weight "
            "and method selection and from original model training/early stopping",
            "Same 160 fixed test queries, evaluated only for configurations selected "
            "on calibration subsets; no test-based choice of size or configuration",
        ],
        "full_32": "Independent test reference; no complementary calibration holdout "
                   "and no repeated-subset SD at size 32",
        "metrics": list(METRICS),
        "dispersion": "Sample SD and linear 2.5/97.5 percentiles across overlapping "
                      "calibration subsets; descriptive, not CIs or training-seed SD",
        "statistical_tests": "None; repeated subsets and repeated test evaluations "
                             "are dependent, not independent replication",
        "training_performed": False, "early_stop_calibration_roles_disjoint": True,
        "early_stop_role_changed": False, "test_used_for_selection": False,
        "server_access_performed": False,
        "limitations": [
            "Only 32 distinct calibration queries, reused across subsets.",
            "One fitted model and split; no training-seed or refitting uncertainty.",
            "This tests calibration-size sensitivity within the current collection, "
            "not independent validation populations or end-to-end retraining robustness.",
            "Complementary holdout size changes with calibration size.",
            "Weight disagreement need not imply ranking disagreement.",
            "No p-values or significance claims from the 800 dependent subsets.",
            "Plan fixed after earlier descriptive/test results; not preregistered.",
            "Size and production configuration are not reselected using test results.",
            "Checkpoint and pretrained-model bytes are not available locally.",
            "Candidate-pool ranking only, not full-corpus retrieval.",
        ],
    }


def make_subsets(ids):
    require(len(ids) == len(set(ids)) == N, "Expected 32 distinct calibration queries")
    result = {str(size): [] for size in SIZES}
    rng = np.random.default_rng(SEED)
    for round_index in range(ROUNDS):
        permutation = rng.permutation(N)
        for rotation in range(4):
            rotated = np.roll(permutation, -8 * rotation)
            for size in SIZES[:-1]:
                selected = set(rotated[:size].tolist())
                result[str(size)].append({
                    "round": round_index, "rotation": rotation,
                    "selection_ids": [q for i, q in enumerate(ids) if i in selected],
                    "holdout_ids": [q for i, q in enumerate(ids) if i not in selected],
                })
    result["32"] = [{"round": None, "rotation": None, "selection_ids": list(ids),
                     "holdout_ids": []}]
    validate_subsets(result, ids)
    return result


def validate_subsets(subsets, ids):
    require(len(ids) == len(set(ids)) == N and set(subsets) == {str(s) for s in SIZES},
            "Invalid calibration IDs or subset sizes")
    for size in SIZES:
        rows, counts = subsets[str(size)], Counter()
        require(len(rows) == (1 if size == N else ROUNDS * 4), "Incomplete subset schedule")
        for index, row in enumerate(rows):
            selected, heldout = row["selection_ids"], row["holdout_ids"]
            require(len(selected) == len(set(selected)) == size
                    and len(heldout) == len(set(heldout)) == N - size
                    and not set(selected) & set(heldout)
                    and set(selected) | set(heldout) == set(ids), "Invalid subset coverage")
            require(selected == [q for q in ids if q in set(selected)]
                    and heldout == [q for q in ids if q in set(heldout)], "Changed query order")
            require(row["round"] == (None if size == N else index // 4)
                    and row["rotation"] == (None if size == N else index % 4),
                    "Changed subset schedule order")
            counts.update(selected)
        expected = 1 if size == N else ROUNDS * size // 8
        require(set(counts) == set(ids) and set(counts.values()) == {expected},
                "Unbalanced selection coverage")
    for index in range(ROUNDS * 4):
        require(set(subsets["8"][index]["selection_ids"])
                <= set(subsets["16"][index]["selection_ids"])
                <= set(subsets["24"][index]["selection_ids"]), "Subsets must be nested")


def mean_rows(rows, ids):
    require(ids and len(ids) == len(set(ids)) and set(ids) <= set(rows), "Invalid query subset")
    return {m: sum(rows[q][m] for q in ids) / len(ids) for m in METRICS}


def measure_main(scores, groups):
    metrics, rows = calibration.measure(scores, groups)
    for q, items in groups.items():
        independent = audit.independent_metrics(scores[q], items)
        for metric in METRICS:
            audit.close(rows[q][metric], independent[metric], "Independent metric check")
    return {m: metrics[m] for m in METRICS}, {
        q: {m: rows[q][m] for m in METRICS} for q in groups
    }


def build_tables(scores, groups, original):
    require(utilities.cv is cv, "Wrong cached runtime module")
    calibration.validate_scores(scores, groups)
    norms = calibration.normalized_scores(scores, groups)
    tables = {"singles": {}, "families": {}}
    for method, expert in calibration.SINGLES.items():
        metrics, rows = measure_main(scores[expert], groups)
        for metric in METRICS:
            audit.close(metrics[metric], original["methods"][method]["val_metrics"][metric],
                        "Original single calibration metric")
        tables["singles"][method] = rows
    for family, experts in calibration.FUSIONS.items():
        recorded = original["methods"][family]
        grid = list(calibration.weight_grid(experts, 0.05))
        require([row["weights"] for row in recorded["validation_grid"]] == grid,
                "Original grid order differs")
        table = {"experts": list(experts), "grid": []}
        for weights, expected in zip(grid, recorded["validation_grid"]):
            metrics, rows = measure_main(calibration.fuse(norms, groups, weights), groups)
            for metric in METRICS:
                audit.close(metrics[metric], expected["val_metrics"][metric],
                            "Original full-32 grid reproduction")
            table["grid"].append({"weights": weights, "per_query": rows})
        equal = {q: {cid: math.fsum(norms[e][q][cid] for e in experts) / len(experts)
                     for cid, _, _ in items} for q, items in groups.items()}
        _, table["equal_per_query"] = measure_main(equal, groups)
        chosen = utilities.pick_weights(table, list(groups))
        require(chosen["weights"] == recorded["cache_weights"],
                "Original full-32 weights do not reproduce")
        table["full_reference"] = chosen
        tables["families"][family] = table
        print(f"Reproduced calibration grid: {family}", flush=True)
    return tables


def select_subset(tables, ids, compiled=None):
    """This API receives calibration tables only, never test or early-stop data."""
    choices = {
        family: utilities.pick_weights(table, ids, compiled[family] if compiled else None)
        for family, table in tables["families"].items()
    }
    objectives = {method: mean_rows(tables["singles"][method], ids)["ndcg@10"]
                  for method in calibration.SINGLES}
    objectives.update({family: choice["selection_metrics"]["ndcg@10"]
                       for family, choice in choices.items()})
    method = max(objectives, key=objectives.get)
    return {
        "families": choices,
        "pipeline": {"method": method, "grid_index": choices[method]["grid_index"]
                     if method in choices else None, "objective": objectives[method]},
    }


def freeze_choices(output, tables, subsets, ids, plan_hash):
    compiled = {f: utilities.compile_table(t, ids) for f, t in tables["families"].items()}
    choices = {
        str(size): [select_subset(tables, row["selection_ids"], compiled)
                    for row in subsets[str(size)]] for size in SIZES
    }
    cv.save_json(output / "calibration_tables.json", tables)
    cv.save_json(output / "subset_choices.json", choices)
    files = ("analysis_plan.json", "subsets.json", "calibration_tables.json", "subset_choices.json")
    marker = {
        "plan_sha256": plan_hash, "choices_frozen_before_test_evaluation": True,
        "choices_frozen_before_holdout_summary": True,
        "artifact_sha256": {name: calibration.sha256(output / name) for name in files},
    }
    cv.save_json(output / "selection_complete.json", marker)
    return choices, marker


def verify_barrier(output, marker):
    require(read(output / "selection_complete.json") == marker
            and marker["choices_frozen_before_test_evaluation"] is True
            and marker["choices_frozen_before_holdout_summary"] is True
            and set(marker["artifact_sha256"]) == {
                "analysis_plan.json", "subsets.json", "calibration_tables.json",
                "subset_choices.json"}, "Incomplete frozen selection barrier")
    for name, digest in marker["artifact_sha256"].items():
        require(calibration.sha256(output / name) == digest, "Frozen selection artifact changed")
    require(marker["plan_sha256"] == marker["artifact_sha256"]["analysis_plan.json"]
            and read(output / "analysis_plan.json") == analysis_plan(), "Analysis plan changed")


def config_key(method, index=None):
    return method if index is None else f"{method}/{index}"


def evaluate_selected_test_configurations(output, marker, tables, choices, scores, groups, original):
    verify_barrier(output, marker)
    calibration.validate_scores(scores, groups)
    norms = calibration.normalized_scores(scores, groups)
    selected = set()
    for rows in choices.values():
        for row in rows:
            selected.update((f, c["grid_index"]) for f, c in row["families"].items())
    evaluated = {"configurations": {}, "equal_families": {}}
    for method, expert in calibration.SINGLES.items():
        metrics, rows = measure_main(scores[expert], groups)
        evaluated["configurations"][method] = {"metrics": metrics, "per_query": rows}
    for count, (family, index) in enumerate(sorted(selected), 1):
        weights = tables["families"][family]["grid"][index]["weights"]
        metrics, rows = measure_main(calibration.fuse(norms, groups, weights), groups)
        evaluated["configurations"][config_key(family, index)] = {
            "weights": weights, "metrics": metrics, "per_query": rows,
        }
        if count % 10 == 0:
            print(f"Evaluated {count}/{len(selected)} calibration-selected test configurations",
                  flush=True)
    for family, experts in calibration.FUSIONS.items():
        equal = {q: {cid: math.fsum(norms[e][q][cid] for e in experts) / len(experts)
                     for cid, _, _ in items} for q, items in groups.items()}
        metrics, rows = measure_main(equal, groups)
        evaluated["equal_families"][family] = {"metrics": metrics, "per_query": rows}
        index = tables["families"][family]["full_reference"]["grid_index"]
        for metric in METRICS:
            audit.close(evaluated["configurations"][config_key(family, index)]["metrics"][metric],
                        original["methods"][family]["test_metrics"][metric],
                        "Original full-32 test result")
            audit.close(metrics[metric], original["equal_weight_families"][family]["test_metrics"][metric],
                        "Original equal-weight test result")
    evaluated["selected_fusion_configuration_count"] = len(selected)
    return evaluated


def distribution(values):
    require(values and all(math.isfinite(v) for v in values), "Invalid descriptive distribution")
    return {
        "mean": statistics.mean(values),
        "sd_across_calibration_subsets": statistics.stdev(values) if len(values) > 1 else None,
        "descriptive_percentiles_2_5_97_5": np.quantile(
            values, [0.025, 0.975], method="linear").tolist(),
        "min": min(values), "max": max(values),
    }


def summarize(tables, choices, subsets, tests):
    families, pipeline = {}, {}
    for family, table in tables["families"].items():
        full = table["full_reference"]
        by_size = {}
        for size in SIZES:
            rows = []
            for part, chosen in zip(subsets[str(size)], choices[str(size)]):
                choice = chosen["families"][family]
                candidate = table["grid"][choice["grid_index"]]
                test = tests["configurations"][config_key(family, choice["grid_index"])]
                eq_test = tests["equal_families"][family]["metrics"]
                eq_selection = mean_rows(table["equal_per_query"], part["selection_ids"])
                heldout = part["holdout_ids"]
                actual_holdout = mean_rows(candidate["per_query"], heldout) if heldout else None
                equal_holdout = mean_rows(table["equal_per_query"], heldout) if heldout else None
                rows.append({
                    "weights": choice["weights"], "grid_index": choice["grid_index"],
                    "selection_metrics": choice["selection_metrics"],
                    "selection_gain_vs_equal": {
                        m: choice["selection_metrics"][m] - eq_selection[m] for m in METRICS},
                    "holdout_metrics": actual_holdout,
                    "holdout_gain_vs_equal": {m: actual_holdout[m] - equal_holdout[m] for m in METRICS}
                    if heldout else None,
                    "test_metrics": test["metrics"],
                    "test_gain_vs_equal": {m: test["metrics"][m] - eq_test[m] for m in METRICS},
                    "test_gain_vs_bm25": {
                        m: test["metrics"][m] - tests["configurations"]["bm25"]["metrics"][m]
                        for m in METRICS},
                })
            weights = [r["weights"] for r in rows]
            by_size[str(size)] = {
                "subset_count": len(rows), "calibration_holdout_size": N - size,
                "full_weight_match_rate": sum(w == full["weights"] for w in weights) / len(rows),
                "mean_weight_l1_distance_from_full": statistics.mean(
                    sum(abs(w[e] - full["weights"][e]) for e in table["experts"]) for w in weights),
                "weight_distribution": {e: {
                    **distribution([w[e] for w in weights]),
                    "zero_rate": sum(w[e] == 0 for w in weights) / len(rows),
                } for e in table["experts"]},
                "test_metrics": {m: distribution([r["test_metrics"][m] for r in rows]) for m in METRICS},
                "test_gain_vs_equal": {
                    m: distribution([r["test_gain_vs_equal"][m] for r in rows]) for m in METRICS},
                "test_gain_vs_bm25": {
                    m: distribution([r["test_gain_vs_bm25"][m] for r in rows]) for m in METRICS},
                "holdout_gain_vs_equal": {
                    m: distribution([r["holdout_gain_vs_equal"][m] for r in rows]) for m in METRICS}
                if size < N else None,
                "selection_optimism_vs_equal": {
                    m: statistics.mean(r["selection_gain_vs_equal"][m]
                                       - r["holdout_gain_vs_equal"][m] for r in rows)
                    for m in METRICS} if size < N else None,
                "rows": rows,
            }
        families[family] = {"full_reference": full, "by_size": by_size}
    for size in SIZES:
        rows = []
        for part, chosen in zip(subsets[str(size)], choices[str(size)]):
            choice, heldout = chosen["pipeline"], part["holdout_ids"]
            method, index = choice["method"], choice["grid_index"]
            selected_rows = (tables["singles"][method] if index is None
                             else tables["families"][method]["grid"][index]["per_query"])
            test = tests["configurations"][config_key(method, index)]
            holdout = mean_rows(selected_rows, heldout) if heldout else None
            bm25_holdout = mean_rows(tables["singles"]["bm25"], heldout) if heldout else None
            rows.append({
                "method": method, "grid_index": index, "test_metrics": test["metrics"],
                "test_gain_vs_bm25": {m: test["metrics"][m]
                                     - tests["configurations"]["bm25"]["metrics"][m] for m in METRICS},
                "holdout_gain_vs_bm25": {m: holdout[m] - bm25_holdout[m] for m in METRICS}
                if heldout else None,
            })
        counts = Counter(r["method"] for r in rows)
        pipeline[str(size)] = {
            "subset_count": len(rows),
            "method_frequencies": {m: {"count": counts[m], "rate": counts[m] / len(rows)}
                                   for m in METHODS},
            "test_metrics": {m: distribution([r["test_metrics"][m] for r in rows]) for m in METRICS},
            "test_gain_vs_bm25": {
                m: distribution([r["test_gain_vs_bm25"][m] for r in rows]) for m in METRICS},
            "holdout_gain_vs_bm25": {
                m: distribution([r["holdout_gain_vs_bm25"][m] for r in rows]) for m in METRICS}
            if size < N else None,
            "rows": rows,
        }
    return {"families": families, "pipeline_by_size": pipeline}


def write_csv(output, report):
    columns = ["scope", "size", "metric", "subset_count", "test_mean", "test_subset_sd",
               "test_percentile_2_5", "test_percentile_97_5", "test_gain_vs_bm25_mean",
               "holdout_gain_mean", "holdout_comparator"]
    with (output / "summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        scopes = {f: r["by_size"] for f, r in report["families"].items()}
        scopes["validation_selected_pipeline"] = report["pipeline_by_size"]
        for scope, by_size in scopes.items():
            for size, row in by_size.items():
                for metric in METRICS:
                    test = row["test_metrics"][metric]
                    holdout_name = ("holdout_gain_vs_bm25" if scope == "validation_selected_pipeline"
                                    else "holdout_gain_vs_equal")
                    holdout = row[holdout_name]
                    writer.writerow({
                        "scope": scope, "size": size, "metric": metric,
                        "subset_count": row["subset_count"], "test_mean": test["mean"],
                        "test_subset_sd": test["sd_across_calibration_subsets"],
                        "test_percentile_2_5": test["descriptive_percentiles_2_5_97_5"][0],
                        "test_percentile_97_5": test["descriptive_percentiles_2_5_97_5"][1],
                        "test_gain_vs_bm25_mean": row["test_gain_vs_bm25"][metric]["mean"],
                        "holdout_gain_mean": holdout[metric]["mean"] if holdout else None,
                        "holdout_comparator": "bm25" if scope == "validation_selected_pipeline" else "equal",
                    })


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=audit.DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=audit.RESULTS)
    parser.add_argument("--prior_audit", type=Path, default=audit.DEFAULT_OUTPUT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite existing results")
    start = time.perf_counter()
    original, _, hashes, paths, source_hashes, epochs = inputs.verify_inputs(
        args.source_dir, args.data_root, args.prior_audit)
    records, groups, _, _, _, _ = audit.audit_inputs(args.source_dir, args.data_root)
    ids = list(groups["calibration"])
    subsets = make_subsets(ids)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv.save_json(args.output_dir / "analysis_plan.json", analysis_plan())
    cv.save_json(args.output_dir / "subsets.json", subsets)
    plan_hash = calibration.sha256(args.output_dir / "analysis_plan.json")
    tables = build_tables(records["fold_1/calibration_scores.json"]["scores"],
                          groups["calibration"], records["fold_1/calibration.json"])
    choices, marker = freeze_choices(args.output_dir, tables, subsets, ids, plan_hash)
    require(choices["32"][0]["pipeline"]["method"] == original["selection"]["method"],
            "Original full-32 pipeline selection differs")
    verify_barrier(args.output_dir, marker)
    print("All 2401 subset choices frozen; evaluating fixed test and calibration holdouts.", flush=True)
    tests = evaluate_selected_test_configurations(
        args.output_dir, marker, tables, choices, records["fold_1/test_scores.json"]["scores"],
        groups["test"], original)
    report = summarize(tables, choices, subsets, tests)
    verify_barrier(args.output_dir, marker)
    require(hashes == {name: calibration.sha256(path) for name, path in paths.items()},
            "Original artifact changed during computation")
    final_inputs = audit.audit_inputs(args.source_dir, args.data_root)
    require(final_inputs[5] == source_hashes, "Original pair/cache source changed")
    modules = (sys.modules[__name__], inputs, audit, audit.runner, cv, calibration,
               cv.evaluation, utilities, utilities.diagnosis)
    report.update(
        complete=True, analysis_plan=analysis_plan(), plan_sha256=plan_hash,
        calibration_query_ids=ids, test_query_count=160, early_stop_query_count=32,
        run_id=original["provenance"]["run_id"], source_files_unchanged=True,
        early_stop_calibration_roles_disjoint=True, checkpoint_bytes_verified=False,
        server_access_performed=False, training_performed=False,
        total_subset_evaluations=2401,
        selected_test_fusion_configuration_count=tests["selected_fusion_configuration_count"],
        input_sha256=hashes, input_paths={n: str(p.resolve()) for n, p in paths.items()},
        original_source_sha256=source_hashes, epoch_checks=epochs,
        code_sha256={str(Path(m.__file__).resolve()): calibration.sha256(Path(m.__file__)) for m in modules},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "test_evaluations.json", tests)
    cv.save_json(args.output_dir / "analysis.json", report)
    write_csv(args.output_dir, report)
    outputs = ("analysis_plan.json", "subsets.json", "calibration_tables.json",
               "subset_choices.json", "selection_complete.json", "test_evaluations.json",
               "analysis.json", "summary.csv")
    cv.save_json(args.output_dir / "complete.json", {
        "complete": True, "source_files_unchanged": True,
        "output_sha256": {name: calibration.sha256(args.output_dir / name) for name in outputs},
    })
    for size in SIZES:
        row = report["pipeline_by_size"][str(size)]
        print(f"Size {size}: test MAP={row['test_metrics']['map']['mean']:.6f}, "
              f"NDCG@10={row['test_metrics']['ndcg@10']['mean']:.6f}", flush=True)
    print(f"Saved: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
