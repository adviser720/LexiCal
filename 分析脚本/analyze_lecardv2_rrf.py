"""Compare cached RRF with audited score fusion; calibration-only choices, no training."""

from __future__ import annotations

import argparse
import copy
import csv
import math
from pathlib import Path

import summarize_lecardv2_seed_repeats as summary


audit, calibration = summary.audit, summary.audit.calibration
SEEDS = summary.SEEDS
FAMILIES = audit.runner.FUSIONS
METHODS = summary.METHODS
PIPELINE = summary.PIPELINE
ARMS = ("calibrated_score", "equal_score", "rrf_fixed60", "rrf_calibrated_k")
K_GRID = (10, 20, 40, 60, 80, 100)
FIXED_K = 60
OBJECTIVE = "ndcg@10"
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_rrf_20261118"


def rank_maps(scores, groups):
    """Use raw-score ranks, never relevance, to break expert-score ties."""
    audit.require(set(scores) == set(calibration.EXPERTS), "Unexpected expert coverage")
    calibration.validate_scores(scores, groups)
    return {
        expert: {
            q: {cid: rank for rank, (cid, _, _) in enumerate(
                audit.independent_rank(scores[expert][q], items), 1)}
            for q, items in groups.items()
        }
        for expert in calibration.EXPERTS
    }


def fuse_rrf(ranks, groups, experts, k):
    audit.require(type(k) is int and k >= 0, "RRF k must be a nonnegative integer")
    audit.require(experts and len(set(experts)) == len(experts)
                  and set(experts) <= set(calibration.EXPERTS), "Invalid RRF expert family")
    return {
        q: {cid: math.fsum(1.0 / (k + ranks[e][q][cid]) for e in experts)
            for cid, _, _ in items}
        for q, items in groups.items()
    }


def equal_scores(norms, groups, experts):
    return {
        q: {cid: math.fsum(norms[e][q][cid] for e in experts) / len(experts)
            for cid, _, _ in items}
        for q, items in groups.items()
    }


def measured(scores, groups, role, independent=False):
    metrics, per_query = calibration.measure(scores, groups)
    if independent:
        for q, items in groups.items():
            expected = audit.independent_metrics(scores[q], items)
            for metric in audit.METRICS:
                audit.close(per_query[q][metric], expected[metric],
                            f"Independent RRF metric/{q}/{metric}")
    return {f"{role}_metrics": metrics, f"{role}_per_query_metrics": per_query}


def pick_method(methods):
    selected = max(METHODS, key=lambda name: methods[name]["val_metrics"][OBJECTIVE])
    return {"method": selected, "metric": OBJECTIVE,
            "val_metric_value": methods[selected]["val_metrics"][OBJECTIVE],
            "uses_test_results": False}


def calibrate_choices(scores, groups, original_calibration):
    """No test scores, test metrics or test labels can enter this function."""
    ranks = rank_maps(scores, groups)
    norms = calibration.normalized_scores(scores, groups)
    linear = copy.deepcopy(original_calibration["methods"])
    audit.require(set(linear) == set(METHODS), "Original calibration method coverage differs")
    for row in linear.values():
        audit.require(not any(key.startswith("test") for key in row),
                      "Test record passed into calibration")
    arms = {"calibrated_score": {"methods": linear, "selection": pick_method(linear)}}
    audit.compare_tree(arms["calibrated_score"]["selection"]["method"],
                       original_calibration["selection"]["method"], "Original method selection")
    for arm in ARMS[1:]:
        methods = {
            name: measured(scores[expert], groups, "val")
            for name, expert in audit.runner.SINGLES.items()
        }
        for name, experts in FAMILIES.items():
            if arm == "equal_score":
                methods[name] = measured(equal_scores(norms, groups, experts), groups, "val")
                methods[name]["weights"] = {e: 1 / len(experts) for e in experts}
                continue
            grid = []
            for k in ((FIXED_K,) if arm == "rrf_fixed60" else K_GRID):
                row = measured(fuse_rrf(ranks, groups, experts, k), groups, "val")
                grid.append({"k": k, "val_metrics": row["val_metrics"]})
            best = max(grid, key=lambda entry: entry["val_metrics"][OBJECTIVE])
            methods[name] = {
                **measured(fuse_rrf(ranks, groups, experts, best["k"]), groups, "val"),
                "k": best["k"], "experts": list(experts), "validation_grid": grid,
                "exact_best_grid_tie_count": sum(
                    row["val_metrics"][OBJECTIVE] == best["val_metrics"][OBJECTIVE]
                    for row in grid),
            }
        arms[arm] = {"methods": methods, "selection": pick_method(methods)}
    return arms


def evaluate_choices(choices, scores, groups):
    ranks = rank_maps(scores, groups)
    norms = calibration.normalized_scores(scores, groups)
    evaluated = copy.deepcopy(choices)
    audit.require(set(evaluated) == set(ARMS), "Frozen arm coverage differs")
    for arm, record in evaluated.items():
        audit.require(set(record["methods"]) == set(METHODS), "Frozen method coverage differs")
        for name, row in record["methods"].items():
            if name in audit.runner.SINGLES:
                values = scores[audit.runner.SINGLES[name]]
            elif arm == "calibrated_score":
                values = calibration.fuse(norms, groups, row["cache_weights"])
            elif arm == "equal_score":
                values = equal_scores(norms, groups, FAMILIES[name])
            else:
                audit.require(row["experts"] == list(FAMILIES[name])
                              and row["k"] in ((FIXED_K,) if arm == "rrf_fixed60" else K_GRID),
                              "Frozen RRF configuration outside planned options")
                values = fuse_rrf(ranks, groups, FAMILIES[name], row["k"])
            row.update(measured(values, groups, "test", independent=arm.startswith("rrf")))
        selected = record["selection"]["method"]
        audit.require(selected == pick_method(record["methods"])["method"],
                      "Frozen method selection differs from calibration")
        record["methods"][PIPELINE] = copy.deepcopy(record["methods"][selected])
    return evaluated


def verify_barrier(output, expected):
    actual = {name: calibration.sha256(output / name) for name in expected}
    audit.require(actual == expected, "Frozen plan, choices or selection marker changed")
    marker = audit.read(output / "selection_complete.json")
    audit.require(marker["choices_sha256"] == expected["frozen_choices.json"]
                  and marker["plan_sha256"] == expected["analysis_plan.json"]
                  and marker["frozen_before_new_test_evaluation"] is True,
                  "Selection barrier is inconsistent")


def input_paths():
    paths = {
        f"plan/{name}": summary.repeats.DEFAULT_OUTPUT / name
        for name in ("plan.json", "plan_complete.json")
    }
    paths.update({f"original/{name}": audit.RESULTS / name
                  for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl")})
    paths["original/score_cache"] = audit.RESULTS / "lecardv2_expert_router_score_cache.json"
    paths["original/reference_split"] = audit.RELEASE / "reference_split.json"
    for seed in SEEDS:
        paths.update({f"seed{seed}/{name}": summary.SOURCES[seed] / name for name in audit.FILES})
        paths[f"seed{seed}/audit.json"] = summary.PROOFS[seed]
    modules = (summary, summary.repeat, audit, summary.repeats, audit.runner,
               audit.cv, calibration, audit.runner.evaluation)
    paths.update({f"code/{Path(m.__file__).name}": Path(m.__file__) for m in modules})
    paths.update({f"release/{name}": audit.RELEASE / name for name in audit.runner.CODE_FILES})
    paths["code/analyze_lecardv2_rrf.py"] = Path(__file__)
    return paths


def fingerprint(paths):
    return {name: calibration.sha256(path) for name, path in paths.items()}


def prepare_inputs(paths, hashes):
    plan = audit.read(paths["plan/plan.json"])
    marker = audit.read(paths["plan/plan_complete.json"])
    audit.require(marker["plan_sha256"] == hashes["plan/plan.json"]
                  and marker["code_sha256"] == calibration.sha256(Path(summary.repeats.__file__)),
                  "Original seed plan changed")
    audit.require(plan == summary.repeats.prepare_plan(
        audit.DEFAULT_SOURCE, audit.RESULTS, audit.DEFAULT_OUTPUT),
        "Original seed plan no longer reproduces")
    audit.require(all(hashes[f"original/{name}"] == digest
                      for name, digest in plan["original_source_sha256"].items()),
                  "Original data/cache/reference changed")
    reference = audit.read(summary.SOURCES[42] / "manifest.json")
    original = {}
    for seed in SEEDS:
        original[seed], _, _ = summary.load_audited_run(
            summary.SOURCES[seed], summary.PROOFS[seed], seed, plan, reference)
    summary.compute_summary(original)
    return reference, original


def check_score_identity(seed, record, original):
    audit.compare_tree(record["identity"], {
        "provenance": original[seed]["provenance"],
        "checkpoint_sha256": original[seed]["training"]["checkpoint_sha256"],
    }, f"Seed {seed} score identity")


def aggregate(per_seed, queries):
    audit.require(set(per_seed) == {str(seed) for seed in SEEDS}, "Expected all three planned seeds")
    tables = {}
    for arm in ARMS:
        tables[arm] = {
            name: {
                metric: summary.summarize_values([
                    summary.validate_metrics(per_seed[str(seed)][arm]["methods"][name],
                                             queries, f"{seed}/{arm}/{name}")[metric]
                    for seed in SEEDS])
                for metric in audit.METRICS
            }
            for name in (*METHODS, PIPELINE)
        }
    differences = {}
    for rrf in ARMS[2:]:
        for baseline in ARMS[:2]:
            differences[f"{rrf}_minus_{baseline}"] = {
                name: {
                    metric: summary.summarize_values([
                        per_seed[str(seed)][rrf]["methods"][name]["test_metrics"][metric]
                        - per_seed[str(seed)][baseline]["methods"][name]["test_metrics"][metric]
                        for seed in SEEDS])
                    for metric in audit.METRICS
                }
                for name in (*FAMILIES, PIPELINE)
            }
    return tables, differences


def write_tables(output, tables, per_seed):
    with (output / "summary.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("arm", "method", "metric", "mean", "sample_sd", "min", "max"))
        for arm, methods in tables.items():
            for name, metrics in methods.items():
                for metric, row in metrics.items():
                    writer.writerow((arm, name, metric, *(row[k] for k in (
                        "mean", "sample_sd", "min", "max"))))
    with (output / "seed_metrics.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("seed", "arm", "method", "selected_method", "k", *audit.METRICS))
        for seed, arms in per_seed.items():
            for arm, record in arms.items():
                for name, row in record["methods"].items():
                    writer.writerow((seed, arm, name, record["selection"]["method"],
                                     row.get("k", ""), *(row["test_metrics"][m]
                                                        for m in audit.METRICS)))


def run_analysis(output):
    output = Path(output).resolve()
    audit.require(not output.exists(), "Refusing to overwrite an existing RRF analysis")
    protected = (audit.RELEASE, *summary.SOURCES.values())
    audit.require(all(p.resolve() not in output.parents for p in protected),
                  "Output must not be inside a frozen release or source directory")
    paths = input_paths()
    hashes = fingerprint(paths)
    reference, original = prepare_inputs(paths, hashes)
    output.mkdir(parents=True, exist_ok=False)
    plan = {
        "protocol": audit.runner.PROTOCOL, "experiment": "cached_equal_weight_rrf_v1",
        "training_seeds": list(SEEDS), "batch_size": 96, "arms": list(ARMS),
        "rrf_formula": "sum_e 1/(k + rank_e); all candidates; rank starts at 1; equal weights",
        "rrf_k_grid": list(K_GRID), "fixed_k": FIXED_K, "calibration_metric": OBJECTIVE,
        "families": {name: list(experts) for name, experts in FAMILIES.items()},
        "pipeline_method_order": list(METHODS),
        "configuration_tie_rule": "First exact maximum in stated k/method order",
        "ranking_tie_rule": "Score descending; numeric ID suffix ascending; then full ID",
        "no_score_rounding": True, "no_rank_truncation": True,
        "role_query_ids": reference["fold"]["roles"],
        "input_sha256": hashes, "input_paths": {name: str(p.resolve()) for name, p in paths.items()},
        "old_test_results_already_known": True,
        "exploratory_not_preregistered_or_independent_confirmation": True,
        "selection_only_calibration": True,
        "inference": "Descriptive sample SD across 3 means; no significance/equivalence tests",
        "limitations": [
            "Same 160 test queries across seeds; not 480 independent queries.",
            "One fixed candidate pool and split; not full-corpus retrieval.",
            "Discrete/constant Charge scores acquire ID-based ranks under this tie policy.",
            "RRF weights fixed equal; linear calibration permits zero weights.",
            "RRF family selection may drop an expert but within-family RRF cannot set its weight to zero.",
            "Local checkpoint bytes and original encoder inference are not independently verified.",
            "No backbone selection, new training, test grid or cross-dataset RRF experiment.",
        ],
    }
    audit.cv.save_json(output / "analysis_plan.json", plan)
    val_all = calibration.load_pairs(paths["original/val_pairs.jsonl"])
    val_groups = {q: val_all[q] for q in reference["fold"]["roles"]["calibration"]}
    choices = {}
    for seed in SEEDS:
        cache = audit.read(paths[f"seed{seed}/fold_1/calibration_scores.json"])
        check_score_identity(seed, cache, original)
        original_cal = audit.read(paths[f"seed{seed}/fold_1/calibration.json"])
        choices[str(seed)] = {
            "identity": original_cal["identity"],
            "arms": calibrate_choices(cache["scores"], val_groups, original_cal),
        }
    audit.require(fingerprint(paths) == hashes, "Inputs changed before freezing choices")
    audit.cv.save_json(output / "frozen_choices.json", choices)
    audit.cv.save_json(output / "selection_complete.json", {
        "choices_sha256": calibration.sha256(output / "frozen_choices.json"),
        "plan_sha256": calibration.sha256(output / "analysis_plan.json"),
        "frozen_before_new_test_evaluation": True, "old_test_results_already_known": True,
    })
    barrier = {name: calibration.sha256(output / name) for name in (
        "analysis_plan.json", "frozen_choices.json", "selection_complete.json")}
    verify_barrier(output, barrier)
    print("All calibration-only RRF and equal-score choices saved; starting frozen test evaluation.",
          flush=True)
    frozen = audit.read(output / "frozen_choices.json")
    test_all = calibration.load_pairs(paths["original/test_pairs.jsonl"])
    queries = reference["fold"]["roles"]["test"]
    test_groups = {q: test_all[q] for q in queries}
    audit.require(len(queries) == len(set(queries)) == 160
                  and not set(queries) & set(val_groups), "Invalid test/calibration query roles")
    per_seed = {}
    for seed in SEEDS:
        verify_barrier(output, barrier)
        cache = audit.read(paths[f"seed{seed}/fold_1/test_scores.json"])
        check_score_identity(seed, cache, original)
        per_seed[str(seed)] = evaluate_choices(frozen[str(seed)]["arms"], cache["scores"], test_groups)
        for name in METHODS:
            for key in ("test_metrics", "test_per_query_metrics"):
                audit.compare_tree(per_seed[str(seed)]["calibrated_score"]["methods"][name][key],
                                   original[seed]["methods"][name][key],
                                   f"Seed {seed} original score fusion/{name}/{key}")
        for name in FAMILIES:
            for key in ("test_metrics", "test_per_query_metrics"):
                audit.compare_tree(per_seed[str(seed)]["equal_score"]["methods"][name][key],
                                   original[seed]["equal_weight_families"][name][key],
                                   f"Seed {seed} original equal fusion/{name}/{key}")
        print(f"Seed {seed} complete; frozen family choices: " + str({
            arm: per_seed[str(seed)][arm]["selection"]["method"] for arm in ARMS}), flush=True)
    tables, differences = aggregate(per_seed, queries)
    verify_barrier(output, barrier)
    audit.require(fingerprint(paths) == hashes, "Inputs or code changed during RRF analysis")
    report = {
        "complete": True, "training_seeds": list(SEEDS), "batch_size": 96,
        "test_query_ids": queries, "unique_test_query_count": 160,
        "summary": tables, "differences": differences, "per_seed": per_seed,
        "barrier_sha256": barrier, "input_sha256": hashes,
        "input_paths": plan["input_paths"], "limitations": plan["limitations"],
        "old_test_results_already_known": True,
        "exploratory_not_independent_confirmation": True,
        "training_performed": False, "server_access_performed": False,
        "test_selection_performed": False, "statistical_tests_performed": False,
        "original_score_and_equal_fusion_metrics_reproduced": True,
        "independent_rrf_metric_checks_passed": True,
        "sample_sd_definition": "ddof=1 across all 3 planned seed means; not a confidence interval",
    }
    audit.cv.save_json(output / "analysis.json", report)
    write_tables(output, tables, per_seed)
    audit.cv.save_json(output / "complete.json", {
        "complete": True, "sources_unchanged": True, "frozen_choices_unchanged": True,
        "artifact_sha256": {name: calibration.sha256(output / name) for name in (
            *barrier, "analysis.json", "summary.csv", "seed_metrics.csv")},
    })
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT,
                        help="New directory only; no overwrite or resume")
    args = parser.parse_args(argv)
    report = run_analysis(args.output_dir)
    for arm in ARMS:
        print(arm)
        for name in (*FAMILIES, PIPELINE):
            print("  " + name + ": " + "; ".join(
                f"{metric}={row['mean']:.6f} +/- {row['sample_sd']:.6f}"
                for metric, row in report["summary"][arm][name].items()))
    print(f"Saved: {args.output_dir}")


if __name__ == "__main__":
    main()
