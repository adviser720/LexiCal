"""Compare frozen LeCaRDv2 fusion weights with true arithmetic equal weights."""

from __future__ import annotations

import argparse
import csv
import platform
from pathlib import Path
import statistics
import sys
import time

import numpy as np

import analyze_lexical_equal_weight as lexical


cv, audit, shared = lexical.cv, lexical.audit, lexical.shared
read, require = lexical.read, lexical.require
FAMILIES, METRICS, ARMS = lexical.FAMILIES, lexical.METRICS, lexical.ARMS
REPETITIONS, SEED = 20000, 42
RESULTS = lexical.evidence.RESULTS
DEFAULT_OUTPUT = RESULTS / "lecardv2_equal_weight_20261115"
SOURCE_REPORT = "lecardv2_tie_fixed_recalibrated_20261111.json"
SOURCE_REPORT_SHA256 = "49224ee95e5380c67c6038ffb378d3cb464767051e89f0a39580503349efac9a"


def analysis_plan():
    return {
        "experiment": "LeCaRDv2 fixed-expert calibrated versus equal-weight fusion",
        "families": {
            name: {"source_method": f"fusion_bm25_{suffix}", "experts": ["bm25", *extras]}
            for name, (suffix, extras, _) in FAMILIES.items()
        },
        "arms": list(ARMS), "metrics": list(METRICS), "test_count": 12,
        "validation_query_count": 64, "test_query_count": 160,
        "calibration": "Reuse original validation-only NDCG@10 weights on the 0.05 "
                       "grid. Reproduce every validation grid entry before evaluating "
                       "the frozen test contrast. No test grid or family reselection.",
        "lexical_backbone": "BM25 fixed in all arms; no lexical-backbone selection.",
        "equal_weights": "math.fsum(per-query minmax expert scores) / expert count; "
                         "exact 1/2 or 1/3, never rounded onto the calibration grid.",
        "calibrated_arithmetic": "Unchanged original two-/three-expert fusion helper.",
        "normalization": "Same per-query minmax in both arms; range <=1e-12 becomes zero.",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "metric_protocol": {"map": "relevance > 0", "ndcg_gain": "2**relevance - 1",
                            "aggregation": "Arithmetic mean of 160 test queries"},
        "selection_barrier": "Save/hash the original weights and analysis plan before "
                             "computing new test contrasts.",
        "test": "Two-sided paired query sign-flip randomization",
        "statistic": "Arithmetic query mean of calibrated minus equal-weight metric",
        "permutations": REPETITIONS, "resampling_seed": SEED,
        "monte_carlo_correction": "(extreme+1)/(permutations+1)",
        "multiplicity": "Holm across all three families and four metrics (12 tests); "
                        "not a correction across all prior adaptive study decisions.",
        "alpha": 0.05, "bootstrap_repetitions": REPETITIONS,
        "bootstrap": "Paired resampling of the 160 fixed test queries; unadjusted "
                     "linear 2.5/97.5 percentile intervals for the mean difference.",
        "training_performed": False, "recalibration_performed": False,
        "checkpoint_training_isolation_verified": False,
        "limitations": [
            "Cache/pair ID disjointness does not establish actual checkpoint training "
            "isolation, pretraining isolation, or separation of early stopping and calibration.",
            "Model bytes and original training artifacts are unavailable to this analysis. "
            "The checkpoint path in cache metadata is a declaration, not a verified fingerprint.",
            "Conditional on fixed cached predictions and weights and query-level "
            "exchangeability. Intervals do not include refitting or recalibration uncertainty.",
            "One cached split/model, not five folds or multiple training seeds. No invented "
            "mean-plus/minus-seed-SD estimates.",
            "Exploratory follow-up after earlier descriptive results and LeCaRD analyses; "
            "not an independent confirmatory evaluation of a new method.",
            "This isolates weight choice within fixed families, not the benefit of "
            "backbone/subset selection, label architecture, or algorithmic novelty.",
            "Failure to reject does not establish equivalence or noninferiority.",
            "Candidate-pool ranking only, not full-corpus retrieval.",
            "Runtime evaluator bytes differ from the source report's recorded evaluator. "
            "All original validation-grid metrics and frozen test metrics must reproduce; "
            "do not claim original evaluator byte identity.",
        ],
    }


def read_inputs(root):
    paths = {
        "source_report": root / SOURCE_REPORT,
        "score_cache": root / "lecardv2_expert_router_score_cache.json",
        "historical_results": root / "lecardv2_dense_lse_fusion.json",
        **{f"{split}_pairs": root / f"{split}_pairs.jsonl" for split in ("train", "val", "test")},
    }
    hashes = {name: cv.calibration.sha256(path) for name, path in paths.items()}
    require(hashes["source_report"] == SOURCE_REPORT_SHA256, "Original source report changed")
    source, cache = read(paths["source_report"]), read(paths["score_cache"])
    require(source["mode"] == "cached_recalibration"
            and source["metadata"]["alpha_step"] == 0.05
            and source["metadata"]["tie_policy"] == cv.evaluation.SCORE_TIE_POLICY
            and source["selection"]["metric"] == "ndcg@10"
            and source["selection"]["uses_test_results"] is False
            and source["metadata"]["checkpoint_training_isolation_verified"] is False,
            "Original evaluation/selection policy differs")
    recorded = source["metadata"]["sources"]
    for name in ("score_cache", "historical_results", "val_pairs", "test_pairs"):
        require(hashes[name] == recorded[name]["sha256"], f"Recorded source changed: {name}")
    require(recorded["recalibration_script"]["sha256"]
            == cv.calibration.sha256(Path(cv.calibration.__file__)),
            "Original calibration helper byte identity differs")
    groups = {split: cv.calibration.load_pairs(paths[f"{split}_pairs"])
              for split in ("train", "val", "test")}
    counts = cv.calibration.validate_split_ids(cache, groups)
    require(counts == source["metadata"]["split_query_counts"]
            == {"train": 576, "val": 64, "test": 160}, "Split query coverage differs")
    for split in groups:
        cv.calibration.validate_scores(cache["splits"][split], groups[split])
        if split != "train":
            summary = cv.calibration.split_summary(groups[split])
            summary["relevance_counts"] = {str(k): v for k, v in summary["relevance_counts"].items()}
            audit.compare_tree(summary, source["splits"][split], f"original qrels/{split}")
    require(sum(counts.values()) == 800, "Expected all 800 distinct query IDs")
    return source, cache, groups, hashes, paths


def verify_original_weights(source, val_scores, val_groups):
    require(len(val_groups) == 64, "Expected original 64 validation queries")
    cv.calibration.validate_scores(val_scores, val_groups)
    norms = cv.calibration.normalized_scores(val_scores, val_groups)
    choices = {}
    for family, (suffix, extras, _) in FAMILIES.items():
        method, experts = f"fusion_bm25_{suffix}", ("bm25", *extras)
        original = source[method]
        grid = list(cv.calibration.weight_grid(experts, 0.05))
        curve = original["validation_grid"]
        require(len(curve) == len(grid) == (21 if len(experts) == 2 else 231)
                and [row["weights"] for row in curve] == grid, "Original weight grid differs")
        best = None
        for weights, entry in zip(grid, curve):
            score_map = cv.calibration.fuse(norms, val_groups, weights)
            metrics = cv.evaluation.evaluate_score_maps(score_map, val_groups, list(val_groups))
            audit.compare_tree(metrics, entry["val_metrics"], f"original val grid/{method}")
            if best is None or metrics["ndcg@10"] > best["val_metrics"]["ndcg@10"]:
                best = {"weights": weights, "val_metrics": metrics}
        require(best["weights"] == original["cache_weights"],
                "Original weights are not the first validation-only maximum")
        metrics, rows = cv.calibration.measure(
            cv.calibration.fuse(norms, val_groups, best["weights"]), val_groups)
        audit.compare_tree(metrics, original["val_metrics"], f"original val mean/{method}")
        audit.compare_tree(rows, original["val_per_query_metrics"], f"original val queries/{method}")
        choices[family] = {"experts": list(experts), "source_method": method,
                           "weights": dict(original["cache_weights"]),
                           "validation_grid_count": len(grid),
                           "validation_metrics_reproduced": True}
    return choices


def compute_report(source, scores, groups, choices, plan):
    require(plan == analysis_plan(), "Changed fixed 12-comparison plan")
    require(len(groups) == 160 and list(choices) == list(FAMILIES), "Incomplete test/family coverage")
    queries, results, summary = list(groups), {}, {}
    for family, (suffix, extras, _) in FAMILIES.items():
        choice, experts = choices[family], ("bm25", *extras)
        require(choice["experts"] == list(experts)
                and choice["source_method"] == f"fusion_bm25_{suffix}"
                and choice["weights"] == source[choice["source_method"]]["cache_weights"],
                "Frozen original choice differs")
        evaluated = lexical.evaluate_family(scores, groups, experts, choice["weights"])
        original = source[choice["source_method"]]
        audit.compare_tree(evaluated["calibrated"]["test_metrics"], original["test_metrics"],
                           f"original test mean/{family}")
        audit.compare_tree(evaluated["calibrated"]["test_per_query_metrics"],
                           original["test_per_query_metrics"], f"original test queries/{family}")
        results[family] = {"experts": list(experts), "source_method": choice["source_method"],
                           "arms": evaluated}
        summary[family] = {
            arm: {m: statistics.mean(data["test_per_query_metrics"][q][m] for q in queries)
                  for m in METRICS} for arm, data in evaluated.items()
        }
    tests = []
    for family in FAMILIES:
        arms = results[family]["arms"]
        for metric in METRICS:
            row = shared.paired_analysis(
                [arms["equal_weight"]["test_per_query_metrics"][q][metric] for q in queries],
                [arms["calibrated"]["test_per_query_metrics"][q][metric] for q in queries],
                [1] * len(queries), REPETITIONS, REPETITIONS, SEED)
            baseline, target = row.pop("baseline_fold_mean"), row.pop("target_fold_mean")
            delta = row.pop("delta_fold_mean")
            row.pop("fold_differences")
            audit.close(baseline, summary[family]["equal_weight"][metric], "equal query mean")
            audit.close(target, summary[family]["calibrated"][metric], "calibrated query mean")
            row.update(family=family, metric=metric, baseline="equal_weight", target="calibrated",
                       baseline_query_mean=baseline, target_query_mean=target,
                       delta_query_mean=delta, relative_change_percent=100 * delta / baseline)
            tests.append(row)
    require(len(tests) == plan["test_count"], "Incorrect multiplicity family")
    for row, adjusted in zip(tests, shared.holm_adjust([r["p_raw"] for r in tests])):
        row.update(p_holm=adjusted, reject_after_holm=adjusted < plan["alpha"])
        row["decision"] = (
            "calibrated_higher" if row["reject_after_holm"] and row["delta_query_mean"] > 0
            else "calibrated_lower" if row["reject_after_holm"] else "not_rejected")
    return {"query_ids": queries, "summary": summary, "families": results, "tests": tests}


def verify_barrier(output, choices, plan_hash):
    marker = read(output / "selection_complete.json")
    require(marker["analysis_plan_sha256"] == plan_hash
            and marker["weights_verified_before_test_contrasts"] is True
            and marker["frozen_choices_sha256"] == cv.calibration.sha256(output / "frozen_choices.json")
            and read(output / "frozen_choices.json") == choices
            and cv.calibration.sha256(output / "analysis_plan.json") == plan_hash,
            "Frozen choices or analysis plan changed")


def write_csv(output, report):
    with (output / "comparison.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["family", "arm", *METRICS])
        writer.writeheader()
        for family, arms in report["summary"].items():
            for arm, metrics in arms.items():
                writer.writerow({"family": family, "arm": arm, **metrics})
    columns = ["family", "metric", "baseline_query_mean", "target_query_mean", "delta_query_mean",
               "relative_change_percent", "ci95_lower", "ci95_upper", "p_raw", "p_holm", "decision"]
    with (output / "paired_tests.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for row in report["tests"]:
            writer.writerow({**{k: row[k] for k in columns if k not in ("ci95_lower", "ci95_upper")},
                             "ci95_lower": row["conditional_ci95"][0],
                             "ci95_upper": row["conditional_ci95"][1]})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_root", type=Path, default=RESULTS)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing analysis")
    start = time.perf_counter()
    source, cache, groups, hashes, paths = read_inputs(args.source_root)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv.save_json(args.output_dir / "analysis_plan.json", analysis_plan())
    plan_hash = cv.calibration.sha256(args.output_dir / "analysis_plan.json")
    choices = verify_original_weights(source, cache["splits"]["val"], groups["val"])
    cv.save_json(args.output_dir / "frozen_choices.json", choices)
    cv.save_json(args.output_dir / "selection_complete.json", {
        "analysis_plan_sha256": plan_hash, "weights_verified_before_test_contrasts": True,
        "frozen_choices_sha256": cv.calibration.sha256(args.output_dir / "frozen_choices.json"),
    })
    verify_barrier(args.output_dir, choices, plan_hash)
    print("All original validation grids/weights reproduced and frozen; evaluating fixed test contrasts.",
          flush=True)
    report = compute_report(source, cache["splits"]["test"], groups["test"], choices,
                            read(args.output_dir / "analysis_plan.json"))
    verify_barrier(args.output_dir, choices, plan_hash)
    require(hashes == {name: cv.calibration.sha256(path) for name, path in paths.items()},
            "Source file changed during computation")
    report.update(
        complete=True, cache_comparison_checks_passed=True, analysis_plan=analysis_plan(),
        analysis_plan_sha256=plan_hash, input_sha256=hashes,
        input_paths={name: str(path.resolve()) for name, path in paths.items()},
        checkpoint_training_isolation_verified=False, declared_cache_model=cache["meta"],
        validation_query_count=64, test_query_count=160,
        runtime_evaluator_matches_recorded_bytes=(
            cv.calibration.sha256(Path(cv.evaluation.__file__))
            == source["metadata"]["sources"]["evaluator"]["sha256"]),
        original_validation_and_test_metrics_reproduced=True,
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], lexical, audit, shared, cv,
                               cv.calibration, cv.evaluation, lexical.sources.randomization)},
        software={"python": platform.python_version(), "numpy": np.__version__},
        elapsed_seconds=time.perf_counter() - start,
    )
    cv.save_json(args.output_dir / "analysis.json", report)
    write_csv(args.output_dir, report)
    cv.save_json(args.output_dir / "complete.json", {
        name: cv.calibration.sha256(args.output_dir / name) for name in (
            "analysis_plan.json", "frozen_choices.json", "selection_complete.json",
            "analysis.json", "comparison.csv", "paired_tests.csv")
    })
    for family, arms in report["summary"].items():
        for arm, metrics in arms.items():
            print(f"{family}/{arm}: " + "; ".join(f"{m}={metrics[m]:.9f}" for m in METRICS),
                  flush=True)
    for row in report["tests"]:
        print(f"{row['family']}/{row['metric']}: delta={row['delta_query_mean']:+.9f}; "
              f"p_raw={row['p_raw']:.9f}; p_Holm={row['p_holm']:.9f}; {row['decision']}",
              flush=True)
    print(f"Elapsed: {report['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
