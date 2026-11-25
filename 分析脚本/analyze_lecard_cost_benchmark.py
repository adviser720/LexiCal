"""Audit copied server cost artifacts without loading a model or changing inputs."""

from __future__ import annotations

import argparse
import math
from pathlib import Path, PurePosixPath
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "lecard_cost_benchmark_20261120"
RESULTS = ROOT / "待核查结果"
sys.path.insert(0, str(PACKAGE))
import run_lecard_cost_benchmark as bench
import run_lecard_nested_cv as cv


METRICS = cv.calibration.MAIN_METRICS
GIB = 1024 ** 3
DEFAULT_INPUT = RESULTS / "lecard_cost_benchmark_20261120"
DEFAULT_RUN = RESULTS / "lecard_fixed_split_seed43_20261119"
DEFAULT_OUTPUT = RESULTS / "lecard_cost_benchmark_analysis_20261121"


def close(actual, expected, label):
    bench.require(
        not isinstance(actual, bool) and isinstance(actual, (int, float))
        and math.isfinite(actual)
        and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10),
        f"Numeric mismatch: {label}",
    )


def check_artifacts(directory, marker):
    hashes = marker["artifact_sha256"]
    for name, digest in hashes.items():
        path = directory / name
        bench.require(path.resolve().is_relative_to(directory.resolve()),
                      f"Artifact outside result directory: {name}")
        bench.require(bench.sha(path) == digest, f"Artifact hash differs: {path}")
    return hashes


def validate_measurement(row):
    seconds = row["seconds"]
    bench.require(not isinstance(seconds, bool) and isinstance(seconds, (float, int))
                  and math.isfinite(seconds) and seconds > 0, "Invalid elapsed time")
    keys = (
        "cpu_rss_start_bytes", "cpu_rss_end_bytes", "cpu_rss_sampled_peak_bytes",
        "cpu_rss_sampled_increment_bytes", "cuda_allocated_start_bytes",
        "cuda_reserved_start_bytes", "cuda_peak_allocated_bytes",
        "cuda_peak_reserved_bytes", "cuda_peak_allocated_increment_bytes",
    )
    bench.require(all(type(row[key]) is int and row[key] >= 0 for key in keys),
                  "Invalid memory counter")
    peak, start = row["cpu_rss_sampled_peak_bytes"], row["cpu_rss_start_bytes"]
    bench.require(peak >= max(start, row["cpu_rss_end_bytes"])
                  and row["cpu_rss_sampled_increment_bytes"] == peak - start,
                  "RSS peak/increment mismatch")
    bench.require(row["cuda_peak_allocated_bytes"] >= row["cuda_allocated_start_bytes"]
                  and row["cuda_peak_reserved_bytes"] >= row["cuda_reserved_start_bytes"]
                  and row["cuda_peak_reserved_bytes"] >= row["cuda_peak_allocated_bytes"],
                  "CUDA peak below residency")
    bench.require(row["cuda_peak_allocated_increment_bytes"]
                  == row["cuda_peak_allocated_bytes"] - row["cuda_allocated_start_bytes"],
                  "CUDA increment mismatch")
    close(row["cpu_rss_sampling_interval_seconds"], 0.01, "RSS interval")
    bench.require(not row.get("simulated", False), "Synthetic timing record")


def validate_rounds(fold):
    bench.require(set(fold["measurements"]) == set(bench.METHODS), "Method coverage differs")
    for method, rows in fold["measurements"].items():
        bench.require(len(rows) == 3, "Expected all three repeats")
        bench.require([row["round_index"] for row in rows] == [0, 1, 2],
                      "Repeat indices differ")
        for index, row in enumerate(rows):
            validate_measurement(row)
            bench.require(row["position"] == bench.round_order(index).index(method),
                          "Cyclic method position differs")
            bench.require(row["query_count"] == len(fold["query_ids"])
                          and row["pair_count"] == fold["pair_count"],
                          "Timed workload differs")
        rebuilt = bench.summarize_samples(rows)
        for key, value in rebuilt.items():
            close(fold["summary"][method][key], value, f"{method}/{key}")
        seconds = rebuilt["seconds_mean"]
        close(fold["summary"][method]["amortized_ms_per_query"],
              seconds * 1000 / len(fold["query_ids"]), "Fold query amortization")
        close(fold["summary"][method]["amortized_ms_per_pair"],
              seconds * 1000 / fold["pair_count"], "Fold pair amortization")
    for method in bench.METHODS:
        close(fold["summary"][method]["ratio_to_lexical_mean"],
              fold["summary"][method]["seconds_mean"]
              / fold["summary"]["selected_lexical"]["seconds_mean"], "Fold time ratio")


def source_scores(selection, method, frozen, groups):
    source, weights = bench.method_weights(selection, method, cv)
    if source in cv.SINGLES:
        return frozen[cv.SINGLES[source]]
    norms = {name: cv.evaluation.minmax_normalize_scores(values, groups)
             for name, values in frozen.items()}
    return cv.calibration.fuse(norms, groups, weights)


def replay_predictions(fold, original):
    groups = cv.calibration.load_pairs(original / "test_pairs.jsonl")
    frozen = bench.read(original / "test_scores.json")["scores"]
    bench.require(list(groups) == fold["query_ids"], "Test query order differs")
    bench.require(sum(map(len, groups.values())) == fold["pair_count"], "Test pair count differs")
    selection = bench.read(original / "calibration.json")["selection"]
    bench.require(selection == fold["selection"], "Calibration selection differs")
    prediction = fold["first_pipeline_predictions"]
    _, weights = bench.method_weights(selection, "lexical_calibrated", cv)
    bench.require(set(prediction["expert_scores"]) == set(weights), "Expert coverage differs")
    errors = {}
    for expert, values in prediction["expert_scores"].items():
        bench.assert_scores(values, frozen[expert], 1e-6 if expert == "lse" else 1e-12)
        errors[expert] = max(abs(value - frozen[expert][qid][cid])
                             for qid, rows in values.items() for cid, value in rows.items())
    norms = {name: cv.evaluation.minmax_normalize_scores(values, groups)
             for name, values in prediction["expert_scores"].items()}
    recombined = cv.calibration.fuse(norms, groups, weights)
    bench.assert_scores(prediction["scores"], recombined, 1e-12)
    rankings = {qid: [cid for _, cid, _, _ in
                     cv.evaluation.rank_scored_candidates(prediction["scores"][qid], rows)]
                for qid, rows in groups.items()}
    bench.require(rankings == prediction["rankings"], "Stored rankings differ from scores")
    metrics = {}
    for method in bench.METHODS:
        expected = source_scores(selection, method, frozen, groups)
        actual = prediction["scores"] if method == "lexical_calibrated" else expected
        bench.assert_scores(actual, expected, 1e-6 if method == "lexical_calibrated" else 1e-12)
        values, queries = cv.calibration.measure(actual, groups)
        _, expected_queries = cv.calibration.measure(expected, groups)
        for qid, row in queries.items():
            for metric in METRICS:
                close(row[metric], expected_queries[qid][metric], f"Ranking/{qid}/{metric}")
        metrics[method] = {metric: values[metric] for metric in METRICS}
    return metrics, errors


def summarize_cost(folds):
    result = {}
    for method in bench.METHODS:
        means = [fold["summary"][method]["seconds_mean"] for fold in folds]
        rows = [row for fold in folds for row in fold["measurements"][method]]
        total = sum(means)
        result[method] = {
            "five_fold_sum_seconds": total,
            "five_fold_equal_mean_ms_per_query": statistics.mean(
                fold["summary"][method]["amortized_ms_per_query"] for fold in folds),
            "pooled_batch_amortized_ms_per_query": total * 1000 / 107,
            "pooled_pairs_per_second": 10718 / total,
            "max_online_shared_rss_gib": max(row["cpu_rss_sampled_peak_bytes"]
                                             for row in rows) / GIB,
            "max_online_shared_cuda_allocated_gib": max(row["cuda_peak_allocated_bytes"]
                                                        for row in rows) / GIB,
            "max_online_shared_cuda_reserved_gib": max(row["cuda_peak_reserved_bytes"]
                                                       for row in rows) / GIB,
            "max_stage_cuda_allocated_increment_gib": max(
                row["cuda_peak_allocated_increment_bytes"] for row in rows) / GIB,
            "repeat_cv_percent_by_fold": [
                fold["summary"][method]["seconds_sample_sd"]
                / fold["summary"][method]["seconds_mean"] * 100 for fold in folds],
            "fold_mean_seconds": means,
            "fold_repeat_sample_sd_seconds": [
                fold["summary"][method]["seconds_sample_sd"] for fold in folds],
        }
    baseline = result["selected_lexical"]["five_fold_sum_seconds"]
    for values in result.values():
        values["ratio_to_lexical_pooled_time"] = values["five_fold_sum_seconds"] / baseline
    return result


def audit(directory, original, comparison):
    paths = set(directory.glob("*.json")) | {Path(__file__), comparison,
                                           comparison.parent / "complete.json"}
    reference, package = bench.verify_package()
    paths.update(PACKAGE / name for name in package["file_sha256"])
    paths.add(PACKAGE / "package.json")
    marker, manifest, summary = (bench.read(directory / name)
                                for name in ("complete.json", "manifest.json", "summary.json"))
    bench.require(marker["benchmark_complete"] and summary["benchmark_complete"],
                  "Benchmark is not complete")
    expected_artifacts = {"manifest.json", "shared_preparation.json", "summary.json"}
    expected_artifacts.update(f"fold_{index}.json" for index in range(1, 6))
    bench.require(set(marker["artifact_sha256"]) == expected_artifacts, "Completion coverage differs")
    check_artifacts(directory, marker)
    identity = bench.object_hash({key: value for key, value in manifest.items()
                                  if key != "benchmark_id"})
    bench.require(identity == marker["benchmark_id"] == manifest["benchmark_id"]
                  == summary["benchmark_id"], "Benchmark identity differs")
    bench.require(manifest["protocol"] == summary["protocol"]["protocol"] == bench.PROTOCOL,
                  "Protocol differs")
    bench.require(manifest["reference_sha256"] == bench.sha(PACKAGE / "reference.json")
                  and manifest["package_sha256"] == bench.sha(PACKAGE / "package.json"),
                  "Reference/package identity differs")
    for key, expected in {"batch_size": 96, "repeats": 3, "warmups": 1,
                          "cpu_threads": 1, "device": "cuda"}.items():
        bench.require(manifest["settings"][key] == expected
                      and summary["protocol"][key] == expected, f"Settings differ: {key}")
    expected_inputs = {}
    missing_original = []
    for field, setting in (("run_files", "run_dir"), ("data_files", "data_dir"),
                           ("encoder_files", "model_name")):
        root = PurePosixPath(manifest["settings"][setting])
        expected_inputs.update({str(root / name): digest
                                for name, digest in reference[field].items()})
    bench.require(manifest["input_sha256"] == expected_inputs, "Server input identity differs")
    for name, digest in reference["run_files"].items():
        local = original / name
        if local.is_file():
            bench.require(bench.sha(local) == digest, f"Copied seed43 input differs: {name}")
            paths.add(local)
        else:
            missing_original.append(name)
    for index in range(1, 6):
        for name in ("test_scores.json", "test_pairs.jsonl", "calibration.json"):
            bench.require((original / f"fold_{index}" / name).is_file(),
                          f"Missing local prediction source: fold_{index}/{name}")
    original_summary = bench.read(original / "summary.json")
    bench.require(original_summary["training_seed"] == 43
                  and original_summary["split_seed"] == 42, "Wrong original run")
    bench.require(summary["fold_count"] == 5 and summary["query_count"] == 107
                  and summary["pair_count"] == 10718, "Summary coverage differs")
    for key in ("training_performed", "recalibration_performed",
                "test_configuration_selection_performed"):
        bench.require(summary[key] is False, f"Unexpected action: {key}")
    bench.require(summary["sources_unchanged"] and marker["original_sources_unchanged"],
                  "Source immutability flag differs")
    hashes = {str(path.resolve()): bench.sha(path) for path in paths}
    dry, smoke = (bench.read(directory / name)
                  for name in ("dry_run.json", "model_smoke_test.json"))
    bench.require(dry["dry_run_passed"] and smoke["model_smoke_passed"]
                  and smoke["checked_pairs"] == 96
                  and dry["benchmark_id"] == smoke["benchmark_id"] == identity,
                  "Prechecks differ")
    close(smoke["prediction_tolerance"], 1e-6, "Model precheck tolerance")
    bench.require(dry["software"] == summary["software"]
                  and smoke["software"] == summary["software"]
                  and smoke["hardware"] == summary["hardware"], "Precheck environment differs")
    folds, metrics, errors = [], [], []
    for ref in reference["folds"]:
        fold = bench.read(directory / f"fold_{ref['index']}.json")
        bench.require(fold["record_sha256"] == bench.object_hash(
            {key: value for key, value in fold.items() if key != "record_sha256"}),
            "Fold content hash differs")
        bench.require(fold["complete"] and fold["benchmark_id"] == identity
                      and fold["fold_index"] == ref["index"]
                      and fold["query_ids"] == ref["query_ids"]
                      and fold["pair_count"] == ref["pair_count"]
                      and fold["selection"] == ref["selection"], "Fold identity differs")
        bench.require(fold["hardware"] == summary["hardware"]
                      and fold["software"] == summary["software"], "Fold environment differs")
        validate_rounds(fold)
        validate_measurement(fold["model_load"])
        validate_measurement(fold["dataset_preparation"])
        bench.require(fold["token_cache"]["test_pair_count"] == ref["pair_count"]
                      and fold["token_cache"]["token_cache_case_count"]
                      >= fold["token_cache"]["test_unique_case_count"],
                      "Token cache workload differs")
        values, differences = replay_predictions(fold, original / f"fold_{ref['index']}")
        folds.append(fold)
        metrics.append(values)
        errors.append(differences)
    queries = [qid for fold in folds for qid in fold["query_ids"]]
    bench.require(len(queries) == len(set(queries)) == 107, "Independent query coverage differs")
    costs = summarize_cost(folds)
    for method in bench.METHODS:
        for key, value in summary["summary"][method].items():
            close(costs[method][key], value, f"Global summary/{method}/{key}")
    quality = {method: {metric: statistics.mean(row[method][metric] for row in metrics)
                        for metric in METRICS} for method in bench.METHODS}
    for method, values in quality.items():
        for metric, value in values.items():
            close(value, original_summary["summary"][method][metric]["fold_mean"],
                  f"Original seed43 fold-mean quality/{method}/{metric}")
    shared = bench.read(directory / "shared_preparation.json")
    for row in shared.values():
        validate_measurement(row)
    prior, prior_marker = bench.read(comparison), bench.read(comparison.parent / "complete.json")
    check_artifacts(comparison.parent, prior_marker)
    bench.require(prior["analysis_complete"] and prior["training_seeds"] == [42, 43, 44]
                  and prior["unique_query_count"] == 107, "Statistical context differs")
    warnings = [
        "Online RSS/CUDA counters describe shared residency, not separate deployment footprints.",
        "Three timing repeats are technical repeats; no new significance test was performed.",
        "Timing covers seed43 on one machine; quality context covers all three planned seeds.",
        "Only the first final-pipeline prediction maps are saved per fold; other rounds were "
        "checked on the server, not replayed locally.",
        "Model weights and unavailable original files are not rehashed locally; server "
        "recorded hashes were matched to the frozen reference.",
        "LeCaRDv2, full-corpus retrieval, single-query latency, training and label acquisition "
        "costs are outside this timing experiment.",
    ]
    hardware = summary["hardware"]
    if "4090" in hardware["gpu"] and hardware["gpu_total_memory_bytes"] > 24 * GIB:
        warnings.append("Confirm GPU identity/capacity: name says RTX 4090, reported capacity "
                        f"is {hardware['gpu_total_memory_bytes'] / GIB:.3f} GiB.")
    preflight = RESULTS / "lecard_cost_lexical_preflight_20261120"
    if not (preflight / "complete.json").exists():
        warnings.append("CPU lexical preflight artifacts have not been copied locally; "
                        "its earlier console success is recorded separately.")
    report = {
        "audit_complete": True, "benchmark_complete": True, "benchmark_id": identity,
        "dataset": "LeCaRD", "training_seed": 43, "split_seed": 42,
        "unique_query_count": 107, "pair_count": 10718, "timing_record_count": 45,
        "cost_summary": costs, "seed43_fold_mean_quality": quality,
        "per_fold_expert_max_absolute_difference": errors,
        "shared_preparation": shared,
        "fold_preparation": [{
            "fold_index": fold["fold_index"], "model_load": fold["model_load"],
            "dataset_preparation": fold["dataset_preparation"],
            "token_cache": fold["token_cache"],
            "final_weights": bench.method_weights(fold["selection"], "lexical_calibrated", cv)[1],
        } for fold in folds],
        "hardware": hardware, "software": summary["software"],
        "existing_three_seed_statistics": prior["tests"],
        "unavailable_original_run_files": missing_original, "warnings": warnings,
        "training_performed": False, "model_loaded": False, "new_gpu_timing_performed": False,
        "new_significance_tests_performed": False, "input_sha256": hashes,
    }
    for name, digest in hashes.items():
        bench.require(bench.sha(Path(name)) == digest, f"Audit input changed: {name}")
    return report


def render_report(report):
    labels = {"selected_lexical": "TF-IDF", "selected_lexical_plus_charge": "TF-IDF + Charge",
              "lexical_calibrated": "Frozen final pipeline (with LSE)"}
    lines = [
        "# LeCaRD cost benchmark audit", "",
        "Source: copied server JSON; no model loading, retraining or new timing.", "",
        "107 fixed queries / 10,718 pairs; seed43, five folds, batch96, CPU threads1, "
        "FP32 CUDA, one warmup and three cyclic timing repeats.", "",
        "## Online Batch Cost", "",
        "| Method | Sum of five fold means (s) | Fold-equal ms/query | "
        "Pooled batch ms/query | Pairs/s | Time / TF-IDF |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for method, row in report["cost_summary"].items():
        lines.append(f"| {labels[method]} | {row['five_fold_sum_seconds']:.6f} | "
                     f"{row['five_fold_equal_mean_ms_per_query']:.6f} | "
                     f"{row['pooled_batch_amortized_ms_per_query']:.6f} | "
                     f"{row['pooled_pairs_per_second']:.3f} | "
                     f"{row['ratio_to_lexical_pooled_time']:.3f} |")
    lines += ["", "Times exclude index/model/tokenizer preparation and verification. "
              "Batch amortization is not a single-query latency measurement.", "",
              "## Fold Repeats", "",
              "| Fold | TF-IDF mean +/- sample SD (s) | TF-IDF + Charge | Final pipeline |",
              "| --- | ---: | ---: | ---: |"]
    for index in range(5):
        cells = [f"{report['cost_summary'][method]['fold_mean_seconds'][index]:.6f} +/- "
                 f"{report['cost_summary'][method]['fold_repeat_sample_sd_seconds'][index]:.6f}"
                 for method in bench.METHODS]
        lines.append(f"| {index + 1} | " + " | ".join(cells) + " |")
    lines += ["", "## Shared Online Memory", "",
              "| Method | Max sampled RSS (GiB) | Max allocated CUDA (GiB) | "
              "Max reserved CUDA (GiB) | Max stage CUDA allocation increment (GiB) |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for method, row in report["cost_summary"].items():
        lines.append(f"| {labels[method]} | {row['max_online_shared_rss_gib']:.3f} | "
                     f"{row['max_online_shared_cuda_allocated_gib']:.3f} | "
                     f"{row['max_online_shared_cuda_reserved_gib']:.3f} | "
                     f"{row['max_stage_cuda_allocated_increment_gib']:.3f} |")
    lines += ["", "These are process/stage counters after all methods are prepared, not "
              "individual deployment requirements. RSS is sampled every 10 ms.", "",
              "## Preparation", "", "| Stage | Seconds |", "| --- | ---: |"]
    for name, row in report["shared_preparation"].items():
        lines.append(f"| Shared: {name} | {row['seconds']:.6f} |")
    for fold in report["fold_preparation"]:
        index = fold["fold_index"]
        for name in ("model_load", "dataset_preparation"):
            lines.append(f"| Fold {index}: {name} | {fold[name]['seconds']:.6f} |")
    lines += ["", "## Same-Seed Ranking Quality", "",
              "Five-fold equal-weight means for the timed seed43 run, replayed from "
              "saved/frozen scores. This is not the three-seed mean.", "",
              "| Method | MAP | NDCG@10 | NDCG@20 | NDCG@30 |",
              "| --- | ---: | ---: | ---: | ---: |"]
    for method, row in report["seed43_fold_mean_quality"].items():
        lines.append(f"| {labels[method]} | " +
                     " | ".join(f"{row[metric]:.6f}" for metric in METRICS) + " |")
    lines += ["", "## Existing Three-Seed Main Comparison", "",
              "Previously completed query-paired analyses are reproduced here as context, "
              "not newly computed tests or timing statistics.", "",
              "| Metric | Mean final minus lexical | Conditional 95% query CI | Holm p |",
              "| --- | ---: | --- | ---: |"]
    for row in report["existing_three_seed_statistics"]:
        lo, hi = row["conditional_ci95"]
        lines.append(f"| {row['metric']} | {row['delta_fold_mean']:+.6f} | "
                     f"[{lo:+.6f}, {hi:+.6f}] | {row['p_holm']:.6f} |")
    hardware = report["hardware"]
    lines += ["", "## Environment", "",
              f"CPU: {hardware['cpu']}; GPU device name: {hardware['gpu']}; "
              f"reported GPU capacity: {hardware['gpu_total_memory_bytes'] / GIB:.3f} GiB; "
              f"CUDA runtime: {hardware['cuda_runtime']}.", "",
              f"Software: {report['software']}", "", "## Boundaries and Follow-Up", ""]
    lines.extend(f"- {warning}" for warning in report["warnings"])
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input_dir", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--original_run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--comparison", type=Path,
                        default=RESULTS / "lecard_main_comparison_statistics_20261120" / "analysis.json")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    bench.require(not args.output_dir.exists(), "Use a new audit output directory")
    for source in (args.input_dir, args.original_run, PACKAGE, args.comparison.parent):
        bench.require(not args.output_dir.resolve().is_relative_to(source.resolve()),
                      "Audit output must be separate from inputs")
    report = audit(args.input_dir, args.original_run, args.comparison)
    bench.save(args.output_dir / "analysis.json", report)
    (args.output_dir / "report.md").write_text(render_report(report), encoding="utf-8")
    bench.save(args.output_dir / "complete.json", {
        "audit_complete": True, "benchmark_id": report["benchmark_id"],
        "artifact_sha256": {name: bench.sha(args.output_dir / name)
                            for name in ("analysis.json", "report.md")},
        "audit_code_sha256": bench.sha(Path(__file__)),
        "training_performed": False, "new_gpu_timing_performed": False,
    })
    print(f"Audited five folds, 45 timings and 107 saved final-pipeline query predictions: "
          f"{args.output_dir}")


if __name__ == "__main__":
    main()
