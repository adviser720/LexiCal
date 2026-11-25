"""Read-only audit and manuscript tables for the two frozen candidate-pool tasks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "待核查结果"
PACKAGE = ROOT / "lecardv2_cost_benchmark_20261122"
sys.path.insert(0, str(PACKAGE))
import run_lecardv2_cost_benchmark as bench


METRICS = ("map", "ndcg@10", "ndcg@20", "ndcg@30")
SEEDS = ("42", "43", "44")
GIB = 1024 ** 3
DEFAULT_OUTPUT = RESULTS / "unified_experiment_tables_20261122"
read, sha, require = bench.read, bench.sha, bench.require


def close(actual, expected, label):
    require(type(actual) in (int, float) and math.isfinite(actual)
            and math.isclose(actual, expected, rel_tol=1e-12, abs_tol=1e-10),
            f"Numeric mismatch: {label}")


def artifact_check(directory, marker):
    for name, digest in marker["artifact_sha256"].items():
        path = directory / name
        require(path.resolve().is_relative_to(directory.resolve()),
                f"Artifact outside directory: {name}")
        require(sha(path) == digest, f"Artifact hash differs: {path}")


def validate_measurement(row):
    require(type(row["seconds"]) in (int, float) and math.isfinite(row["seconds"])
            and row["seconds"] > 0, "Invalid elapsed time")
    keys = ("cpu_rss_start_bytes", "cpu_rss_end_bytes", "cpu_rss_sampled_peak_bytes",
            "cpu_rss_sampled_increment_bytes")
    require(all(type(row[key]) is int and row[key] >= 0 for key in keys),
            "Invalid memory counter")
    peak, start = row["cpu_rss_sampled_peak_bytes"], row["cpu_rss_start_bytes"]
    require(peak >= max(start, row["cpu_rss_end_bytes"])
            and row["cpu_rss_sampled_increment_bytes"] == peak - start,
            "RSS peak/increment mismatch")
    close(row["cpu_rss_sampling_interval_seconds"], 0.01, "RSS sampling interval")
    require(row["gpu_used"] is False and not row.get("simulated", False),
            "GPU or simulated timing in CPU benchmark")


def validate_rounds(result):
    require(set(result["measurements"]) == set(bench.METHODS), "Method coverage differs")
    stats = {}
    for method in bench.METHODS:
        rows = result["measurements"][method]
        require(len(rows) == 3 and [row["round_index"] for row in rows] == [0, 1, 2],
                "Expected exactly three cyclic rounds")
        for index, row in enumerate(rows):
            validate_measurement(row)
            require(row["position"] == bench.round_order(index).index(method),
                    "Cyclic method position differs")
            require(row["query_count"] == 160 and row["pair_count"] == 15985,
                    "Timed workload differs")
        stats[method] = bench.summarize(rows, 160, 15985)
        for key, value in stats[method].items():
            close(result["summary"][method][key], value, f"{method}/{key}")
    for method, values in stats.items():
        values["ratio_to_bm25_mean"] = (
            values["seconds_mean"] / stats["bm25"]["seconds_mean"])
        close(result["summary"][method]["ratio_to_bm25_mean"],
              values["ratio_to_bm25_mean"], f"{method}/ratio")
    return stats


def audit_v2(directory):
    reference = bench.verify_package()
    marker = read(directory / "complete.json")
    required = {"manifest.json", "dry_run.json", "score_precheck.json",
                "bm25_index_state.json", "shared_preparation.json", "result.json", "summary.json"}
    require(required <= set(marker["artifact_sha256"]), "Incomplete completion coverage")
    require(all(name in required or
                (name.startswith("shared_preparation_resume_") and name.endswith(".json"))
                for name in marker["artifact_sha256"]), "Unexpected completion artifact")
    artifact_check(directory, marker)
    manifest, dry, pre, result, summary = (
        read(directory / name) for name in
        ("manifest.json", "dry_run.json", "score_precheck.json", "result.json", "summary.json"))
    identity = bench.object_hash({k: v for k, v in manifest.items() if k != "benchmark_id"})
    require(all(row["benchmark_id"] == identity
                for row in (marker, manifest, dry, pre, result, summary)), "Benchmark ID differs")
    require(all(row["benchmark_complete"] is True for row in (marker, result, summary))
            and marker["sources_unchanged"] and summary["sources_unchanged"],
            "Unfinished benchmark")
    require(dry["dry_run_passed"] and pre["score_reconstruction_passed"],
            "Required prechecks not passed")
    require(manifest["protocol"] == bench.PROTOCOL
            and summary["protocol"] == reference["timing_plan"], "Protocol differs")
    for key, expected in {"repeats": 3, "warmups": 1, "cpu_threads": 1, "device": "cpu"}.items():
        require(manifest["settings"][key] == expected, f"Settings differ: {key}")
    require(manifest["reference_sha256"] == sha(PACKAGE / "reference.json")
            and manifest["package_sha256"] == sha(PACKAGE / "package.json"),
            "Reference/package differs")
    original = RESULTS / "lecardv2_disjoint_seed43_20261116"
    checked_inputs = {}
    for name, digest in reference["run_files"].items():
        path = original / name
        require(sha(path) == digest, f"Original source differs: {path}")
        server_path = str(PurePosixPath(manifest["settings"]["run_dir"]) / name)
        require(manifest["input_sha256"].get(server_path) == digest, "Server run input differs")
        checked_inputs[str(path)] = digest
    for name, digest in reference["data_files"].items():
        path = (RESULTS / "lecardv2_rank_splits_metadata_20261118" / name
                if name == "cases.jsonl" else RESULTS / name)
        require(sha(path) == digest, f"Original data differs: {path}")
        require(manifest["input_sha256"].get(
            str(PurePosixPath(manifest["settings"]["data_dir"]) / name)) == digest,
            "Server data input differs")
        checked_inputs[str(path)] = digest
    cache = RESULTS / "lecardv2_expert_router_score_cache.json"
    require(sha(cache) == reference["score_cache_sha256"]
            == manifest["input_sha256"].get(manifest["settings"]["score_cache"]),
            "Score cache differs")
    checked_inputs[str(cache)] = sha(cache)
    package_hashes = dict(read(PACKAGE / "package.json")["file_sha256"])
    package_hashes["package.json"] = sha(PACKAGE / "package.json")
    for name, digest in package_hashes.items():
        matches = [value for path, value in manifest["input_sha256"].items()
                   if PurePosixPath(path).name == name
                   and "lecardv2_cost_benchmark_20261122" in path]
        require(matches == [digest], f"Server package input differs: {name}")
    for row in (dry, pre, result):
        require(row["hardware"] == summary["hardware"] and row["software"] == summary["software"],
                "Precheck/timing hardware or software differs")
    for row in (result, summary):
        require(all(row[key] is False for key in
                    ("gpu_used", "model_loaded", "training_performed", "recalibration_performed")),
                "Unexpected model/training/GPU activity")
    require(result["record_sha256"] == bench.object_hash(
        {k: v for k, v in result.items() if k != "record_sha256"}), "Record hash differs")
    require(result["weights"] == reference["weights"], "Fixed weights differ")
    groups = bench.calibration.load_pairs(RESULTS / "test_pairs.jsonl")
    require(set(groups) == set(reference["query_ids"]), "Test query coverage differs")
    groups = {qid: groups[qid] for qid in reference["query_ids"]}
    require(len(groups) == 160 and sum(map(len, groups.values())) == 15985,
            "Test pool differs")
    candidates = sorted({cid for rows in groups.values() for cid, _, _ in rows})
    require(candidates == reference["candidate_ids"], "Candidate identity differs")
    index = read(directory / "bm25_index_state.json")
    require(index["candidate_ids"] == candidates and index["corpus_size"] == 13756,
            "BM25 corpus differs")
    # Cross-platform floating IDF hashes need not certify identical serialized values.
    local = read(RESULTS / "lecardv2_cost_benchmark_release_20261122/local_reconstruction.json")
    require({k: v for k, v in index.items() if k != "idf_sha256"}
            == {k: v for k, v in local["index"].items() if k != "idf_sha256"}
            and result["counts"] == pre["counts"]
            == summary["counts"] == local["counts"], "Index/preparation identity differs")
    frozen_all = read(original / "fold_1/test_scores.json")["scores"]
    frozen = {name: frozen_all[name] for name in ("bm25", "charge")}
    cached = read(cache)["splits"]["test"]
    require(all(frozen[name] == cached[name] for name in frozen), "Original cache alignment differs")
    stats = validate_rounds(result)
    replay = {}
    require(set(result["first_round_predictions"]) == set(bench.METHODS),
            "Prediction method coverage differs")
    for method in bench.METHODS:
        prediction = result["first_round_predictions"][method]
        check = bench.verify_prediction(prediction, method, groups, frozen, reference)
        require(check["passed"], f"Frozen scores/metrics differ: {method}")
        expected = bench.expected_scores(method, groups, frozen, reference["weights"])
        for qid, rows in groups.items():
            ranks = [cid for _, cid, _, _ in bench.evaluation.rank_scored_candidates(
                prediction["scores"][qid], rows)]
            require(ranks == prediction["rankings"][qid], "Saved ranking differs from scores")
            require(set(prediction["scores"][qid]) == set(expected[qid]),
                    "Candidate coverage differs")
        for metric in METRICS:
            close(result["verified_metrics"][method][metric], check["metrics"][metric], metric)
            close(summary["verified_metrics"][method][metric], check["metrics"][metric], metric)
            close(pre["checks"][method]["metrics"][metric], check["metrics"][metric], metric)
        replay[method] = check
        require(summary["summary"][method] == result["summary"][method], "Published summary differs")
    preparation = read(directory / "shared_preparation.json")
    for stage in preparation.values():
        validate_measurement(stage)
    return {
        "audit_complete": True, "benchmark_id": identity, "timing_record_count": 9,
        "query_count": 160, "pair_count": 15985, "candidate_count": len(candidates),
        "cost_summary": stats, "shared_preparation": preparation,
        "offline_preparation_seconds": sum(row["seconds"] for row in preparation.values()),
        "first_round_score_and_ranking_replay": replay,
        "hardware": summary["hardware"], "software": summary["software"],
        "cross_platform_index_check": {
            "all_non_idf_fields_identical": True,
            "idf_digest_identical": index["idf_sha256"] == local["index"]["idf_sha256"],
            "server_idf_sha256": index["idf_sha256"],
            "local_idf_sha256": local["index"]["idf_sha256"],
            "individual_idf_values_exported": False,
            "cause_independently_established": False,
            "server_precheck_to_timing_state_guard_recorded": True,
        },
        "checked_original_input_sha256": checked_inputs,
        "warnings": [
            "Only saved first-round predictions replayed locally; all rounds checked on server.",
            "RSS includes shared index and buffers; zero sampled increment is not zero memory use.",
            "Batch amortization is not single-query or full-corpus latency.",
            "Preparation excludes initial fingerprint verification and process startup.",
            "Windows reconstruction and Linux timing IDF digests differ; individual IDF values "
            "were not exported. Cause unverified. Frozen score tolerances remain unchanged.",
        ],
        "training_performed": False, "new_timing_performed": False,
        "new_significance_tests_performed": False,
    }


def seed_summary(analysis, dataset):
    require(analysis["complete"] and analysis["planned_seeds_complete"]
            and analysis["training_seeds"] == [42, 43, 44] and analysis["batch_size"] == 96,
            f"Three-seed protocol differs: {dataset}")
    require(set(analysis["per_seed"]) == set(SEEDS), "Missing or extra training seed")
    for method, metrics in analysis["summary"].items():
        for metric, values in metrics.items():
            if metric not in METRICS:
                continue
            numbers = [analysis["per_seed"][seed]["metrics"][method][metric] for seed in SEEDS]
            if dataset == "LeCaRD":
                numbers = [row["fold_mean"] for row in numbers]
            close(values["mean"], statistics.mean(numbers), f"{dataset}/{method}/mean")
            close(values["sample_sd"], statistics.stdev(numbers), f"{dataset}/{method}/SD")
    return analysis["summary"]


def metric_row(dataset, label, source_key, summary, learned):
    return {"dataset": dataset, "method": label, "source_key": source_key,
            "replication": "3 LSE seeds" if learned else "deterministic",
            "metrics": {m: {"mean": summary[source_key][m]["mean"],
                            "seed_sample_sd": summary[source_key][m]["sample_sd"]
                            if learned else None} for m in METRICS}}


def pool_counts(groups):
    return {"query_count": len(groups), "pair_count": sum(map(len, groups.values())),
            "unique_candidate_count": len({cid for rows in groups.values() for cid, _, _ in rows}),
            "candidates_per_query_min": min(map(len, groups.values())),
            "candidates_per_query_max": max(map(len, groups.values()))}


def roles_check(roles):
    require(set(roles) == {"train", "early_stop", "calibration", "test"},
            "Role coverage differs")
    seen = set()
    for values in roles.values():
        require(len(values) == len(set(values)) and not (seen & set(values)),
                "Overlapping query roles")
        seen.update(values)
    return {key: len(values) for key, values in roles.items()}


def build_tables(v2_audit):
    paths = {
        "lecard_seeds": RESULTS / "lecard_seed_repeats_analysis_20261120/analysis.json",
        "v2_seeds": RESULTS / "lecardv2_seed_repeats_analysis_20261118/analysis.json",
        "lecard_ce": RESULTS / "lecard_cross_encoder_statistics_20261114/analysis.json",
        "lecard_sailer": RESULTS / "lecard_sailer_statistics_20261115/analysis.json",
        "v2_ce": RESULTS / "lecardv2_cross_encoder_statistics_20261119/analysis.json",
        "v2_sailer": RESULTS / "lecardv2_sailer_statistics_20261118/analysis.json",
        "lecard_tests": RESULTS / "lecard_main_comparison_statistics_20261120/analysis.json",
        "v2_tests": RESULTS / "lecardv2_disjoint_statistics_20261116/analysis.json",
        "lecard_cost": RESULTS / "lecard_cost_benchmark_analysis_20261121/analysis.json",
    }
    sources = {}
    for key, path in paths.items():
        sources[key] = read(path)
        marker = path.parent / "complete.json"
        if marker.exists():
            completion = read(marker)
            hashes = completion.get("artifact_sha256", completion.get("output_sha256"))
            require(isinstance(hashes, dict) and "analysis.json" in hashes,
                    "Completion hash coverage differs")
            artifact_check(path.parent, {"artifact_sha256": hashes})
        else:
            # Older baseline analyses predate completion markers; replay their recorded means.
            data = sources[key]
            require(key in ("lecard_ce", "lecard_sailer") and data["audit_passed"],
                    "Missing completion marker for an unaudited source")
            baseline = "Cross-Encoder" if key == "lecard_ce" else "SAILER (zero-shot)"
            query_key = "Cross-Encoder" if key == "lecard_ce" else "SAILER"
            queries = data["paired_query_metrics"]
            require(len(queries) == 107, "Older baseline query coverage differs")
            for metric in METRICS:
                means = [statistics.mean(row[query_key][metric] for row in queries.values()
                                         if row["fold"] == fold) for fold in range(1, 6)]
                close(data["descriptive_table"][baseline][metric]["fold_mean"],
                      statistics.mean(means), f"{baseline}/fold mean")
                close(data["descriptive_table"][baseline][metric]["fold_std"],
                      statistics.stdev(means), f"{baseline}/fold SD")
            for name, input_path in data["input_paths"].items():
                if name in data["input_sha256"]:
                    require(sha(Path(input_path)) == data["input_sha256"][name],
                            f"Older baseline input differs: {name}")
    a, b = sources["lecard_seeds"], sources["v2_seeds"]
    sa, sb = seed_summary(a, "LeCaRD"), seed_summary(b, "LeCaRDv2")
    require(a["unique_test_query_count"] == 107 and b["unique_test_query_count"] == 160,
            "Independent query counts differ")
    methods = (
        ("BM25", "bm25", "bm25", False),
        ("Selected lexical", "selected_lexical", "bm25", False),
        ("Charge-Jaccard", "charge_jaccard", "charge_jaccard", False),
        ("LSE", "model", "model", True),
        ("Lexical + Charge", "selected_lexical_plus_charge", "fusion_bm25_charge_jaccard", False),
        ("Lexical + LSE", "selected_lexical_plus_lse", "fusion_bm25_model", True),
        ("LexiCal (selected pipeline)", "lexical_calibrated", "validation_selected_pipeline", True),
    )
    main, seeds, selection = [], [], []
    for dataset, analysis, summary, offset in (("LeCaRD", a, sa, 1), ("LeCaRDv2", b, sb, 2)):
        for label, ka, kb, learned in methods:
            key = (ka, kb)[offset - 1]
            uses_learning = learned and not (dataset == "LeCaRDv2" and key
                                             == "validation_selected_pipeline")
            main.append(metric_row(dataset, label, key, summary, uses_learning))
        for seed in SEEDS:
            row = analysis["per_seed"][seed]
            for label, ka, kb in (("LSE", "model", "model"),
                                  ("Lexical + LSE", "selected_lexical_plus_lse", "fusion_bm25_model"),
                                  ("LexiCal", "lexical_calibrated", "validation_selected_pipeline")):
                key = (ka, kb)[offset - 1]
                values = row["metrics"][key]
                seeds.append({"dataset": dataset, "method": label, "seed": int(seed),
                              "metrics": {m: values[m]["fold_mean"] if dataset == "LeCaRD"
                                          else values[m] for m in METRICS}})
            if dataset == "LeCaRD":
                for fold in row["folds"]:
                    selection.append({"dataset": dataset, "seed": int(seed),
                                      "fold": fold["fold_index"],
                                      "method": fold["selected_method"],
                                      "weights": fold["selected_weights"]})
            else:
                selection.append({"dataset": dataset, "seed": int(seed), "fold": 1,
                                  "method": row["selected_method"],
                                  "weights": row["weights"][row["selected_method"]]})
    for dataset in ("LeCaRD", "LeCaRDv2"):
        for label, source in (("Cross-Encoder", "ce"), ("SAILER (zero-shot)", "sailer")):
            data = sources[("lecard_" if dataset == "LeCaRD" else "v2_") + source]
            if dataset == "LeCaRD":
                key = "Cross-Encoder" if source == "ce" else "SAILER (zero-shot)"
                values = data["descriptive_table"][key]
                metrics = {m: {"mean": values[m]["fold_mean"], "seed_sample_sd": None,
                               "fold_sample_sd": values[m]["fold_std"]} for m in METRICS}
            else:
                values = data["cross_encoder_metrics" if source == "ce" else "sailer_metrics"]
                metrics = {m: {"mean": values[m], "seed_sample_sd": None} for m in METRICS}
            main.append({"dataset": dataset, "method": label, "source_key": source,
                         "replication": "single training seed" if source == "ce" else "zero-shot",
                         "metrics": metrics})
    contrasts = []
    for row in sources["lecard_tests"]["tests"]:
        contrasts.append({"dataset": "LeCaRD", "metric": row["metric"],
                          "delta": row["delta_fold_mean"], "ci95": row["conditional_ci95"],
                          "p_holm": row["p_holm"], "reject": row["reject_after_holm"],
                          "family_size": 4, "source": str(paths["lecard_tests"])})
    for row in sources["v2_tests"]["tests"]:
        if row["family"] == "fusion_bm25_charge_jaccard" and row["baseline"] == "bm25":
            contrasts.append({"dataset": "LeCaRDv2", "metric": row["metric"],
                              "delta": row["delta_query_mean"], "ci95": row["conditional_ci95"],
                              "p_holm": row["p_holm"], "reject": row["reject_after_holm"],
                              "family_size": 24, "source": str(paths["v2_tests"])})
    require(len(contrasts) == 8, "Expected two complete four-metric contrasts")
    lecard_groups = {}
    fold_roles = []
    for index in range(1, 6):
        directory = RESULTS / "lecard_fixed_split_seed43_20261119" / f"fold_{index}"
        groups = bench.calibration.load_pairs(directory / "test_pairs.jsonl")
        require(not set(groups) & set(lecard_groups), "Overlapping outer tests")
        lecard_groups.update(groups)
        roles = read(directory / "split_manifest.json")["fold"]["roles"]
        counts = roles_check(roles)
        require(counts == {"train": 65 if index <= 2 else 66, "early_stop": 10,
                           "calibration": 10, "test": 22 if index <= 2 else 21},
                "LeCaRD fold roles differ")
        fold_roles.append({"fold": index, **counts})
    v2_roles = roles_check(read(RESULTS /
        "lecardv2_disjoint_seed43_20261116/fold_1/split_manifest.json")["fold"]["roles"])
    require(v2_roles == {"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
            "LeCaRDv2 roles differ")
    v2_groups = bench.calibration.load_pairs(RESULTS / "test_pairs.jsonl")
    pools = {"LeCaRD": pool_counts(lecard_groups), "LeCaRDv2": pool_counts(v2_groups)}
    require(pools["LeCaRD"]["pair_count"] == 10718
            and pools["LeCaRD"]["unique_candidate_count"] == 9088,
            "LeCaRD candidate pool differs")
    cost, preparation = [], []
    old = sources["lecard_cost"]
    require(old["audit_complete"] and old["training_seed"] == 43, "Unaudited LeCaRD cost")
    for method, label in (("selected_lexical", "TF-IDF"),
                          ("selected_lexical_plus_charge", "TF-IDF + Charge"),
                          ("lexical_calibrated", "LexiCal (with LSE)")):
        row = old["cost_summary"][method]
        cost.append({"dataset": "LeCaRD", "method": label, "timed_seed": 43,
                     "device": "CPU + CUDA" if method == "lexical_calibrated" else "CPU",
                     "batch_seconds": row["five_fold_sum_seconds"],
                     "batch_ms_per_query": row["pooled_batch_amortized_ms_per_query"],
                     "pairs_per_second": row["pooled_pairs_per_second"],
                     "ratio_to_lexical": row["ratio_to_lexical_pooled_time"],
                     "shared_rss_gib": row["max_online_shared_rss_gib"],
                     "shared_cuda_allocated_gib": row["max_online_shared_cuda_allocated_gib"],
                     "shared_cuda_reserved_gib": row["max_online_shared_cuda_reserved_gib"],
                     "timing_sd_scope": "Three technical repeats separately per fold",
                     "fold_repeat_sample_sd_seconds": row["fold_repeat_sample_sd_seconds"],
                     "same_seed_metrics": old["seed43_fold_mean_quality"][method]})
    for method, label in (("bm25", "BM25"), ("charge_jaccard", "Charge-Jaccard"),
                          ("validation_selected_pipeline", "LexiCal (BM25 + Charge)")):
        row = v2_audit["cost_summary"][method]
        cost.append({"dataset": "LeCaRDv2", "method": label, "timed_seed": 43, "device": "CPU",
                     "batch_seconds": row["seconds_mean"],
                     "batch_ms_per_query": row["batch_amortized_ms_per_query"],
                     "pairs_per_second": row["pairs_per_second"],
                     "ratio_to_lexical": row["ratio_to_bm25_mean"],
                     "shared_rss_gib": row["cpu_rss_sampled_peak_bytes"] / GIB,
                     "shared_cuda_allocated_gib": None, "shared_cuda_reserved_gib": None,
                     "timing_sd_scope": "Three technical repeats of the full test batch",
                     "batch_seconds_sample_sd": row["seconds_sample_sd"],
                     "same_seed_metrics":
                         v2_audit["first_round_score_and_ranking_replay"][method]["metrics"]})
    for dataset, stages in (("LeCaRD", old["shared_preparation"]),
                            ("LeCaRDv2", v2_audit["shared_preparation"])):
        for stage, row in stages.items():
            preparation.append({"dataset": dataset, "stage": stage, "fold": None,
                                "seconds": row["seconds"],
                                "shared_rss_peak_gib": row["cpu_rss_sampled_peak_bytes"] / GIB})
    for fold in old["fold_preparation"]:
        for stage in ("model_load", "dataset_preparation"):
            row = fold[stage]
            preparation.append({"dataset": "LeCaRD", "stage": stage,
                                "fold": fold["fold_index"], "seconds": row["seconds"],
                                "shared_rss_peak_gib": row["cpu_rss_sampled_peak_bytes"] / GIB})
    require(old["hardware"]["cpu"] == v2_audit["hardware"]["cpu"], "CPU identity differs")
    hardware = read(RESULTS /
        "lecard_cost_benchmark_hardware_confirmation_20261122/hardware_confirmation.json")
    return {"main_results": main, "per_seed_results": seeds, "selected_configurations": selection,
            "main_paired_statistics": contrasts, "online_cost": cost,
            "offline_preparation": preparation, "candidate_pools": pools,
            "query_roles": {"LeCaRD": fold_roles, "LeCaRDv2": v2_roles},
            "hardware": {"LeCaRD": old["hardware"], "LeCaRDv2": v2_audit["hardware"],
                         "gpu_confirmation": hardware},
            "source_paths": {key: str(path) for key, path in paths.items()},
            "new_significance_tests_performed": False, "training_performed": False}


def markdown_table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |",
                      "| " + " | ".join("---" for _ in headers) + " |",
                      *("| " + " | ".join(map(str, row)) + " |" for row in rows)])


def metric_cell(value):
    result = f'{value["mean"]:.4f}'
    if value["seed_sample_sd"] is not None:
        result += f' +/- {value["seed_sample_sd"]:.4f}'
    return result


def tables_markdown(tables):
    parts = ["# Unified Frozen Experiment Tables", "",
             "Date: 2026-11-22. Four metrics; all three planned LSE seeds retained.",
             "No training, inference, new timing, recalibration or new significance tests.", "",
             "## Table 1. Main Results", "",
             "LeCaRD: mean of five equally weighted fold means, then mean across LSE seeds.",
             "LeCaRDv2: mean over 160 fixed test queries, then mean across LSE seeds.",
             "+/- is sample SD across seeds 42/43/44 only, never fold SD or a query CI.",
             "Deterministic and single-run baselines have no seed SD in this table.",
             "Selected lexical is TF-IDF on LeCaRD and BM25 on LeCaRDv2.",
             "CE and SAILER differ from LSE/lexical in input or pretraining; see input definitions.",
             "", markdown_table(["Dataset", "Method", "Replication", *METRICS], [
                 [r["dataset"], r["method"], r["replication"],
                  *(metric_cell(r["metrics"][m]) for m in METRICS)]
                 for dataset in ("LeCaRD", "LeCaRDv2") for r in tables["main_results"]
                 if r["dataset"] == dataset]), "",
             "## Table 2. Three-Seed Results", "",
             "Same test queries in each seed: 107 on LeCaRD, 160 on LeCaRDv2.",
             "LSE + selection repeats are independent training runs, not extra test queries.",
             "LeCaRDv2 final results are deterministic because the selected branch excludes LSE.",
             "", markdown_table(["Dataset", "Method", "Seed", *METRICS], [
                 [r["dataset"], r["method"], r["seed"],
                  *(f'{r["metrics"][m]:.6f}' for m in METRICS)]
                 for r in tables["per_seed_results"]]), "",
             "## Table 3. Existing Main Paired Statistics", "",
             "Target: selected pipeline minus selected lexical. Conditional 95% query intervals.",
             "LeCaRD uses the existing shared-query, three-seed, equal-fold contrast (Holm 4).",
             "LeCaRDv2 uses the existing seed42 frozen contrast (Holm 24); selected two-expert",
             "predictions are unchanged across seeds. No new unified correction was computed.",
             "Earlier CE/SAILER-versus-pipeline tests on LeCaRD concern seed42, not the new mean.",
             "", markdown_table(["Dataset", "Metric", "Delta", "95% CI", "Holm p", "Family", "Reject"], [
                 [r["dataset"], r["metric"], f'{r["delta"]:+.6f}',
                  f'[{r["ci95"][0]:+.6f}, {r["ci95"][1]:+.6f}]',
                  f'{r["p_holm"]:.6f}', r["family_size"], r["reject"]]
                 for r in tables["main_paired_statistics"]]), "",
             "## Table 4. Online Cost", "",
             "Seed43 only. CPU threads=1; one warmup; three cyclic technical repeats.",
             "LeCaRD batch seconds = sum of five per-fold repeat means; amortize over 107 queries.",
             "LeCaRDv2 batch seconds = repeat mean for all 160 queries.",
             "Ratios use the lexical baseline within each dataset, not cross-dataset speedups.",
             "Times include actual scoring and full supplied-candidate sorting; exclude preparation.",
             "Batch ms/query is not single-query service latency or full-corpus retrieval latency.",
             "", markdown_table(["Dataset", "Method", "Device", "Batch s", "Batch ms/query",
                                  "Pairs/s", "Time/lexical"], [
                 [r["dataset"], r["method"], r["device"], f'{r["batch_seconds"]:.6f}',
                  f'{r["batch_ms_per_query"]:.6f}', f'{r["pairs_per_second"]:.3f}',
                  f'{r["ratio_to_lexical"]:.6f}'] for r in tables["online_cost"]]), "",
             "## Table 5. Shared Online Memory", "",
             "RSS sampled every 10 ms. All methods share prepared indexes, model/buffers;",
             "these are process/stage counters, not independent deployment requirements.",
             "CUDA residency in LeCaRD lexical rows belongs to the shared benchmark process.",
             "LeCaRDv2 never uses GPU; N/A is not a measured zero-GPU-memory experiment.",
             "", markdown_table(["Dataset", "Method", "RSS GiB", "CUDA allocated GiB",
                                  "CUDA reserved GiB"], [
                 [r["dataset"], r["method"], f'{r["shared_rss_gib"]:.3f}',
                  "N/A" if r["shared_cuda_allocated_gib"] is None
                  else f'{r["shared_cuda_allocated_gib"]:.3f}',
                  "N/A" if r["shared_cuda_reserved_gib"] is None
                  else f'{r["shared_cuda_reserved_gib"]:.3f}'] for r in tables["online_cost"]]), "",
             "## Table S1. Offline Preparation", "",
             "Index scopes differ: LeCaRD global 9,088 candidates; LeCaRDv2 original test-split",
             "13,756 candidates. LeCaRD neural preparation caches token tensors, not case vectors.",
             "", markdown_table(["Dataset", "Stage", "Fold", "Seconds", "RSS peak GiB"], [
                 [r["dataset"], r["stage"], "-" if r["fold"] is None else r["fold"],
                  f'{r["seconds"]:.6f}', f'{r["shared_rss_peak_gib"]:.3f}']
                 for r in tables["offline_preparation"]]), "",
             "## Table S2. Selected Configurations", "",
             markdown_table(["Dataset", "Seed", "Fold", "Selected method", "Weights"], [
                 [r["dataset"], r["seed"], r["fold"], r["method"],
                  ", ".join(f"{k}={v:g}" for k, v in r["weights"].items())]
                 for r in tables["selected_configurations"]]), "",
             "## Data and Query Roles", "",
             markdown_table(["Dataset", "Test queries", "Test pairs", "Unique test candidates",
                             "Candidates/query"], [
                 [dataset, row["query_count"], row["pair_count"], row["unique_candidate_count"],
                  f'{row["candidates_per_query_min"]}-{row["candidates_per_query_max"]}']
                 for dataset, row in tables["candidate_pools"].items()]), "",
             "Training/query uncertainty, inference intervals and timing repeats are separate.",
             "Training cost and label-acquisition cost were not measured in these cost experiments.",
             "Hardware: AMD Ryzen 9 7950X. LeCaRD neural path: reported RTX 4090,",
             "nvidia-smi 49,140 MiB; PyTorch 47.371 GiB; driver 580.178.04.",
             "No standard 24-GB specification or unverified hardware modification is assumed.", ""]
    return "\n".join(parts)


def latex_table(caption, label, headers, rows):
    def escape(value):
        text = str(value).replace("\\", r"\textbackslash{}")
        for char, replacement in (("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
            text = text.replace(char, replacement)
        return text.replace("+/-", r"$\pm$")
    return "\n".join([
        r"\begin{table*}[t]", r"\centering", r"\small",
        r"\caption{" + caption + "}", r"\label{" + label + "}",
        r"\begin{tabular}{" + "l" * len(headers) + "}", r"\toprule",
        " & ".join(map(escape, headers)) + r" \\",
        r"\midrule", *(" & ".join(map(escape, row)) + r" \\" for row in rows),
        r"\bottomrule", r"\end{tabular}", r"\end{table*}", ""])


def export_latex(tables):
    main = [[r["dataset"], r["method"], *(metric_cell(r["metrics"][m]) for m in METRICS)]
            for dataset in ("LeCaRD", "LeCaRDv2") for r in tables["main_results"]
            if r["dataset"] == dataset]
    costs = [[r["dataset"], r["method"], r["device"], f'{r["batch_ms_per_query"]:.4f}',
              f'{r["ratio_to_lexical"]:.4f}', f'{r["shared_rss_gib"]:.3f}',
              "N/A" if r["shared_cuda_allocated_gib"] is None
              else f'{r["shared_cuda_allocated_gib"]:.3f}'] for r in tables["online_cost"]]
    seeds = [[r["dataset"], r["method"], r["seed"],
              *(f'{r["metrics"][m]:.4f}' for m in METRICS)]
             for r in tables["per_seed_results"]]
    return {
        "main_results.tex": latex_table(
            "Candidate-pool ranking. LeCaRD uses equal-fold means; LeCaRDv2 uses fixed-query "
            "means. $\\pm$ is sample SD across three LSE seeds only. CE is a single training "
            "run and SAILER is zero-shot. Deterministic rows have no seed SD.",
            "tab:unified-main", ["Dataset", "Method", "MAP", "NDCG@10", "NDCG@20", "NDCG@30"], main),
        "seed_results.tex": latex_table(
            "All three LSE seeds on fixed test queries. LeCaRDv2's selected pipeline excludes LSE.",
            "tab:seed-results", ["Dataset", "Method", "Seed", "MAP", "NDCG@10", "NDCG@20",
                                 "NDCG@30"], seeds),
        "online_cost.tex": latex_table(
            "Seed43 online cost with one warmup, three cyclic repeats and one CPU thread. "
            "Batch ms/query divides the sum of LeCaRD fold means by 107, and LeCaRDv2's batch "
            "mean by 160. Ratios are within-dataset. Preparation is excluded. RSS and CUDA "
            "allocated peaks describe shared process residency, not separate deployments; "
            "LeCaRD CPU rows retain shared CUDA residency. LeCaRDv2 uses no GPU.",
            "tab:online-cost", ["Dataset", "Method", "Device", "Batch ms/query", "Ratio",
                               "RSS GiB", "CUDA GiB"], costs),
    }


def run(output):
    require(not output.exists(), "Refusing to overwrite an existing consolidation")
    v2_dir = RESULTS / "lecardv2_cost_benchmark_20261122"
    paths = list(v2_dir.glob("*.json")) + [Path(__file__)]
    paths += [RESULTS / name for name in (
        "train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl",
        "lecardv2_expert_router_score_cache.json")]
    # Snapshot immutable experiment artifacts before reading them.
    for name in ("lecard_seed_repeats_analysis_20261120",
                 "lecardv2_seed_repeats_analysis_20261118",
                 "lecard_cost_benchmark_analysis_20261121",
                 "lecard_main_comparison_statistics_20261120",
                 "lecardv2_disjoint_statistics_20261116",
                 "lecard_cross_encoder_statistics_20261114", "lecard_sailer_statistics_20261115",
                 "lecardv2_cross_encoder_statistics_20261119",
                 "lecardv2_sailer_statistics_20261118"):
        paths += list((RESULTS / name).glob("*.json"))
    before = {str(path): sha(path) for path in paths}
    audit = audit_v2(v2_dir)
    tables = build_tables(audit)
    require(all(sha(Path(path)) == digest for path, digest in before.items()), "Source changed")
    output.mkdir(parents=True)
    bench.save(output / "v2_cost_audit.json", audit)
    bench.save(output / "tables.json", tables)
    (output / "tables.md").write_text(tables_markdown(tables), encoding="utf-8")
    for name, content in export_latex(tables).items():
        (output / name).write_text(content, encoding="utf-8")
    bench.save(output / "complete.json", {
        "audit_complete": True, "consolidation_complete": True, "sources_unchanged": True,
        "input_sha256": before, "code_sha256": sha(Path(__file__)),
        "artifact_sha256": {path.name: sha(path) for path in output.iterdir() if path.is_file()},
        "training_performed": False, "new_timing_performed": False,
        "new_significance_tests_performed": False, "whole_manuscript_complete": False})
    print(f"V2 cost audit and unified tables complete: {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    run(parser.parse_args().output_dir)
