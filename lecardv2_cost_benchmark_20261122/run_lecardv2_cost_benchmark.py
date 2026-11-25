"""Time the frozen zero-LSE LeCaRDv2 pipeline on CPU, without training."""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import threading
import time

import eval_fusion as evaluation
import recalibrate_cached_fusion as calibration


HERE = Path(__file__).resolve().parent
PROTOCOL = "lecardv2_seed43_zero_lse_cpu_cost_v1"
METHODS = ("bm25", "charge_jaccard", "validation_selected_pipeline")
METRICS = calibration.MAIN_METRICS
BM25_TOLERANCE = 1e-9
FUSION_TOLERANCE = 1e-12
METRIC_TOLERANCE = 1e-10
read, sha = calibration.read_json, calibration.sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def round_order(index):
    offset = index % len(METHODS)
    return METHODS[offset:] + METHODS[:offset]


def summarize(rows, query_count, pair_count):
    values = [row["seconds"] for row in rows]
    require(len(values) == 3 and all(math.isfinite(v) and v > 0 for v in values),
            "Expected three complete positive timing samples")
    mean = statistics.mean(values)
    return {
        "measurement_count": 3, "seconds_mean": mean,
        "seconds_median": statistics.median(values),
        "seconds_sample_sd": statistics.stdev(values),
        "seconds_min": min(values), "seconds_max": max(values),
        "batch_amortized_ms_per_query": mean * 1000 / query_count,
        "batch_amortized_ms_per_pair": mean * 1000 / pair_count,
        "pairs_per_second": pair_count / mean,
        "cpu_rss_sampled_peak_bytes": max(row["cpu_rss_sampled_peak_bytes"] for row in rows),
        "cpu_rss_sampled_increment_peak_bytes": max(
            row["cpu_rss_sampled_increment_bytes"] for row in rows),
    }


class CPUMeter:
    def __init__(self):
        import psutil
        self.process = psutil.Process()

    def measure(self, function):
        start = self.process.memory_info().rss
        samples, stop = [start], threading.Event()

        def sample():
            while not stop.wait(0.01):
                samples.append(self.process.memory_info().rss)

        worker = threading.Thread(target=sample, daemon=True)
        worker.start()
        started = time.perf_counter()
        try:
            value = function()
            seconds = time.perf_counter() - started
        finally:
            stop.set()
            worker.join()
        end = self.process.memory_info().rss
        peak = max(*samples, end)
        return value, {
            "seconds": seconds, "cpu_rss_start_bytes": start, "cpu_rss_end_bytes": end,
            "cpu_rss_sampled_peak_bytes": peak,
            "cpu_rss_sampled_increment_bytes": peak - start,
            "cpu_rss_sampling_interval_seconds": 0.01,
            "gpu_used": False,
        }


def hardware():
    cpu = platform.processor()
    path = Path("/proc/cpuinfo")
    if path.is_file():
        cpu = next((row.partition(":")[2].strip() for row in path.read_text().splitlines()
                    if row.startswith("model name")), cpu)
    return {"cpu": cpu, "logical_cpu_count": os.cpu_count(),
            "hostname": platform.node(), "cpu_threads": 1, "gpu_used": False}


def software():
    libraries = {}
    for name in ("psutil", "threadpoolctl", "jieba", "numpy", "scikit-learn"):
        try:
            libraries[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            libraries[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "python_executable": str(Path(os.sys.executable).resolve()),
            "library_versions": libraries,
            "tokenizer": "jieba" if hasattr(evaluation, "jieba") else "char_unigram_bigram",
            "thread_environment": {name: os.environ.get(name) for name in
                                   ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}


def verify_package():
    marker = read(HERE / "package.json")
    require(marker["protocol"] == PROTOCOL, "Wrong package protocol")
    for name, digest in marker["file_sha256"].items():
        require(sha(HERE / name) == digest, f"Package file changed: {name}")
    reference = read(HERE / "reference.json")
    require(reference["protocol"] == PROTOCOL and reference["training_seed"] == 43
            and reference["selected_method"] == "fusion_bm25_charge_jaccard"
            and reference["weights"] == {"bm25": 0.55, "charge": 0.45},
            "Wrong frozen zero-LSE pipeline")
    return reference


def verify_inputs(args, reference):
    hashes = {}
    for field, root in (("run_files", args.run_dir), ("data_files", args.data_dir)):
        for name, digest in reference[field].items():
            path = root / name
            require(sha(path) == digest, f"Frozen input hash differs: {path}")
            hashes[str(path.resolve())] = digest
    require(sha(args.score_cache) == reference["score_cache_sha256"], "Wrong original score cache")
    hashes[str(args.score_cache.resolve())] = reference["score_cache_sha256"]
    manifest = read(args.run_dir / "manifest.json")
    result = read(args.run_dir / "result.json")
    require(manifest["run_id"] == reference["run_id"] and manifest["settings"]["seed"] == 43
            and manifest["settings"]["batch_size"] == 96
            and manifest["role_query_counts"] == reference["role_query_counts"],
            "Wrong source run or query roles")
    require(result["complete"] and result["selection"]["method"] == reference["selected_method"]
            and result["selection"]["uses_test_results"] is False
            and result["test_query_ids"] == reference["query_ids"], "Selection/query identity differs")
    require(result["methods"][reference["selected_method"]]["cache_weights"]
            == reference["weights"], "Frozen weights differ")
    groups = calibration.load_pairs(args.data_dir / "test_pairs.jsonl")
    require(set(groups) == set(reference["query_ids"]), "Fixed test query coverage differs")
    groups = {qid: groups[qid] for qid in reference["query_ids"]}
    require(len(groups) == reference["query_count"] == 160
            and sum(map(len, groups.values())) == reference["pair_count"], "Test workload differs")
    frozen = read(args.run_dir / "fold_1/test_scores.json")["scores"]
    cached = read(args.score_cache)["splits"]["test"]
    for expert in ("bm25", "charge"):
        require(frozen[expert] == cached[expert], f"Frozen lexical cache differs: {expert}")
        require(set(frozen[expert]) == set(groups), "Frozen query coverage differs")
        for qid, rows in groups.items():
            require(set(frozen[expert][qid]) == {cid for cid, _, _ in rows},
                    "Frozen candidate coverage differs")
    candidates = sorted({cid for rows in groups.values() for cid, _, _ in rows})
    require(candidates == reference["candidate_ids"], "Historical test-split index corpus differs")
    return groups, {name: frozen[name] for name in ("bm25", "charge")}, hashes


def scan_cases(path, groups):
    candidates = {cid for rows in groups.values() for cid, _, _ in rows}
    needed = set(groups) | candidates
    texts, charges, seen = {}, {}, set()
    count = 0
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=calibration.unique_object)
            cid = row["case_id"]
            require(isinstance(cid, str) and cid and cid not in seen, "Invalid/duplicate case ID")
            seen.add(cid)
            count += 1
            if cid in needed:
                texts[cid] = evaluation.build_case_text(row)
                charges[cid] = evaluation.extract_charge_set(row)
    require(set(texts) == needed and all(text.strip() for text in texts.values()),
            "Missing/empty referenced legacy text")
    return texts, charges, {"scanned_case_count": count, "used_case_count": len(texts),
                           "candidate_count": len(candidates), "query_count": len(groups)}


class BM25Index:
    def __init__(self, texts, tokens, candidate_ids):
        self.texts, self.ids = texts, list(candidate_ids)
        self.positions = {cid: index for index, cid in enumerate(self.ids)}
        self.model = evaluation.BM25(k1=evaluation.BM25_K1, b=evaluation.BM25_B)
        self.model.fit([tokens[cid] for cid in self.ids])

    def score(self, groups):
        scores = {}
        for qid, rows in groups.items():
            query = evaluation.tokenize(self.texts[qid])
            require(query, f"Empty query tokens: {qid}")
            scores[qid] = {cid: self.model.score_one(query, self.positions[cid])
                           for cid, _, _ in rows}
        return scores

    def state(self):
        return {
            "candidate_ids": self.ids, "corpus_size": self.model.corpus_size,
            "avgdl": self.model.avgdl, "doc_len_sha256": object_hash(self.model.doc_len),
            "idf_sha256": object_hash(self.model.idf),
            "k1": self.model.k1, "b": self.model.b,
            "fit_scope": "Original test-split candidate union, not all 800 queries",
            "query_tokenization": "Inside each online scoring call",
        }


def score_and_rank(method, groups, index, charges, weights):
    require(method in METHODS, "Unknown timing method")
    raw = {}
    if method != "charge_jaccard":
        raw["bm25"] = index.score(groups)
    if method != "bm25":
        raw["charge"] = evaluation.build_charge_scores(groups, list(groups), charges, "jaccard")
    if method == "validation_selected_pipeline":
        norms = {name: evaluation.minmax_normalize_scores(values, groups)
                 for name, values in raw.items()}
        scores = calibration.fuse(norms, groups, weights)
    else:
        scores = raw["bm25" if method == "bm25" else "charge"]
    ranks = {qid: [cid for _, cid, _, _ in evaluation.rank_scored_candidates(scores[qid], rows)]
             for qid, rows in groups.items()}
    return {"scores": scores, "rankings": ranks, "expert_scores": raw}


def compare_scores(actual, expected, tolerance):
    require(set(actual) == set(expected), "Scoring query coverage differs")
    differences = []
    for qid, rows in expected.items():
        require(set(actual[qid]) == set(rows), "Scoring candidate coverage differs")
        for cid, value in rows.items():
            score = actual[qid][cid]
            require(math.isfinite(score) and math.isfinite(value), "Nonfinite score")
            differences.append({"query_id": qid, "candidate_id": cid,
                                "reconstructed": score, "frozen": value,
                                "absolute_difference": abs(score - value)})
    require(differences, "No scores to compare")
    failures = [row for row in differences if row["absolute_difference"] > tolerance]
    return {
        "passed": not failures, "tolerance": tolerance, "mismatch_count": len(failures),
        "pair_count": len(differences),
        "max_absolute_difference": max(row["absolute_difference"] for row in differences),
        "largest_differences": sorted(differences, key=lambda row: -row["absolute_difference"])[:5],
    }


def expected_scores(method, groups, frozen, weights):
    if method != "validation_selected_pipeline":
        return frozen["bm25" if method == "bm25" else "charge"]
    norms = {name: evaluation.minmax_normalize_scores(values, groups)
             for name, values in frozen.items()}
    return calibration.fuse(norms, groups, weights)


def verify_prediction(prediction, method, groups, frozen, reference):
    checks = {name: compare_scores(values, frozen[name],
                                   BM25_TOLERANCE if name == "bm25" else 1e-12)
              for name, values in prediction["expert_scores"].items()}
    expected = expected_scores(method, groups, frozen, reference["weights"])
    checks["output"] = compare_scores(prediction["scores"], expected,
                                     BM25_TOLERANCE if method == "bm25" else FUSION_TOLERANCE)
    metrics, per_query = calibration.measure(prediction["scores"], groups)
    _, expected_queries = calibration.measure(expected, groups)
    metric_passed = all(abs(per_query[qid][metric] - expected_queries[qid][metric])
                        <= METRIC_TOLERANCE for qid in groups for metric in METRICS)
    metric_passed = metric_passed and all(
        abs(metrics[metric] - reference["expected_metrics"][method][metric])
        <= METRIC_TOLERANCE for metric in METRICS)
    return {"passed": metric_passed and all(row["passed"] for row in checks.values()),
            "scores": checks, "ranking_metrics_passed": metric_passed,
            "metrics": {name: metrics[name] for name in METRICS}}


def prepare(args, groups, reference, meter=None):
    preparation = {}

    def run(name, function):
        if meter is None:
            return function()
        value, record = meter.measure(function)
        preparation[name] = record
        return value

    texts, charges, counts = run("case_scan_legacy_text_and_charge_sets",
                                lambda: scan_cases(args.data_dir / "cases.jsonl", groups))
    tokens = run("candidate_tokenization", lambda: {
        cid: evaluation.tokenize(texts[cid]) for cid in reference["candidate_ids"]})
    index = run("test_split_bm25_index_build",
                lambda: BM25Index(texts, tokens, reference["candidate_ids"]))
    return index, charges, counts, preparation


def verify_source_immutability(hashes):
    for path, digest in hashes.items():
        require(sha(Path(path)) == digest, f"Source changed during run: {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run_dir", "data_dir", "score_cache", "output_dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu_threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu",), default="cpu")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--check_scores", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    require(args.repeats == 3 and args.warmups == 1 and args.cpu_threads == 1,
            "Keep frozen repeats=3, warmups=1, cpu_threads=1")
    require(not (args.dry_run and args.check_scores), "Choose one precheck mode")
    for root in (args.run_dir, args.data_dir, HERE):
        require(not args.output_dir.resolve().is_relative_to(root.resolve()),
                "Output must be separate from original data, run and code")
    require(not args.score_cache.resolve().is_relative_to(args.output_dir.resolve()),
            "Output must not contain the original score cache")
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    reference = verify_package()
    print("Verifying frozen v2 data, 160 test queries, calibration and score cache...", flush=True)
    groups, frozen, hashes = verify_inputs(args, reference)
    hashes.update({str((HERE / name).resolve()): sha(HERE / name)
                   for name in (*read(HERE / "package.json")["file_sha256"], "package.json")})
    settings = {name: str(getattr(args, name).resolve()) for name in
                ("run_dir", "data_dir", "score_cache", "output_dir")}
    settings.update(repeats=3, warmups=1, cpu_threads=1, device="cpu")
    identity = {
        "protocol": PROTOCOL, "settings": settings,
        "reference_sha256": sha(HERE / "reference.json"),
        "package_sha256": sha(HERE / "package.json"), "input_sha256": hashes,
    }
    benchmark_id = object_hash(identity)
    manifest = {"benchmark_id": benchmark_id, **identity}
    path = args.output_dir / "manifest.json"
    if path.exists():
        require(args.resume and read(path) == manifest, "Existing output requires identical --resume")
    else:
        require(not args.resume, "Cannot resume without manifest.json")
        require(not args.output_dir.exists() or not any(args.output_dir.iterdir()),
                "Use a new empty benchmark output directory")
        save(path, manifest)
    environment, machine = software(), hardware()
    if args.dry_run:
        verify_source_immutability(hashes)
        save(args.output_dir / "dry_run.json", {
            "benchmark_id": benchmark_id, "dry_run_passed": True,
            "query_count": len(groups), "pair_count": reference["pair_count"],
            "software": environment, "hardware": machine,
            "model_loaded": False, "training_performed": False, "benchmark_complete": False,
        })
        print("Dry run passed. No model/GPU, score reconstruction, training or timing performed.",
              flush=True)
        return
    dry = read(args.output_dir / "dry_run.json")
    require(dry["dry_run_passed"] and dry["benchmark_id"] == benchmark_id
            and dry["software"] == environment and dry["hardware"] == machine,
            "Run dry_run first in the same hardware/software environment")
    complete = args.output_dir / "complete.json"
    if complete.exists():
        marker = read(complete)
        require(marker["benchmark_id"] == benchmark_id and marker["benchmark_complete"],
                "Wrong completed timing identity")
        summary = read(args.output_dir / "summary.json")
        require(summary["software"] == environment and summary["hardware"] == machine,
                "Completed timing hardware/software changed")
        for name, digest in marker["artifact_sha256"].items():
            require(sha(args.output_dir / name) == digest, f"Completed artifact changed: {name}")
        print("V2 CPU timing already complete; existing results retained.", flush=True)
        return
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        if args.check_scores:
            index, charges, counts, _ = prepare(args, groups, reference)
            checks = {method: verify_prediction(
                score_and_rank(method, groups, index, charges, reference["weights"]),
                method, groups, frozen, reference) for method in METHODS}
            passed = all(check["passed"] for check in checks.values())
            verify_source_immutability(hashes)
            save(args.output_dir / "score_precheck.json", {
                "benchmark_id": benchmark_id, "score_reconstruction_passed": passed,
                "checks": checks, "counts": counts, "hardware": machine, "software": environment,
                "training_performed": False, "model_loaded": False, "benchmark_complete": False,
            })
            save(args.output_dir / "bm25_index_state.json", index.state())
            for method, check in checks.items():
                print(f"{method}: scores/metrics {'MATCH' if check['passed'] else 'DID NOT MATCH'}",
                      flush=True)
            print(f"V2 score reconstruction {'PASSED' if passed else 'DID NOT MATCH'}. "
                  "No model/GPU, training or benchmark timing performed.", flush=True)
            return
        precheck = read(args.output_dir / "score_precheck.json")
        require(precheck["benchmark_id"] == benchmark_id and precheck["score_reconstruction_passed"]
                and precheck["software"] == environment and precheck["hardware"] == machine,
                "Matching check_scores required before timing; do not relax tolerances")
        meter = CPUMeter()
        index, charges, counts, preparation = prepare(args, groups, reference, meter)
        require(read(args.output_dir / "bm25_index_state.json") == index.state(),
                "BM25 index differs from passed score precheck")
        preparation_path = args.output_dir / "shared_preparation.json"
        if preparation_path.exists():
            attempt = 1
            while (args.output_dir / f"shared_preparation_resume_{attempt}.json").exists():
                attempt += 1
            preparation_path = args.output_dir / f"shared_preparation_resume_{attempt}.json"
        save(preparation_path, preparation)
        functions = {method: lambda name=method: score_and_rank(
            name, groups, index, charges, reference["weights"]) for method in METHODS}
        for method in METHODS:
            prediction = functions[method]()
            require(verify_prediction(prediction, method, groups, frozen, reference)["passed"],
                    f"Pre-timing prediction differs: {method}")
        del prediction
        measurements, predictions, verified_metrics = {name: [] for name in METHODS}, {}, {}
        for round_index in range(3):
            for position, method in enumerate(round_order(round_index)):
                prediction, timing = meter.measure(functions[method])
                check = verify_prediction(prediction, method, groups, frozen, reference)
                require(check["passed"], f"Frozen scores or ranking metrics changed: {method}")
                timing.update(round_index=round_index, position=position,
                              query_count=len(groups), pair_count=reference["pair_count"])
                measurements[method].append(timing)
                if method not in predictions:
                    predictions[method] = prediction
                verified_metrics[method] = check["metrics"]
                print(f"V2 round {round_index+1}/3 {method}: {timing['seconds']:.6f}s", flush=True)
        del functions
        gc.collect()
    verify_source_immutability(hashes)
    stats = {method: summarize(rows, len(groups), reference["pair_count"])
             for method, rows in measurements.items()}
    for row in stats.values():
        row["ratio_to_bm25_mean"] = row["seconds_mean"] / stats["bm25"]["seconds_mean"]
    result = {
        "benchmark_id": benchmark_id, "benchmark_complete": True, "counts": counts,
        "hardware": machine, "software": environment, "weights": reference["weights"],
        "measurements": measurements, "summary": stats, "first_round_predictions": predictions,
        "verified_metrics": verified_metrics, "gpu_used": False, "model_loaded": False,
        "training_performed": False, "recalibration_performed": False,
    }
    result["record_sha256"] = object_hash(result)
    save(args.output_dir / "result.json", result)
    save(args.output_dir / "summary.json", {
        "benchmark_id": benchmark_id, "benchmark_complete": True,
        "protocol": reference["timing_plan"], "counts": counts, "summary": stats,
        "verified_metrics": verified_metrics, "hardware": machine, "software": environment,
        "method_aliases": {"selected_lexical": "bm25",
                          "selected_lexical_plus_charge": "validation_selected_pipeline"},
        "gpu_used": False, "training_performed": False, "model_loaded": False,
        "recalibration_performed": False, "sources_unchanged": True,
    })
    names = ("manifest.json", "dry_run.json", "score_precheck.json", "bm25_index_state.json",
             "shared_preparation.json", "result.json", "summary.json")
    names += tuple(path.name for path in sorted(
        args.output_dir.glob("shared_preparation_resume_*.json")))
    save(complete, {
        "benchmark_id": benchmark_id, "benchmark_complete": True, "sources_unchanged": True,
        "artifact_sha256": {name: sha(args.output_dir / name) for name in names},
        "gpu_used": False, "training_performed": False,
    })
    print(f"V2 CPU timing complete. Copy the whole output directory: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
