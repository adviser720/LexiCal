"""Benchmark the frozen seed43 LeCaRD pipeline without training or selection."""

from __future__ import annotations

import argparse
from collections import defaultdict
import gc
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import statistics
import sys
import threading
import time


HERE = Path(__file__).resolve().parent
METHODS = ("selected_lexical", "selected_lexical_plus_charge", "lexical_calibrated")
PROTOCOL = "lecard_seed43_existing_pair_forward_cost_v1"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_object)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def object_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     allow_nan=False).encode("utf-8")).hexdigest()


def verify_package():
    package = read(HERE / "package.json")
    for name, digest in package["file_sha256"].items():
        require(sha(HERE / name) == digest, f"Benchmark package file changed: {name}")
    require(package["protocol"] == PROTOCOL, "Wrong benchmark package")
    return read(HERE / "reference.json"), package


def settings(args):
    require(args.repeats == 3 and args.warmups == 1 and args.batch_size == 96
            and args.cpu_threads == 1 and args.device == "cuda",
            "Frozen protocol requires repeats=3, warmups=1, batch_size=96, cpu_threads=1, cuda")
    return {name: (str(getattr(args, name).resolve()) if name.endswith("_dir")
                   or name == "model_name" else getattr(args, name))
            for name in ("run_dir", "data_dir", "model_name", "output_dir",
                         "repeats", "warmups", "batch_size", "cpu_threads", "device")}


def validate_output(args):
    output = args.output_dir.resolve()
    for root in (args.run_dir, args.data_dir, args.model_name):
        require(not output.is_relative_to(root.resolve()),
                "Benchmark output must be outside original run, data and model directories")


def verify_inputs(args, reference):
    hashes = {}

    def check(path, digest):
        path = Path(path).resolve()
        require(path.is_file(), f"Missing frozen input/checkpoint: {path}")
        actual = sha(path)
        require(actual == digest, f"Frozen input/checkpoint hash mismatch: {path}")
        hashes[str(path)] = actual

    for name, digest in reference["run_files"].items():
        check(args.run_dir / name, digest)
    for name, digest in reference["data_files"].items():
        check(args.data_dir / name, digest)
    for name, digest in reference["encoder_files"].items():
        check(args.model_name / name, digest)
    manifest = read(args.run_dir / "manifest.json")
    require(manifest["run_id"] == reference["run_id"]
            and manifest["settings"]["training_seed"] == 43
            and manifest["settings"]["split_seed"] == 42, "Wrong fixed seed43 run")
    return hashes


def assert_scores(actual, expected, tolerance):
    require(set(actual) == set(expected), "Prediction query coverage differs")
    for qid, rows in expected.items():
        require(set(actual[qid]) == set(rows), f"Prediction candidates differ: {qid}")
        for cid, value in rows.items():
            score = actual[qid][cid]
            require(math.isfinite(score) and abs(score - value) <= tolerance,
                    f"Frozen prediction differs: {qid}/{cid}: {score} versus {value}")


def method_weights(selection, method, cv):
    source = {"selected_lexical": selection["lexical_backbone"],
              "selected_lexical_plus_charge": f"fusion_{selection['lexical_backbone']}_charge_jaccard",
              "lexical_calibrated": selection["selected_method"]}[method]
    return source, ({cv.SINGLES[source]: 1.0} if source in cv.SINGLES else
                    selection["methods"][source]["weights"])


def score_and_rank(method, groups, selection, lexical_score, charge_score, lse_score, cv):
    source, weights = method_weights(selection, method, cv)
    raw = {selection["lexical_backbone"]: lexical_score()}
    if "charge" in weights:
        raw["charge"] = charge_score()
    if "lse" in weights:
        raw["lse"] = lse_score()
    if source in cv.SINGLES:
        scores = raw[cv.SINGLES[source]]
    else:
        norms = {name: cv.evaluation.minmax_normalize_scores(values, groups)
                 for name, values in raw.items()}
        scores = cv.calibration.fuse(norms, groups, weights)
    rankings = {
        qid: [cid for _, cid, _, _ in cv.evaluation.rank_scored_candidates(scores[qid], rows)]
        for qid, rows in groups.items()
    }
    return {"scores": scores, "rankings": rankings, "expert_scores": raw}


def round_order(round_index):
    offset = round_index % len(METHODS)
    return METHODS[offset:] + METHODS[:offset]


def summarize_samples(rows):
    values = [row["seconds"] for row in rows]
    require(len(values) == 3 and all(math.isfinite(x) and x > 0 for x in values),
            "Expected three positive complete timing samples")
    return {"seconds_mean": statistics.mean(values), "seconds_median": statistics.median(values),
            "seconds_sample_sd": statistics.stdev(values), "seconds_min": min(values),
            "seconds_max": max(values), "measurement_count": len(values)}


class Meter:
    """Stage-scoped sampled process RSS and synchronized CUDA memory counters."""

    def __init__(self, torch):
        import psutil
        self.torch, self.process = torch, psutil.Process()
        self.interval = 0.01

    def measure(self, function):
        torch = self.torch
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        rss_start = self.process.memory_info().rss
        allocated_start = torch.cuda.memory_allocated()
        reserved_start = torch.cuda.memory_reserved()
        samples = [rss_start]
        stop = threading.Event()

        def sample():
            while not stop.wait(self.interval):
                samples.append(self.process.memory_info().rss)

        thread = threading.Thread(target=sample, daemon=True)
        thread.start()
        started = time.perf_counter()
        try:
            result = function()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
        finally:
            stop.set()
            thread.join()
        rss_end = self.process.memory_info().rss
        peak = max(*samples, rss_end)
        return result, {
            "seconds": elapsed, "cpu_rss_start_bytes": rss_start,
            "cpu_rss_end_bytes": rss_end, "cpu_rss_sampled_peak_bytes": peak,
            "cpu_rss_sampled_increment_bytes": max(0, peak - rss_start),
            "cpu_rss_sampling_interval_seconds": self.interval,
            "cuda_allocated_start_bytes": allocated_start,
            "cuda_reserved_start_bytes": reserved_start,
            "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "cuda_peak_reserved_bytes": torch.cuda.max_memory_reserved(),
            "cuda_peak_allocated_increment_bytes": max(
                0, torch.cuda.max_memory_allocated() - allocated_start),
        }


class LexicalIndex:
    def __init__(self, texts, candidate_ids):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.ids = sorted(candidate_ids)
        self.position = {cid: i for i, cid in enumerate(self.ids)}
        self.vectorizer = TfidfVectorizer(
            analyzer="char", ngram_range=(2, 2), max_features=50000, sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform([texts[cid] for cid in self.ids])
        self.texts = texts

    def score(self, groups):
        from sklearn.metrics.pairwise import cosine_similarity
        result = {}
        for qid, rows in groups.items():
            query = self.vectorizer.transform([self.texts[qid]])
            indices = [self.position[cid] for cid, _, _ in rows]
            values = cosine_similarity(query, self.matrix[indices])[0].tolist()
            result[qid] = {cid: float(value) for (cid, _, _), value in zip(rows, values)}
        return result


class ModelScorer:
    def __init__(self, args, reference, fold, torch):
        from transformers import AutoTokenizer
        from config import LSEConfig
        from lse_model import LSEMatchModel
        self.torch, self.args, self.fold = torch, args, fold
        self.config = LSEConfig()
        for name, value in reference["model_config"].items():
            setattr(self.config, name, value)
        self.config.MODEL_NAME = str(args.model_name)
        self.config.MODEL_NAME_OR_PATH = str(args.model_name)
        checkpoint = torch.load(args.run_dir / f"fold_{fold['index']}" / "model" / "best.pt",
                                map_location="cuda", weights_only=False)
        require(checkpoint["run_provenance"] == fold["provenance"],
                "Checkpoint internal provenance differs")
        require(checkpoint["best_epoch"] == fold["best_epoch"], "Checkpoint epoch differs")
        self.tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
        self.model = LSEMatchModel(self.config).to("cuda")
        self.model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        self.model.eval()
        self.dataset = None

    def prepare(self):
        from data import LSEDataset
        directory = self.args.run_dir / f"fold_{self.fold['index']}"
        self.dataset = LSEDataset(str(directory / "scoring_cases.jsonl"),
                                  str(directory / "test_pairs.jsonl"),
                                  self.tokenizer, self.config)
        require(len(self.dataset.pairs) == self.fold["pair_count"],
                "Dataset dropped or added pairs")
        return {"token_cache_case_count": len(self.dataset.encoded_cases),
                "test_pair_count": len(self.dataset.pairs),
                "test_unique_case_count": len({
                    cid for row in self.dataset.pairs
                    for cid in (row["case_id_a"], row["case_id_b"])}),
                "cache_type": "CPU tokenized input tensors, not neural case vectors"}

    def score(self, first_batch_only=False):
        from torch.utils.data import DataLoader
        from data import lse_collate_fn
        require(self.dataset is not None, "Model dataset was not prepared")
        loader = DataLoader(self.dataset, batch_size=self.args.batch_size, shuffle=False,
                            num_workers=0, pin_memory=True, collate_fn=lse_collate_fn)
        result = defaultdict(dict)
        with self.torch.no_grad():
            for batch in loader:
                a = {key: value.to("cuda") for key, value in batch["case_a"].items()}
                b = {key: value.to("cuda") for key, value in batch["case_b"].items()}
                output = self.model(a, b)
                values = self.torch.sigmoid(output["match_logit"]).cpu().tolist()
                for qid, cid, score in zip(batch["case_id_a"], batch["case_id_b"], values):
                    result[qid][cid] = float(score)
                if first_batch_only:
                    break
        return dict(result)


def software():
    versions = {}
    for name in ("torch", "transformers", "numpy", "scikit-learn", "psutil"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    return {"python": platform.python_version(), "platform": platform.platform(),
            "library_versions": versions,
            "thread_environment": {name: os.environ.get(name) for name in
                                   ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")}}


def prepare_torch():
    import torch
    require(torch.cuda.is_available(), "CUDA unavailable; do not substitute CPU timings")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    return torch


def run_measurements(args, reference, cv, torch, scorer_factory=ModelScorer, meter_factory=Meter):
    from threadpoolctl import threadpool_limits
    meter = meter_factory(torch)
    preparations = {}
    def load_texts():
        texts, charges = {}, {}
        for row in cv.case_rows(args.data_dir / "cases.jsonl"):
            cid = row["case_id"]
            require(cid not in texts, f"Duplicate source case: {cid}")
            texts[cid] = (row["raw_text"] if reference["lexical_text_mode"] == "raw_text"
                          else cv.evaluation.build_case_text(row))
            charges[cid] = cv.evaluation.extract_charge_set(row)
        return texts, charges
    (texts, charges), preparations["case_scan_legacy_text_and_charge_sets"] = meter.measure(load_texts)
    all_candidates = reference["lexical_candidate_ids"]
    with threadpool_limits(limits=1):
        index, preparations["global_tfidf_index_build"] = meter.measure(
            lambda: LexicalIndex(texts, all_candidates))
        preparation_path = args.output_dir / "shared_preparation.json"
        if preparation_path.exists():
            attempt = 1
            while (args.output_dir / f"shared_preparation_resume_{attempt}.json").exists():
                attempt += 1
            preparation_path = args.output_dir / f"shared_preparation_resume_{attempt}.json"
        save(preparation_path, preparations)
        folds = []
        for fold in reference["folds"]:
            output = args.output_dir / f"fold_{fold['index']}.json"
            if output.exists():
                record = read(output)
                require(record["benchmark_id"] == args.benchmark_id and record["complete"],
                        "Existing timing fold has the wrong identity")
                require(record["record_sha256"] == object_hash(
                    {key: value for key, value in record.items() if key != "record_sha256"}),
                    "Completed timing fold content changed")
                require(record["hardware"] == hardware(torch), "Resume hardware changed")
                require(record["software"] == software(), "Resume software changed")
                folds.append(record)
                print(f"Reusing completed timing fold {fold['index']}", flush=True)
                continue
            directory = args.run_dir / f"fold_{fold['index']}"
            groups = cv.calibration.load_pairs(directory / "test_pairs.jsonl")
            require(list(groups) == fold["query_ids"], "Fixed test query order changed")
            frozen = read(directory / "test_scores.json")["scores"]
            selection = read(directory / "calibration.json")["selection"]
            require(selection == fold["selection"], "Frozen calibration changed")
            lexical = lambda: index.score(groups)
            charge = lambda: cv.evaluation.build_charge_scores(
                groups, list(groups), charges, "jaccard")
            assert_scores(lexical(), frozen["tfidf"], 1e-12)
            assert_scores(charge(), frozen["charge"], 1e-12)
            model, loading = meter.measure(lambda: scorer_factory(args, reference, fold, torch))
            token_counts, tokenizing = meter.measure(model.prepare)
            functions = {method: lambda name=method: score_and_rank(
                name, groups, selection, lexical, charge, model.score, cv) for method in METHODS}
            # Verification and evaluation are outside every recorded online timing.
            frozen_results = cv.evaluate_frozen(selection, frozen, groups)
            for _ in range(args.warmups):
                for method in METHODS:
                    functions[method]()
            measurements = {method: [] for method in METHODS}
            first_predictions = None
            for round_index in range(args.repeats):
                for position, method in enumerate(round_order(round_index)):
                    result, timing = meter.measure(functions[method])
                    expected_method = frozen_results[method]["selected_method"]
                    _, weights = method_weights(selection, method, cv)
                    if expected_method in cv.SINGLES:
                        expected = frozen[cv.SINGLES[expected_method]]
                    else:
                        norms = {expert: cv.evaluation.minmax_normalize_scores(values, groups)
                                 for expert, values in frozen.items()}
                        expected = cv.calibration.fuse(norms, groups, weights)
                    assert_scores(result["scores"], expected, 1e-6 if "lse" in weights else 1e-12)
                    for expert in weights:
                        assert_scores(result["expert_scores"][expert], frozen[expert],
                                      1e-6 if expert == "lse" else 1e-12)
                    _, per_query = cv.calibration.measure(result["scores"], groups)
                    for qid, row in per_query.items():
                        for metric in cv.calibration.MAIN_METRICS:
                            require(abs(row[metric] - frozen_results[method]["test_per_query_metrics"]
                                        [qid][metric]) <= 1e-10,
                                    f"Ranking metric changed: {method}/{qid}/{metric}")
                    if method == "lexical_calibrated" and first_predictions is None:
                        first_predictions = result
                    timing.update(round_index=round_index, position=position,
                                  query_count=len(groups), pair_count=fold["pair_count"])
                    measurements[method].append(timing)
                    print(f"Fold {fold['index']} round {round_index+1}/3 {method}: "
                          f"{timing['seconds']:.3f}s", flush=True)
            summaries = {method: summarize_samples(rows) for method, rows in measurements.items()}
            lexical_mean = summaries["selected_lexical"]["seconds_mean"]
            for row in summaries.values():
                row.update(amortized_ms_per_query=1000 * row["seconds_mean"] / len(groups),
                           amortized_ms_per_pair=1000 * row["seconds_mean"] / fold["pair_count"],
                           ratio_to_lexical_mean=row["seconds_mean"] / lexical_mean)
            record = {"benchmark_id": args.benchmark_id, "complete": True, "fold_index": fold["index"],
                      "query_ids": list(groups), "pair_count": fold["pair_count"],
                      "selection": selection, "model_load": loading, "dataset_preparation": tokenizing,
                      "token_cache": token_counts, "measurements": measurements, "summary": summaries,
                      "first_pipeline_predictions": first_predictions,
                      "hardware": hardware(torch), "software": software()}
            record["record_sha256"] = object_hash(record)
            save(output, record)
            folds.append(record)
            del functions, model
            gc.collect()
            torch.cuda.empty_cache()
    return folds


def hardware(torch):
    cpu = platform.processor()
    info = Path("/proc/cpuinfo")
    if info.is_file():
        cpu = next((line.partition(":")[2].strip() for line in info.read_text().splitlines()
                    if line.startswith("model name")), cpu)
    properties = torch.cuda.get_device_properties(0)
    return {"cpu": cpu, "logical_cpu_count": os.cpu_count(),
            "gpu": torch.cuda.get_device_name(0),
            "gpu_total_memory_bytes": properties.total_memory,
            "gpu_uuid": str(getattr(properties, "uuid", "unavailable")),
            "cuda_runtime": torch.version.cuda, "cpu_threads": torch.get_num_threads(),
            "tf32_matmul": torch.backends.cuda.matmul.allow_tf32,
            "tf32_cudnn": torch.backends.cudnn.allow_tf32}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("run_dir", "data_dir", "model_name", "output_dir"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmups", type=int, default=1)
    parser.add_argument("--cpu_threads", type=int, default=1)
    parser.add_argument("--device", choices=("cuda",), default="cuda")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--check_model", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    require(not (args.dry_run and args.check_model), "Choose one precheck mode")
    validate_output(args)
    frozen_settings = settings(args)
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ[name] = "1"
    reference, package = verify_package()
    print("Verifying five fixed folds, original inputs, encoder and checkpoint bytes...", flush=True)
    hashes = verify_inputs(args, reference)
    manifest = {"protocol": PROTOCOL, "settings": frozen_settings,
                "reference_sha256": sha(HERE / "reference.json"),
                "package_sha256": sha(HERE / "package.json"), "input_sha256": hashes}
    args.benchmark_id = object_hash(manifest)
    manifest["benchmark_id"] = args.benchmark_id
    manifest_path = args.output_dir / "manifest.json"
    if manifest_path.exists():
        require(args.resume, "Existing output requires --resume; do not delete the directory")
        require(read(manifest_path) == manifest, "Resume configuration/input identity changed")
    else:
        require(not args.output_dir.exists() or not any(args.output_dir.iterdir()),
                "Unrecognized nonempty benchmark directory")
        save(manifest_path, manifest)
    if args.dry_run:
        save(args.output_dir / "dry_run.json", {
            "dry_run_passed": True, "benchmark_complete": False, "benchmark_id": args.benchmark_id,
            "queries": 107, "pairs": 10718, "model_loaded": False,
            "gpu_checked": False, "training_performed": False, "software": software()})
        print("Dry run passed. No model loaded, GPU checked, training or timing performed.", flush=True)
        return
    torch = prepare_torch()
    import run_lecard_nested_cv as cv
    if args.check_model:
        fold = reference["folds"][0]
        model = ModelScorer(args, reference, fold, torch)
        counts = model.prepare()
        scores = model.score(first_batch_only=True)
        cached = read(args.run_dir / "fold_1" / "test_scores.json")["scores"]["lse"]
        subset = {qid: {cid: cached[qid][cid] for cid in rows} for qid, rows in scores.items()}
        assert_scores(scores, subset, 1e-6)
        save(args.output_dir / "model_smoke_test.json", {
            "model_smoke_passed": True, "benchmark_complete": False,
            "benchmark_id": args.benchmark_id, "checked_pairs": sum(map(len, scores.values())),
            "token_cache": counts, "prediction_tolerance": 1e-6,
            "hardware": hardware(torch), "software": software(), "training_performed": False})
        print("Model smoke test passed. First batch matches frozen LSE scores. "
              "No ranking evaluation, training or benchmark measurements performed.", flush=True)
        return
    if (args.output_dir / "complete.json").exists():
        marker = read(args.output_dir / "complete.json")
        require(marker["benchmark_id"] == args.benchmark_id, "Completed timing identity changed")
        for name, digest in marker["artifact_sha256"].items():
            require(sha(args.output_dir / name) == digest, f"Completed timing artifact changed: {name}")
        print("All five timing folds already complete; existing results retained.", flush=True)
        return
    folds = run_measurements(args, reference, cv, torch)
    require(len(folds) == 5 and sum(len(f["query_ids"]) for f in folds) == 107,
            "Incomplete timing fold coverage")
    for path, digest in hashes.items():
        require(sha(path) == digest, f"Original source/checkpoint changed during timing: {path}")
    result = {
        "benchmark_complete": True, "benchmark_id": args.benchmark_id,
        "protocol": reference["timing_plan"], "fold_count": 5, "query_count": 107, "pair_count": 10718,
        "summary": {method: {
            "five_fold_sum_seconds": sum(f["summary"][method]["seconds_mean"] for f in folds),
            "five_fold_equal_mean_ms_per_query": statistics.mean(
                f["summary"][method]["amortized_ms_per_query"] for f in folds),
            "pooled_batch_amortized_ms_per_query": 1000 * sum(
                f["summary"][method]["seconds_mean"] for f in folds) / 107,
        } for method in METHODS},
        "hardware": hardware(torch), "software": software(),
        "training_performed": False, "recalibration_performed": False,
        "test_configuration_selection_performed": False, "sources_unchanged": True}
    save(args.output_dir / "summary.json", result)
    names = ["manifest.json", "shared_preparation.json", "summary.json"] + [
        f"fold_{i}.json" for i in range(1, 6)]
    save(args.output_dir / "complete.json", {
        "benchmark_complete": True, "benchmark_id": args.benchmark_id,
        "artifact_sha256": {name: sha(args.output_dir / name) for name in names},
        "original_sources_unchanged": True, "training_performed": False})
    print(f"All five timing folds complete. Copy the whole output directory: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
