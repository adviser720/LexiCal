"""Read-only reconstruction of the pinned supervised LeCaRDv2 CE result."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path, PurePosixPath
import statistics
import struct
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "lecardv2_cross_encoder_20261118"
RESULTS = ROOT / "\u5f85\u6838\u67e5\u7ed3\u679c"
sys.path.insert(0, str(RELEASE))
import run_cross_encoder_lecardv2 as runner
import audit_lecardv2_disjoint_validation as metric_audit

# The formula helper imports another release; retain the CE runtime identity.
sys.path.insert(0, str(RELEASE))
cv, read, sha, require, save = runner.cv, runner.read, runner.sha, runner.require, runner.save
METRICS = tuple(runner.MAIN_METRICS)
BASE_FILES = ("manifest.json", "query_roles.json", "data_preflight.json",
              "initial_model.json", "model_preflight.json")
FOLD_FILES = ("split_manifest.json", "training_started.json", "history.json",
              "training_complete.json", "early_stop_scores.json", "test_scores.json")
MODEL_FILES = ("config.json", "cross_encoder_meta.json", "model.safetensors",
               "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.txt")
DERIVED_FILES = tuple(runner.locked.SPLIT_FILES)
FILES = (*BASE_FILES, "protocol_frozen.json", "result.json", "complete.json",
         *(f"fold_1/{n}" for n in FOLD_FILES),
         *(f"fold_1/best_model/{n}" for n in MODEL_FILES),
         *(f"fold_1/{n}" for n in sorted(DERIVED_FILES)))
DEFAULT_SOURCE = RESULTS / "lecardv2_cross_encoder_20261118"
DEFAULT_OUTPUT = RESULTS / "lecardv2_cross_encoder_audit_20261119"
SEED_PROOF = RESULTS / "lecardv2_seed_repeats_analysis_20261118" / "analysis.json"
SEED_PROOF_SHA = "6060c9a9ea9234d1ace88a9847b21b3fe6d0646c67adcbd9b5dbc2ec1921872d"
TARGETS = ("bm25", "fusion_bm25_charge_jaccard")
compare = metric_audit.compare_tree


def verify_hashes(paths, expected):
    require(set(paths) == set(expected), "Fingerprint coverage differs")
    for name, path in paths.items():
        require(sha(path) == expected[name], f"File fingerprint changed: {name}")


def verify_termination(history, trained, args):
    rows = history["history"]
    require(1 <= len(rows) <= args.epochs
            and [r["epoch"] for r in rows] == list(range(1, len(rows) + 1)),
            "Invalid training epoch sequence")
    best, best_epoch, counter = -math.inf, None, 0
    for i, row in enumerate(rows):
        require(set(row) == {"epoch", "train_loss", "val_metrics"}
                and type(row["train_loss"]) in (int, float)
                and math.isfinite(row["train_loss"]) and row["train_loss"] >= 0,
                "Invalid loss or unexpected training/test entry")
        metrics = row["val_metrics"]
        require(metrics["valid_query_count"] == 32, "History must use 32 early-stop queries")
        for metric in METRICS:
            require(type(metrics[metric]) in (int, float)
                    and math.isfinite(metrics[metric]) and 0 <= metrics[metric] <= 1,
                    "Invalid recorded validation metric")
        value = metrics["ndcg@10"]
        if value > best:
            best, best_epoch, counter = value, row["epoch"], 0
        else:
            counter += 1
        require(i == len(rows) - 1 or counter < args.patience,
                "Training continued after patience was exhausted")
    require(counter >= args.patience or len(rows) == args.epochs,
            "Training stopped without patience or epoch-limit reason")
    require(best_epoch == history["best_epoch"] == trained["best_epoch"]
            and best == history["best_metric"] == trained["best_metric"]
            and len(rows) == trained["epochs_run"], "Selected epoch/metric differs")
    return {"epochs_completed": len(rows), "best_epoch_one_based": best_epoch,
            "best_early_stop_ndcg10": best, "final_no_improvement_counter": counter,
            "no_test_entries_in_training_history": True,
            "historical_execution_independently_observed": False}


def verify_scores(record, subset, identity, role):
    require(set(record) == {"score_record", "scoring_seconds", "timing_scope"},
            "Unexpected scoring record fields")
    compare(record["score_record"], runner.locked.score_record(
        record["score_record"]["scores"], subset, identity, role), f"{role} raw scores/qrels")
    timer = record["scoring_seconds"]
    require(type(timer) in (int, float) and math.isfinite(timer) and timer >= 0,
            "Invalid scoring timer")
    require(record["timing_scope"] ==
            "Role score call including text parsing and forward; not total wall time",
            "Unexpected scoring timing scope")
    return verify_metrics(record["score_record"]["scores"], subset)


def verify_metrics(scores, subset):
    aggregate, rows = cv.calibration.measure(scores, subset)
    independent = {}
    for qid, items in subset.items():
        values = metric_audit.independent_metrics(scores[qid], items)
        require(rows[qid]["candidate_count"] == len(items), "Candidate count differs")
        for metric in METRICS:
            metric_audit.close(rows[qid][metric], values[metric], f"{qid}/{metric}")
        independent[qid] = values
    means = {m: statistics.mean(row[m] for row in independent.values()) for m in METRICS}
    for metric in METRICS:
        metric_audit.close(means[metric], aggregate[metric], f"Independent mean/{metric}")
    return aggregate, rows, independent


def inspect_checkpoint(path):
    size = path.stat().st_size
    with path.open("rb") as stream:
        prefix = stream.read(8)
        require(len(prefix) == 8, "Truncated safetensors header")
        length = struct.unpack("<Q", prefix)[0]
        require(0 < length <= min(size - 8, 16 * 1024 * 1024), "Invalid safetensors header length")
        header = json.loads(stream.read(length))
    require(isinstance(header, dict), "Invalid checkpoint header")
    tensors = {n: v for n, v in header.items() if n != "__metadata__"}
    ranges = []
    for name, value in tensors.items():
        start, end = value["data_offsets"]
        require(type(start) is int and type(end) is int and 0 <= start < end <= size - 8 - length,
                f"Invalid tensor bounds: {name}")
        require(value["dtype"] == "F32" and all(type(x) is int and x > 0 for x in value["shape"])
                and end - start == 4 * math.prod(value["shape"]), f"Invalid tensor shape: {name}")
        ranges.append((start, end))
    ranges.sort()
    require(ranges and ranges[0][0] == 0 and ranges[-1][1] == size - 8 - length
            and all(a[1] == b[0] for a, b in zip(ranges, ranges[1:])),
            "Checkpoint tensor payload has gaps/overlap")
    require(tensors["classifier.weight"]["shape"] == [1, 768]
            and tensors["classifier.bias"]["shape"] == [1], "Not a single-output classifier")
    return {"byte_count": size, "tensor_count": len(tensors),
            "single_output_classifier_header_verified": True,
            "tensor_values_loaded_or_forward_performed": False}


def verified_baselines(groups, queries):
    require(sha(SEED_PROOF) == SEED_PROOF_SHA, "Three-seed summary changed")
    proof = read(SEED_PROOF)
    require(proof["complete"] and proof["training_seeds"] == [42, 43, 44]
            and proof["batch_size"] == 96 and proof["unique_test_query_count"] == 160,
            "Incompatible three-seed summary")
    paths = {n: Path(p) for n, p in proof["input_paths"].items()}
    verify_hashes(paths, proof["input_sha256"])
    verify_hashes({p: Path(p) for p in proof["code_sha256"]}, proof["code_sha256"])
    require(sha(ROOT / "\u5206\u6790\u811a\u672c" / "summarize_lecardv2_seed_repeats.py")
            == proof["summary_code_sha256"], "Summary code changed")
    subset, paired = {q: groups[q] for q in queries}, {}
    for seed in (42, 43, 44):
        result = read(paths[f"seed{seed}/result.json"])
        manifest = read(paths[f"seed{seed}/manifest.json"])
        require(manifest["fold"]["roles"]["test"] == result["test_query_ids"] == queries
                and result["selection"]["method"] == TARGETS[1]
                and result["test_used_for_selection"] is False, "Baseline roles/selection differ")
        cache = read(paths[f"seed{seed}/fold_1/test_scores.json"])["scores"]
        cv.validate_scores(cache, subset, cv.calibration.EXPERTS)
        norms = cv.calibration.normalized_scores(cache, subset)
        for name in TARGETS:
            record = result["methods"][name]
            scores = (cache[cv.calibration.SINGLES[name]] if name == "bm25"
                      else cv.calibration.fuse(norms, subset, record["cache_weights"]))
            aggregate, rows, independent = verify_metrics(scores, subset)
            compare(record, {**record, "test_metrics": aggregate,
                             "test_per_query_metrics": rows}, f"Baseline {name}")
            for metric in METRICS:
                metric_audit.close(aggregate[metric], proof["summary"][name][metric]["mean"],
                                   f"Baseline summary/{name}/{metric}")
            if seed == 42:
                paired[name] = independent
            else:
                compare(independent, paired[name], f"Deterministic baseline/seed{seed}")
    return {"three_seed_summary_sha256": SEED_PROOF_SHA, "summary": proof["summary"],
            "paired_baselines": paired, "baseline_cache_metrics_recomputed": True,
            "n_unique_queries": 160,
            "summary_input_paths": proof["input_paths"], "summary_input_sha256": proof["input_sha256"]}


def audit(source, data_root, cases):
    require(Path(runner.__file__).resolve() == RELEASE / "run_cross_encoder_lecardv2.py"
            and Path(cv.__file__).resolve() == RELEASE / "run_lecard_nested_cv.py",
            "Wrong runtime; isolate release processes")
    paths = {name: source / name for name in FILES}
    # Optional derived JSONL copies are checked if provided; reference pins cover absent ones.
    optional = {f"fold_1/{n}" for n in DERIVED_FILES}
    require(all(paths[n].is_file() for n in set(FILES) - optional), "Required result file missing")
    paths = {n: p for n, p in paths.items() if n not in optional or p.exists()}
    hashes = {n: sha(p) for n, p in paths.items()}
    docs = {n: read(p) for n, p in paths.items() if n.endswith(".json")}
    manifest, trained = docs["manifest.json"], docs["fold_1/training_complete.json"]
    args = runner.build_parser().parse_args([
        "--data_dir", str(data_root), "--cases", str(cases),
        "--score_cache", str(data_root / "lecardv2_expert_router_score_cache.json"),
        "--model_name", str(ROOT / "tmp" / "unloaded_ce_initial_model"),
        "--output_dir", str(ROOT / "tmp" / "ce_audit_mapping_only"), "--dry_run"])
    groups, _, reference, plan, sources, count = runner.load_inputs(args)
    require(set(manifest["sources"]) == set(sources), "Original source coverage differs")
    for name, row in sources.items():
        require(manifest["sources"][name]["sha256"] == row["sha256"]
                and PurePosixPath(manifest["sources"][name]["path"]).is_absolute(),
                f"Source bytes/path differ: {name}")
    prep = read(RESULTS / "lecardv2_cross_encoder_release_20261118" / "release.json")
    template = ROOT / "tmp" / "lecardv2_cross_encoder_data_preflight_20261118" / "manifest.json"
    original_template = read(template)
    require(original_template["run_id"] == prep["real_data_preflight"]["run_id"]
            == "b0412f63869b319cdc42253358abc17c7fd9085e18fd6c4c9da652f62fe856ba"
            == cv.object_hash({k: v for k, v in original_template.items() if k != "run_id"}),
            "Local protocol template changed")
    expected = copy.deepcopy(original_template)
    expected["sources"] = manifest["sources"]
    expected["settings"].update(model_name="/home/lijianyi/models/text2vec-base-chinese", device="cuda")
    expected["run_id"] = cv.object_hash({k: v for k, v in expected.items() if k != "run_id"})
    compare(manifest, expected, "Entire frozen manifest")
    for name, value in manifest["settings"].items():
        setattr(args, name, value)
    verify_hashes({n: RELEASE / n for n in runner.CODE_FILES}, manifest["code_sha256"])
    roles = reference["fold"]["roles"]
    compare(docs["query_roles.json"], {
        "run_id": manifest["run_id"], "fold": manifest["fold"],
        "role_qrels_sha256": {r: cv.object_hash({q: groups[q] for q in ids})
                             for r, ids in roles.items()}}, "Query roles")
    compare(docs["data_preflight.json"], {
        "run_id": manifest["run_id"], "data_and_roles_verified": True,
        "original_case_count": count, "model_loaded": False, "gpu_checked": False,
        "training_performed": False}, "Data preflight")
    split = read(RELEASE / "reference_effective_split.json")
    compare(docs["fold_1/split_manifest.json"], split, "Effective split")
    require(hashes["fold_1/split_manifest.json"] == runner.REFERENCE_PINS["reference_effective_split.json"],
            "Effective split bytes changed")
    for name, digest in split["files"].items():
        if f"fold_1/{name}" in hashes:
            require(hashes[f"fold_1/{name}"] == digest, f"Derived data changed: {name}")
    initial = docs["initial_model.json"]
    require(set(initial["files"]) == {"config.json", "modules.json", "pytorch_model.bin",
            "sentence_bert_config.json", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt"}
            and all(isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)
                    for v in initial["files"].values()), "Invalid initial model inventory")
    compare(initial, {"run_id": manifest["run_id"], "model_path": args.model_name,
                      "files": initial["files"], "files_sha256": cv.object_hash(initial["files"]),
                      "scope": "Local weight/tokenizer identity; does not prove external pretraining data provenance"},
            "Initial model record (not independently available bytes)")
    provenance = {"protocol": runner.PROTOCOL, "run_id": manifest["run_id"], "fold_index": 1,
                  "split_manifest_sha256": hashes["fold_1/split_manifest.json"],
                  "initial_model_sha256": initial["files_sha256"], "training_seed": 42,
                  "settings": manifest["settings"]}
    compare(docs["fold_1/training_started.json"], {"provenance": provenance}, "Training start")
    compare(trained["provenance"], provenance, "Training provenance")
    required_trained = {f"best_model/{n}" for n in MODEL_FILES} | {"history.json"}
    require(set(trained["artifact_sha256"]) == required_trained, "Checkpoint/history coverage differs")
    verify_hashes({n: source / "fold_1" / n for n in required_trained}, trained["artifact_sha256"])
    runner.verify_history(source / "fold_1", provenance, trained, args)
    trajectory = verify_termination(docs["fold_1/history.json"], trained, args)
    compare(docs["fold_1/best_model/cross_encoder_meta.json"], {
        "model_name": args.model_name, "best_epoch": trained["best_epoch"],
        "primary_metric": "ndcg@10", "best_metric": trained["best_metric"],
        "max_length": 512, "max_chars_per_case": 1200, "run_provenance": provenance}, "Model metadata")
    config = docs["fold_1/best_model/config.json"]
    require(config["model_type"] == "bert" and config["architectures"] == ["BertForSequenceClassification"]
            and config["hidden_size"] == 768 and config["max_position_embeddings"] >= 512
            and len(config["id2label"]) == 1, "Saved classifier config differs")
    checkpoint = inspect_checkpoint(source / "fold_1/best_model/model.safetensors")
    environment = trained["environment"]
    version = tuple(int(x) for x in environment["torch"].split("+")[0].split(".")[:2])
    require(environment["device"] == "cuda" and environment["transformers"] == "4.57.6"
            and (2, 6) <= version < (3, 0) and environment["cuda"] and environment["gpu"]
            and environment["amp_enabled"] is True, "Recorded runtime differs")
    smoke = docs["model_preflight.json"]
    runner.validate_loading(smoke["loading_info"])
    compare(smoke, {"run_id": manifest["run_id"], "initial_model_sha256": initial["files_sha256"],
                    "environment": environment, "model_loaded": True, "gpu_checked": True,
                    "loading_info": smoke["loading_info"], "sample_pair_count": 8,
                    "sample_query_roles": ["train"], "training_performed": False,
                    "ranking_evaluation_performed": False}, "Smoke preflight")
    require(trained["primary_metric"] == "ndcg@10"
            and type(trained["train_seconds"]) in (int, float)
            and math.isfinite(trained["train_seconds"]) and trained["train_seconds"] >= 0,
            "Training objective/timer differs")
    require(set(trained) == {"provenance", "best_epoch", "best_metric", "primary_metric",
                            "epochs_run", "train_seconds", "environment", "artifact_sha256"},
            "Unexpected training fields")
    identity = {"provenance": provenance,
                "training_complete_sha256": hashes["fold_1/training_complete.json"]}
    metrics, rows, independent, timers = {}, {}, {}, {}
    for role in ("early_stop", "test"):
        metrics[role], rows[role], independent[role] = verify_scores(
            docs[f"fold_1/{role}_scores.json"], {q: groups[q] for q in roles[role]}, identity, role)
        timers[role] = docs[f"fold_1/{role}_scores.json"]["scoring_seconds"]
    require(math.isclose(metrics["early_stop"]["ndcg@10"], trained["best_metric"],
                         rel_tol=0, abs_tol=1e-6), "Reloaded best early-stop score changed")
    frozen = {n: hashes[n] for n in (
        *BASE_FILES, "fold_1/split_manifest.json", "fold_1/training_started.json",
        "fold_1/training_complete.json", "fold_1/early_stop_scores.json")}
    frozen.update({f"fold_1/{n}": digest for n, digest in trained["artifact_sha256"].items()})
    compare(docs["protocol_frozen.json"], {
        "run_id": manifest["run_id"], "fixed_before_test_scoring": True,
        "calibration_unused": True, "artifact_sha256": frozen}, "Pre-test frozen coverage")
    artifacts = {**frozen, **{n: hashes[n] for n in ("protocol_frozen.json", "fold_1/test_scores.json")}}
    expected_result = {
        "protocol": runner.PROTOCOL, "run_id": manifest["run_id"], "complete": True,
        "provenance": provenance, "training": trained, "test_query_ids": roles["test"],
        "query_count": 160, "methods": {"cross_encoder": {
            "test_metrics": metrics["test"], "test_per_query_metrics": rows["test"]}},
        "early_stop_metrics": metrics["early_stop"], "scoring_seconds": timers,
        "uncertainty": "One training seed on one fixed split; no seed/fold SD.",
        "artifact_sha256": artifacts}
    compare(docs["result.json"], expected_result, "Entire reconstructed result")
    compare(docs["complete.json"], {
        "protocol": runner.PROTOCOL, "run_id": manifest["run_id"], "complete": True,
        "result_sha256": hashes["result.json"], "artifact_sha256": artifacts,
        "sources_unchanged": True, "training_and_scoring_complete": True}, "Completion marker")
    baselines = verified_baselines(groups, roles["test"])
    verify_hashes(paths, hashes)
    source_paths = {n: Path(r["path"]) for n, r in sources.items()}
    source_hashes = {n: r["sha256"] for n, r in sources.items()}
    verify_hashes(source_paths, source_hashes)
    return {
        "audit_passed": True, "run_id": manifest["run_id"],
        "reference_run_id": manifest["reference_run_id"], "verified_input_file_count": len(paths),
        "required_result_files_byte_verified": True, "copied_best_weights_byte_verified": True,
        "fixed_roles_and_candidate_qrels_verified": True, "full_result_reconstructed": True,
        "independent_main_metric_checks_passed": True, "checkpoint_header": checkpoint,
        "initial_server_model_bytes_independently_read": False, "model_forward_performed_locally": False,
        "recorded_environment": environment, "training_trajectory": trajectory,
        "test_query_ids": roles["test"], "test_metrics": {m: metrics["test"][m] for m in METRICS},
        "early_stop_metrics": {m: metrics["early_stop"][m] for m in METRICS},
        "independent_per_query_metrics": independent, "baseline_comparison": baselines,
        "recorded_timings": {"train_seconds": trained["train_seconds"], "scoring_seconds": timers},
        "timing_scope": "Recorded training call and role score calls; excludes initial loading, "
                        "hash checks, preparation and other I/O. Not total wall time or a speed comparison.",
        "input_paths": {n: str(p.resolve()) for n, p in paths.items()}, "input_sha256": hashes,
        "original_source_paths": {n: str(p.resolve()) for n, p in source_paths.items()},
        "original_source_sha256": source_hashes,
        "runtime_code_sha256": {str(RELEASE / n): sha(RELEASE / n) for n in runner.CODE_FILES},
        "audit_code_sha256": sha(Path(__file__)),
        "independent_metric_code_sha256": sha(Path(metric_audit.__file__)),
        "limitations": plan["remaining_limits"] + [
            "Copied best checkpoint bytes verified; initial server model bytes unavailable locally.",
            "Recorded loading/environment and history are checked, not independent server observation.",
            "Consistent files cannot independently prove historical execution or exclude unrecorded test use.",
            "One CE seed does not establish CE multi-seed stability.",
        ]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=RESULTS)
    parser.add_argument("--cases", type=Path,
                        default=RESULTS / "lecardv2_rank_splits_metadata_20261118" / "cases.jsonl")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing audit")
    report = audit(args.source_dir, args.data_root, args.cases)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    save(args.output_dir / "audit.json", report)
    save(args.output_dir / "complete.json", {
        "audit_complete": True, "audit_sha256": sha(args.output_dir / "audit.json")})
    print("CE artifact, history, checkpoint and independent metric audit passed.")
    print("Test metrics:", report["test_metrics"])
    print("Trajectory:", report["training_trajectory"])
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
