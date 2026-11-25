"""Independent supervised Cross-Encoder on the pinned LeCaRDv2 query roles."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import platform
import time

import run_cross_encoder_nested_cv as locked


ROOT = Path(__file__).resolve().parent
cv, read, save, sha, require = (
    locked.cv, locked.read_json, locked.save_json, locked.sha256, locked.require)
PROTOCOL = "cross_encoder_lecardv2_disjoint_v1"
ROLES = ("train", "early_stop", "calibration", "test")
MAIN_METRICS = cv.calibration.MAIN_METRICS
REFERENCE_PINS = {
    "reference_manifest.json": "ba193b7f0f2296a9711af94eebfa85245cfa6d30273d448e9cadd699e8822463",
    "reference_split.json": "c311129731ce8f02e45205ab2a79f25d3006016012ad865d88efc66063243192",
    "reference_effective_split.json": "1743b99de4820a50a29aa5e1b4680dc63d87a1aaf8235ac662d56ff12406b016",
    "experiment_plan.json": "e86369e1a39aa05197537fb3393d7a2d818968994c34218263bb7e3b9e447547",
}
BACKEND_PINS = {
    "run_cross_encoder_nested_cv.py": "af78c8566cc4aa3aa10e5a413f5fb0fa06e7c37bbcb25aeca66108a5737f83a6",
    "train_cross_encoder.py": "4c5afc0b13ee050840a5817cc60ffe47e60a7daeb24f5f9530eb7525af0157a4",
}
REFERENCE_HELPERS = ("run_lecard_nested_cv.py", "eval_fusion.py",
                     "recalibrate_cached_fusion.py", "config.py")
CODE_FILES = ("run_cross_encoder_lecardv2.py", *BACKEND_PINS, *REFERENCE_HELPERS, "requirements.txt")
SETTING_NAMES = ("model_name", "text_mode", "epochs", "patience", "batch_size", "eval_batch_size",
                 "lr", "weight_decay", "max_length", "max_chars_per_case", "accumulation_steps",
                 "primary_metric", "seed", "device", "no_amp")


def persist(path, record):
    if path.exists():
        require(read(path) == record, f"Saved artifact changed: {path.name}")
    else:
        save(path, record)


def path_hashes(paths):
    return {name: sha(path) for name, path in paths.items()}


def validate_args(args):
    for key in ("epochs", "patience", "batch_size", "eval_batch_size", "max_chars_per_case"):
        require(getattr(args, key) >= 1, f"{key} must be positive")
    require(args.max_length == 512 and args.accumulation_steps == 1 and args.seed == 42
            and args.text_mode == "legacy_fields", "Keep the declared input, seed and pair-token policy")
    require(math.isfinite(args.lr) and args.lr > 0
            and math.isfinite(args.weight_decay) and args.weight_decay >= 0, "Invalid optimizer settings")
    cases = args.cases.resolve() if args.cases else args.data_dir.resolve() / "cases.jsonl"
    output = args.output_dir.resolve()
    require(not args.output_dir.is_symlink(), "Output cannot be a symlink")
    for source in (args.data_dir.resolve(), cases.parent, Path(args.model_name).resolve(), ROOT):
        require(source != output and source not in output.parents and output not in source.parents,
                "Output must be separate from data, model and code release")
    require(not (args.dry_run and args.check_model), "Choose dry_run or check_model, not both")
    require(Path(locked.__file__).resolve() == ROOT / "run_cross_encoder_nested_cv.py"
            and Path(cv.__file__).resolve() == ROOT / "run_lecard_nested_cv.py",
            "Wrong local runtime module loaded; isolate release processes")
    return cases


def load_inputs(args):
    cases = validate_args(args)
    paths = {name: ROOT / name for name in REFERENCE_PINS}
    require(path_hashes(paths) == REFERENCE_PINS, "Pinned reference/experiment plan changed")
    reference, split, effective, plan = (read(paths[name]) for name in REFERENCE_PINS)
    require(reference["run_id"] == cv.object_hash({
        k: v for k, v in reference.items() if k != "run_id"})
        and split["reference_id"] == cv.object_hash({
            k: v for k, v in split.items() if k != "reference_id"}), "Invalid reference identity")
    require(reference["protocol"] == split["protocol"] == "lecardv2_fixed_split_disjoint_validation_v1"
            and reference["reference_id"] == split["reference_id"] == plan["reference_id"]
            and reference["fold"] == split["fold"] == effective["fold"] == plan["fold"],
            "Reference roles or protocol differ")
    require(reference["tie_policy"] == cv.evaluation.SCORE_TIE_POLICY, "Metric tie rule changed")
    require(path_hashes({name: ROOT / name for name in BACKEND_PINS}) == BACKEND_PINS,
            "Copied CE backend changed")
    require(all(sha(ROOT / name) == reference["code_sha256"][name]
                for name in REFERENCE_HELPERS), "Copied input/metric helper changed")
    paths.update({name: args.data_dir.resolve() / name
                  for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl")})
    paths.update({"cases.jsonl": cases, "score_cache": args.score_cache.resolve()})
    hashes = path_hashes(paths)
    for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl", "cases.jsonl", "score_cache"):
        require(hashes[name] == reference["sources"][name]["sha256"], f"Original source bytes changed: {name}")
    groups, original = {}, {}
    for role, count in (("train", 576), ("val", 64), ("test", 160)):
        path = paths[f"{role}_pairs.jsonl"]
        table = cv.calibration.load_pairs(path)
        require(len(table) == count and sum(map(len, table.values())) == split["original_pair_counts"][role],
                f"Original split query/candidate count differs: {role}")
        require(not set(table) & set(groups), "Original query roles overlap")
        groups.update(table)
        for row in cv.case_rows(path):
            original.setdefault(row["case_id_a"], []).append(row)
    roles = reference["fold"]["roles"]
    require({r: len(ids) for r, ids in roles.items()}
            == {"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
            "Expected fixed roles 576/32/32/160")
    require(sum(map(len, roles.values())) == len(set.union(
        *(set(ids) for ids in roles.values()))) == len(groups) == 800, "Duplicate or overlapping roles")
    require(all(any(rel > 0 for _, _, rel in items) and any(rel == 0 for _, _, rel in items)
                for items in groups.values()), "A candidate pool lacks positives or negatives")
    needed, seen = cv.needed_cases(groups, groups), set()
    for row in cv.case_rows(cases):
        cid = row.get("case_id")
        require(isinstance(cid, str) and cid and cid not in seen, "Invalid or duplicate case ID")
        seen.add(cid)
        if cid in needed:
            require(isinstance(row.get("raw_text"), str) and row["raw_text"].strip(),
                    f"Referenced case has no raw_text: {cid}")
    require(needed <= seen, "Referenced cases missing")
    sources = {name: {"path": str(path.resolve()), "sha256": hashes[name]} for name, path in paths.items()}
    return groups, original, reference, plan, sources, len(seen)


def prepare_run(args, groups, reference, plan, sources, case_count):
    settings = {key: getattr(args, key) for key in SETTING_NAMES}
    settings["model_name"] = str(Path(settings["model_name"]).resolve())
    content = {
        "protocol": PROTOCOL, "reference_run_id": reference["run_id"],
        "reference_id": reference["reference_id"], "fold": reference["fold"],
        "sources": sources, "settings": settings,
        "settings_match_proposed_except_path_device": all(
            settings[k] == plan["proposed_settings"][k] for k in SETTING_NAMES
            if k not in ("model_name", "device")),
        "reference_split_sha256": {"1": REFERENCE_PINS["reference_effective_split.json"]},
        "code_sha256": path_hashes({name: ROOT / name for name in CODE_FILES}),
        "role_query_counts": {r: len(ids) for r, ids in reference["fold"]["roles"].items()},
        "role_pair_counts": {r: sum(len(groups[q]) for q in ids)
                             for r, ids in reference["fold"]["roles"].items()},
        "input_policy": plan["input_policy"], "training_policy": plan["training_policy"],
        "metric_protocol": {"map_relevance": "relevance > 0", "ndcg_gain": "2**relevance - 1",
                            "discount": "log2(rank+1)", "aggregation": "unweighted query mean"},
        "tie_policy": cv.evaluation.SCORE_TIE_POLICY,
        "old_scores_used": False, "calibration_role_scored_or_used": False,
        "test_barrier": "Save checkpoint/history-bound protocol_frozen before test scoring.",
        "resume_scope": "Completed training or scores only; refuses partial training.",
        "limitations": plan["remaining_limits"], "historical_test_results_already_known": True,
        "evidence_class": plan["evidence_class"], "scope": "Provided candidate pools, not full-corpus retrieval",
    }
    manifest = {"run_id": cv.object_hash(content), **content}
    output = args.output_dir.resolve()
    if (output / "manifest.json").exists():
        require(args.resume, "Run exists; use --resume with identical settings")
        require(read(output / "manifest.json") == manifest, "Resume refused: inputs/code/settings changed")
    else:
        require(not args.resume, "Cannot resume without manifest.json")
        require(not output.exists() or not any(output.iterdir()), "Refusing a nonempty output directory")
        persist(output / "manifest.json", manifest)
    persist(output / "query_roles.json", {
        "run_id": manifest["run_id"], "fold": manifest["fold"],
        "role_qrels_sha256": {r: cv.object_hash({q: groups[q] for q in ids})
                             for r, ids in manifest["fold"]["roles"].items()}})
    persist(output / "data_preflight.json", {
        "run_id": manifest["run_id"], "data_and_roles_verified": True,
        "original_case_count": case_count, "model_loaded": False, "gpu_checked": False,
        "training_performed": False})
    return output, manifest


def verify_sources(manifest):
    require(all(sha(Path(row["path"])) == row["sha256"] for row in manifest["sources"].values()),
            "Source files changed during run")
    require(path_hashes({name: ROOT / name for name in CODE_FILES}) == manifest["code_sha256"],
            "Code files changed during run")


def environment(args):
    import torch
    import transformers
    import numpy as np

    require(transformers.__version__ == "4.57.6", "Use transformers==4.57.6")
    version = tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2])
    require((2, 6) <= version < (3, 0), "Use torch>=2.6,<3")
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    return {"python": platform.python_version(), "torch": str(torch.__version__),
            "transformers": str(transformers.__version__), "numpy": str(np.__version__),
            "cuda": torch.version.cuda, "device": args.device,
            "gpu": torch.cuda.get_device_name() if args.device == "cuda" else None,
            "amp_enabled": not args.no_amp and args.device == "cuda"}


def validate_loading(info):
    allowed = {"classifier.weight", "classifier.bias"}
    require(set(info.get("missing_keys", [])) <= allowed, "Initial encoder has missing base weights")
    require(all(row[0] in allowed for row in info.get("mismatched_keys", [])),
            "Initial encoder has mismatched base weights")
    require(not info.get("error_msgs"), "Initial model loading errors")


def smoke_test(args, directory):
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    import train_cross_encoder as ce
    import numpy as np

    ce.set_seed(args.seed)
    np.random.seed(args.seed)
    env = environment(args)
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    model, loading = AutoModelForSequenceClassification.from_pretrained(
        args.model_name, num_labels=1, local_files_only=True,
        ignore_mismatched_sizes=True, output_loading_info=True)
    validate_loading(loading)
    require(model.config.model_type == "bert" and model.config.max_position_embeddings >= 512,
            "Expected the declared BERT initial encoder")
    texts = {row["case_id"]: cv.evaluation.build_case_text(row)
             for row in cv.case_rows(directory / "training_cases.jsonl")}
    groups = cv.calibration.load_pairs(directory / "train_pairs.jsonl")
    dataset = ce.CrossEncoderPairDataset(groups, list(groups)[:1], texts, args.max_chars_per_case)
    sample = [dataset[i] for i in range(min(args.batch_size, len(dataset)))]
    batch = ce.make_collate_fn(tokenizer, args.max_length)(sample)
    try:
        model.to(args.device).eval()
        with torch.no_grad():
            logits = ce.model_logits(model, batch, torch.device(args.device))
            require(logits.numel() == len(sample) and torch.isfinite(logits).all().item(),
                    "Smoke forward produced invalid logits")
        return {"environment": env, "model_loaded": True, "gpu_checked": args.device == "cuda",
                "loading_info": loading, "sample_pair_count": len(sample),
                "sample_query_roles": ["train"], "training_performed": False,
                "ranking_evaluation_performed": False}
    finally:
        del model
        if args.device == "cuda":
            torch.cuda.empty_cache()


def verify_history(directory, provenance, trained, args):
    history = read(directory / "history.json")
    meta = read(directory / "best_model" / "cross_encoder_meta.json")
    rows = history["history"]
    require(history["run_provenance"] == meta["run_provenance"] == provenance
            and 1 <= len(rows) <= args.epochs
            and [row["epoch"] for row in rows] == list(range(1, len(rows) + 1)),
            "Training history identity/epoch order mismatch")
    require(all(math.isfinite(row["train_loss"])
                and row["val_metrics"]["valid_query_count"] == 32
                and math.isfinite(row["val_metrics"]["ndcg@10"])
                and 0 <= row["val_metrics"]["ndcg@10"] <= 1 for row in rows),
            "Early-stop history must use exactly 32 queries")
    best = max(rows, key=lambda row: row["val_metrics"]["ndcg@10"])
    require(best["epoch"] == history["best_epoch"] == meta["best_epoch"] == trained["best_epoch"]
            and best["val_metrics"]["ndcg@10"] == history["best_metric"]
            == meta["best_metric"] == trained["best_metric"]
            and len(rows) == trained["epochs_run"], "Best epoch is not first strict NDCG@10 maximum")


def run_experiment(args, output, manifest, groups, initial, backend_factory=locked.TorchBackend):
    directory = output / "fold_1"
    provenance = {"protocol": PROTOCOL, "run_id": manifest["run_id"], "fold_index": 1,
                  "split_manifest_sha256": sha(directory / "split_manifest.json"),
                  "initial_model_sha256": initial["files_sha256"], "training_seed": args.seed,
                  "settings": manifest["settings"]}
    trained_path = directory / "training_complete.json"
    preflight = read(output / "model_preflight.json")
    require(preflight["run_id"] == manifest["run_id"] and preflight["model_loaded"] is True
            and preflight["initial_model_sha256"] == initial["files_sha256"],
            "Model preflight does not belong to this run")
    backend = None
    try:
        if trained_path.exists():
            trained = read(trained_path)
            require(trained["provenance"] == provenance, "Training marker provenance changed")
            locked.verify_artifacts(directory, trained["artifact_sha256"])
        else:
            require(not (directory / "training_started.json").exists()
                    and not (directory / "best_model").exists(),
                    "Partial training detected; use a new output_dir. Exact optimizer resume is unavailable.")
            verify_sources(manifest)
            backend = backend_factory(args, directory, provenance)
            persist(directory / "training_started.json", {"provenance": provenance})
            info = backend.train()
            trained = {"provenance": provenance, **info,
                       "artifact_sha256": locked.artifact_hashes(directory)}
            verify_history(directory, provenance, trained, args)
            require(trained["environment"] == preflight["environment"], "Training environment changed")
            persist(trained_path, trained)
        verify_history(directory, provenance, trained, args)
        require(locked.model_files(Path(args.model_name)) == initial["files"],
                "Initial model files changed during training")
        identity = {"provenance": provenance, "training_complete_sha256": sha(trained_path)}
        records, metrics_by_role = {}, {}
        for role in ("early_stop", "test"):
            subset = {q: groups[q] for q in manifest["fold"]["roles"][role]}
            path = directory / f"{role}_scores.json"
            if role == "test":
                frozen_hashes = {name: sha(output / name) for name in (
                    "manifest.json", "query_roles.json", "data_preflight.json", "initial_model.json",
                    "model_preflight.json", "fold_1/split_manifest.json",
                    "fold_1/training_started.json", "fold_1/training_complete.json",
                    "fold_1/early_stop_scores.json")}
                frozen_hashes.update({f"fold_1/{name}": digest
                                      for name, digest in trained["artifact_sha256"].items()})
                persist(output / "protocol_frozen.json", {
                    "run_id": manifest["run_id"], "fixed_before_test_scoring": True,
                    "calibration_unused": True, "artifact_sha256": frozen_hashes})
                locked.verify_artifacts(output, frozen_hashes)
                verify_sources(manifest)
            if path.exists():
                record = read(path)
                require(record["score_record"] == locked.score_record(
                    record["score_record"]["scores"], subset, identity, role),
                    f"Score identity/candidates/qrels changed: {role}")
            else:
                if backend is None:
                    backend = backend_factory(args, directory, provenance)
                start = time.perf_counter()
                scores = backend.score(role, subset)
                record = {"score_record": locked.score_record(scores, subset, identity, role),
                          "scoring_seconds": time.perf_counter() - start,
                          "timing_scope": "Role score call including text parsing and forward; not total wall time"}
                persist(path, record)
            require(math.isfinite(record["scoring_seconds"]) and record["scoring_seconds"] >= 0,
                    "Invalid scoring timer")
            records[role] = record
            metrics_by_role[role] = cv.calibration.measure(record["score_record"]["scores"], subset)
            if role == "early_stop":
                require(math.isclose(metrics_by_role[role][0]["ndcg@10"], trained["best_metric"],
                                     rel_tol=0, abs_tol=1e-6), "Reloaded best early-stop metric changed")
        locked.verify_artifacts(output, frozen_hashes)
        verify_sources(manifest)
        metrics, per_query = metrics_by_role["test"]
        artifacts = {**frozen_hashes, **{name: sha(output / name) for name in (
            "protocol_frozen.json", "fold_1/test_scores.json")}}
        result = {"protocol": PROTOCOL, "run_id": manifest["run_id"], "complete": True,
                  "provenance": provenance, "training": trained,
                  "test_query_ids": manifest["fold"]["roles"]["test"], "query_count": len(per_query),
                  "methods": {"cross_encoder": {"test_metrics": metrics,
                                               "test_per_query_metrics": per_query}},
                  "early_stop_metrics": metrics_by_role["early_stop"][0],
                  "scoring_seconds": {role: records[role]["scoring_seconds"] for role in records},
                  "uncertainty": "One training seed on one fixed split; no seed/fold SD.",
                  "artifact_sha256": artifacts}
        persist(output / "result.json", result)
        persist(output / "complete.json", {
            "protocol": PROTOCOL, "run_id": manifest["run_id"], "complete": True,
            "result_sha256": sha(output / "result.json"), "artifact_sha256": artifacts,
            "sources_unchanged": True, "training_and_scoring_complete": True})
        return result
    finally:
        if backend is not None:
            backend.close()


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path)
    parser.add_argument("--score_cache", type=Path, required=True, help="Identity only; never used as model scores")
    parser.add_argument("--model_name", required=True, help="Existing local initial text2vec encoder")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--text_mode", choices=("legacy_fields",), default="legacy_fields")
    for name, default in (("epochs", 8), ("patience", 3), ("batch_size", 8), ("eval_batch_size", 16),
                          ("max_length", 512), ("max_chars_per_case", 1200),
                          ("accumulation_steps", 1), ("seed", 42)):
        parser.add_argument(f"--{name}", type=int, default=default)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--primary_metric", choices=("ndcg@10",), default="ndcg@10")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--dry_run", action="store_true", help="Data-only, no model load or forward")
    parser.add_argument("--check_model", action="store_true", help="Training-role forward only, no training")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.model_name = str(Path(args.model_name).resolve())
    groups, rows, reference, plan, sources, count = load_inputs(args)
    output, manifest = prepare_run(args, groups, reference, plan, sources, count)
    directory = locked.materialize_fold(output, manifest, manifest["fold"], groups, rows,
                                        Path(sources["cases.jsonl"]["path"]))
    print("Fixed reference: train=576; early_stop=32; calibration=32 (unused); test=160", flush=True)
    print(f"Queries={len(groups)}; pairs={sum(map(len, groups.values()))}; effective data hashes MATCH")
    if args.dry_run:
        print("Data dry run passed. No model loaded, GPU checked, forward or training performed.")
        return
    model_config = read(Path(args.model_name) / "config.json")
    require(not any("SequenceClassification" in name for name in model_config.get("architectures", [])),
            "Do not initialize from an unverified task classifier")
    initial = locked.initial_model_record(args, output, manifest)
    if args.check_model:
        require(not (directory / "training_started.json").exists(), "Do not redo preflight after training starts")
        report = smoke_test(args, directory)
        verify_sources(manifest)
        require(locked.model_files(Path(args.model_name)) == initial["files"], "Initial model files changed")
        persist(output / "model_preflight.json", {
            "run_id": manifest["run_id"], "initial_model_sha256": initial["files_sha256"], **report})
        print("Model smoke test passed. No ranking evaluation or training performed.")
        return
    require((output / "model_preflight.json").exists(), "Run --check_model first, then identical settings --resume")
    require(environment(args) == read(output / "model_preflight.json")["environment"], "Runtime environment changed")
    if (output / "complete.json").exists():
        complete, result = read(output / "complete.json"), read(output / "result.json")
        require(complete["run_id"] == result["run_id"] == manifest["run_id"]
                and complete["complete"] is True and result["complete"] is True
                and complete["result_sha256"] == sha(output / "result.json")
                and complete["artifact_sha256"] == result["artifact_sha256"], "Completed root records changed")
        locked.verify_artifacts(output, complete["artifact_sha256"])
    else:
        result = run_experiment(args, output, manifest, groups, initial)
    print("Finished fixed supervised Cross-Encoder evaluation; calibration unused.")
    for metric in MAIN_METRICS:
        print(f"{metric}={result['methods']['cross_encoder']['test_metrics'][metric]:.6f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
