"""Pinned zero-shot SAILER on the original LeCaRDv2 fixed candidate pools."""

from __future__ import annotations

import argparse
import gc
import importlib.util
import platform
from pathlib import Path
import time

import run_lecard_nested_cv as cv
import sailer_checkpoint as checkpoint


ROOT = Path(__file__).resolve().parent
calibration, evaluation = cv.calibration, cv.evaluation
read, save, sha256, require = calibration.read_json, cv.save_json, calibration.sha256, checkpoint.require
PROTOCOL = "sailer_zero_shot_lecardv2_disjoint_v1"
REFERENCE_PROTOCOL = "lecardv2_fixed_split_disjoint_validation_v1"
METHOD = "sailer_zero_shot"
ROLES = ("train", "early_stop", "calibration", "test")
SCORE_ROLES = ("calibration", "test")
SPLIT_COUNTS = {"train": 576, "val": 64, "test": 160}
REFERENCE_HASHES = {
    "reference_manifest": "ba193b7f0f2296a9711af94eebfa85245cfa6d30273d448e9cadd699e8822463",
    "reference_split": "c311129731ce8f02e45205ab2a79f25d3006016012ad865d88efc66063243192",
}
COPIED_REFERENCE_CODE = ("run_lecard_nested_cv.py", "eval_fusion.py",
                         "recalibrate_cached_fusion.py", "config.py")
CODE_FILES = ("run_sailer_lecardv2.py", "sailer_checkpoint.py",
              *COPIED_REFERENCE_CODE, "requirements.txt")
MAIN_METRICS = calibration.MAIN_METRICS


def persist(path, record):
    if path.exists():
        require(read(path) == record, f"Saved artifact changed: {path.name}")
    else:
        save(path, record)


def hashes(paths):
    return {name: sha256(path) for name, path in paths.items()}


def validate_paths(args):
    cases = args.cases.resolve() if args.cases else args.data_dir.resolve() / "cases.jsonl"
    output, model = args.output_dir.resolve(), args.model_dir.resolve()
    require(not args.output_dir.is_symlink() and not args.model_dir.is_symlink(),
            "Output and model directories cannot be symlinks")
    for source in (args.data_dir.resolve(), cases.parent, model, ROOT):
        require(output != source and source not in output.parents and output not in source.parents,
                "Output must be separate from data, model and the code release")
    require(model != args.data_dir.resolve() and model not in args.data_dir.resolve().parents
            and args.data_dir.resolve() not in model.parents, "Model and data cannot be nested")
    require(args.batch_size >= 1 and args.check_cases >= 2, "Invalid batch or smoke sample size")
    require(not (args.dry_run and args.download_model), "Data dry_run cannot download a model")
    return cases


def load_inputs(args):
    cases = validate_paths(args)
    paths = {name: args.data_dir.resolve() / name
             for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl")}
    paths.update({"cases.jsonl": cases, "score_cache": args.score_cache.resolve(),
                  "reference_manifest": args.reference_manifest.resolve(),
                  "reference_split": args.reference_split.resolve()})
    for name in ("reference_manifest", "reference_split"):
        require(sha256(paths[name]) == REFERENCE_HASHES[name],
                f"Not the pinned original reference: {name}")
    reference, split = read(paths["reference_manifest"]), read(paths["reference_split"])
    require(reference["run_id"] == cv.object_hash({
        k: v for k, v in reference.items() if k != "run_id"}), "Reference manifest identity changed")
    require(split["reference_id"] == cv.object_hash({
        k: v for k, v in split.items() if k != "reference_id"}), "Reference split identity changed")
    require(reference["protocol"] == split["protocol"] == REFERENCE_PROTOCOL
            and reference["reference_id"] == split["reference_id"]
            and reference["fold"] == split["fold"], "Reference roles/protocol differ")
    require(reference["tie_policy"] == evaluation.SCORE_TIE_POLICY, "Reference tie rule differs")
    for name in COPIED_REFERENCE_CODE:
        require(sha256(ROOT / name) == reference["code_sha256"][name],
                f"Copied metric/input helper differs from original release: {name}")
    source_hashes = hashes(paths)
    for name in ("cases.jsonl", "train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl", "score_cache"):
        require(source_hashes[name] == reference["sources"][name]["sha256"],
                f"Original source bytes changed: {name}")
    require(split["source_sha256"] == {name: source_hashes[name] for name in split["source_sha256"]},
            "Original pair/cache hashes differ from split")
    original = {s: calibration.load_pairs(paths[f"{s}_pairs.jsonl"]) for s in SPLIT_COUNTS}
    require({s: len(g) for s, g in original.items()} == SPLIT_COUNTS, "Original query counts differ")
    require({s: sum(map(len, g.values())) for s, g in original.items()}
            == split["original_pair_counts"], "Original candidate-pool sizes differ")
    groups = {}
    for subset in original.values():
        require(not set(subset) & set(groups), "Original query splits overlap")
        groups.update(subset)
    roles = reference["fold"]["roles"]
    require(reference["fold"]["fold_index"] == 1 and set(roles) == set(ROLES), "Invalid role plan")
    require({r: len(ids) for r, ids in roles.items()}
            == {"train": 576, "early_stop": 32, "calibration": 32, "test": 160},
            "Expected fixed role counts 576/32/32/160")
    require(sum(len(ids) for ids in roles.values()) == len(set.union(
        *(set(ids) for ids in roles.values()))) == len(groups) == 800, "Duplicate/overlapping roles")
    require(set(roles["train"]) == set(original["train"])
            and set(roles["test"]) == set(original["test"])
            and set(roles["early_stop"]) | set(roles["calibration"]) == set(original["val"]),
            "Role query coverage differs from original splits")
    require(all(any(rel > 0 for _, _, rel in items) and any(rel == 0 for _, _, rel in items)
                for items in groups.values()), "A query pool lacks a positive or negative")
    sources = {name: {"path": str(path), "sha256": source_hashes[name]} for name, path in paths.items()}
    return groups, reference, sources


def read_texts(cases, groups, roles):
    needed_all = cv.needed_cases(groups, groups)
    needed = {role: cv.needed_cases(groups, roles[role]) for role in SCORE_ROLES}
    scoring_ids, seen, texts = set.union(*needed.values()), set(), {}
    for row in cv.case_rows(cases):
        require(isinstance(row, dict), "Case row must be an object")
        cid = row.get("case_id")
        require(isinstance(cid, str) and cid and cid not in seen, "Invalid or duplicate case ID")
        seen.add(cid)
        if cid in needed_all:
            text = row.get("raw_text")
            require(isinstance(text, str) and text.strip(), f"Invalid referenced raw_text: {cid}")
            if cid in scoring_ids:
                texts[cid] = text
    require(needed_all <= seen and set(texts) == scoring_ids, "Referenced cases missing")
    by_role = {
        role: {cid: texts[cid] for cid in sorted(ids, key=evaluation.candidate_id_sort_key)}
        for role, ids in needed.items()}
    return by_role, {"original_case_count": len(seen), "scoring_unique_case_count": len(scoring_ids),
                     "role_unique_case_counts": {role: len(ids) for role, ids in needed.items()},
                     "role_text_sha256": {role: cv.object_hash(table) for role, table in by_role.items()}}


def prepare_run(args, groups, reference, sources):
    output = args.output_dir.resolve()
    content = {
        "protocol": PROTOCOL, "model_id": checkpoint.MODEL_ID, "model_revision": checkpoint.REVISION,
        "author_code_revision": checkpoint.AUTHOR_CODE_REVISION, "sources": sources,
        "reference_protocol": REFERENCE_PROTOCOL, "reference_run_id": reference["run_id"],
        "reference_id": reference["reference_id"], "fold": reference["fold"],
        "role_query_counts": {r: len(ids) for r, ids in reference["fold"]["roles"].items()},
        "role_pair_counts": {r: sum(len(groups[q]) for q in ids)
                             for r, ids in reference["fold"]["roles"].items()},
        "settings": {"model_dir": str(args.model_dir.resolve()), "batch_size": args.batch_size,
                     "max_length": 512, "device": args.device, "inference_seed": 42,
                     "precision": "float32; no autocast or TF32", "attention_implementation": "eager"},
        "input_policy": "Original raw_text only; no appended charges or character-prefix limit; "
                        "right truncation at 512 tokens",
        "score_policy": "Final-layer CLS; L2-normalized vectors; float32 inner product",
        "training_policy": "No training, early stopping or calibration selection. Score only "
                           "calibration/test query pools with one fixed external encoder.",
        "historical_lse_scores_used": False, "original_score_cache_used_for_inference": False,
        "test_used_for_selection": False, "predeclared_scoring_order": list(SCORE_ROLES),
        "metric_protocol": {"map_relevance": "relevance > 0", "ndcg_gain": "2**relevance - 1",
                            "discount": "log2(rank+1)", "aggregation": "unweighted query mean"},
        "tie_policy": evaluation.SCORE_TIE_POLICY,
        "code_sha256": {name: sha256(ROOT / name) for name in CODE_FILES},
        "limitations": [
            "Candidate-pool ranking, not full-corpus retrieval.",
            "One fixed zero-shot model; no independent training seeds or fold/seed SD.",
            "SAILER pretraining overlap with evaluation documents cannot be independently excluded.",
            "Different pretraining/input from LSE; this is not a same-information architecture ablation.",
            "Old LSE test results already known; this added baseline is not independent confirmation.",
        ],
    }
    manifest = {"run_id": cv.object_hash(content), **content}
    marker = output / "manifest.json"
    if marker.exists():
        require(args.resume, "Run exists; add --resume with identical settings")
        require(read(marker) == manifest, "Resume refused: inputs, code or settings changed")
    else:
        require(not args.resume, "Cannot resume without an existing manifest")
        require(not output.exists() or not any(output.iterdir()), "Output directory is not empty")
        persist(marker, manifest)
    roles = reference["fold"]["roles"]
    persist(output / "query_roles.json", {
        "run_id": manifest["run_id"], "fold": reference["fold"],
        "role_candidate_qrels_sha256": {
            role: cv.object_hash({q: groups[q] for q in ids}) for role, ids in roles.items()}})
    texts, counts = read_texts(Path(sources["cases.jsonl"]["path"]), groups, roles)
    data = {"run_id": manifest["run_id"], "data_and_roles_verified": True,
            "source_bytes_match_original_run": True, **counts,
            "model_loaded": False, "gpu_checked": False, "training_performed": False}
    persist(output / "data_preflight.json", data)
    return output, manifest, texts, data


def model_record(args, output, manifest):
    files = (checkpoint.download_official_files(args.model_dir, args.download_endpoint)
             if args.download_model else checkpoint.verify_official_files(args.model_dir))
    record = {"run_id": manifest["run_id"], "model_id": checkpoint.MODEL_ID,
              "revision": checkpoint.REVISION, "files": files, "files_sha256": cv.object_hash(files)}
    persist(output / "model_record.json", record)
    return record


def verify_inputs(manifest, model=None):
    require(hashes({name: Path(row["path"]) for name, row in manifest["sources"].items()})
            == {name: row["sha256"] for name, row in manifest["sources"].items()}, "Source bytes changed")
    require({name: sha256(ROOT / name) for name in CODE_FILES} == manifest["code_sha256"],
            "Code bytes changed")
    if model is not None:
        require(checkpoint.verify_official_files(Path(manifest["settings"]["model_dir"])) == model["files"],
                "Pinned model files changed")


def frozen_protocol(output, manifest):
    names = ("manifest.json", "query_roles.json", "data_preflight.json", "model_record.json")
    record = {"run_id": manifest["run_id"], "fixed_before_test_inference": True,
              "selection_performed": False, "artifact_sha256": {name: sha256(output / name) for name in names}}
    persist(output / "protocol_frozen.json", record)
    return {name: sha256(output / name) for name in (*names, "protocol_frozen.json")}


def verify_frozen(output, expected):
    require({name: sha256(output / name) for name in expected} == expected,
            "Frozen protocol/data/model records changed")


def verify_completed(output, run_id):
    marker = output / "complete.json"
    if not marker.exists():
        return
    complete = read(marker)
    require(complete["complete"] is True and complete["run_id"] == run_id
            and complete["sources_unchanged"] is True, "Completed run identity changed")
    require(sha256(output / "manifest.json") == complete["manifest_sha256"]
            and sha256(output / "result.json") == complete["result_sha256"],
            "Completed root artifacts changed")
    result = read(output / "result.json")
    require(result["complete"] is True and result["run_id"] == run_id
            and result["artifact_sha256"] == complete["artifact_sha256"],
            "Completed result identity changed")
    require({name: sha256(output / name) for name in result["artifact_sha256"]}
            == result["artifact_sha256"], "Completed artifacts changed")


def infer(args, texts, sample_only):
    missing = [name for name in ("torch", "transformers", "numpy")
               if importlib.util.find_spec(name) is None]
    require(not missing, f"Inference dependencies missing: {missing}; use the dedicated inference "
            "environment and install this release's requirements.txt")
    import torch
    import transformers
    import numpy as np

    require(transformers.__version__ == "4.57.6", "Use pinned transformers==4.57.6")
    version = torch.__version__.split("+", 1)[0].split(".")
    require(int(version[0]) == 2 and int(version[1]) >= 6, "Use torch>=2.6,<3 for safe weight loading")
    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    environment = {
        "python": platform.python_version(), "torch": str(torch.__version__),
        "transformers": transformers.__version__, "numpy": np.__version__, "cuda": torch.version.cuda,
        "device": args.device, "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
    }
    persist(args.output_dir.resolve() / "environment.json", environment)
    torch.manual_seed(42)
    np.random.seed(42)
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    started = time.perf_counter()
    model, tokenizer, device, audit = checkpoint.load_encoder(args.model_dir, args.device)
    load_seconds = time.perf_counter() - started
    ids = list(texts)
    if sample_only:
        count = min(args.check_cases, len(ids))
        longest = sorted(ids, key=lambda cid: (-len(texts[cid]), evaluation.candidate_id_sort_key(cid)))
        ids = list(dict.fromkeys(ids[:max(1, count // 2)] + longest))[:count]
    try:
        if args.device == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        vectors, lengths = checkpoint.encode_texts(
            model, tokenizer, device, [texts[cid] for cid in ids], args.batch_size, 512)
        if args.device == "cuda":
            torch.cuda.synchronize()
        require(len(ids) == len(vectors) and vectors.shape[1] == 768, "Unexpected encoder output shape")
        evidence = {
            "model_loading": audit, "training_performed": False, "environment": environment,
            "load_seconds": load_seconds, "encode_seconds": time.perf_counter() - started,
            "encoded_case_count": len(ids), "case_ids_sha256": cv.object_hash(ids),
            "max_encoded_tokens": max(lengths), "embedding_dimension": int(vectors.shape[1]),
            "full_evaluation_performed": not sample_only,
        }
        if sample_only:
            evidence.update(sample_case_ids=ids,
                            timing_scope="Mixed short/long smoke sample, not a full-runtime estimate")
        return ids, vectors, evidence
    finally:
        del model, tokenizer
        gc.collect()
        if args.device == "cuda":
            torch.cuda.empty_cache()


def score_embeddings(ids, vectors, groups):
    import numpy as np

    require(len(ids) == len(set(ids)) == len(vectors), "Invalid embedding IDs")
    require(vectors.ndim == 2 and vectors.dtype == np.float32 and np.isfinite(vectors).all(),
            "Expected finite float32 vectors")
    require(np.allclose(np.linalg.norm(vectors, axis=1), 1., atol=1e-5), "Vectors must be L2 normalized")
    index = {cid: i for i, cid in enumerate(ids)}
    require(cv.needed_cases(groups, groups) <= set(index), "Missing encoded cases")
    scores = {}
    for q, items in groups.items():
        values = vectors[[index[cid] for cid, _, _ in items]] @ vectors[index[q]]
        scores[q] = {cid: float(v) for (cid, _, _), v in zip(items, values)}
    cv.validate_scores({METHOD: scores}, groups, (METHOD,))
    return scores


def score_record(scores, groups, identity, inference):
    cv.validate_scores({METHOD: scores}, groups, (METHOD,))
    return {"identity": identity, "scores": {METHOD: scores}, "inference": inference,
            "qrels": {q: [{"candidate_id": cid, "label": label, "relevance": rel}
                         for cid, label, rel in items] for q, items in groups.items()},
            "tie_policy": evaluation.SCORE_TIE_POLICY}


def run_role(args, output, manifest, model, data, groups, texts, role, barrier):
    path = output / "fold_1" / f"{role}_scores.json"
    marker = output / "fold_1" / f"{role}_scoring_complete.json"
    identity = {"protocol": PROTOCOL, "run_id": manifest["run_id"], "role": role,
                "reference_run_id": manifest["reference_run_id"], "training_seed": None,
                "model_files_sha256": model["files_sha256"],
                "raw_text_sha256": data["role_text_sha256"][role],
                "candidate_qrels_sha256": cv.object_hash(groups)}
    verify_frozen(output, barrier)
    if path.exists():
        require(marker.exists(), "Score file has no completion marker; preserve it and use a new output_dir")
        record = read(marker)
        require(record == {"identity": identity, "score_sha256": sha256(path)},
                "Cached scores changed or belong to another run")
        cache = read(path)
        require(cache == score_record(cache["scores"][METHOD], groups, identity, cache["inference"]),
                "Cached candidate identities, qrels or schema changed")
        print(f"{role}: reused complete verified scores.", flush=True)
    else:
        require(not marker.exists(), "Scoring marker exists without a score file")
        print(f"{role}: encoding {len(texts)} cases for {len(groups)} queries.", flush=True)
        ids, vectors, inference = infer(args, texts, sample_only=False)
        started = time.perf_counter()
        scores = score_embeddings(ids, vectors, groups)
        inference["pair_scoring_seconds"] = time.perf_counter() - started
        cache = score_record(scores, groups, identity, inference)
        verify_inputs(manifest, model)
        verify_frozen(output, barrier)
        save(path, cache)
        save(marker, {"identity": identity, "score_sha256": sha256(path)})
    aggregate, per_query = calibration.measure(cache["scores"][METHOD], groups)
    return {"query_ids": list(groups), "metrics": aggregate, "per_query_metrics": per_query}


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--cases", type=Path, help="Default: data_dir/cases.jsonl; separate file allowed")
    parser.add_argument("--score_cache", type=Path, required=True, help="Hash-only original reference cache")
    parser.add_argument("--reference_manifest", type=Path, default=ROOT / "reference_manifest.json")
    parser.add_argument("--reference_split", type=Path, default=ROOT / "reference_split.json")
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=16, help="Inference batch, not LSE training batch")
    parser.add_argument("--max_length", type=int, choices=(512,), default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry_run", action="store_true", help="Data-only preflight, no encoder load")
    modes.add_argument("--check_model", action="store_true", help="Small forward pass; no ranking metrics")
    parser.add_argument("--verify_model_files", action="store_true", help="Also pin-check files during dry_run")
    parser.add_argument("--check_cases", type=int, default=8)
    parser.add_argument("--download_model", action="store_true", help="Explicit download of pinned files only")
    parser.add_argument("--download_endpoint", choices=checkpoint.ENDPOINTS, default=checkpoint.ENDPOINTS[0])
    parser.add_argument("--resume", action="store_true", help="Exact run only; complete role caches reused")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    groups, reference, sources = load_inputs(args)
    output, manifest, texts, data = prepare_run(args, groups, reference, sources)
    verify_completed(output, manifest["run_id"])
    print("Fixed reference: train=576; early_stop=32; calibration=32; test=160", flush=True)
    print(f"SAILER zero-shot, raw_text only. Unique scoring cases={data['scoring_unique_case_count']}",
          flush=True)
    if args.dry_run and not args.verify_model_files:
        verify_inputs(manifest)
        print("Data preflight passed. No model loaded or downloaded; GPU not checked.")
        return
    model = model_record(args, output, manifest)
    barrier = frozen_protocol(output, manifest)
    if args.dry_run:
        verify_inputs(manifest, model)
        verify_frozen(output, barrier)
        print("Data and pinned model file checks passed. No forward pass; GPU not checked.")
        return
    if args.check_model:
        require(not (output / "result.json").exists(), "Run already evaluated; use a new smoke output directory")
        require(not (output / "model_preflight.json").exists(),
                "Smoke record already exists; proceed to formal evaluation or use a new output directory")
        union = {cid: text for role in SCORE_ROLES for cid, text in texts[role].items()}
        union = dict(sorted(union.items(), key=lambda item: evaluation.candidate_id_sort_key(item[0])))
        _, _, inference = infer(args, union, sample_only=True)
        verify_inputs(manifest, model)
        verify_frozen(output, barrier)
        save(output / "model_preflight.json", {
            "run_id": manifest["run_id"], "model_files_sha256": model["files_sha256"], **inference})
        print("Model smoke test passed. No ranking evaluation or training performed.")
        return
    evaluated = {}
    for role in SCORE_ROLES:
        subset = {q: groups[q] for q in manifest["fold"]["roles"][role]}
        evaluated[role] = run_role(
            args, output, manifest, model, data, subset, texts[role], role, barrier)
    verify_inputs(manifest, model)
    verify_frozen(output, barrier)
    names = ("manifest.json", "query_roles.json", "data_preflight.json", "model_record.json",
             "protocol_frozen.json", *(f"fold_1/{role}_{suffix}.json"
                                      for role in SCORE_ROLES for suffix in ("scores", "scoring_complete")))
    optional = tuple(name for name in ("model_preflight.json", "environment.json") if (output / name).exists())
    result = {
        "complete": True, "protocol": PROTOCOL, "run_id": manifest["run_id"],
        "reference_run_id": manifest["reference_run_id"], "reference_protocol": REFERENCE_PROTOCOL,
        "training_performed": False, "independent_training_runs": 0, "test_used_for_selection": False,
        "test_query_ids": evaluated["test"]["query_ids"], "unique_test_query_count": 160,
        "calibration_query_ids": evaluated["calibration"]["query_ids"],
        "methods": {METHOD: {"test_metrics": evaluated["test"]["metrics"],
                             "test_per_query_metrics": evaluated["test"]["per_query_metrics"]}},
        "calibration": evaluated["calibration"], "model": model,
        "uncertainty": "One fixed model and test split. No fold SD, training-seed SD or CI.",
        "limitations": manifest["limitations"],
        "artifact_sha256": {name: sha256(output / name) for name in (*names, *optional)},
    }
    persist(output / "result.json", result)
    persist(output / "complete.json", {
        "complete": True, "run_id": manifest["run_id"], "sources_unchanged": True,
        "manifest_sha256": sha256(output / "manifest.json"), "result_sha256": sha256(output / "result.json"),
        "artifact_sha256": result["artifact_sha256"],
    })
    print("Finished fixed zero-shot evaluation; no training or method selection.")
    for metric in MAIN_METRICS:
        print(f"{metric}={result['methods'][METHOD]['test_metrics'][metric]:.6f}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
