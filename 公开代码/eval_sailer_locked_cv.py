"""Zero-shot SAILER evaluation on verified, fixed LeCaRD candidate pools."""

from __future__ import annotations

import argparse
import gc
import platform
import statistics
import time
from pathlib import Path

import run_cross_encoder_nested_cv as locked
import sailer_checkpoint as checkpoint


cv = locked.cv
require = locked.require
read_json, save_json, sha256 = locked.read_json, locked.save_json, locked.sha256
PROTOCOL = "sailer_zero_shot_locked_folds_v1"
METHOD = "sailer_zero_shot"
CODE_FILES = (
    "eval_sailer_locked_cv.py", "sailer_checkpoint.py", "run_cross_encoder_nested_cv.py",
    "run_lecard_nested_cv.py", "eval_fusion.py", "recalibrate_cached_fusion.py", "config.py",
)


def validate_paths(args):
    output, data, model = (path.resolve() for path in
                           (args.output_dir, args.data_dir, args.model_dir))
    for left, right in ((output, data), (output, model), (model, data)):
        require(left != right and left not in right.parents and right not in left.parents,
                "Data, model and output must be separate, non-nested directories")
    for ref in (args.fold_manifest.resolve(), args.reference_summary.resolve()):
        require(output not in ref.parents and model not in ref.parents,
                "Reference files must be outside model and output directories")
    require(not (args.dry_run and args.download_model),
            "Data-only dry_run cannot download or load a model")
    require(args.batch_size > 0 and args.check_cases >= 2, "Invalid batch or sample size")
    require(not args.model_dir.is_symlink(), "Model directory cannot be a symlink")


def raw_texts(cases_path, groups):
    needed = cv.needed_cases(groups, groups)
    texts = {}
    for row in cv.case_rows(cases_path):
        if row["case_id"] in needed:
            text = row.get("raw_text")
            require(isinstance(text, str) and bool(text.strip()), "Invalid raw_text")
            require(row["case_id"] not in texts, "Duplicate input case")
            texts[row["case_id"]] = text
    require(set(texts) == needed, "Referenced text coverage mismatch")
    return {key: texts[key] for key in sorted(texts, key=cv.evaluation.candidate_id_sort_key)}


def prepare_run(args, groups, original, sources):
    validate_paths(args)
    ref, expected = locked.read_reference(args.fold_manifest, args.reference_summary, groups)
    content = {
        "protocol": PROTOCOL, "model_id": checkpoint.MODEL_ID,
        "model_revision": checkpoint.REVISION, "author_code_revision": checkpoint.AUTHOR_CODE_REVISION,
        "sources": sources,
        "reference": {"run_id": ref["run_id"], "manifest_sha256": sha256(args.fold_manifest),
                      "summary_sha256": sha256(args.reference_summary)},
        "reference_split_sha256": {str(k): v for k, v in expected.items()},
        "folds": ref["folds"], "query_count": len(groups),
        "pair_count": sum(map(len, groups.values())),
        "settings": {"model_dir": str(args.model_dir.resolve()), "batch_size": args.batch_size,
                     "max_length": args.max_length, "device": args.device,
                     "precision": "float32, no autocast or TF32",
                     "attention_implementation": "eager", "inference_seed": 42},
        "input_policy": "Unmodified raw_text only; no appended charges, elements or laws; "
                        "tokenizer right truncation at 512 tokens, no character-prefix limit",
        "score_policy": "Final-layer CLS, L2-normalized vectors, float32 inner product",
        "training_policy": "No training, early stopping, calibration or test-based selection; "
                           "one fixed external pretrained encoder for all folds",
        "metric_protocol": ref["metric_protocol"], "tie_policy": cv.evaluation.SCORE_TIE_POLICY,
        "test_scope": "Provided candidate-pool ranking, not full-corpus retrieval",
        "pretraining_overlap": "Author pretraining corpus is unavailable; overlap not independently excluded",
        "code_sha256": {name: sha256(Path(__file__).parent / name) for name in CODE_FILES},
    }
    manifest = {"run_id": cv.object_hash(content), **content}
    output = args.output_dir.resolve()
    marker = output / "manifest.json"
    if marker.exists():
        require(args.resume, "Run exists; add --resume with unchanged settings")
        require(read_json(marker) == manifest, "Resume refused: inputs, code or settings changed")
    else:
        require(not args.resume, "Cannot resume without an existing manifest")
        require(not output.exists() or not any(output.iterdir()), "Output directory is not empty")
        save_json(marker, manifest)
    for fold in manifest["folds"]:
        locked.materialize_fold(output, manifest, fold, groups, original, args.data_dir / "cases.jsonl")
        print(f"Fold {fold['fold_index']}: " + ", ".join(
            f"{role}={len(fold['roles'][role])}" for role in cv.ROLES)
              + "; reference data hash MATCH", flush=True)
    texts = raw_texts(args.data_dir / "cases.jsonl", groups)
    record = {
        "run_id": manifest["run_id"], "data_and_roles_verified": True,
        "query_count": len(groups), "pair_count": manifest["pair_count"],
        "unique_case_count": len(texts),
        "raw_text_sha256": cv.object_hash(texts),
        "training_performed": False, "model_loaded": False, "gpu_checked": False,
    }
    if (output / "data_preflight.json").exists():
        require(read_json(output / "data_preflight.json") == record, "Raw input texts changed")
    else:
        save_json(output / "data_preflight.json", record)
    return output, manifest, texts, record


def model_record(args, output, manifest):
    if args.download_model:
        files = checkpoint.download_official_files(args.model_dir, args.download_endpoint)
    else:
        files = checkpoint.verify_official_files(args.model_dir)
    record = {
        "run_id": manifest["run_id"], "model_id": checkpoint.MODEL_ID,
        "revision": checkpoint.REVISION, "files": files, "files_sha256": cv.object_hash(files),
        "verification": "Pinned weight SHA256 and pinned git-blob hashes for config/tokenizer",
    }
    path = output / "model_record.json"
    if path.exists():
        require(read_json(path) == record, "Verified model record changed")
    else:
        save_json(path, record)
    return record


def score_embeddings(ids, vectors, groups):
    import numpy as np

    require(len(ids) == len(set(ids)) and len(ids) == len(vectors), "Invalid embedding IDs")
    require(vectors.ndim == 2 and np.isfinite(vectors).all(), "Invalid embedding matrix")
    require(np.allclose(np.linalg.norm(vectors, axis=1), 1.0, atol=1e-5),
            "Vectors must be L2-normalized")
    index = {cid: position for position, cid in enumerate(ids)}
    require(cv.needed_cases(groups, groups) <= set(index), "Missing encoded cases")
    scores = {}
    for qid, items in groups.items():
        values = vectors[[index[cid] for cid, _, _ in items]] @ vectors[index[qid]]
        scores[qid] = {cid: float(value) for (cid, _, _), value in zip(items, values)}
    cv.validate_scores({METHOD: scores}, groups, (METHOD,))
    return scores


def score_record(scores, groups, identity, inference):
    cv.validate_scores({METHOD: scores}, groups, (METHOD,))
    return {
        "identity": identity, "scores": scores, "inference": inference,
        "qrels": {qid: [{"candidate_id": cid, "label": label, "relevance": rel}
                        for cid, label, rel in items] for qid, items in groups.items()},
        "tie_policy": cv.evaluation.SCORE_TIE_POLICY,
    }


def infer(args, texts, sample_only):
    import torch
    import transformers
    import numpy as np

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
        # Include long inputs in the smoke test; this is not a representative timing sample.
        count = min(args.check_cases, len(ids))
        longest = sorted(ids, key=lambda key: (-len(texts[key]), key))
        ids = list(dict.fromkeys(ids[:max(1, count // 2)] + longest))[:count]
    try:
        if device.type == "cuda":
            torch.cuda.synchronize()
        started = time.perf_counter()
        vectors, token_lengths = checkpoint.encode_texts(
            model, tokenizer, device, [texts[cid] for cid in ids], args.batch_size, args.max_length)
        if device.type == "cuda":
            torch.cuda.synchronize()
        seconds = time.perf_counter() - started
        require(len(ids) == len(vectors), "Encoder output count mismatch")
        evidence = {
            "model_loading": audit, "training_performed": False, "encoded_case_count": len(ids),
            "load_seconds": load_seconds, "encode_seconds": seconds,
            "case_ids_sha256": cv.object_hash(ids), "max_encoded_tokens": max(token_lengths),
            "embedding_dimension": int(vectors.shape[1]),
            "zero_or_nonfinite_vectors": False,
            "environment": {"python": platform.python_version(), "torch": str(torch.__version__),
                            "transformers": transformers.__version__, "numpy": np.__version__,
                            "cuda": torch.version.cuda, "device": str(device),
                            "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None},
        }
        if sample_only:
            evidence.update(sample_case_ids=ids, full_evaluation_performed=False,
                            timing_scope="Mixed short/long smoke sample; not a full-runtime estimate")
        return ids, vectors, evidence
    finally:
        del model, tokenizer
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()


def evaluate(output, manifest, groups, cache, model):
    rows, folds = {}, []
    for fold in manifest["folds"]:
        subset = {qid: groups[qid] for qid in fold["roles"]["test"]}
        scores = {qid: cache["scores"][qid] for qid in subset}
        metrics, per_query = cv.calibration.measure(scores, subset)
        require(not set(rows) & set(per_query), "Duplicate fold-out query")
        rows.update(per_query)
        result = {
            "provenance": {"protocol": PROTOCOL, "run_id": manifest["run_id"],
                           "fold_index": fold["fold_index"],
                           "split_manifest_sha256": manifest["reference_split_sha256"][str(fold["fold_index"])],
                           "model_files_sha256": model["files_sha256"], "training_seed": None},
            "test_query_ids": fold["roles"]["test"], "training_performed": False,
            "methods": {METHOD: {"test_metrics": metrics, "test_per_query_metrics": per_query}},
        }
        path = output / f"fold_{fold['fold_index']}" / "result.json"
        if path.exists():
            require(read_json(path) == result, "Saved fold differs from current score cache")
        else:
            save_json(path, result)
        folds.append(result)
    require(set(rows) == set(groups), "Incomplete fold-out coverage")
    summary = {
        "protocol": PROTOCOL, "run_id": manifest["run_id"], "complete": True,
        "completed_folds": len(folds), "query_count": len(rows),
        "training_performed": False, "independent_training_runs": 0,
        "uncertainty": "Sample SD of test-fold means, ddof=1; one fixed zero-shot model, not seed SD",
        "summary": {METHOD: {}}, "out_of_fold_per_query_metrics": {METHOD: rows},
        "folds": folds, "model": model,
        "artifact_sha256": {"score_cache.json": sha256(output / "score_cache.json")},
    }
    for metric in cv.calibration.MAIN_METRICS:
        means = [fold["methods"][METHOD]["test_metrics"][metric] for fold in folds]
        summary["summary"][METHOD][metric] = {
            "fold_mean": statistics.mean(means), "fold_std": statistics.stdev(means),
            "pooled_query_mean": statistics.mean(row[metric] for row in rows.values()),
        }
    save_json(output / "summary.json", summary)
    return summary


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--fold_manifest", type=Path, required=True)
    parser.add_argument("--reference_summary", type=Path, required=True)
    parser.add_argument("--model_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_length", type=int, choices=(512,), default=512)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry_run", action="store_true", help="Only verify data; no model needed")
    mode.add_argument("--check_model", action="store_true", help="Strict model load and small forward pass; no ranking metrics")
    parser.add_argument("--check_cases", type=int, default=8)
    parser.add_argument("--download_model", action="store_true", help="Explicitly download only pinned model/tokenizer files")
    parser.add_argument("--download_endpoint", choices=checkpoint.ENDPOINTS,
                        default="https://huggingface.co")
    parser.add_argument("--resume", action="store_true", help="Reuse verified data and a complete score cache")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    validate_paths(args)
    groups, original, sources = cv.load_inputs(args.data_dir)
    output, manifest, texts, data = prepare_run(args, groups, original, sources)
    print(f"SAILER zero-shot: queries={len(groups)}, pairs={manifest['pair_count']}, "
          f"unique_cases={len(texts)}; raw_text only", flush=True)
    if args.dry_run:
        print("Data preflight passed. No model downloaded/loaded; GPU not checked.")
        return
    model = model_record(args, output, manifest)
    identity = {"run_id": manifest["run_id"], "model_files_sha256": model["files_sha256"],
                "raw_text_sha256": data["raw_text_sha256"]}
    if args.check_model:
        _, _, inference = infer(args, texts, sample_only=True)
        save_json(output / "model_preflight.json", {"identity": identity, **inference})
        print("Model smoke test passed. No training or ranking evaluation performed.")
        return
    path, marker = output / "score_cache.json", output / "scoring_complete.json"
    if path.exists():
        require(marker.exists(), "Score cache lacks completion marker; use a new output_dir")
        record = read_json(marker)
        require(record["identity"] == identity and record["sha256"] == sha256(path),
                "Score cache changed or belongs to a different run")
        cache = read_json(path)
        require(cache == score_record(cache["scores"], groups, identity, cache["inference"]),
                "Cached query/candidate identities or qrels changed")
    else:
        require(not marker.exists(), "Completion marker exists without a score cache")
        ids, vectors, inference = infer(args, texts, sample_only=False)
        started = time.perf_counter()
        scores = score_embeddings(ids, vectors, groups)
        inference["pair_scoring_seconds"] = time.perf_counter() - started
        cache = score_record(scores, groups, identity, inference)
        save_json(path, cache)
        save_json(marker, {"identity": identity, "sha256": sha256(path)})
    summary = evaluate(output, manifest, groups, cache, model)
    for metric, values in summary["summary"][METHOD].items():
        print(f"{metric}: {values['fold_mean']:.6f} +/- {values['fold_std']:.6f}")
    print(f"Completed fixed-model evaluation: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
