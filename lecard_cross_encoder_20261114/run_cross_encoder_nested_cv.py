"""Train a cross-encoder on a verified, pre-existing four-role fold plan."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import statistics
import time
from pathlib import Path

import run_lecard_nested_cv as cv


PROTOCOL = "cross_encoder_locked_outer_folds_v1"
CODE_FILES = (
    "run_cross_encoder_nested_cv.py", "train_cross_encoder.py",
    "run_lecard_nested_cv.py", "eval_fusion.py",
    "recalibrate_cached_fusion.py", "config.py",
)
SPLIT_FILES = tuple(f"{role}_pairs.jsonl" for role in cv.ROLES) + (
    "training_cases.jsonl", "scoring_cases.jsonl",
)
read_json = cv.calibration.read_json
sha256 = cv.calibration.sha256
save_json = cv.save_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_reference(manifest_path, summary_path, groups):
    reference, summary = read_json(manifest_path), read_json(summary_path)
    require(reference["protocol"] == cv.PROTOCOL, "Unsupported reference protocol")
    require(reference["run_id"] == cv.object_hash({
        key: value for key, value in reference.items() if key != "run_id"
    }), "Reference manifest content hash mismatch")
    require(summary["run_id"] == reference["run_id"] and summary["complete"] is True,
            "Reference summary must be complete and belong to the manifest")
    require(summary["protocol"] == cv.PROTOCOL, "Reference summary protocol mismatch")
    require(reference["query_count"] == summary["query_count"] == len(groups),
            "Reference query count mismatch")
    require(reference["pair_count"] == sum(map(len, groups.values())),
            "Reference pair count mismatch")
    require(reference["tie_policy"] == cv.evaluation.SCORE_TIE_POLICY,
            "Reference uses a different score tie policy")
    require(reference["metric_protocol"] == {
        "map_relevance": "relevance > 0", "ndcg_gain": "2**relevance - 1",
    }, "Reference metric protocol mismatch")
    folds = reference["folds"]
    cv.validate_folds(folds, set(groups))
    require([f["fold_index"] for f in folds] == list(range(1, len(folds) + 1)),
            "Reference fold IDs must be consecutive and ordered")
    records = summary["folds"]
    require(len(records) == len(folds) == summary["completed_folds"],
            "Reference summary fold count mismatch")
    by_id = {r["provenance"]["fold_index"]: r for r in records}
    require(len(by_id) == len(folds), "Duplicate reference result fold")
    expected = {}
    for fold in folds:
        index = fold["fold_index"]
        result = by_id[index]
        require(result["provenance"]["run_id"] == reference["run_id"],
                f"Reference result run mismatch: fold {index}")
        require(result["test_query_ids"] == fold["roles"]["test"],
                f"Reference test query mismatch: fold {index}")
        digest = result["provenance"]["split_manifest_sha256"]
        require(isinstance(digest, str) and len(digest) == 64
                and all(c in "0123456789abcdef" for c in digest),
                "Invalid reference split hash")
        expected[index] = digest
    return reference, expected


def validate_args(args):
    for name in ("epochs", "patience", "batch_size", "eval_batch_size",
                 "accumulation_steps", "max_length", "max_chars_per_case"):
        require(getattr(args, name) >= 1, f"{name} must be positive")
    require(args.max_length <= 512, "This baseline supports at most 512 pair tokens")
    require(math.isfinite(args.lr) and args.lr > 0, "Invalid learning rate")
    require(math.isfinite(args.weight_decay) and args.weight_decay >= 0,
            "Invalid weight decay")
    require(args.accumulation_steps == 1,
            "Use accumulation_steps=1 for this audited baseline")
    require(args.seed >= 0, "Seed must be nonnegative")
    data, output = args.data_dir.resolve(), args.output_dir.resolve()
    model = Path(args.model_name).expanduser().resolve()
    for source in (data, model):
        require(output != source and source not in output.parents and output not in source.parents,
                "Output must be separate from data and the initial model")
    for source in (args.fold_manifest.resolve(), args.reference_summary.resolve()):
        require(output not in source.parents, "Reference files cannot be inside output_dir")


def prepare_run(args, groups, sources):
    validate_args(args)
    reference, expected = read_reference(args.fold_manifest, args.reference_summary, groups)
    requested = args.run_folds if args.run_folds is not None else list(expected)
    require(len(requested) == len(set(requested)) and set(requested) <= set(expected),
            "run_folds must contain distinct reference fold IDs")
    settings = {key: value for key, value in vars(args).items() if key not in {
        "data_dir", "output_dir", "fold_manifest", "reference_summary",
        "run_folds", "resume", "dry_run",
    }}
    content = {
        "protocol": PROTOCOL, "sources": sources, "settings": settings,
        "reference": {
            "run_id": reference["run_id"],
            "manifest_sha256": sha256(args.fold_manifest),
            "summary_sha256": sha256(args.reference_summary),
            "raw_source_hashes_match": all(
                sources[name]["sha256"] == entry["sha256"]
                for name, entry in reference["sources"].items()),
        },
        "folds": reference["folds"],
        "reference_split_sha256": {str(k): v for k, v in expected.items()},
        "query_count": len(groups), "pair_count": sum(map(len, groups.values())),
        "code_sha256": {name: sha256(Path(__file__).parent / name) for name in CODE_FILES},
        "metric_protocol": reference["metric_protocol"],
        "tie_policy": cv.evaluation.SCORE_TIE_POLICY,
        "test_scope": "Provided candidate-pool ranking, not full-corpus retrieval",
        "input_policy": {
            "text_mode": args.text_mode,
            "legacy_fields": "raw text, charges, elements, skeletons and laws when present",
            "truncation": "Per-case character prefix, then tokenizer longest_first pair truncation",
            "max_pair_tokens": args.max_length, "max_chars_per_case": args.max_chars_per_case,
        },
        "training_policy": {
            "objective": "Unweighted BCEWithLogitsLoss on label=(relevance>0)",
            "negative_sampling": "All provided training candidates; no online or in-batch mining",
            "sampler": "Standard shuffled pair DataLoader",
            "optimizer": "AdamW", "optimizer_betas": [0.9, 0.999],
            "optimizer_eps": 1e-8, "gradient_clip_norm": 1.0,
            "scheduler": None, "encoder_frozen": False,
            "seed_policy": "Reset Python, NumPy and torch seeds before each fold",
            "selection": "early_stop queries only, strict improvement in NDCG@10",
            "calibration_role": "Reserved and unused; never merged into training",
            "resume_scope": "Completed folds or completed training only; no partial-training resume",
        },
    }
    manifest = {"run_id": cv.object_hash(content), **content}
    output = args.output_dir.resolve()
    path = output / "manifest.json"
    if path.exists():
        require(args.resume, "Run exists; use --resume with identical settings")
        require(read_json(path) == manifest, "Resume refused: data, code, plan or settings changed")
    else:
        require(not args.resume, "Cannot resume without a matching manifest")
        require(not output.exists() or not any(output.iterdir()),
                "Refusing a nonempty output directory")
        save_json(path, manifest)
    return output, manifest


def materialize_fold(output, manifest, fold, groups, original_rows, cases_path):
    directory = output / f"fold_{fold['fold_index']}"
    expected = manifest["reference_split_sha256"][str(fold["fold_index"])]
    marker = directory / "split_manifest.json"
    if directory.exists():
        require(marker.exists(), "Incomplete fold data directory; use a new output_dir")
        require(sha256(marker) == expected, "Stored fold split does not match reference")
        record = read_json(marker)
        require(record["fold"] == fold and set(record["files"]) == set(SPLIT_FILES),
                "Stored fold manifest has wrong roles or files")
        for name, digest in record["files"].items():
            require(sha256(directory / name) == digest, f"Fold data changed: {name}")
        return directory
    directory.mkdir()
    # Reproduce the original server's UTF-8/LF serialization after Windows transfers.
    def write_rows(name, rows):
        with (directory / name).open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    for role in cv.ROLES:
        write_rows(f"{role}_pairs.jsonl",
                   (row for qid in fold["roles"][role] for row in original_rows[qid]))
    for name, roles in (("training_cases.jsonl", ("train", "early_stop")),
                        ("scoring_cases.jsonl", ("calibration", "test"))):
        needed = cv.needed_cases(groups, [q for role in roles for q in fold["roles"][role]])
        write_rows(name, (r for r in cv.case_rows(cases_path) if r["case_id"] in needed))
    record = {"fold": fold, "files": {
        name: sha256(directory / name) for name in sorted(SPLIT_FILES)
    }}
    payload = json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    require(hashlib.sha256(payload.encode("utf-8")).hexdigest() == expected,
            f"Effective data differs from reference in fold {fold['fold_index']}; training forbidden")
    with marker.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return directory


def model_files(directory):
    directory = Path(directory)
    require(directory.is_dir(), f"Local model directory is missing: {directory}")
    files = sorted(p for p in directory.iterdir() if p.is_file()
                   and p.suffix in (".json", ".txt", ".safetensors", ".bin", ".model"))
    require(any(p.name == "config.json" for p in files), "Model config.json is missing")
    require(any(p.suffix == ".safetensors" or p.name.startswith("pytorch_model")
                and p.suffix == ".bin" for p in files), "Model weights are missing")
    return {p.name: sha256(p) for p in files}


def initial_model_record(args, output, manifest):
    root = Path(args.model_name).expanduser().resolve()
    require(not (root / "cross_encoder_meta.json").exists(),
            "An old fine-tuned Cross-Encoder cannot be used as the unverified initial model")
    files = model_files(root)
    record = {"run_id": manifest["run_id"], "model_path": str(root), "files": files,
              "files_sha256": cv.object_hash(files),
              "scope": "Local weight/tokenizer identity; does not prove external pretraining data provenance"}
    path = output / "initial_model.json"
    if path.exists():
        require(read_json(path) == record, "Initial model files changed")
    else:
        save_json(path, record)
    return record


def artifact_hashes(directory):
    result = {f"best_model/{name}": digest
              for name, digest in model_files(directory / "best_model").items()}
    result["history.json"] = sha256(directory / "history.json")
    return result


def verify_artifacts(directory, hashes):
    require(bool(hashes), "Empty artifact manifest")
    for name, digest in hashes.items():
        path = (directory / name).resolve()
        require(directory.resolve() in path.parents, "Artifact path escapes fold directory")
        require(sha256(path) == digest, f"Artifact changed: {name}")


def score_record(scores, groups, identity, role):
    cv.validate_scores({"cross_encoder": scores}, groups, ("cross_encoder",))
    return {
        "identity": identity, "role": role, "scores": scores,
        "qrels": {qid: [{"candidate_id": cid, "label": label, "relevance": rel}
                        for cid, label, rel in items] for qid, items in groups.items()},
        "tie_policy": cv.evaluation.SCORE_TIE_POLICY,
    }


class TorchBackend:
    def __init__(self, args, directory, provenance):
        import torch
        import train_cross_encoder as ce

        self.ce, self.torch = ce, torch
        self.args, self.directory, self.provenance = args, directory, provenance
        self.device = ce.resolve_device(args.device)
        if self.device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        self.model = self.tokenizer = None

    def texts(self, path):
        return {row["case_id"]: (row["raw_text"] if self.args.text_mode == "raw_text"
                                else cv.evaluation.build_case_text(row))
                for row in cv.case_rows(path)}

    def train(self):
        import numpy as np
        import transformers

        ce, args = self.ce, self.args
        ce.set_seed(args.seed)
        np.random.seed(args.seed)
        train = cv.calibration.load_pairs(self.directory / "train_pairs.jsonl")
        val = cv.calibration.load_pairs(self.directory / "early_stop_pairs.jsonl")
        texts = self.texts(self.directory / "training_cases.jsonl")
        tokenizer, model = ce.load_cross_encoder(args.model_name, self.device)
        require(args.max_length <= model.config.max_position_embeddings,
                "Pair token budget exceeds model position budget")
        start = time.perf_counter()
        state = ce.train_with_validation(
            args, model, tokenizer, texts, train, list(train), val, list(val), self.device,
            str(self.directory), f"fold {self.provenance['fold_index']}",
            run_metadata=self.provenance,
        )
        self.model, self.tokenizer = state["model"], state["tokenizer"]
        return {
            "best_epoch": state["best_epoch"], "best_metric": state["best_metric"],
            "primary_metric": args.primary_metric, "epochs_run": len(state["history"]),
            "train_seconds": time.perf_counter() - start,
            "environment": {
                "python": platform.python_version(), "torch": str(self.torch.__version__),
                "transformers": str(transformers.__version__), "numpy": str(np.__version__),
                "cuda": self.torch.version.cuda, "device": str(self.device),
                "gpu": (self.torch.cuda.get_device_name(self.device)
                        if self.device.type == "cuda" else None),
                "amp_enabled": not args.no_amp and self.device.type == "cuda",
            },
        }

    def score(self, role, groups):
        if self.model is None:
            self.tokenizer, self.model = self.ce.load_cross_encoder(
                str(self.directory / "best_model"), self.device)
        path = self.directory / ("training_cases.jsonl" if role == "early_stop"
                                 else "scoring_cases.jsonl")
        return self.ce.score_query_groups(
            self.model, self.tokenizer, self.texts(path), groups, list(groups), self.device,
            self.args.eval_batch_size, self.args.max_length, self.args.max_chars_per_case,
        )

    def close(self):
        self.model = self.tokenizer = None
        gc.collect()
        if self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


def run_fold(args, output, manifest, fold, groups, model_record, backend_factory=TorchBackend):
    directory = output / f"fold_{fold['fold_index']}"
    provenance = {
        "protocol": PROTOCOL, "run_id": manifest["run_id"], "fold_index": fold["fold_index"],
        "split_manifest_sha256": sha256(directory / "split_manifest.json"),
        "initial_model_sha256": model_record["files_sha256"], "training_seed": args.seed,
        "settings": manifest["settings"],
    }
    require(provenance["split_manifest_sha256"]
            == manifest["reference_split_sha256"][str(fold["fold_index"])],
            "Fold split identity mismatch")
    result_path, trained_path = directory / "result.json", directory / "training_complete.json"
    if result_path.exists():
        result = read_json(result_path)
        require(result["provenance"] == provenance and result["test_query_ids"] == fold["roles"]["test"],
                "Completed result belongs to another run/fold")
        verify_artifacts(directory, result["artifact_sha256"])
        return result
    backend = None
    try:
        if trained_path.exists():
            trained = read_json(trained_path)
            require(trained["provenance"] == provenance, "Training marker provenance mismatch")
            verify_artifacts(directory, trained["artifact_sha256"])
        else:
            require(not (directory / "training_started.json").exists()
                    and not (directory / "best_model").exists(),
                    "Partial training detected; no exact optimizer resume is available. "
                    "Use a new output_dir; do not reuse the old best_model on new folds.")
            backend = backend_factory(args, directory, provenance)
            save_json(directory / "training_started.json", {"provenance": provenance})
            info = backend.train()
            meta = read_json(directory / "best_model" / "cross_encoder_meta.json")
            require(meta["run_provenance"] == provenance, "Saved model provenance mismatch")
            trained = {"provenance": provenance, **info, "artifact_sha256": artifact_hashes(directory)}
            save_json(trained_path, trained)
        identity = {"provenance": provenance, "training_complete_sha256": sha256(trained_path)}
        metrics_by_role = {}
        for role in ("early_stop", "test"):
            role_groups = {q: groups[q] for q in fold["roles"][role]}
            path = directory / f"{role}_scores.json"
            if path.exists():
                record = read_json(path)
                require(record == score_record(record["scores"], role_groups, identity, role),
                        f"Score cache identity or qrels changed: {role}")
            else:
                if backend is None:
                    backend = backend_factory(args, directory, provenance)
                values = backend.score(role, role_groups)
                record = score_record(values, role_groups, identity, role)
                save_json(path, record)
            metrics_by_role[role] = cv.calibration.measure(record["scores"], role_groups)
            if role == "early_stop":
                require(math.isclose(metrics_by_role[role][0]["ndcg@10"], trained["best_metric"],
                                     rel_tol=1e-6, abs_tol=1e-6),
                        "Reloaded best-model validation metric does not match selection record")
        metrics, per_query = metrics_by_role["test"]
        result = {
            "provenance": provenance, "test_query_ids": fold["roles"]["test"], "training": trained,
            "methods": {"cross_encoder": {"test_metrics": metrics,
                                         "test_per_query_metrics": per_query}},
            "early_stop_metrics": metrics_by_role["early_stop"][0],
            "artifact_sha256": {**trained["artifact_sha256"], **{
                name: sha256(directory / name) for name in (
                    "training_complete.json", "early_stop_scores.json", "test_scores.json",
                )}},
        }
        save_json(result_path, result)
        return result
    finally:
        if backend is not None:
            backend.close()


def aggregate_results(manifest, results):
    expected = {f["fold_index"]: f["roles"]["test"] for f in manifest["folds"]}
    ids, rows, values = set(), {}, {m: [] for m in cv.calibration.MAIN_METRICS}
    for result in results:
        index = result["provenance"]["fold_index"]
        require(index not in ids and index in expected, "Duplicate or unknown result fold")
        require(result["provenance"]["run_id"] == manifest["run_id"]
                and result["test_query_ids"] == expected[index], "Result fold identity mismatch")
        ids.add(index)
        block = result["methods"]["cross_encoder"]
        per_query = block["test_per_query_metrics"]
        require(set(per_query) == set(expected[index]) and not set(rows) & set(per_query),
                "Out-of-fold query coverage mismatch")
        for metric in values:
            numbers = [r[metric] for r in per_query.values()]
            require(all(math.isfinite(x) and 0 <= x <= 1 for x in numbers), "Invalid ranking metric")
            mean = statistics.mean(numbers)
            require(math.isclose(mean, block["test_metrics"][metric], abs_tol=1e-12),
                    "Saved fold mean does not match per-query results")
            values[metric].append(mean)
        rows.update(per_query)
    return {
        "protocol": PROTOCOL, "run_id": manifest["run_id"],
        "complete": len(ids) == len(expected) and len(rows) == manifest["query_count"],
        "completed_folds": len(ids), "query_count": len(rows),
        "uncertainty": "Sample SD across outer folds (ddof=1), not seed SD or a confidence interval",
        "summary": {"cross_encoder": {
            m: {"fold_mean": statistics.mean(v),
                "fold_std": statistics.stdev(v) if len(v) > 1 else None,
                "pooled_query_mean": statistics.mean(r[m] for r in rows.values())}
            for m, v in values.items() if v}},
        "out_of_fold_per_query_metrics": {"cross_encoder": rows}, "folds": results,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--fold_manifest", type=Path, required=True)
    parser.add_argument("--reference_summary", type=Path, required=True)
    parser.add_argument("--model_name", required=True, help="Local initial encoder directory")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--text_mode", choices=("legacy_fields", "raw_text"), default="legacy_fields")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_chars_per_case", type=int, default=1200)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--primary_metric", choices=("ndcg@10",), default="ndcg@10")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--run_folds", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse completed folds/training; refuses partial training")
    parser.add_argument("--dry_run", action="store_true",
                        help="Verify and materialize all fold data without loading torch or models")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.data_dir = args.data_dir.resolve()
    groups, original, sources = cv.load_inputs(args.data_dir)
    output, manifest = prepare_run(args, groups, sources)
    for fold in manifest["folds"]:
        materialize_fold(output, manifest, fold, groups, original, args.data_dir / "cases.jsonl")
        print(f"Fold {fold['fold_index']}: " + ", ".join(
            f"{role}={len(fold['roles'][role])}" for role in cv.ROLES)
            + "; reference data hash MATCH", flush=True)
    print(f"Queries={len(groups)}; pairs={sum(map(len, groups.values()))}; "
          f"text_mode={args.text_mode}; output={output}", flush=True)
    if args.dry_run:
        save_json(output / "preflight.json", {
            "run_id": manifest["run_id"], "data_and_roles_verified": True,
            "all_reference_split_hashes_match": True, "model_loaded": False,
            "training_started": False, "model_weights_and_gpu_verified": False,
        })
        print("Dry run complete. No model loaded or trained; GPU/model availability not checked.")
        return
    model_record = initial_model_record(args, output, manifest)
    requested = set(args.run_folds or [f["fold_index"] for f in manifest["folds"]])
    results = []
    for fold in manifest["folds"]:
        if fold["fold_index"] not in requested and not (
                output / f"fold_{fold['fold_index']}" / "result.json").exists():
            continue
        result = run_fold(args, output, manifest, fold, groups, model_record)
        results.append(result)
        save_json(output / "summary.json", aggregate_results(manifest, results))
    print(f"Finished {len(results)}/{len(manifest['folds'])} folds. Summary: {output / 'summary.json'}")


if __name__ == "__main__":
    main()
