"""Independent outer-fold LSE training with disjoint early stopping and calibration."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import importlib.util
import json
import math
import os
import random
import re
import statistics
import tempfile
from collections import Counter
from pathlib import Path

import eval_fusion as evaluation
import recalibrate_cached_fusion as calibration
from config import LSEConfig


PROTOCOL = "independent_outer_folds_v1"
ROLES = ("train", "early_stop", "calibration", "test")
SINGLES = {"bm25": "bm25", "tfidf": "tfidf", "charge_jaccard": "charge", "model": "lse"}
FUSIONS = {
    f"fusion_{lexical}_{suffix}": experts
    for lexical in ("bm25", "tfidf")
    for suffix, experts in (
        ("charge_jaccard", (lexical, "charge")),
        ("model", (lexical, "lse")),
        ("charge_jaccard_model", (lexical, "charge", "lse")),
    )
}
CODE_FILES = (
    "run_lecard_nested_cv.py", "train_lse.py", "eval_fusion.py",
    "recalibrate_cached_fusion.py", "config.py", "data.py", "lse_model.py",
    "losses.py", "schema.py", "checkpoint_init.py",
)


def object_hash(value):
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    os.replace(temporary, path)


def case_rows(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line, object_pairs_hook=calibration.unique_object)


def load_inputs(data_dir):
    data_dir = Path(data_dir).resolve()
    paths = {name: data_dir / name for name in (
        "cases.jsonl", "train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl", "split_report.json",
    )}
    sources = {name: {"path": str(path), "sha256": calibration.sha256(path)}
               for name, path in paths.items()}
    groups, original_rows = {}, {}
    for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl"):
        split = calibration.load_pairs(paths[name])
        if set(groups) & set(split):
            raise ValueError("The input pair files share query IDs")
        groups.update(split)
        for row in case_rows(paths[name]):
            original_rows.setdefault(row["case_id_a"], []).append(row)
    report = calibration.read_json(paths["split_report.json"])
    if report.get("candidate_pool", {}).get("complete") is not True:
        raise ValueError("Use the repaired full-pool prepare_lecard.py output, not capped pairs")
    counts = {qid.removeprefix("query_"): len(items) for qid, items in groups.items()}
    pool = report["candidate_pool"]
    if counts != pool["source_count_by_query"] or counts != pool["output_count_by_query"]:
        raise ValueError("Pair candidate counts differ from the preparation report")
    if any(not any(rel == 0 for _, _, rel in items) for items in groups.values()):
        raise ValueError("Each training query must have positive and negative candidates")
    required = set(groups) | {cid for items in groups.values() for cid, _, _ in items}
    seen = set()
    for row in case_rows(paths["cases.jsonl"]):
        cid = row.get("case_id")
        if not isinstance(cid, str) or not cid or cid in seen:
            raise ValueError(f"Invalid or duplicate case ID: {cid!r}")
        seen.add(cid)
        if cid in required and not str(row.get("raw_text") or "").strip():
            raise ValueError(f"Referenced case has no raw_text: {cid}")
    if required - seen:
        raise ValueError(f"Missing referenced cases: {sorted(required - seen)[:10]}")
    return groups, original_rows, sources


def make_folds(query_ids, count, seed, early_stop_count, calibration_count):
    ids = sorted(query_ids, key=evaluation.candidate_id_sort_key)
    if len(ids) != len(set(ids)) or count < 2 or count > len(ids):
        raise ValueError("Invalid query IDs or outer-fold count")
    if early_stop_count < 1 or calibration_count < 1:
        raise ValueError("Early stopping and calibration each need held-out queries")
    random.Random(seed).shuffle(ids)
    folds = []
    for index in range(count):
        test = ids[index::count]
        remaining = sorted(set(ids) - set(test), key=evaluation.candidate_id_sort_key)
        random.Random(seed + 1009 * (index + 1)).shuffle(remaining)
        if len(remaining) <= early_stop_count + calibration_count:
            raise ValueError("Not enough queries for the four disjoint roles")
        roles = {
            "early_stop": remaining[:early_stop_count],
            "calibration": remaining[early_stop_count:early_stop_count + calibration_count],
            "train": remaining[early_stop_count + calibration_count:],
            "test": test,
        }
        folds.append({"fold_index": index + 1, "roles": {
            role: sorted(roles[role], key=evaluation.candidate_id_sort_key) for role in ROLES
        }})
    validate_folds(folds, set(ids))
    return folds


def validate_folds(folds, all_ids):
    tests = []
    for fold in folds:
        sets = [set(fold["roles"][role]) for role in ROLES]
        if any(not ids for ids in sets):
            raise ValueError("Every fold role must be nonempty")
        if any(len(ids) != len(fold["roles"][role]) for role, ids in zip(ROLES, sets)):
            raise ValueError("Duplicate query within a role")
        if set.union(*sets) != all_ids or sum(map(len, sets)) != len(all_ids):
            raise ValueError("Fold roles overlap or fail to cover the query pool")
        tests.extend(fold["roles"]["test"])
    if len(tests) != len(all_ids) or set(tests) != all_ids:
        raise ValueError("Outer test folds must cover every query exactly once")


def model_config(args):
    config = LSEConfig()
    config.MODEL_NAME = args.model_name
    config.MODEL_NAME_OR_PATH = args.model_name
    config.INPUT_MODE = args.input_mode
    config.NODE_INTERACTION = args.node_interaction
    config.CASE_REPRESENTATION = args.case_representation
    config.FLAT_MAX_SEQ_LEN = args.flat_max_seq_len
    if (args.node_interaction == "none" and args.input_mode != "raw_text+charges"
            and not (args.case_representation == "flat_concat" and args.input_mode == "raw_text")):
        raise ValueError("This node-interaction ablation requires input_mode=raw_text+charges")
    if args.case_representation == "flat_concat":
        if args.node_interaction != "none" or args.input_mode not in ("raw_text", "raw_text+charges"):
            raise ValueError("flat_concat requires raw_text or raw_text+charges and node_interaction=none")
        if not config.MAX_SEQ_LEN <= args.flat_max_seq_len <= 512:
            raise ValueError("flat_max_seq_len must be between MAX_SEQ_LEN and 512")
    config.SEED = args.seed
    config.EPOCHS = args.epochs
    config.BATCH_SIZE = args.batch_size
    config.LEARNING_RATE = args.lr
    config.EARLY_STOPPING_PATIENCE = args.patience
    config.NUM_WORKERS = args.num_workers
    config.PRIMARY_METRIC = "ndcg@10"
    config.PRIMARY_METRIC_MODE = "max"
    config.NEGATIVE_SETTING = "full"
    config.TRAIN_NEGATIVE_SETTING = "full"
    config.VAL_NEGATIVE_SETTING = "full"
    config.TEST_NEGATIVE_SETTING = "full"
    config.USE_QUERY_BATCH_SAMPLER = True
    config.POS_WEIGHT = None
    return config


def config_values(config):
    result = {}
    for key in dir(config):
        if not key.isupper():
            continue
        value = getattr(config, key)
        if isinstance(value, Path):
            value = str(value)
        result[key] = value
    return result


def flat_input_policy(config):
    facts_only = config.INPUT_MODE == "raw_text"
    return {
        "source_truncation_per_node": config.MAX_SEQ_LEN,
        "maximum_flat_tokens": config.FLAT_MAX_SEQ_LEN,
        "content": (
            "Original visible fact-token prefix only; remove appended CASE charges and separate charge segments"
            if facts_only else "Original visible CASE and charge tokens; no additional fact text"
        ),
        "boundaries": ("One initial CLS and one final SEP" if facts_only
                       else "One initial CLS; retain SEP between original text segments"),
        "overflow": "Fail before training; never silently truncate",
        **({"fact_matching": "Exact token-prefix comparison with the original 128-token CASE segment",
            "exclusion_scope": "Added charge metadata only; natural legal words in raw_text are retained"}
           if facts_only else {}),
    }


def prepare_run(args, groups, sources):
    folds = make_folds(groups, args.folds, args.seed, args.early_stop_queries, args.calibration_queries)
    settings = {key: value for key, value in vars(args).items()
                if key not in ("resume", "dry_run", "run_folds", "output_dir", "data_dir")}
    root = Path(__file__).resolve().parent
    content = {
        "protocol": PROTOCOL, "sources": sources, "settings": settings,
        "model_config": config_values(model_config(args)),
        "code_sha256": {name: calibration.sha256(root / name) for name in CODE_FILES},
        "query_count": len(groups), "pair_count": sum(map(len, groups.values())),
        "folds": folds, "tie_policy": evaluation.SCORE_TIE_POLICY,
        "metric_protocol": {"map_relevance": "relevance > 0", "ndcg_gain": "2**relevance - 1"},
        "initialization": "Fresh trainable parameters in each fold; frozen pretrained text encoder",
        "node_interaction": args.node_interaction,
        "case_representation": args.case_representation,
        "flat_input_policy": flat_input_policy(model_config(args)) if args.case_representation == "flat_concat" else None,
        "ablation_scope": (
            ("Facts-only flat neural branch; unchanged lexical/explicit-charge branches and training protocol"
             if args.input_mode == "raw_text" else
             "Single frozen-encoder sequence; no separate charge nodes; same V/O, FFN, norms and prediction head")
            if args.case_representation == "flat_concat" else (
                "Disable cross-node attention only; retain V/O, FFN, norms, pooling and identical inputs"
                if args.node_interaction == "none" else "Original full node interaction"
            )
        ),
        "lexical_corpus": "Shared candidate-document pool, fitted without relevance labels or query texts",
        "lexical_tokenizer": "Chinese character unigrams and bigrams for BM25; char bigrams for TF-IDF",
        "lexical_text_mode": args.lexical_text_mode,
        "test_scope": "Provided candidate-pool ranking, not full-corpus retrieval",
    }
    manifest = {"run_id": object_hash(content), **content}
    output = Path(args.output_dir).resolve()
    path = output / "manifest.json"
    if path.exists():
        if not args.resume:
            raise ValueError("Run exists; use --resume with identical settings, or a new output_dir")
        if calibration.read_json(path) != manifest:
            raise ValueError("Resume refused: input hashes, code, settings or fold assignment changed")
    else:
        if args.resume:
            raise ValueError("Cannot resume: manifest.json is missing")
        if output.exists() and any(output.iterdir()):
            raise ValueError("Refusing to use a nonempty output directory without a matching manifest")
        save_json(path, manifest)
    return output, manifest


def needed_cases(groups, query_ids):
    return set(query_ids) | {cid for qid in query_ids for cid, _, _ in groups[qid]}


def materialize_fold(output, fold, groups, original_rows, cases_path):
    directory = output / f"fold_{fold['fold_index']}"
    if directory.exists():
        record = calibration.read_json(directory / "split_manifest.json")
        if record["fold"] != fold:
            raise ValueError("Existing fold has different query roles")
        for name, expected in record["files"].items():
            if calibration.sha256(directory / name) != expected:
                raise ValueError(f"Fold file changed: {name}")
        return directory
    stage = Path(tempfile.mkdtemp(prefix=f".fold_{fold['fold_index']}_", dir=output))
    stage.resolve().relative_to(output.resolve())
    directory.resolve().relative_to(output.resolve())
    for role in ROLES:
        with (stage / f"{role}_pairs.jsonl").open("x", encoding="utf-8") as stream:
            for qid in fold["roles"][role]:
                for row in original_rows[qid]:
                    stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    training_ids = needed_cases(groups, fold["roles"]["train"] + fold["roles"]["early_stop"])
    scoring_ids = needed_cases(groups, fold["roles"]["calibration"] + fold["roles"]["test"])
    with (stage / "training_cases.jsonl").open("x", encoding="utf-8") as train_stream, \
            (stage / "scoring_cases.jsonl").open("x", encoding="utf-8") as score_stream:
        for row in case_rows(cases_path):
            line = json.dumps(row, ensure_ascii=False) + "\n"
            if row["case_id"] in training_ids:
                train_stream.write(line)
            if row["case_id"] in scoring_ids:
                score_stream.write(line)
    record = {"fold": fold, "files": {
        path.name: calibration.sha256(path) for path in sorted(stage.glob("*.jsonl"))
    }}
    save_json(stage / "split_manifest.json", record)
    stage.rename(directory)
    return directory


def validate_scores(scores, groups, experts):
    for expert in experts:
        if expert not in scores or set(scores[expert]) != set(groups):
            raise ValueError(f"Score query coverage mismatch: {expert}")
        for qid, items in groups.items():
            values = scores[expert][qid]
            if set(values) != {cid for cid, _, _ in items}:
                raise ValueError(f"Score candidate coverage mismatch: {expert}/{qid}")
            if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
                   for v in values.values()):
                raise ValueError(f"Nonfinite or invalid score: {expert}/{qid}")


def lexical_scores(output, manifest, groups, cases_path, text_mode):
    path = output / "lexical_score_cache.json"
    if path.exists():
        cached = calibration.read_json(path)
        if cached["run_id"] != manifest["run_id"]:
            raise ValueError("Lexical cache belongs to another run")
        scores = cached["scores"]
    else:
        texts, tokens, charges = {}, {}, {}
        for case in case_rows(cases_path):
            cid = case["case_id"]
            text = case["raw_text"] if text_mode == "raw_text" else evaluation.build_case_text(case)
            texts[cid] = text
            chars = re.findall(r"[\u4e00-\u9fff]", text)
            tokens[cid] = chars + [chars[i] + chars[i + 1] for i in range(len(chars) - 1)]
            charges[cid] = evaluation.extract_charge_set(case)
        scores = {
            "bm25": evaluation.build_bm25_scores(groups, list(groups), tokens),
            "tfidf": evaluation.build_tfidf_scores(groups, list(groups), texts),
            "charge": evaluation.build_charge_scores(groups, list(groups), charges, "jaccard"),
        }
        validate_scores(scores, groups, ("bm25", "tfidf", "charge"))
        save_json(path, {"run_id": manifest["run_id"], "scores": scores})
    validate_scores(scores, groups, ("bm25", "tfidf", "charge"))
    return scores


def audit_flat_inputs(args, output, manifest, groups):
    import copy
    from transformers import AutoTokenizer
    from data import flat_concat_token_ids, safe_get_list
    path = output / "flat_input_audit.json"
    if path.exists():
        record = calibration.read_json(path)
        if record["run_id"] != manifest["run_id"]:
            raise ValueError("Flat input audit belongs to another run")
        return record
    config = model_config(args)
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    required = needed_cases(groups, list(groups))
    lengths, charges, reference_lengths = [], [], []
    missing_charges = 0
    facts_only = config.INPUT_MODE == "raw_text"
    reference_config = copy.copy(config)
    reference_config.INPUT_MODE = "raw_text+charges"
    for row in case_rows(args.data_dir / "cases.jsonl"):
        if row["case_id"] not in required:
            continue
        ids, segments = flat_concat_token_ids(row, tokenizer, config)
        lengths.append(len(ids))
        charges.append(segments - 1)
        missing_charges += not any(safe_get_list(row, "charges"))
        if facts_only:
            reference_ids, _ = flat_concat_token_ids(row, tokenizer, reference_config)
            reference_lengths.append(len(reference_ids))
    if len(lengths) != len(required):
        raise ValueError("Flat input audit case coverage mismatch")
    record = {
        "run_id": manifest["run_id"], "case_count": len(lengths),
        "tokenizer_class": type(tokenizer).__name__,
        "source_node_max_seq_len": config.MAX_SEQ_LEN,
        "flat_max_seq_len": config.FLAT_MAX_SEQ_LEN,
        "max_observed_tokens": max(lengths),
        "mean_observed_tokens": statistics.mean(lengths),
        "max_charge_segments": max(charges),
        "missing_charge_case_count": missing_charges,
        "overflow_count": 0,
        "policy": manifest["flat_input_policy"],
    }
    if facts_only:
        record.update({
            "input_mode": config.INPUT_MODE,
            "reference_input_mode": "raw_text+charges",
            "fact_prefix_checked_case_count": len(lengths),
            "additional_fact_token_count": 0,
            "reference_max_observed_tokens": max(reference_lengths),
            "removed_input_tokens_including_separators": sum(reference_lengths) - sum(lengths),
            "cases_with_removed_input_tokens": sum(
                before > after for before, after in zip(reference_lengths, lengths)),
        })
    save_json(path, record)
    print(f"Flat input audit: {len(lengths)} cases; max tokens={max(lengths)}; "
          f"budget={config.FLAT_MAX_SEQ_LEN}; no content truncated", flush=True)
    return record


def select_configuration(scores, groups, step, metric):
    """No test scores or test labels enter this function."""
    if not math.isfinite(step) or not 0 < step <= 1 or metric not in calibration.MAIN_METRICS:
        raise ValueError("Invalid calibration grid or metric")
    validate_scores(scores, groups, ("bm25", "tfidf", "charge", "lse"))
    norms = {name: evaluation.minmax_normalize_scores(values, groups) for name, values in scores.items()}
    methods = {}
    for name, expert in SINGLES.items():
        metrics, per_query = calibration.measure(scores[expert], groups)
        methods[name] = {"val_metrics": metrics, "val_per_query_metrics": per_query}
    for name, experts in FUSIONS.items():
        curve, best = [], None
        for weights in calibration.weight_grid(experts, step):
            metrics = evaluation.evaluate_score_maps(calibration.fuse(norms, groups, weights), groups, list(groups))
            entry = {"weights": weights, "val_metrics": metrics}
            curve.append(entry)
            if best is None or metrics[metric] > best["val_metrics"][metric]:
                best = entry
        methods[name] = {
            "weights": best["weights"], "val_metrics": best["val_metrics"],
            "validation_grid": curve, "score_normalization": "per-query minmax",
        }
    lexical = max(("bm25", "tfidf"), key=lambda name: methods[name]["val_metrics"][metric])
    eligible = (lexical, "charge_jaccard", "model",
                f"fusion_{lexical}_charge_jaccard", f"fusion_{lexical}_model",
                f"fusion_{lexical}_charge_jaccard_model")
    selected = max(eligible, key=lambda name: methods[name]["val_metrics"][metric])
    return {
        "metric": metric, "lexical_backbone": lexical, "selected_method": selected,
        "selection_rule": "Standalone lexical calibration first, then evidence subset/weights",
        "tie_rule": "First maximum in the recorded deterministic method and grid order",
        "uses_test_results": False, "methods": methods,
    }


def evaluate_frozen(selection, scores, groups):
    validate_scores(scores, groups, ("bm25", "tfidf", "charge", "lse"))
    norms = {name: evaluation.minmax_normalize_scores(values, groups) for name, values in scores.items()}
    results = {}
    for name, chosen in selection["methods"].items():
        values = scores[SINGLES[name]] if name in SINGLES else calibration.fuse(norms, groups, chosen["weights"])
        metrics, per_query = calibration.measure(values, groups)
        results[name] = {"test_metrics": metrics, "test_per_query_metrics": per_query}
    lexical = selection["lexical_backbone"]
    aliases = {
        "selected_lexical": lexical,
        "selected_lexical_plus_charge": f"fusion_{lexical}_charge_jaccard",
        "selected_lexical_plus_lse": f"fusion_{lexical}_model",
        "selected_lexical_three_way": f"fusion_{lexical}_charge_jaccard_model",
        "lexical_calibrated": selection["selected_method"],
    }
    for alias, source in aliases.items():
        results[alias] = {**copy.deepcopy(results[source]), "selected_method": source}
    return results


class TorchBackend:
    def __init__(self, args, directory, provenance):
        import torch
        if args.device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is unavailable")
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
        self.args, self.directory, self.provenance = args, directory, provenance
        self.config = model_config(args)
        self.config.CASES_JSONL = str(directory / "training_cases.jsonl")
        self.config.TRAIN_PAIRS = str(directory / "train_pairs.jsonl")
        self.config.VAL_PAIRS = str(directory / "early_stop_pairs.jsonl")
        self.config.TEST_PAIRS = str(directory / "test_pairs.jsonl")
        self.model = self.tokenizer = self.encoded_cases = None

    def train(self, resume):
        import torch
        import train_lse
        train_lse.set_seed(self.args.seed)
        model_dir = self.directory / "model"
        resume_path = next((model_dir / name for name in ("latest.pt", "best.pt")
                            if (model_dir / name).exists()), None)
        if resume_path is not None and not resume:
            raise ValueError("Existing model requires --resume")
        train_lse.train_and_evaluate(
            self.config, self.device, str(self.directory), "model",
            accumulation_steps=self.args.accumulation_steps,
            resume=str(resume_path) if resume_path else None,
            init_checkpoint=None, no_amp=self.args.no_amp,
            skip_test=True, run_provenance=self.provenance,
        )
        checkpoint = torch.load(model_dir / "best.pt", map_location="cpu", weights_only=False)
        if checkpoint.get("run_provenance") != self.provenance:
            raise ValueError("Best checkpoint provenance mismatch")
        if evaluation.resolve_node_interaction(checkpoint) != self.args.node_interaction:
            raise ValueError("Best checkpoint node interaction mode mismatch")
        evaluation.validate_case_layout(checkpoint, self.config)
        info = {"best_epoch": checkpoint["best_epoch"], "best_metric": checkpoint["best_metric"],
                "best_metric_value": checkpoint["best_metric_value"],
                "torch_version": str(torch.__version__), "device": self.device,
                "node_interaction": self.args.node_interaction,
                "case_representation": self.args.case_representation,
                "input_mode": self.args.input_mode,
                "flat_max_seq_len": self.args.flat_max_seq_len,
                "parameter_counts": checkpoint.get("parameter_counts")}
        del checkpoint
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return info

    def score(self, role, groups):
        import torch
        if self.model is None:
            from transformers import AutoTokenizer
            from lse_model import LSEMatchModel
            checkpoint = torch.load(self.directory / "model" / "best.pt",
                                    map_location=self.device, weights_only=False)
            if checkpoint.get("run_provenance") != self.provenance:
                raise ValueError("Scoring checkpoint provenance mismatch")
            if evaluation.resolve_node_interaction(checkpoint) != self.args.node_interaction:
                raise ValueError("Scoring checkpoint node interaction mode mismatch")
            evaluation.validate_case_layout(checkpoint, self.config)
            self.tokenizer = AutoTokenizer.from_pretrained(self.config.MODEL_NAME)
            self.model = LSEMatchModel(self.config).to(self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.model.eval()
            del checkpoint
        scores, self.encoded_cases = evaluation.score_pairs_with_model(
            str(self.directory / "scoring_cases.jsonl"), str(self.directory / f"{role}_pairs.jsonl"),
            self.tokenizer, self.model, self.config, self.device,
            self.args.batch_size, encoded_cases=self.encoded_cases,
        )
        return scores

    def close(self):
        import torch
        self.model = self.tokenizer = self.encoded_cases = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_fold(args, output, manifest, fold, groups, original_rows, lexical, backend_factory=TorchBackend):
    directory = materialize_fold(output, fold, groups, original_rows, args.data_dir / "cases.jsonl")
    provenance = {
        "protocol": PROTOCOL, "run_id": manifest["run_id"], "fold_index": fold["fold_index"],
        "split_manifest_sha256": calibration.sha256(directory / "split_manifest.json"),
        "training_seed": args.seed,
        "node_interaction": args.node_interaction,
        "case_representation": args.case_representation,
        "input_mode": args.input_mode,
    }
    best_path = directory / "model" / "best.pt"
    result_path = directory / "result.json"
    if result_path.exists():
        result = calibration.read_json(result_path)
        if result["provenance"] != provenance or result["test_query_ids"] != fold["roles"]["test"]:
            raise ValueError("Completed result belongs to another fold")
        for name, expected in result["artifact_sha256"].items():
            if calibration.sha256(directory / name) != expected:
                raise ValueError(f"Completed artifact changed: {name}")
        return result
    backend = backend_factory(args, directory, provenance)
    try:
        trained_path = directory / "training_complete.json"
        if trained_path.exists():
            trained = calibration.read_json(trained_path)
            if trained["provenance"] != provenance or trained["checkpoint_sha256"] != calibration.sha256(best_path):
                raise ValueError("Training marker/checkpoint mismatch")
        else:
            info = backend.train(args.resume)
            trained = {"provenance": provenance, "checkpoint_sha256": calibration.sha256(best_path), **info}
            save_json(trained_path, trained)
        score_identity = {"provenance": provenance, "checkpoint_sha256": trained["checkpoint_sha256"]}

        def get_scores(role):
            role_groups = {qid: groups[qid] for qid in fold["roles"][role]}
            path = directory / f"{role}_scores.json"
            if path.exists():
                record = calibration.read_json(path)
                if record["identity"] != score_identity:
                    raise ValueError("Score cache has the wrong checkpoint/fold")
                scores = record["scores"]
            else:
                scores = {name: {qid: maps[qid] for qid in role_groups} for name, maps in lexical.items()}
                scores["lse"] = backend.score(role, role_groups)
                validate_scores(scores, role_groups, ("bm25", "tfidf", "charge", "lse"))
                save_json(path, {"identity": score_identity, "scores": scores})
            validate_scores(scores, role_groups, ("bm25", "tfidf", "charge", "lse"))
            return scores, role_groups

        cal_scores, cal_groups = get_scores("calibration")
        selection_identity = {
            **score_identity,
            "calibration_scores_sha256": calibration.sha256(directory / "calibration_scores.json"),
        }
        selection_path = directory / "calibration.json"
        if selection_path.exists():
            record = calibration.read_json(selection_path)
            if record["identity"] != selection_identity:
                raise ValueError("Calibration belongs to a different checkpoint/fold")
            selection = record["selection"]
        else:
            selection = select_configuration(cal_scores, cal_groups, args.alpha_step, args.fusion_metric)
            save_json(selection_path, {"identity": selection_identity, "selection": selection})
        # Test inference and evaluation start only after the calibration choice is persisted.
        test_scores, test_groups = get_scores("test")
        result = {
            "provenance": provenance, "test_query_ids": fold["roles"]["test"],
            "training": trained, "lexical_backbone": selection["lexical_backbone"],
            "selected_method": selection["selected_method"],
            "methods": evaluate_frozen(selection, test_scores, test_groups),
            "artifact_sha256": {name: calibration.sha256(directory / name) for name in (
                "model/best.pt", "training_complete.json", "calibration.json",
                "calibration_scores.json", "test_scores.json",
            )},
        }
        save_json(result_path, result)
        return result
    finally:
        backend.close()


def aggregate_results(manifest, results):
    expected = {fold["fold_index"]: set(fold["roles"]["test"]) for fold in manifest["folds"]}
    fold_ids = [result["provenance"]["fold_index"] for result in results]
    if len(fold_ids) != len(set(fold_ids)):
        raise ValueError("Duplicate fold in out-of-fold results")
    for result in results:
        if (result["provenance"]["run_id"] != manifest["run_id"]
                or set(result["test_query_ids"]) != expected.get(result["provenance"]["fold_index"])):
            raise ValueError("Result test IDs do not match the locked fold plan")
    tests = [qid for result in results for qid in result["test_query_ids"]]
    if len(tests) != len(set(tests)):
        raise ValueError("Duplicate query in out-of-fold results")
    summary, per_query = {}, {}
    if results:
        for name in results[0]["methods"]:
            rows = {}
            for result in results:
                block = result["methods"][name]
                if set(block["test_per_query_metrics"]) != set(result["test_query_ids"]):
                    raise ValueError("Result query coverage mismatch")
                rows.update(block["test_per_query_metrics"])
            per_query[name] = rows
            summary[name] = {}
            for metric in calibration.MAIN_METRICS:
                values = [result["methods"][name]["test_metrics"][metric] for result in results]
                summary[name][metric] = {
                    "fold_mean": statistics.mean(values),
                    "fold_std": statistics.stdev(values) if len(values) > 1 else None,
                    "pooled_query_mean": statistics.mean(row[metric] for row in rows.values()),
                }
    complete = len(results) == len(manifest["folds"]) and len(tests) == manifest["query_count"]
    return {
        "protocol": PROTOCOL, "run_id": manifest["run_id"], "complete": complete,
        "node_interaction": manifest["node_interaction"],
        "case_representation": manifest["case_representation"],
        "input_mode": manifest["settings"]["input_mode"],
        "completed_folds": len(results), "query_count": len(tests),
        "uncertainty": "Sample SD across outer folds (ddof=1), not training-seed SD or a confidence interval",
        "summary": summary, "out_of_fold_per_query_metrics": per_query,
        "folds": results,
    }


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--early_stop_queries", type=int, default=10)
    parser.add_argument("--calibration_queries", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--model_name", default=LSEConfig.MODEL_NAME)
    parser.add_argument("--input_mode", choices=evaluation.VALID_INPUT_MODES, default="raw_text+charges")
    parser.add_argument("--node_interaction", choices=("full", "none"), default="full",
                        help="none removes cross-node attention but retains node-wise transforms")
    parser.add_argument("--case_representation", choices=("nodes", "flat_concat"), default="nodes")
    parser.add_argument("--flat_max_seq_len", type=int, default=256)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--alpha_step", type=float, default=0.05)
    parser.add_argument("--fusion_metric", choices=calibration.MAIN_METRICS, default="ndcg@10")
    parser.add_argument("--lexical_text_mode", choices=("legacy_fields", "raw_text"), default="legacy_fields",
                        help="legacy_fields preserves the existing text/charge/element/path/law lexical input")
    parser.add_argument("--run_folds", nargs="+", type=int, help="Optional subset of the predefined fold IDs")
    parser.add_argument("--resume", action="store_true", help="Resume this exact run, never an external checkpoint")
    parser.add_argument("--dry_run", action="store_true", help="Validate inputs and write the plan without training")
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.data_dir = args.data_dir.resolve()
    if args.epochs < 1 or args.batch_size < 2 or args.accumulation_steps < 1:
        raise ValueError("Invalid epochs, batch size or accumulation_steps")
    if args.patience < 0 or args.num_workers < 0 or not math.isfinite(args.lr) or args.lr <= 0:
        raise ValueError("Invalid patience, worker count or learning rate")
    if not math.isfinite(args.alpha_step) or not 0 < args.alpha_step <= 1:
        raise ValueError("alpha_step must be finite and in (0, 1]")
    requested = args.run_folds or list(range(1, args.folds + 1))
    if len(set(requested)) != len(requested) or any(i < 1 or i > args.folds for i in requested):
        raise ValueError("run_folds must contain distinct valid fold IDs")
    if not args.dry_run:
        missing = [name for name in ("torch", "transformers", "numpy", "sklearn")
                   if importlib.util.find_spec(name) is None]
        if missing:
            raise RuntimeError(f"Missing runtime dependencies: {', '.join(missing)}")
    groups, original_rows, sources = load_inputs(args.data_dir)
    output, manifest = prepare_run(args, groups, sources)
    print(f"Protocol: {PROTOCOL}; queries={len(groups)}; pairs={sum(map(len, groups.values()))}", flush=True)
    for fold in manifest["folds"]:
        print(f"Fold {fold['fold_index']}: " + ", ".join(
            f"{role}={len(fold['roles'][role])}" for role in ROLES), flush=True)
    print(f"Lexical text: {args.lexical_text_mode}; outputs: {output}", flush=True)
    print(f"Node interaction: {args.node_interaction}", flush=True)
    print(f"Case representation: {args.case_representation}", flush=True)
    if args.dry_run:
        print("Dry run complete. No model loaded, trained or evaluated.", flush=True)
        return
    if args.case_representation == "flat_concat":
        audit_flat_inputs(args, output, manifest, groups)
    lexical = lexical_scores(output, manifest, groups, args.data_dir / "cases.jsonl", args.lexical_text_mode)
    results = []
    for fold in manifest["folds"]:
        if fold["fold_index"] not in requested and not (output / f"fold_{fold['fold_index']}" / "result.json").exists():
            continue
        print(f"\n=== Outer fold {fold['fold_index']} ===", flush=True)
        result = run_fold(args, output, manifest, fold, groups, original_rows, lexical)
        results.append(result)
        save_json(output / "summary.json", aggregate_results(manifest, results))
    print(f"Finished {len(results)}/{args.folds} folds. Summary: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
