"""Fresh LeCaRDv2 LSE training with separate early-stop and fusion-calibration queries."""

from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
import random
import sys

import run_lecard_nested_cv as cv


evaluation, calibration = cv.evaluation, cv.calibration
ROOT = Path(__file__).resolve().parent
PROTOCOL = "lecardv2_fixed_split_disjoint_validation_v1"
SPLIT_COUNTS = {"train": 576, "val": 64, "test": 160}
ROLES = ("train", "early_stop", "calibration", "test")
SOURCE_NAMES = ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl", "score_cache")
CODE_FILES = ("run_lecardv2_disjoint_validation.py", *cv.CODE_FILES)
SINGLES, FUSIONS = calibration.SINGLES, calibration.FUSIONS


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_pairs(data_dir, score_cache):
    paths = {name: Path(data_dir) / name for name in SOURCE_NAMES if name != "score_cache"}
    paths["score_cache"] = Path(score_cache)
    hashes = {name: calibration.sha256(path) for name, path in paths.items()}
    groups = {split: calibration.load_pairs(paths[f"{split}_pairs.jsonl"]) for split in SPLIT_COUNTS}
    require({s: len(g) for s, g in groups.items()} == SPLIT_COUNTS, "Original split counts differ")
    require(sum(map(len, groups.values())) == len(set.union(*(set(g) for g in groups.values()))),
            "Original train/validation/test query IDs overlap")
    cache = calibration.read_json(paths["score_cache"])
    for split, subset in groups.items():
        # Historical LSE scores are deliberately not inspected or passed to the new model.
        cv.validate_scores(cache["splits"][split], subset, ("bm25", "charge"))
    return groups, cache, paths, hashes


def make_reference(data_dir, score_cache):
    groups, _, _, hashes = source_pairs(data_dir, score_cache)
    validation_ids = sorted(groups["val"], key=evaluation.candidate_id_sort_key)
    random.Random(42).shuffle(validation_ids)
    roles = {
        "train": sorted(groups["train"], key=evaluation.candidate_id_sort_key),
        "early_stop": sorted(validation_ids[:32], key=evaluation.candidate_id_sort_key),
        "calibration": sorted(validation_ids[32:], key=evaluation.candidate_id_sort_key),
        "test": sorted(groups["test"], key=evaluation.candidate_id_sort_key),
    }
    content = {
        "protocol": PROTOCOL, "split_seed": 42, "source_sha256": hashes,
        "original_split_counts": SPLIT_COUNTS,
        "original_pair_counts": {s: sum(map(len, g.values())) for s, g in groups.items()},
        "fold": {"fold_index": 1, "roles": roles},
        "purpose": "Validation-role separation only; original train/test queries unchanged",
        "lexical_policy": "Fixed audited BM25 and Charge scores; no historical LSE scores",
    }
    return {"reference_id": cv.object_hash(content), **content}


def validate_reference(reference, groups, hashes):
    require(reference["reference_id"] == cv.object_hash(
        {k: v for k, v in reference.items() if k != "reference_id"}), "Reference plan content changed")
    require(reference["protocol"] == PROTOCOL and reference["split_seed"] == 42
            and reference["source_sha256"] == hashes, "Audited source hashes or protocol differ")
    roles = reference["fold"]["roles"]
    require(reference["fold"]["fold_index"] == 1 and set(roles) == set(ROLES),
            "Invalid fixed role plan")
    require({r: len(q) for r, q in roles.items()} == {
        "train": 576, "early_stop": 32, "calibration": 32, "test": 160},
        "Expected train=576, early_stop=32, calibration=32, test=160")
    sets = [set(roles[r]) for r in ROLES]
    require(sum(map(len, sets)) == sum(map(len, roles.values()))
            == len(set.union(*sets)) == 800, "Duplicate or overlapping query roles")
    require(set(roles["train"]) == set(groups["train"])
            and set(roles["test"]) == set(groups["test"])
            and set(roles["early_stop"]) | set(roles["calibration"]) == set(groups["val"]),
            "Original train/test split changed")
    ids = sorted(groups["val"], key=evaluation.candidate_id_sort_key)
    random.Random(42).shuffle(ids)
    require(roles["early_stop"] == sorted(ids[:32], key=evaluation.candidate_id_sort_key)
            and roles["calibration"] == sorted(ids[32:], key=evaluation.candidate_id_sort_key),
            "Early-stop/calibration assignment differs from the fixed seeded plan")
    require(reference["original_split_counts"] == SPLIT_COUNTS
            and reference["original_pair_counts"] == {
                s: sum(map(len, g.values())) for s, g in groups.items()}, "Pair counts changed")


def model_config(args):
    config = cv.model_config(args)
    config.LAMBDA_RANKING, config.LAMBDA_MATCH, config.LAMBDA_CASE_CL = 1.0, 0.1, 0.1
    config.LAMBDA_ELEMENT_CL = config.LAMBDA_PATH_CL = 0.0
    config.USE_POS_WEIGHT = False
    config.POS_WEIGHT_MODE = "none"
    config.POS_WEIGHT = 1.0
    return config


def model_source(path):
    directory = Path(path).resolve()
    require(directory.is_dir(), f"Local pretrained encoder directory missing: {directory}")
    require((directory / "config.json").is_file(), "Pretrained encoder config.json missing")
    weights = sorted(set(directory.glob("*.safetensors")) | set(directory.glob("pytorch_model*.bin")))
    require(weights, "Pretrained encoder weights missing")
    tokenizers = [directory / name for name in (
        "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json")
        if (directory / name).is_file()]
    require(any(p.name in ("vocab.txt", "tokenizer.json") for p in tokenizers),
            "Pretrained encoder tokenizer/vocabulary missing")
    files = [directory / "config.json", *tokenizers, *weights,
             *sorted(directory.glob("*index.json"))]
    return {"directory": str(directory), "files": {
        p.name: calibration.sha256(p) for p in files}}


def load_inputs(args):
    groups, cache, paths, hashes = source_pairs(args.data_dir, args.score_cache)
    reference = calibration.read_json(args.reference_split)
    validate_reference(reference, groups, hashes)
    all_groups = {q: items for split in SPLIT_COUNTS for q, items in groups[split].items()}
    original_rows = {}
    for name in ("train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl"):
        for row in cv.case_rows(paths[name]):
            original_rows.setdefault(row["case_id_a"], []).append(row)
    require(all(any(label == 0 for _, label, _ in items) for items in all_groups.values()),
            "Every training/query pool must contain a negative candidate")
    cases_path = args.data_dir / "cases.jsonl"
    required_ids = cv.needed_cases(all_groups, list(all_groups))
    seen = set()
    for row in cv.case_rows(cases_path):
        cid = row.get("case_id")
        require(isinstance(cid, str) and cid and cid not in seen, "Invalid or duplicate case ID")
        seen.add(cid)
        if cid in required_ids:
            require(isinstance(row.get("raw_text"), str) and row["raw_text"].strip(),
                    f"Referenced case has no raw_text: {cid}")
    require(required_ids <= seen, "Referenced cases missing from cases.jsonl")
    paths.update({"cases.jsonl": cases_path, "reference_split": args.reference_split})
    hashes.update({name: calibration.sha256(paths[name]) for name in ("cases.jsonl", "reference_split")})
    pretrained = model_source(args.model_name)
    sources = {name: {"path": str(path.resolve()), "sha256": hashes[name]} for name, path in paths.items()}
    return all_groups, original_rows, cache, reference, sources, pretrained


def prepare_run(args, groups, reference, sources, pretrained):
    settings = {key: value for key, value in vars(args).items() if key not in (
        "output_dir", "resume", "dry_run", "data_dir", "score_cache", "reference_split")}
    content = {
        "protocol": PROTOCOL, "reference_id": reference["reference_id"],
        "sources": sources, "settings": settings, "pretrained_encoder": pretrained,
        "model_config": cv.config_values(model_config(args)),
        "code_sha256": {name: calibration.sha256(ROOT / name) for name in CODE_FILES},
        "fold": reference["fold"], "query_count": len(groups),
        "pair_count": sum(map(len, groups.values())),
        "role_query_counts": {r: len(q) for r, q in reference["fold"]["roles"].items()},
        "initialization": "Fresh task parameters; frozen local pretrained encoder; no task checkpoint",
        "validation_roles": "32 early-stop queries only for epoch/threshold selection; "
                            "32 other queries only for fusion calibration",
        "selection_policy": "BM25 backbone fixed. Original three fusion families calibrated "
                            "on the 0.05 NDCG@10 grid; all families reported, no test-based choice.",
        "lexical_policy": "Reuse byte-audited BM25 and Charge scores. Discard historical LSE scores.",
        "test_barrier": "Persist checkpoint-bound calibration choices before test model scoring",
        "tie_policy": evaluation.SCORE_TIE_POLICY,
        "scope": "One fixed query split and training seed; provided candidate-pool ranking",
        "limitations": [
            "This changes validation role assignment, not the task or evidence architecture.",
            "The historical early-stop policy and this run use different query counts. "
            "A performance difference alone does not isolate a causal effect of validation reuse.",
            "No new independent test dataset or multiple training-seed estimate.",
            "Query-role separation does not require disjoint candidate-document IDs.",
            "Historical training-time case-file fingerprints were unavailable; this run "
            "records current case/model/code fingerprints prospectively.",
        ],
    }
    manifest = {"run_id": cv.object_hash(content), **content}
    output = args.output_dir.resolve()
    if (output / "manifest.json").exists():
        require(args.resume, "Run exists; use --resume with identical settings")
        require(calibration.read_json(output / "manifest.json") == manifest,
                "Resume refused: sources, settings, pretrained weights or code changed")
    else:
        require(not args.resume, "Cannot resume without manifest.json")
        require(not output.exists() or not any(output.iterdir()), "Refusing a nonempty output directory")
        cv.save_json(output / "manifest.json", manifest)
    return output, manifest


class TorchBackend(cv.TorchBackend):
    def __init__(self, args, directory, provenance):
        super().__init__(args, directory, provenance)
        config = model_config(args)
        for key in ("LAMBDA_RANKING", "LAMBDA_MATCH", "LAMBDA_CASE_CL", "LAMBDA_ELEMENT_CL",
                    "LAMBDA_PATH_CL", "USE_POS_WEIGHT", "POS_WEIGHT_MODE", "POS_WEIGHT"):
            setattr(self.config, key, getattr(config, key))


def evaluate_methods(methods, scores, groups):
    evaluated = copy.deepcopy(methods)
    calibration.evaluate_frozen_choices(evaluated, scores, groups)
    norms = calibration.normalized_scores(scores, groups)
    equal = {}
    for name, experts in FUSIONS.items():
        values = {q: {cid: math.fsum(norms[e][q][cid] for e in experts) / len(experts)
                      for cid, _, _ in items} for q, items in groups.items()}
        metrics, per_query = calibration.measure(values, groups)
        equal[name] = {"weights": {e: 1 / len(experts) for e in experts},
                       "test_metrics": metrics, "test_per_query_metrics": per_query}
    return evaluated, equal


def run_experiment(args, output, manifest, groups, original_rows, cache, backend_factory=TorchBackend):
    fold = manifest["fold"]
    directory = cv.materialize_fold(output, fold, groups, original_rows, args.data_dir / "cases.jsonl")
    provenance = {
        "protocol": PROTOCOL, "run_id": manifest["run_id"], "fold_index": 1,
        "split_manifest_sha256": calibration.sha256(directory / "split_manifest.json"),
        "model_config_sha256": cv.object_hash(manifest["model_config"]),
        "training_seed": args.seed, "node_interaction": "full",
        "case_representation": "nodes", "input_mode": "raw_text+charges",
    }
    result_path, best_path = output / "result.json", directory / "model/best.pt"
    if result_path.exists():
        result = calibration.read_json(result_path)
        require(result["provenance"] == provenance, "Completed run provenance changed")
        for name, expected in result["artifact_sha256"].items():
            require(calibration.sha256(directory / name) == expected, "Completed artifact changed")
        return result
    backend = backend_factory(args, directory, provenance)
    try:
        trained_path = directory / "training_complete.json"
        if trained_path.exists():
            trained = calibration.read_json(trained_path)
            require(trained["provenance"] == provenance
                    and trained["checkpoint_sha256"] == calibration.sha256(best_path),
                    "Training marker or checkpoint changed")
        else:
            info = backend.train(args.resume)
            trained = {"provenance": provenance, "checkpoint_sha256": calibration.sha256(best_path), **info}
            cv.save_json(trained_path, trained)
        score_identity = {"provenance": provenance, "checkpoint_sha256": trained["checkpoint_sha256"]}

        def get_scores(role):
            subset = {q: groups[q] for q in fold["roles"][role]}
            path = directory / f"{role}_scores.json"
            source_split = "val" if role == "calibration" else "test"
            if path.exists():
                record = calibration.read_json(path)
                require(record["identity"] == score_identity, "Score cache checkpoint identity changed")
                values = record["scores"]
            else:
                values = {e: {q: cache["splits"][source_split][e][q] for q in subset}
                          for e in ("bm25", "charge")}
                values["lse"] = backend.score(role, subset)
                calibration.validate_scores(values, subset)
                cv.save_json(path, {"identity": score_identity, "scores": values})
            calibration.validate_scores(values, subset)
            for expert in ("bm25", "charge"):
                require(values[expert] == {q: cache["splits"][source_split][expert][q] for q in subset},
                        "Cached lexical/explicit scores differ from the audited source")
            return values, subset

        cal_scores, cal_groups = get_scores("calibration")
        identity = {**score_identity,
                    "calibration_scores_sha256": calibration.sha256(directory / "calibration_scores.json")}
        selection_path = directory / "calibration.json"
        if selection_path.exists():
            selection = calibration.read_json(selection_path)
            require(selection["identity"] == identity, "Frozen calibration identity changed")
        else:
            methods, selected = calibration.calibrate(cal_scores, cal_groups, 0.05, "ndcg@10")
            selection = {"identity": identity, "methods": methods, "selection": selected}
            cv.save_json(selection_path, selection)
        frozen_hash = calibration.sha256(selection_path)
        marker_path = directory / "selection_complete.json"
        expected_marker = {"identity": identity, "calibration_sha256": frozen_hash,
                           "weights_frozen_before_test_scoring": True}
        if marker_path.exists():
            require(calibration.read_json(marker_path) == expected_marker,
                    "Frozen calibration file or selection marker changed")
        else:
            methods, selected = calibration.calibrate(cal_scores, cal_groups, 0.05, "ndcg@10")
            require(selection == {"identity": identity, "methods": methods, "selection": selected},
                    "Calibration choice does not reproduce from calibration-only scores")
            cv.save_json(marker_path, expected_marker)
        print("Fusion weights frozen on 32 calibration queries; beginning test scoring.", flush=True)
        test_scores, test_groups = get_scores("test")
        methods, equal = evaluate_methods(selection["methods"], test_scores, test_groups)
        require(calibration.sha256(selection_path) == frozen_hash, "Calibration changed during test evaluation")
        result = {
            "complete": True, "protocol": PROTOCOL, "provenance": provenance,
            "role_query_counts": manifest["role_query_counts"],
            "test_query_ids": fold["roles"]["test"], "training": trained,
            "selection": selection["selection"], "methods": methods, "equal_weight_families": equal,
            "historical_lse_scores_used": False, "test_used_for_selection": False,
            "early_stop_and_calibration_query_ids_disjoint": True,
            "uncertainty": "One split/seed; no invented fold or seed standard deviations",
            "artifact_sha256": {name: calibration.sha256(directory / name) for name in (
                "model/best.pt", "training_complete.json", "split_manifest.json",
                "calibration_scores.json", "calibration.json", "selection_complete.json", "test_scores.json")},
        }
        cv.save_json(result_path, result)
        return result
    finally:
        backend.close()


def verify_inputs(manifest):
    for source in manifest["sources"].values():
        require(calibration.sha256(source["path"]) == source["sha256"], "Source file changed during run")
    require(model_source(manifest["settings"]["model_name"]) == manifest["pretrained_encoder"],
            "Pretrained model changed during run")
    require(manifest["code_sha256"] == {
        name: calibration.sha256(ROOT / name) for name in CODE_FILES}, "Runtime code changed during run")


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--score_cache", type=Path, required=True)
    parser.add_argument("--reference_split", type=Path, default=ROOT / "reference_split.json")
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--model_name", required=True, help="Existing local pretrained encoder directory")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Only this exact run; no external checkpoint")
    parser.set_defaults(input_mode="raw_text+charges", node_interaction="full",
                        case_representation="nodes", flat_max_seq_len=256)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    args.data_dir, args.score_cache = args.data_dir.resolve(), args.score_cache.resolve()
    args.reference_split = args.reference_split.resolve()
    args.model_name = str(Path(args.model_name).resolve())
    require(args.epochs >= 1 and args.patience >= 0 and args.batch_size >= 2
            and args.num_workers >= 0 and args.accumulation_steps >= 1
            and math.isfinite(args.lr) and args.lr > 0, "Invalid training configuration")
    groups, original_rows, cache, reference, sources, pretrained = load_inputs(args)
    output, manifest = prepare_run(args, groups, reference, sources, pretrained)
    print("LeCaRDv2 fixed-split validation-role separation", flush=True)
    print("; ".join(f"{role}={count}" for role, count in manifest["role_query_counts"].items()), flush=True)
    print(f"Queries={len(groups)}; pairs={manifest['pair_count']}; original input hashes MATCH", flush=True)
    print("Fresh task parameters; frozen pretrained encoder; loss weights=1/0.1/0.1/0/0", flush=True)
    print("Original BM25/Charge scores fixed; historical LSE scores ignored", flush=True)
    print(f"Pretrained model files fingerprinted: {args.model_name}", flush=True)
    print(f"Output: {output}", flush=True)
    if args.dry_run:
        cv.materialize_fold(output, manifest["fold"], groups, original_rows, args.data_dir / "cases.jsonl")
        verify_inputs(manifest)
        print("Dry run passed. No model loaded/trained; CUDA and model execution not checked.", flush=True)
        return
    result = run_experiment(args, output, manifest, groups, original_rows, cache)
    verify_inputs(manifest)
    cv.save_json(output / "complete.json", {
        "run_id": manifest["run_id"], "sources_unchanged": True,
        "manifest_sha256": calibration.sha256(output / "manifest.json"),
        "result_sha256": calibration.sha256(output / "result.json")})
    for name, record in result["methods"].items():
        print(name + ": " + "; ".join(f"{m}={record['test_metrics'][m]:.6f}"
                                      for m in calibration.MAIN_METRICS), flush=True)
    print(f"Saved: {output / 'result.json'}", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
