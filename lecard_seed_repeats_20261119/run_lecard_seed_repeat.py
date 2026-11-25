"""Repeat LSE training seeds while preserving the audited LeCaRD outer folds."""

from __future__ import annotations

import argparse
import gc
import importlib.util
from pathlib import Path
import time

import run_lecard_nested_cv as cv


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "lecard_fixed_split_training_seed_repeats_v1"
NEW_SEEDS = (43, 44)
CODE_FILES = ("run_lecard_seed_repeat.py", *cv.CODE_FILES)
PATH_CONFIG_KEYS = {
    "CASES_JSONL", "CHECKPOINT_DIR", "CHECKPOINT_ROOT", "DATA_ROOT", "PAIRS_DIR",
    "TEST_PAIRS", "TRAIN_PAIRS", "VAL_PAIRS", "MODEL_NAME", "MODEL_NAME_OR_PATH",
    "PROJECT_ROOT", "SPLIT_DIR",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def core_config(config):
    return {key: value for key, value in config.items()
            if key not in PATH_CONFIG_KEYS | {"SEED"}}


def validate_reference(reference):
    content = {key: value for key, value in reference.items() if key != "reference_id"}
    require(reference["reference_id"] == cv.object_hash(content), "Reference content changed")
    require(reference["experiment"] == EXPERIMENT
            and reference["reference_training_seed"] == reference["split_seed"] == 42
            and reference["new_training_seeds"] == list(NEW_SEEDS),
            "Unexpected seed-repeat reference")
    require(reference["query_count"] == 107 and reference["pair_count"] == 10718
            and len(reference["folds"]) == 5, "Expected the full 107-query LeCaRD protocol")
    require([fold["fold_index"] for fold in reference["folds"]] == list(range(1, 6)),
            "Invalid fold IDs")
    ids = set.union(*(set(fold["roles"]["test"]) for fold in reference["folds"]))
    cv.validate_folds(reference["folds"], ids)
    require(len(ids) == 107, "Reference does not cover all 107 queries")
    for fold in reference["folds"]:
        index = fold["fold_index"]
        require({role: len(q) for role, q in fold["roles"].items()} == {
            "train": 65 if index <= 2 else 66, "early_stop": 10,
            "calibration": 10, "test": 22 if index <= 2 else 21,
        }, f"Reference role counts changed: fold {index}")
    require(set(reference["original_code_sha256"]) == set(cv.CODE_FILES),
            "Incomplete original-code reference")
    for name, digest in reference["original_code_sha256"].items():
        require(cv.calibration.sha256(ROOT / name) == digest,
                f"Original runtime changed: {name}; do not replace release files")


def validate_settings(args, reference):
    require(args.training_seed in NEW_SEEDS and args.seed == args.training_seed
            and args.split_seed == 42, "Only training seeds 43/44 and split seed 42 are allowed")
    for key, expected in reference["settings"].items():
        if key not in ("seed", "model_name"):
            require(getattr(args, key) == expected, f"Fixed setting changed: {key}")
    require(Path(args.model_name).name == Path(reference["settings"]["model_name"]).name,
            "Expected the original chinese-roberta-wwm-ext model directory, not another encoder")
    require(core_config(cv.config_values(cv.model_config(args))) == reference["core_model_config"],
            "Training/model recipe differs from the original full LSE")


def model_source(path):
    directory = Path(path).resolve()
    require(directory.is_dir(), f"Local pretrained encoder missing: {directory}")
    require((directory / "config.json").is_file(), "Encoder config.json missing")
    weights = sorted(set(directory.glob("*.safetensors")) | set(directory.glob("pytorch_model*.bin")))
    require(weights, "Encoder weights missing")
    tokenizers = [directory / name for name in (
        "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
        "added_tokens.json", "merges.txt",
    ) if (directory / name).is_file()]
    require(any(path.name in ("vocab.txt", "tokenizer.json") for path in tokenizers),
            "Encoder tokenizer/vocabulary missing")
    files = [directory / "config.json", *tokenizers, *weights,
             *sorted(directory.glob("*index.json"))]
    return {"directory": str(directory), "files": {
        path.name: cv.calibration.sha256(path) for path in files}}


def load_locked_inputs(args):
    reference_path = ROOT / "reference_split.json"
    reference = cv.calibration.read_json(reference_path)
    validate_reference(reference)
    validate_settings(args, reference)
    groups, rows, sources = cv.load_inputs(args.data_dir)
    require({name: source["sha256"] for name, source in sources.items()}
            == reference["source_sha256"],
            "Original server input hashes differ. Do not rebuild/replace data or edit the reference; "
            "return this log and the original seed-42 manifest for inspection.")
    require(len(groups) == reference["query_count"]
            and sum(map(len, groups.values())) == reference["pair_count"], "Query/pair counts changed")
    require(cv.make_folds(groups, 5, 42, 10, 10) == reference["folds"],
            "Fixed four-role fold plan changed")
    lexical_path = ROOT / "reference_lexical_scores.json"
    require(cv.calibration.sha256(lexical_path) == reference["lexical_scores_sha256"],
            "Frozen original lexical scores changed")
    lexical = cv.calibration.read_json(lexical_path)
    require(lexical["reference_run_id"] == reference["reference_run_id"]
            and set(lexical["scores"]) == {"bm25", "tfidf", "charge"},
            "Unexpected lexical cache; historical LSE must not be reused")
    cv.validate_scores(lexical["scores"], groups, ("bm25", "tfidf", "charge"))
    sources.update({
        "reference_split": {"path": str(reference_path),
                            "sha256": cv.calibration.sha256(reference_path)},
        "reference_lexical_scores": {"path": str(lexical_path),
                                    "sha256": cv.calibration.sha256(lexical_path)},
    })
    return groups, rows, sources, reference, lexical["scores"]


def prepare_run(args, groups, sources, reference, pretrained):
    content = {
        "protocol": cv.PROTOCOL, "experiment": EXPERIMENT,
        "reference_id": reference["reference_id"],
        "reference_run_id": reference["reference_run_id"],
        "sources": sources, "pretrained_encoder": pretrained,
        "settings": {key: value for key, value in vars(args).items() if key not in (
            "resume", "dry_run", "check_model", "run_folds", "output_dir", "data_dir")},
        "model_config": cv.config_values(cv.model_config(args)),
        "code_sha256": {name: cv.calibration.sha256(ROOT / name) for name in CODE_FILES},
        "folds": reference["folds"], "query_count": len(groups),
        "pair_count": sum(map(len, groups.values())),
        "initialization": "Fresh task parameters per fold; frozen original-family pretrained encoder",
        "lexical_policy": "Reuse original raw BM25/TF-IDF/Charge scores; never historical LSE scores",
        "selection_policy": "Original standalone-lexical then evidence/weight selection; "
                            "independent per-fold calibration for each training seed",
        "test_barrier": "Persist checkpoint-bound calibration before test scoring",
        "limitations": [
            "Same 107 outer-test queries across seeds, not 321 independent queries.",
            "Original seed-42 encoder-file hashes were not archived. Current encoder hashes "
            "are recorded prospectively; the original model directory must be reused.",
            "New entry and provenance records differ, while the original ten runtime files "
            "and materialized training/scoring inputs must match the pinned reference.",
            "Historical results were already inspected; seeds 43/44 are fixed before their results.",
            "The inherited checkpoint resume implementation does not promise bitwise replay "
            "of multi-worker data loading after an interruption.",
        ],
    }
    manifest = {"run_id": cv.object_hash(content), **content}
    output = args.output_dir.resolve()
    path = output / "manifest.json"
    if path.exists():
        require(args.resume, "Run exists; use --resume with identical settings")
        require(cv.calibration.read_json(path) == manifest,
                "Resume refused: seed, inputs, model files, code or settings changed")
    else:
        require(not args.resume, "Cannot resume without manifest.json")
        require(not output.exists() or not any(output.iterdir()),
                "Refusing a nonempty output directory without a matching manifest")
        cv.save_json(path, manifest)
    return output, manifest


def verify_materialized_folds(args, output, reference, groups, rows):
    for fold in reference["folds"]:
        directory = cv.materialize_fold(output, fold, groups, rows, args.data_dir / "cases.jsonl")
        expected = reference["split_manifest_sha256"][str(fold["fold_index"])]
        require(cv.calibration.sha256(directory / "split_manifest.json") == expected,
                f"Effective training/scoring inputs differ from seed 42: fold {fold['fold_index']}")
    cv.save_json(output / "data_preflight.json", {
        "reference_id": reference["reference_id"], "split_seed": 42,
        "training_seed": args.training_seed, "query_count": len(groups),
        "pair_count": sum(map(len, groups.values())),
        "original_input_bytes_verified": True, "all_five_effective_folds_verified": True,
        "historical_lse_scores_used": False, "model_loaded": False,
        "gpu_checked": False, "training_performed": False,
    })


def check_model(args, output):
    import torch
    from transformers import AutoTokenizer
    from data import encode_case
    from lse_model import LSEMatchModel
    import train_lse

    require(args.device != "cuda" or torch.cuda.is_available(), "CUDA requested but unavailable")
    device = ("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device
    train_lse.set_seed(args.training_seed)
    config = cv.model_config(args)
    pair = next(cv.case_rows(output / "fold_1" / "train_pairs.jsonl"))
    required = {pair["case_id_a"], pair["case_id_b"]}
    cases = {row["case_id"]: row for row in cv.case_rows(output / "fold_1" / "training_cases.jsonl")
             if row["case_id"] in required}
    tokenizer = AutoTokenizer.from_pretrained(args.model_name, local_files_only=True)
    started = time.perf_counter()
    model = LSEMatchModel(config).to(device)
    model.eval()
    encoded = {cid: {key: value.unsqueeze(0).to(device)
                     for key, value in encode_case(case, tokenizer, config).items()}
               for cid, case in cases.items()}
    with torch.no_grad():
        result = model(encoded[pair["case_id_a"]], encoded[pair["case_id_b"]])
    require(result["match_logit"].numel() == 1
            and bool(torch.isfinite(result["match_logit"]).all()), "Nonfinite model smoke output")
    require(all(not parameter.requires_grad for parameter in model.text_encoder.parameters()),
            "Pretrained text encoder is not frozen")
    cv.save_json(output / "model_preflight.json", {
        "run_id": cv.calibration.read_json(output / "manifest.json")["run_id"],
        "training_seed": args.training_seed, "device": device,
        "torch_version": str(torch.__version__), "elapsed_seconds": time.perf_counter() - started,
        "model_loaded": True, "model_forward_passed": True,
        "frozen_encoder_verified": True, "gpu_checked": device == "cuda",
        "ranking_evaluation_performed": False, "training_performed": False,
    })
    del model, encoded, result
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print("Model smoke test passed. No training or ranking evaluation performed.", flush=True)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    parser.add_argument("--training_seed", type=int, choices=NEW_SEEDS, required=True)
    parser.add_argument("--split_seed", type=int, choices=(42,), default=42)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--patience", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=96)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--device", choices=("cuda", "cpu", "auto"), default="cuda")
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--run_folds", nargs="+", type=int)
    parser.add_argument("--resume", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--dry_run", action="store_true")
    modes.add_argument("--check_model", action="store_true")
    parser.set_defaults(folds=5, early_stop_queries=10, calibration_queries=10,
                        input_mode="raw_text+charges", alpha_step=0.05,
                        fusion_metric="ndcg@10", lexical_text_mode="legacy_fields")
    return parser


def main(argv=None, backend_factory=cv.TorchBackend):
    args = build_parser().parse_args(argv)
    args.seed = args.training_seed
    args.data_dir = args.data_dir.resolve()
    args.model_name = str(Path(args.model_name).resolve())
    requested = args.run_folds or list(range(1, 6))
    require(len(set(requested)) == len(requested) and all(index in range(1, 6) for index in requested),
            "run_folds must contain distinct fold IDs from 1 to 5")
    groups, rows, sources, reference, lexical = load_locked_inputs(args)
    pretrained = model_source(args.model_name)
    output, manifest = prepare_run(args, groups, sources, reference, pretrained)
    verify_materialized_folds(args, output, reference, groups, rows)
    print(f"Fixed split_seed=42; training_seed={args.training_seed}; "
          f"queries={len(groups)}; pairs={sum(map(len, groups.values()))}", flush=True)
    for fold in reference["folds"]:
        print(f"Fold {fold['fold_index']}: " + "; ".join(
            f"{role}={len(fold['roles'][role])}" for role in cv.ROLES), flush=True)
    print("Original ten runtime files, input bytes, lexical scores and all five folds MATCH.", flush=True)
    if args.dry_run:
        print("Dry run passed. No model loaded, GPU checked, trained or evaluated.", flush=True)
        return
    if backend_factory is cv.TorchBackend:
        missing = [name for name in ("torch", "transformers", "numpy", "sklearn")
                   if importlib.util.find_spec(name) is None]
        require(not missing, f"Missing runtime dependencies: {missing}")
    if args.check_model:
        check_model(args, output)
        return
    results = []
    for fold in reference["folds"]:
        if (fold["fold_index"] not in requested
                and not (output / f"fold_{fold['fold_index']}" / "result.json").exists()):
            continue
        print(f"\n=== Training seed {args.training_seed}; outer fold {fold['fold_index']} ===", flush=True)
        result = cv.run_fold(args, output, manifest, fold, groups, rows, lexical, backend_factory)
        results.append(result)
        summary = cv.aggregate_results(manifest, results)
        summary.update({"experiment": EXPERIMENT, "training_seed": args.training_seed,
                        "split_seed": 42, "reference_id": reference["reference_id"]})
        cv.save_json(output / "summary.json", summary)
    print(f"Finished {len(results)}/5 folds. Summary: {output / 'summary.json'}", flush=True)


if __name__ == "__main__":
    main()
