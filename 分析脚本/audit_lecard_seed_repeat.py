"""Reproduce a fixed-split LeCaRD repeat from copied artifacts, without training."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "lecard_seed_repeats_20261119"
RELEASE_RECORD = ROOT / "待核查结果" / "lecard_seed_repeat_release_20261119"
RESULTS = ROOT / "待核查结果"
sys.path.insert(0, str(RELEASE))
import run_lecard_seed_repeat as runner

import audit_node_interaction_summary as arithmetic


cv = runner.cv
read = cv.calibration.read_json
sha256 = cv.calibration.sha256
require = runner.require
METRICS = cv.calibration.MAIN_METRICS
METHODS = (
    "selected_lexical", "model", "selected_lexical_plus_charge",
    "selected_lexical_plus_lse", "selected_lexical_three_way", "lexical_calibrated",
)


def compare(actual, expected, label):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected),
                f"{label}: object keys differ")
        for key, value in expected.items():
            compare(actual[key], value, f"{label}/{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected),
                f"{label}: list length differs")
        for index, value in enumerate(expected):
            compare(actual[index], value, f"{label}/{index}")
    elif isinstance(expected, float):
        require(not isinstance(actual, bool) and isinstance(actual, (float, int))
                and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
                f"{label}: numeric value differs")
    else:
        require(type(actual) is type(expected) and actual == expected,
                f"{label}: value differs")


def verify_epochs(rows, trained, groups, config):
    budget, patience = config["EPOCHS"], config["EARLY_STOPPING_PATIENCE"]
    require(0 < len(rows) <= budget, "Invalid epoch count")
    require([row["epoch"] for row in rows] == list(range(len(rows))),
            "Missing or repeated epochs")
    best, best_epoch, stale = -math.inf, None, 0
    pair_count = sum(map(len, groups.values()))
    positives = sum(label for items in groups.values() for _, label, _ in items)
    for index, row in enumerate(rows):
        require(row["init_checkpoint"] is None and row["init_scope"] == "full"
                and row["input_mode"] == config["INPUT_MODE"],
                "Unexpected initialization or input mode")
        require(not any(key in row for key in ("test", "final")),
                "Unexpected test record in epoch log")
        require(math.isfinite(row["train_loss"]) and row["train_loss"] >= 0,
                "Nonfinite or negative training loss")
        compare(row["train_loss"], row["train"]["loss"], "Training loss")
        val = row["val"]
        require(val["valid_query_count"] == len(groups)
                and val["positive_count"] == positives
                and val["negative_count"] == pair_count - positives,
                "Early-stop query/pair counts differ")
        compare(val["avg_candidates_per_query"], pair_count / len(groups),
                "Early-stop mean candidate count")
        value = val["ndcg@10"]
        require(math.isfinite(value) and 0 <= value <= 1, "Invalid early-stop NDCG")
        if value > best + config["EARLY_STOPPING_MIN_DELTA"]:
            best, best_epoch, stale = value, index, 0
        else:
            stale += 1
        require(not (patience > 0 and stale >= patience and index < len(rows) - 1),
                "Training continued after the recorded early-stop trigger")
    require(len(rows) == budget or (patience > 0 and stale >= patience),
            "Training stopped before budget without an early-stop trigger")
    require(trained["best_metric"] == "ndcg@10" and trained["best_epoch"] == best_epoch,
            "Best epoch/metric differs from the training log")
    compare(trained["best_metric_value"], best, "Best early-stop metric")
    return {"epochs_completed": len(rows), "best_epoch_zero_based": best_epoch,
            "best_early_stop_ndcg10": best, "early_stop_queries": len(groups)}


def check_manifest(manifest, reference, seed):
    require(manifest["run_id"] == cv.object_hash(
        {key: value for key, value in manifest.items() if key != "run_id"}),
        "Manifest content hash differs")
    require(manifest["protocol"] == cv.PROTOCOL and manifest["experiment"] == runner.EXPERIMENT
            and manifest["reference_id"] == reference["reference_id"]
            and manifest["reference_run_id"] == reference["reference_run_id"],
            "Run/reference identity differs")
    args = argparse.Namespace(**manifest["settings"])
    require(args.training_seed == seed, "Wrong training seed")
    runner.validate_settings(args, reference)
    compare(runner.core_config(manifest["model_config"]),
            reference["core_model_config"], "Core model configuration")
    require(manifest["model_config"]["SEED"] == seed, "Model configuration seed differs")
    compare(manifest["folds"], reference["folds"], "Fixed query roles")
    require(manifest["query_count"] == 107 and manifest["pair_count"] == 10718,
            "Query/pair count differs")
    expected_sources = {
        **reference["source_sha256"],
        "reference_split": sha256(RELEASE / "reference_split.json"),
        "reference_lexical_scores": sha256(RELEASE / "reference_lexical_scores.json"),
    }
    compare({name: record["sha256"] for name, record in manifest["sources"].items()},
            expected_sources, "Pinned server source hash records")
    compare(manifest["code_sha256"],
            {name: sha256(RELEASE / name) for name in runner.CODE_FILES},
            "Deployed runtime hash records")
    encoder = manifest["pretrained_encoder"]
    require(encoder["directory"] == args.model_name
            and {"config.json", "vocab.txt", "pytorch_model.bin"} <= set(encoder["files"]),
            "Encoder identity records incomplete")
    require(all(isinstance(value, str) and len(value) == 64
                and all(char in "0123456789abcdef" for char in value)
                for value in encoder["files"].values()), "Invalid recorded encoder hash")


def run_audit(source, seed):
    paths, hashes = {}, {}

    def track(label, path):
        paths[label] = path
        hashes[label] = sha256(path)
        return read(path) if path.suffix == ".json" else None

    release_record = track("release/release.json", RELEASE_RECORD / "release.json")
    release_complete = track("release/complete.json", RELEASE_RECORD / "complete.json")
    for name, expected in release_complete["artifact_sha256"].items():
        path = RELEASE_RECORD / name
        if path.suffix == ".zip" and not path.exists():
            continue
        track(f"release/{name}", path)
        require(hashes[f"release/{name}"] == expected, f"Release artifact differs: {name}")
    for name, expected in release_record["file_sha256"].items():
        require(sha256(RELEASE / name) == expected, f"Release file differs: {name}")
        require(sha256(RELEASE_RECORD / RELEASE.name / name) == expected,
                f"Archived unpacked release differs: {name}")
    reference = track("release/reference_split.json", RELEASE / "reference_split.json")
    lexical = track("release/reference_lexical_scores.json", RELEASE / "reference_lexical_scores.json")
    runner.validate_reference(reference)
    original_groups = {}
    for field in ("evidence_sha256", "original_score_sources_sha256",
                  "candidate_relevance_crosscheck_sha256"):
        for name, expected in reference[field].items():
            track(f"reference/{name}", ROOT / name)
            require(hashes[f"reference/{name}"] == expected, f"Reference evidence differs: {name}")
            if field == "candidate_relevance_crosscheck_sha256":
                group = cv.calibration.load_pairs(ROOT / name)
                require(not set(group) & set(original_groups), "Original query groups overlap")
                original_groups.update(group)
    require(sha256(RELEASE / "reference_lexical_scores.json") == reference["lexical_scores_sha256"]
            and lexical["reference_run_id"] == reference["reference_run_id"]
            and set(lexical["scores"]) == {"bm25", "tfidf", "charge"},
            "Frozen lexical cache differs")
    manifest = track("repeat/manifest.json", source / "manifest.json")
    check_manifest(manifest, reference, seed)
    summary = track("repeat/summary.json", source / "summary.json")
    baseline = track("seed42/summary.json", RESULTS / "summary.json")
    new_folds, old_folds = arithmetic.audit_summary(summary), arithmetic.audit_summary(baseline)
    require(baseline["run_id"] == reference["reference_run_id"]
            and summary["run_id"] == manifest["run_id"],
            "Summary run identity differs")
    compare(baseline["summary"], reference["original_seed42_metrics"], "Pinned seed42 metrics")
    data_preflight = track("repeat/data_preflight.json", source / "data_preflight.json")
    compare(data_preflight, {
        "reference_id": reference["reference_id"], "split_seed": 42, "training_seed": seed,
        "query_count": 107, "pair_count": 10718, "original_input_bytes_verified": True,
        "all_five_effective_folds_verified": True, "historical_lse_scores_used": False,
        "model_loaded": False, "gpu_checked": False, "training_performed": False,
    }, "Data preflight record")
    model_preflight = track("repeat/model_preflight.json", source / "model_preflight.json")
    for key, value in {
        "run_id": manifest["run_id"], "training_seed": seed, "device": "cuda",
        "model_loaded": True, "model_forward_passed": True, "frozen_encoder_verified": True,
        "gpu_checked": True, "ranking_evaluation_performed": False, "training_performed": False,
    }.items():
        compare(model_preflight[key], value, f"Model preflight/{key}")
    reports, reproduced, all_groups, checkpoints = [], [], {}, []
    for plan in reference["folds"]:
        index = plan["fold_index"]
        directory = source / f"fold_{index}"
        prefix = f"repeat/fold_{index}"
        split = track(f"{prefix}/split_manifest.json", directory / "split_manifest.json")
        require(hashes[f"{prefix}/split_manifest.json"]
                == reference["split_manifest_sha256"][str(index)],
                f"Seed42 effective data fingerprint differs: fold {index}")
        compare(split["fold"], plan, "Materialized fold roles")
        require(set(split["files"]) == {
            "training_cases.jsonl", "scoring_cases.jsonl",
            *(f"{role}_pairs.jsonl" for role in cv.ROLES),
        }, "Materialized file coverage differs")
        for name, expected in split["files"].items():
            track(f"{prefix}/{name}", directory / name)
            require(hashes[f"{prefix}/{name}"] == expected, f"Copied data differs: {prefix}/{name}")
        groups = {role: cv.calibration.load_pairs(directory / f"{role}_pairs.jsonl")
                  for role in cv.ROLES}
        for role, group in groups.items():
            require(list(group) == plan["roles"][role], f"Pair query IDs differ: fold {index}/{role}")
            for qid, items in group.items():
                if qid in all_groups:
                    compare(items, all_groups[qid], f"Pair labels across folds/{qid}")
                all_groups[qid] = items
        result = track(f"{prefix}/result.json", directory / "result.json")
        compare(result, new_folds[index], "Fold result versus summary")
        provenance = {"protocol": cv.PROTOCOL, "run_id": manifest["run_id"],
                      "fold_index": index, "training_seed": seed,
                      "split_manifest_sha256": hashes[f"{prefix}/split_manifest.json"]}
        compare(result["provenance"], provenance, "Fold provenance")
        require(old_folds[index]["provenance"]["split_manifest_sha256"]
                == provenance["split_manifest_sha256"], "Seed42 materialized split differs")
        trained = track(f"{prefix}/training_complete.json", directory / "training_complete.json")
        compare(trained, result["training"], "Training marker")
        checkpoint = trained["checkpoint_sha256"]
        require(checkpoint != old_folds[index]["training"]["checkpoint_sha256"],
                "Historical checkpoint identity reused")
        checkpoints.append(checkpoint)
        require(set(result["artifact_sha256"]) == {
            "model/best.pt", "training_complete.json", "calibration.json",
            "calibration_scores.json", "test_scores.json",
        }, "Scoring artifact coverage differs")
        score_identity = {"provenance": provenance, "checkpoint_sha256": checkpoint}
        scores = {}
        for role in ("calibration", "test"):
            record = track(f"{prefix}/{role}_scores.json", directory / f"{role}_scores.json")
            compare(record["identity"], score_identity, f"{role} score identity")
            scores[role] = record["scores"]
            require(set(scores[role]) == {"bm25", "tfidf", "charge", "lse"},
                    "Scoring expert coverage differs")
            cv.validate_scores(scores[role], groups[role], ("bm25", "tfidf", "charge", "lse"))
            for expert in ("bm25", "tfidf", "charge"):
                require(scores[role][expert] == {
                    qid: lexical["scores"][expert][qid] for qid in groups[role]
                }, f"Original raw lexical scores changed: fold {index}/{role}/{expert}")
        calibration = track(f"{prefix}/calibration.json", directory / "calibration.json")
        compare(calibration["identity"], {
            **score_identity,
            "calibration_scores_sha256": hashes[f"{prefix}/calibration_scores.json"],
        }, "Calibration identity")
        selection = cv.select_configuration(
            scores["calibration"], groups["calibration"],
            manifest["settings"]["alpha_step"], manifest["settings"]["fusion_metric"],
        )
        compare(calibration["selection"], selection, "Full calibration grids and selected choice")
        compare(result["lexical_backbone"], selection["lexical_backbone"], "Lexical backbone")
        compare(result["selected_method"], selection["selected_method"], "Selected method")
        methods = cv.evaluate_frozen(selection, scores["test"], groups["test"])
        compare(result["methods"], methods, "All frozen test metrics and per-query rows")
        for name, expected in result["artifact_sha256"].items():
            if name == "model/best.pt":
                require(checkpoint == expected, "Recorded checkpoint identity differs")
                if (directory / name).exists():
                    track(f"{prefix}/{name}", directory / name)
                    require(hashes[f"{prefix}/{name}"] == expected, "Copied checkpoint bytes differ")
            else:
                require(hashes[f"{prefix}/{name}"] == expected, f"Artifact bytes differ: {name}")
        log_path = directory / "model" / "metrics.jsonl"
        track(f"{prefix}/model/metrics.jsonl", log_path)
        epochs = verify_epochs(list(cv.case_rows(log_path)), trained, groups["early_stop"],
                               manifest["model_config"])
        require(trained["torch_version"] == model_preflight["torch_version"]
                and trained["device"] == "cuda", "Training/preflight environment differs")
        selected_weights = selection["methods"][selection["selected_method"]].get("weights")
        reports.append({
            "fold_index": index, "role_counts": {
                role: {"queries": len(group), "pairs": sum(map(len, group.values()))}
                for role, group in groups.items()
            }, "epochs": epochs, "selected_method": selection["selected_method"],
            "selected_weights": selected_weights,
            "selected_test_metrics": methods["lexical_calibrated"]["test_metrics"],
            "checkpoint_sha256": checkpoint,
        })
        reproduced.append({**result, "methods": methods})
        print(f"PASS fold {index}: data, training log, calibration grid and test metrics", flush=True)
    require(len(all_groups) == 107 and sum(map(len, all_groups.values())) == 10718,
            "Full query/pair coverage differs")
    compare(
        {qid: {cid: (label, rel) for cid, label, rel in items}
         for qid, items in all_groups.items()},
        {qid: {cid: (label, rel) for cid, label, rel in items}
         for qid, items in original_groups.items()},
        "Original candidate relevance crosscheck",
    )
    require(len(set(checkpoints)) == 5, "Checkpoint identity reused across folds")
    cv.validate_folds(reference["folds"], set(all_groups))
    cv.validate_scores(lexical["scores"], all_groups, ("bm25", "tfidf", "charge"))
    expected_summary = cv.aggregate_results(manifest, reproduced)
    expected_summary.update(experiment=runner.EXPERIMENT, training_seed=seed,
                            split_seed=42, reference_id=reference["reference_id"])
    compare(summary, expected_summary, "Full summary reproduction")
    comparisons = {
        method: {
            metric: {
                "seed42": baseline["summary"][method][metric],
                "repeat": summary["summary"][method][metric],
                "repeat_minus_seed42_fold_mean": (
                    summary["summary"][method][metric]["fold_mean"]
                    - baseline["summary"][method][metric]["fold_mean"]
                ),
            } for metric in METRICS
        } for method in METHODS
    }
    for method in ("selected_lexical", "selected_lexical_plus_charge"):
        compare(summary["out_of_fold_per_query_metrics"][method],
                baseline["out_of_fold_per_query_metrics"][method],
                f"Untrained control/{method}")
    for label, path in paths.items():
        require(hashes[label] == sha256(path), f"Input changed during audit: {label}")
    return {
        "audit_passed": True, "run_id": manifest["run_id"], "training_seed": seed,
        "split_seed": 42, "query_count": 107, "pair_count": 10718, "completed_folds": 5,
        "full_calibration_grids_reproduced": True, "frozen_test_metrics_reproduced": True,
        "original_ten_runtime_files_unchanged": True, "effective_seed42_input_bytes_verified": True,
        "unpacked_release_bytes_verified": True,
        "release_zip_bytes_verified": (RELEASE_RECORD / f"{RELEASE.name}.zip").exists(),
        "historical_lexical_scores_reused_unchanged": True,
        "checkpoint_identities_verified": True,
        "checkpoint_bytes_verified": all((source / f"fold_{i}/model/best.pt").exists()
                                         for i in range(1, 6)),
        "pretrained_encoder_bytes_verified": False,
        "recorded_pretrained_encoder": manifest["pretrained_encoder"],
        "three_seed_experiment_complete": False, "seed_aggregation_performed": False,
        "inference": "Descriptive comparison only; no significance or equivalence test",
        "uncertainty": "Existing fold SD is not training-seed SD",
        "training_performed": False, "server_access_performed": False,
        "folds": reports, "comparisons": comparisons,
        "input_sha256": hashes,
        "input_paths": {label: str(path.resolve()) for label, path in paths.items()},
        "audit_code_sha256": {
            str(Path(module.__file__).resolve()): sha256(Path(module.__file__))
            for module in (sys.modules[__name__], arithmetic, runner, cv, cv.calibration)
        },
        "limitations": [
            "Seed44 remains pending; two seeds do not complete the planned three-seed report.",
            "Original server source files are not local; copied effective fold bytes match seed42.",
            "Absent model weights cannot be loaded or rescored locally; identities alone are checked.",
            "Original seed42 pretrained-encoder file hashes were not archived.",
            "Preflight assertions are recorded server evidence, not locally repeated GPU checks.",
            "Epoch logs are hashed now but were not hash-bound in server training-completion markers.",
            "Recorded calibration-before-test ordering cannot rule out every unrecorded test use.",
            "Seeds share the same 107 queries and one fixed split, not new independent samples.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path,
                        default=RESULTS / "lecard_fixed_split_seed43_20261119")
    parser.add_argument("--seed", type=int, choices=(43, 44), default=43)
    parser.add_argument("--output", type=Path,
                        default=RESULTS / "lecard_seed43_audit_20261120" / "audit.json")
    args = parser.parse_args(argv)
    require(not args.output.exists(), "Refusing to overwrite an existing audit")
    report = run_audit(args.source_dir, args.seed)
    cv.save_json(args.output, report)
    for method in METHODS:
        print(method + ": " + "; ".join(
            f"{metric}={report['comparisons'][method][metric]['repeat']['fold_mean']:.6f}"
            for metric in ("map", "ndcg@10")))
    print(f"Audit saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
