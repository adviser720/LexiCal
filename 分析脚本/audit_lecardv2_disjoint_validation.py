"""Audit copied disjoint-validation artifacts without training or test-time tuning."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "lecardv2_disjoint_validation_20261115"
sys.path.insert(0, str(RELEASE))
import run_lecardv2_disjoint_validation as runner


cv, calibration = runner.cv, runner.calibration
read, require = calibration.read_json, runner.require
METRICS = calibration.MAIN_METRICS
RESULTS = ROOT / "待核查结果"
DEFAULT_SOURCE = RESULTS / "lecardv2_disjoint_validation_20261115"
DEFAULT_OUTPUT = RESULTS / "lecardv2_disjoint_audit_20261116" / "audit.json"
FILES = (
    "manifest.json", "result.json", "complete.json", "fold_1/split_manifest.json",
    "fold_1/training_complete.json", "fold_1/calibration.json",
    "fold_1/calibration_scores.json", "fold_1/selection_complete.json",
    "fold_1/test_scores.json", "fold_1/model/metrics.jsonl",
)


def close(actual, expected, label):
    require(math.isfinite(actual) and math.isfinite(expected)
            and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12),
            f"Numeric mismatch: {label}")


def compare_tree(actual, expected, label="record"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected), f"Record keys differ: {label}")
        for key in expected:
            compare_tree(actual[key], expected[key], f"{label}/{key}")
    elif isinstance(expected, list):
        require(isinstance(actual, list) and len(actual) == len(expected), f"Record list differs: {label}")
        for index, (left, right) in enumerate(zip(actual, expected)):
            compare_tree(left, right, f"{label}/{index}")
    elif type(expected) in (int, float):
        require(type(actual) in (int, float), f"Record type differs: {label}")
        close(actual, expected, label)
    else:
        require(actual == expected, f"Record value differs: {label}")


def independent_rank(scores, items):
    require(len(items) == len({cid for cid, _, _ in items})
            and set(scores) == {cid for cid, _, _ in items}, "Invalid candidate coverage")
    require(all(type(v) in (int, float) and math.isfinite(v) for v in scores.values()),
            "Nonfinite or nonnumeric scores")

    def key(item):
        cid = item[0]
        suffix = cid.rsplit("_", 1)[-1]
        tie = (0, int(suffix), cid) if suffix.isdecimal() else (1, 0, cid)
        return -scores[cid], tie

    return sorted(items, key=key)


def independent_metrics(scores, items):
    ordered = independent_rank(scores, items)
    grades = [rel for _, _, rel in ordered]
    positives = sum(rel > 0 for rel in grades)
    require(positives > 0, "Query has no relevant candidates")
    hits, terms = 0, []
    for rank, rel in enumerate(grades, 1):
        if rel > 0:
            hits += 1
            terms.append(hits / rank)
    metrics = {"map": math.fsum(terms) / positives}
    ideal = sorted(grades, reverse=True)
    for k in (10, 20, 30):
        dcg = math.fsum((2 ** rel - 1) / math.log2(rank + 1)
                       for rank, rel in enumerate(grades[:k], 1))
        idcg = math.fsum((2 ** rel - 1) / math.log2(rank + 1)
                        for rank, rel in enumerate(ideal[:k], 1))
        metrics[f"ndcg@{k}"] = dcg / idcg
    return metrics


def verify_epochs(rows, trained, early_groups, manifest):
    require(rows and [r.get("epoch") for r in rows] == list(range(len(rows))),
            "Expected consecutive epoch records without final test entries")
    config, best_value, best_epoch, counter = manifest["model_config"], -math.inf, -1, 0
    for index, row in enumerate(rows):
        require(row["input_mode"] == "raw_text+charges"
                and row["node_interaction"] == "full"
                and row["case_representation"] == "nodes"
                and row["init_checkpoint"] is None, "Training architecture or initialization differs")
        require("test_metrics" not in row and "test" not in row, "Training log contains test evaluation")
        metrics = row["val"]
        require(metrics["valid_query_count"] == len(early_groups) == 32
                and metrics["positive_count"] == sum(label for g in early_groups.values()
                                                    for _, label, _ in g)
                and metrics["negative_count"] == sum(1 - label for g in early_groups.values()
                                                     for _, label, _ in g),
                "Early-stop log query/label counts differ")
        value = metrics["ndcg@10"]
        if value > best_value + config["EARLY_STOPPING_MIN_DELTA"]:
            best_value, best_epoch, counter = value, index, 0
        else:
            counter += 1
        require(index == len(rows) - 1 or counter < config["EARLY_STOPPING_PATIENCE"],
                "Training continued after the logged early-stop criterion")
    close(best_value, trained["best_metric_value"], "Early-stop best objective")
    require(trained["best_epoch"] == best_epoch and trained["best_metric"] == "ndcg@10",
            "Best epoch does not follow the declared early-stop rule")
    require(counter >= config["EARLY_STOPPING_PATIENCE"] or len(rows) == config["EPOCHS"],
            "Training records stop without an early-stop or epoch-limit reason")
    return {"epochs_completed": len(rows), "best_epoch_zero_based": best_epoch,
            "best_early_stop_ndcg10": best_value, "final_no_improvement_counter": counter,
            "init_checkpoint_null_in_all_epoch_records": True,
            "no_test_metric_entries_in_epoch_log": True,
            "log_byte_linked_to_server_completion_marker": False}


def audit_inputs(source, data_root):
    paths = {name: source / name for name in FILES}
    hashes = {name: calibration.sha256(path) for name, path in paths.items()}
    records = {name: read(path) for name, path in paths.items() if name.endswith(".json")}
    manifest, result, complete = (records[n] for n in ("manifest.json", "result.json", "complete.json"))
    require(manifest["run_id"] == cv.object_hash({k: v for k, v in manifest.items() if k != "run_id"}),
            "Manifest content fingerprint differs")
    require(manifest["protocol"] == result["protocol"] == runner.PROTOCOL
            and result["complete"] is True and complete["sources_unchanged"] is True
            and complete["run_id"] == manifest["run_id"], "Completed run identity differs")
    require(complete["manifest_sha256"] == hashes["manifest.json"]
            and complete["result_sha256"] == hashes["result.json"], "Completed root artifact changed")
    unavailable = []
    for name, expected in result["artifact_sha256"].items():
        if f"fold_1/{name}" in hashes:
            require(hashes[f"fold_1/{name}"] == expected, f"Completed fold artifact changed: {name}")
        else:
            unavailable.append(name)
    require(unavailable == ["model/best.pt"], "Unexpected missing audited artifact")
    for name, digest in manifest["code_sha256"].items():
        require(digest == calibration.sha256(RELEASE / name), f"Recorded runtime code differs: {name}")
    require(set(manifest["code_sha256"]) == set(runner.CODE_FILES), "Runtime code coverage differs")
    require(Path(runner.__file__).resolve() == RELEASE / "run_lecardv2_disjoint_validation.py"
            and Path(cv.__file__).resolve() == RELEASE / "run_lecard_nested_cv.py"
            and Path(calibration.__file__).resolve() == RELEASE / "recalibrate_cached_fusion.py",
            "Wrong local runtime module loaded")
    source_groups, old_cache, original_paths, original_hashes = runner.source_pairs(
        data_root, data_root / "lecardv2_expert_router_score_cache.json")
    reference = read(RELEASE / "reference_split.json")
    runner.validate_reference(reference, source_groups, original_hashes)
    require(calibration.sha256(RELEASE / "reference_split.json")
            == manifest["sources"]["reference_split"]["sha256"], "Locked reference bytes differ")
    for name, digest in original_hashes.items():
        require(digest == manifest["sources"][name]["sha256"], f"Original source changed: {name}")
    compare_tree(manifest["fold"], reference["fold"], "Fixed reference roles")
    split = records["fold_1/split_manifest.json"]
    compare_tree(split["fold"], manifest["fold"], "Materialized query roles")
    all_groups = {q: g for groups in source_groups.values() for q, g in groups.items()}
    groups = {role: {q: all_groups[q] for q in manifest["fold"]["roles"][role]} for role in runner.ROLES}
    compare_tree(result["role_query_counts"], manifest["role_query_counts"])
    require(result["test_query_ids"] == list(groups["test"])
            and result["test_used_for_selection"] is False
            and result["historical_lse_scores_used"] is False, "Result selection/query policy differs")
    original_rows = {}
    for name, path in original_paths.items():
        if name.endswith("_pairs.jsonl"):
            for row in cv.case_rows(path):
                original_rows.setdefault(row["case_id_a"], []).append(row)
    for role, queries in groups.items():
        digest = hashlib.sha256()
        for q in queries:
            for row in original_rows[q]:
                digest.update((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))
        require(digest.hexdigest() == split["files"][f"{role}_pairs.jsonl"],
                f"Materialized role pairs do not reproduce: {role}")
    provenance = result["provenance"]
    expected_provenance = {
        "protocol": runner.PROTOCOL, "run_id": manifest["run_id"], "fold_index": 1,
        "split_manifest_sha256": hashes["fold_1/split_manifest.json"],
        "model_config_sha256": cv.object_hash(manifest["model_config"]),
        "training_seed": 42, "node_interaction": "full",
        "case_representation": "nodes", "input_mode": "raw_text+charges"}
    compare_tree(provenance, expected_provenance, "Run provenance")
    trained = records["fold_1/training_complete.json"]
    compare_tree(trained, result["training"], "Training marker versus result")
    compare_tree(trained["provenance"], provenance, "Training provenance")
    require(trained["checkpoint_sha256"] == result["artifact_sha256"]["model/best.pt"],
            "Recorded checkpoint identities differ")
    checkpoint_hash = trained["checkpoint_sha256"]
    for role in ("calibration", "test"):
        record = records[f"fold_1/{role}_scores.json"]
        compare_tree(record["identity"], {"provenance": provenance, "checkpoint_sha256": checkpoint_hash},
                     "Scoring provenance")
        calibration.validate_scores(record["scores"], groups[role])
        split_name = "val" if role == "calibration" else "test"
        for expert in ("bm25", "charge"):
            compare_tree(record["scores"][expert],
                         {q: old_cache["splits"][split_name][expert][q] for q in groups[role]},
                         f"Unchanged original {role}/{expert} scores")
    identity = {
        "provenance": provenance, "checkpoint_sha256": checkpoint_hash,
        "calibration_scores_sha256": hashes["fold_1/calibration_scores.json"]}
    selection = records["fold_1/calibration.json"]
    compare_tree(selection["identity"], identity, "Calibration provenance")
    compare_tree(records["fold_1/selection_complete.json"], {
        "identity": identity, "calibration_sha256": hashes["fold_1/calibration.json"],
        "weights_frozen_before_test_scoring": True}, "Frozen selection marker")
    rows = [json.loads(line) for line in paths["fold_1/model/metrics.jsonl"].read_text(
        encoding="utf-8-sig").splitlines() if line.strip()]
    epochs = verify_epochs(rows, trained, groups["early_stop"], manifest)
    old_proof = read(data_root / "lecardv2_model_origin_20261115/checkpoint_audit.json")
    require(checkpoint_hash != old_proof["input_sha256"]["best.pt"],
            "New run declares the same checkpoint hash as the historical model")
    config = manifest["model_config"]
    require(tuple(config[k] for k in (
        "LAMBDA_RANKING", "LAMBDA_MATCH", "LAMBDA_CASE_CL", "LAMBDA_ELEMENT_CL", "LAMBDA_PATH_CL"))
            == (1.0, 0.1, 0.1, 0.0, 0.0) and config["POS_WEIGHT"] == 1.0
            and config["USE_QUERY_BATCH_SAMPLER"] is True
            and manifest["settings"]["seed"] == 42, "Declared training recipe differs")
    source_hashes = {name: calibration.sha256(path) for name, path in original_paths.items()}
    source_hashes["reference_split"] = calibration.sha256(RELEASE / "reference_split.json")
    return records, groups, epochs, hashes, paths, source_hashes


def reproduce_metrics(records, groups):
    calibration_scores = records["fold_1/calibration_scores.json"]["scores"]
    methods, chosen = calibration.calibrate(calibration_scores, groups["calibration"], 0.05, "ndcg@10")
    selection = records["fold_1/calibration.json"]
    compare_tree(methods, selection["methods"], "All calibration grids and selected weights")
    compare_tree(chosen, selection["selection"], "Calibration-only method choice")
    compare_tree(chosen, records["result.json"]["selection"], "Frozen result method choice")
    test_scores = records["fold_1/test_scores.json"]["scores"]
    actual, equal = runner.evaluate_methods(methods, test_scores, groups["test"])
    compare_tree(actual, records["result.json"]["methods"], "Frozen test results")
    compare_tree(equal, records["result.json"]["equal_weight_families"], "Exact equal-weight results")
    norms = calibration.normalized_scores(test_scores, groups["test"])
    for name, row in actual.items():
        scores = (test_scores[runner.SINGLES[name]] if name in runner.SINGLES
                  else calibration.fuse(norms, groups["test"], row["cache_weights"]))
        for q, items in groups["test"].items():
            expected = independent_metrics(scores[q], items)
            for metric in METRICS:
                close(row["test_per_query_metrics"][q][metric], expected[metric],
                      f"Independent test metric/{name}/{q}/{metric}")
    for name, row in equal.items():
        experts = runner.FUSIONS[name]
        for q, items in groups["test"].items():
            scores = {cid: math.fsum(norms[e][q][cid] for e in experts) / len(experts)
                      for cid, _, _ in items}
            independent = independent_metrics(scores, items)
            for metric in METRICS:
                close(row["test_per_query_metrics"][q][metric], independent[metric],
                      f"Independent equal-weight metric/{name}/{q}/{metric}")
    pair, three = "fusion_bm25_charge_jaccard", "fusion_bm25_charge_jaccard_model"
    first = calibration.fuse(norms, groups["test"], actual[pair]["cache_weights"])
    second = calibration.fuse(norms, groups["test"], actual[three]["cache_weights"])
    rank_equal = sum(
        [cid for cid, _, _ in independent_rank(first[q], items)]
        == [cid for cid, _, _ in independent_rank(second[q], items)]
        for q, items in groups["test"].items())
    main_equal = sum(all(actual[pair]["test_per_query_metrics"][q][m]
                         == actual[three]["test_per_query_metrics"][q][m] for m in METRICS)
                     for q in groups["test"])
    return {
        "all_validation_grid_entries_reproduced": True, "frozen_test_metrics_reproduced": True,
        "equal_weight_metrics_reproduced": True, "independent_main_metric_checks_passed": True,
        "selected_method": chosen["method"],
        "calibration_weights": {name: row["cache_weights"] for name, row in methods.items()
                                if name in runner.FUSIONS},
        "calibration_ndcg10": {name: row["val_metrics"]["ndcg@10"] for name, row in methods.items()},
        "test_summary": {name: {m: row["test_metrics"][m] for m in METRICS}
                         for name, row in actual.items()},
        "equal_weight_test_summary": {name: {m: row["test_metrics"][m] for m in METRICS}
                                      for name, row in equal.items()},
        "three_way_versus_charge_pair": {
            "lse_weight": actual[three]["cache_weights"]["lse"],
            "identical_full_ranking_query_count": rank_equal, "query_count": len(groups["test"]),
            "identical_four_main_metrics_query_count": main_equal,
            "max_absolute_fused_score_difference": max(
                abs(first[q][cid] - second[q][cid]) for q in first for cid in first[q]),
            "interpretation": "The calibration maximum excludes LSE. Adding an available "
                              "expert does not force a positive weight. Score arithmetic "
                              "can differ at machine precision without a retrieval gain.",
        },
        "statistical_tests_performed": False,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output.exists(), "Refusing to overwrite an existing audit")
    records, groups, epochs, hashes, paths, source_hashes = audit_inputs(args.source_dir, args.data_root)
    findings = reproduce_metrics(records, groups)
    require(hashes == {name: calibration.sha256(path) for name, path in paths.items()},
            "Copied files changed during audit")
    findings.update(
        audit_passed=True, run_id=records["manifest.json"]["run_id"],
        input_sha256=hashes, input_paths={name: str(path.resolve()) for name, path in paths.items()},
        original_source_sha256=source_hashes, epoch_checks=epochs,
        role_counts={role: {"queries": len(g), "pairs": sum(map(len, g.values()))}
                     for role, g in groups.items()},
        reference_roles_and_materialized_pair_hashes_reproduced=True,
        source_code_bytes_match_server_manifest=True,
        recorded_checkpoint_identities_consistent=True, checkpoint_bytes_verified=False,
        early_stop_and_calibration_query_roles_verified_disjoint=True,
        no_new_training=True, no_test_time_weight_selection=True, server_access_performed=False,
        copied_files_unchanged=True,
        code_sha256={str(Path(m.__file__).resolve()): calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], runner, cv, calibration, runner.evaluation)},
        limitations=[
            "best.pt is not copied; its hash is consistent across recorded artifacts but "
            "its bytes, embedded provenance and executed weights are not independently verified here.",
            "Original cases, materialized training/scoring case files and pretrained-model "
            "bytes are not local. Their server-recorded fingerprints are not byte-verified here.",
            "metrics.jsonl is consistent with epoch selection and early-stop label counts, "
            "but its bytes were not linked to the original server completion marker.",
            "One split and training seed. Point differences are not statistical significance "
            "or proof that all calibration/architecture choices generalize.",
            "Role verification and frozen-selection markers support the executed protocol, "
            "not a proof against every possible unrecorded use of test labels.",
        ],
    )
    cv.save_json(args.output, findings)
    print("10 copied artifacts checked; original roles and materialized pair hashes reproduce.")
    print("All calibration grids, frozen test metrics and equal-weight metrics reproduce.")
    print(f"Three-way weights: {findings['calibration_weights']['fusion_bm25_charge_jaccard_model']}")
    print(f"Full rankings equal: {findings['three_way_versus_charge_pair']['identical_full_ranking_query_count']}/160")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
