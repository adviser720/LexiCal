"""Audit a planned batch-96 seed repeat without training or changing frozen inputs."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import audit_lecardv2_disjoint_validation as audit
import prepare_lecardv2_seed_repeats as repeats


DEFAULT_SOURCE = audit.RESULTS / "lecardv2_disjoint_seed43_20261116"
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_seed43_bs96_audit_20261118" / "audit.json"


def check_records(records, hashes, baseline, groups, seed):
    audit.require(seed in (43, 44), "Expected a new seed from the fixed repeat plan")
    manifest, result, complete = (
        records[name] for name in ("manifest.json", "result.json", "complete.json")
    )
    repeats.validate_manifest(manifest, baseline["manifest.json"], seed)
    audit.require(
        complete["run_id"] == manifest["run_id"]
        and complete["manifest_sha256"] == hashes["manifest.json"]
        and complete["result_sha256"] == hashes["result.json"]
        and complete["sources_unchanged"] is True
        and result["complete"] is True
        and result["protocol"] == audit.runner.PROTOCOL,
        "Completed run identity or hash differs",
    )
    audit.require(
        set(result["artifact_sha256"]) == set(baseline["result.json"]["artifact_sha256"]),
        "Fold artifact coverage differs",
    )
    for name, digest in result["artifact_sha256"].items():
        if name != "model/best.pt":
            audit.require(hashes[f"fold_1/{name}"] == digest, f"Copied artifact changed: {name}")
    audit.compare_tree(
        records["fold_1/split_manifest.json"],
        baseline["fold_1/split_manifest.json"],
        "Identical materialized query roles and file fingerprints",
    )
    provenance = {
        "protocol": audit.runner.PROTOCOL,
        "run_id": manifest["run_id"],
        "fold_index": 1,
        "split_manifest_sha256": hashes["fold_1/split_manifest.json"],
        "model_config_sha256": audit.cv.object_hash(manifest["model_config"]),
        "training_seed": seed,
        "node_interaction": "full",
        "case_representation": "nodes",
        "input_mode": "raw_text+charges",
    }
    audit.compare_tree(result["provenance"], provenance, "Run provenance")
    audit.compare_tree(result["role_query_counts"], manifest["role_query_counts"], "Role counts")
    audit.require(
        result["test_query_ids"] == list(groups["test"])
        and result["historical_lse_scores_used"] is False
        and result["test_used_for_selection"] is False
        and result["early_stop_and_calibration_query_ids_disjoint"] is True,
        "Scoring or selection policy differs",
    )
    trained = records["fold_1/training_complete.json"]
    audit.compare_tree(trained, result["training"], "Training marker versus result")
    audit.compare_tree(trained["provenance"], provenance, "Training provenance")
    checkpoint = trained["checkpoint_sha256"]
    audit.require(
        checkpoint == result["artifact_sha256"]["model/best.pt"]
        and checkpoint != baseline["fold_1/training_complete.json"]["checkpoint_sha256"],
        "New checkpoint identity inconsistent or reused from seed 42",
    )
    for role in ("calibration", "test"):
        scoring = records[f"fold_1/{role}_scores.json"]
        audit.compare_tree(
            scoring["identity"],
            {"provenance": provenance, "checkpoint_sha256": checkpoint},
            "Score identity",
        )
        audit.calibration.validate_scores(scoring["scores"], groups[role])
        for expert in ("bm25", "charge"):
            audit.compare_tree(
                scoring["scores"][expert],
                baseline[f"fold_1/{role}_scores.json"]["scores"][expert],
                f"Unchanged {role}/{expert} scores",
            )
    identity = {
        "provenance": provenance,
        "checkpoint_sha256": checkpoint,
        "calibration_scores_sha256": hashes["fold_1/calibration_scores.json"],
    }
    audit.compare_tree(records["fold_1/calibration.json"]["identity"], identity, "Calibration identity")
    audit.compare_tree(
        records["fold_1/selection_complete.json"],
        {
            "identity": identity,
            "calibration_sha256": hashes["fold_1/calibration.json"],
            "weights_frozen_before_test_scoring": True,
        },
        "Frozen calibration marker",
    )


def reference_comparison(baseline, result):
    return {
        method: {
            metric: {
                "seed42_batch96": original["test_metrics"][metric],
                "repeat_batch96": result["methods"][method]["test_metrics"][metric],
                "difference": (
                    result["methods"][method]["test_metrics"][metric]
                    - original["test_metrics"][metric]
                ),
            }
            for metric in audit.METRICS
        }
        for method, original in baseline["methods"].items()
    }


def run_audit(source, data_root, seed=43, plan_dir=repeats.DEFAULT_OUTPUT):
    plan_paths = {name: plan_dir / name for name in ("plan.json", "plan_complete.json")}
    plan_hashes = {name: audit.calibration.sha256(path) for name, path in plan_paths.items()}
    plan, marker = (audit.read(plan_paths[name]) for name in ("plan.json", "plan_complete.json"))
    audit.require(
        marker["plan_sha256"] == plan_hashes["plan.json"]
        and marker["code_sha256"] == audit.calibration.sha256(Path(repeats.__file__)),
        "Frozen repeat plan or preparation code changed",
    )
    expected_plan = repeats.prepare_plan(audit.DEFAULT_SOURCE, data_root, audit.DEFAULT_OUTPUT)
    audit.require(plan == expected_plan, "Saved seed plan no longer matches audited reference")
    baseline, groups, _, baseline_hashes, baseline_paths, source_hashes = audit.audit_inputs(
        audit.DEFAULT_SOURCE, data_root
    )
    paths = {name: source / name for name in audit.FILES}
    hashes = {name: audit.calibration.sha256(path) for name, path in paths.items()}
    records = {name: audit.read(path) for name, path in paths.items() if name.endswith(".json")}
    check_records(records, hashes, baseline, groups, seed)
    audit.require(
        records["manifest.json"]["run_id"] == plan["expected_run_ids"][str(seed)],
        "Run ID differs from the pre-existing seed plan",
    )
    rows = [
        audit.json.loads(line)
        for line in paths["fold_1/model/metrics.jsonl"].read_text(
            encoding="utf-8-sig"
        ).splitlines()
        if line.strip()
    ]
    epochs = audit.verify_epochs(
        rows, records["fold_1/training_complete.json"], groups["early_stop"], records["manifest.json"]
    )
    findings = audit.reproduce_metrics(records, groups)
    # The original audit's explanatory sentence is specific to its zero-LSE result.
    if findings["three_way_versus_charge_pair"]["lse_weight"] != 0:
        findings["three_way_versus_charge_pair"]["interpretation"] = (
            "Interpret the selected weights and verified rankings for this seed; "
            "a positive LSE weight alone does not establish an incremental benefit."
        )
    for label, before, files in (
        ("Copied", hashes, paths),
        ("Reference", baseline_hashes, baseline_paths),
        ("Plan", plan_hashes, plan_paths),
    ):
        audit.require(
            before == {name: audit.calibration.sha256(path) for name, path in files.items()},
            f"{label} inputs changed during audit",
        )
    source_groups, _, original_paths, current_hashes = audit.runner.source_pairs(
        data_root, data_root / "lecardv2_expert_router_score_cache.json"
    )
    audit.runner.validate_reference(
        audit.read(audit.RELEASE / "reference_split.json"), source_groups, current_hashes
    )
    audit.require(
        all(audit.calibration.sha256(path) == source_hashes[name]
            for name, path in original_paths.items())
        and audit.calibration.sha256(audit.RELEASE / "reference_split.json")
        == source_hashes["reference_split"],
        "Original sources changed during audit",
    )
    findings.update(
        audit_passed=True,
        run_id=records["manifest.json"]["run_id"],
        training_seed=seed,
        batch_size=96,
        expected_configuration_difference_only=["training_seed"],
        repeated_seed_protocol_compatible=True,
        expected_run_id_matches_frozen_plan=True,
        reference_comparison=reference_comparison(baseline["result.json"], records["result.json"]),
        reference_selected_method=baseline["result.json"]["selection"]["method"],
        epoch_checks=epochs,
        role_counts={role: {"queries": len(g), "pairs": sum(map(len, g.values()))}
                     for role, g in groups.items()},
        input_sha256=hashes,
        input_paths={name: str(path.resolve()) for name, path in paths.items()},
        reference_input_sha256=baseline_hashes,
        reference_input_paths={name: str(path.resolve()) for name, path in baseline_paths.items()},
        original_source_sha256=source_hashes,
        plan_input_sha256=plan_hashes,
        plan_input_paths={name: str(path.resolve()) for name, path in plan_paths.items()},
        early_stop_calibration_roles_disjoint=True,
        source_code_bytes_match_server_manifest=True,
        recorded_checkpoint_identities_consistent=True,
        checkpoint_bytes_verified=False,
        copied_files_unchanged=True,
        source_files_unchanged=True,
        training_performed=False,
        server_access_performed=False,
        seed_aggregation_performed=False,
        code_sha256={
            str(Path(module.__file__).resolve()): audit.calibration.sha256(Path(module.__file__))
            for module in (sys.modules[__name__], audit, repeats, audit.runner, audit.cv,
                           audit.calibration, audit.runner.evaluation)
        },
        limitations=[
            "This audits one planned repeat, not completion of the three-seed experiment.",
            "Point differences between seeds are descriptive, not significance tests.",
            "A zero seed difference for an untrained branch does not establish LSE stability.",
            "best.pt, original cases and pretrained encoder bytes are not verified locally.",
            "Epoch log bytes were not linked to the original server completion marker.",
            "Frozen records do not prove absence of every possible unrecorded test use.",
            "All repeats use one fixed split; they do not measure cross-split generalization.",
        ],
    )
    return findings


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=audit.RESULTS)
    parser.add_argument("--seed", type=int, choices=(43, 44), default=43)
    parser.add_argument("--plan_dir", type=Path, default=repeats.DEFAULT_OUTPUT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    audit.require(not args.output.exists(), "Refusing to overwrite an existing audit")
    findings = run_audit(args.source_dir, args.data_root, args.seed, args.plan_dir)
    audit.cv.save_json(args.output, findings)
    print("All 10 artifacts checked; same-configuration seed-repeat contract passed.")
    print("Full calibration grids, frozen test metrics and equal-weight metrics reproduce.")
    print(f"Selected method: {findings['selected_method']}")
    print(f"Calibration weights: {findings['calibration_weights']}")
    print(f"Epoch checks: {findings['epoch_checks']}")
    print(f"Identical three-way/pair rankings: "
          f"{findings['three_way_versus_charge_pair']['identical_full_ranking_query_count']}/160")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()
