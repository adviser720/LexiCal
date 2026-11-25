"""Freeze the three-seed plan without changing the audited training release."""

from __future__ import annotations

import argparse
import copy
from pathlib import Path
import sys

import audit_lecardv2_disjoint_validation as audit


SEEDS = (42, 43, 44)
DEFAULT_OUTPUT = audit.RESULTS / "lecardv2_seed_repeats_20261116"
SERVER_CODE = "/home/lijianyi/PycharmProjects/LSE-Match/code"


def expected_manifest(reference, seed):
    audit.require(seed in SEEDS, "Seed not included in the fixed repeat plan")
    audit.require(reference["settings"]["seed"] == reference["model_config"]["SEED"] == 42,
                  "Expected the original training-seed-42 reference")
    content = copy.deepcopy({k: v for k, v in reference.items() if k != "run_id"})
    content["settings"]["seed"] = seed
    content["model_config"]["SEED"] = seed
    return {"run_id": audit.cv.object_hash(content), **content}


def validate_manifest(actual, reference, seed):
    audit.require(actual == expected_manifest(reference, seed),
                  "Repeat changed data, roles, recipe, pretrained encoder, or source code")


def prepare_plan(source, data_root, proof_path):
    records, groups, epochs, hashes, paths, source_hashes = audit.audit_inputs(source, data_root)
    proof = audit.read(proof_path)
    audit.require(proof["audit_passed"] is True and proof["input_sha256"] == hashes
                  and proof["original_source_sha256"] == source_hashes
                  and proof["run_id"] == records["manifest.json"]["run_id"],
                  "Seed-42 inputs changed since their audit")
    for path, digest in proof["code_sha256"].items():
        audit.require(audit.calibration.sha256(Path(path)) == digest, "Audited code changed")
    reference = records["manifest.json"]
    validate_manifest(reference, reference, 42)
    plan = {
        "protocol": "lecardv2_fixed_split_training_seed_repeats_v1",
        "training_seeds": list(SEEDS), "new_training_seeds": [43, 44], "split_seed": 42,
        "reference_seed": 42, "reference_run_id": reference["run_id"],
        "reference_manifest_sha256": hashes["manifest.json"],
        "reference_result_sha256": hashes["result.json"],
        "reference_checkpoint_sha256": records["fold_1/training_complete.json"]["checkpoint_sha256"],
        "reference_epoch_checks": epochs,
        "role_query_counts": {r: len(g) for r, g in groups.items()},
        "training_recipe": reference["settings"],
        "training_release_code_sha256": reference["code_sha256"],
        "original_source_sha256": source_hashes,
        "expected_run_ids": {str(s): expected_manifest(reference, s)["run_id"] for s in SEEDS},
        "server_script": f"{SERVER_CODE}/lecardv2_disjoint_validation_20261115/"
                         "run_lecardv2_disjoint_validation.py",
        "server_working_directory": f"{SERVER_CODE}/lecardv2_disjoint_validation_20261115",
        "server_output_dirs": {
            "42": f"{SERVER_CODE}/checkpoints/lecardv2_disjoint_validation_20261115",
            **{str(s): f"{SERVER_CODE}/checkpoints/lecardv2_disjoint_seed{s}_20261116"
               for s in (43, 44)},
        },
        "change_policy": "Only settings.seed, model_config.SEED and derived run_id "
                         "may differ. No changes to original release files or seed-42 run.",
        "initialization": "Fresh task parameters per new seed; frozen original pretrained "
                          "encoder. No seed-42 task checkpoint initialization.",
        "selection": "Epoch selected on the same 32 early-stop queries. Each seed "
                     "calibrated independently on the same other 32 queries; test never "
                     "selects seeds, epochs, weights or evidence families.",
        "aggregation": "Report all three planned seeds. Arithmetic mean and sample "
                       "SD (ddof=1) of test query means, not fold SD or a confidence interval.",
        "randomness_focus": ["model", "fusion_bm25_model", "fusion_bm25_charge_jaccard_model",
                             "validation-selected pipeline"],
        "deterministic_methods": ["bm25", "charge_jaccard", "fusion_bm25_charge_jaccard"],
        "deterministic_zero_sd_note": "Zero seed SD for BM25+Charge does not demonstrate "
                                      "LSE training stability; this branch is untrained.",
        "resume": "Use a separate output directory per seed. After dry-run preparation, "
                  "resume only that identical seed's manifest. No cross-seed resume.",
        "local_input_sha256": {**hashes, "prior_audit": audit.calibration.sha256(proof_path)},
        "local_input_paths": {**{n: str(p.resolve()) for n, p in paths.items()},
                              "prior_audit": str(proof_path.resolve())},
        "model_training_performed_locally": False, "server_access_performed": False,
        "limitations": [
            "Three training seeds on one fixed split, not different data populations.",
            "Seed 42 was already inspected; seeds 43/44 fixed before their results.",
            "No seed is selected by test performance; incomplete results must be flagged.",
            "Recorded checkpoint identity is consistent but model bytes are not copied locally.",
            "Identical seeds need not be bitwise reproducible on every GPU/software stack.",
        ],
    }
    return plan


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=audit.DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=audit.RESULTS)
    parser.add_argument("--prior_audit", type=Path, default=audit.DEFAULT_OUTPUT)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    audit.require(not args.output_dir.exists(), "Refusing to overwrite an existing seed plan")
    plan = prepare_plan(args.source_dir, args.data_root, args.prior_audit)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    audit.cv.save_json(args.output_dir / "plan.json", plan)
    for seed in (43, 44):
        (args.output_dir / f"seed_{seed}" / "fold_1" / "model").mkdir(parents=True, exist_ok=False)
    audit.cv.save_json(args.output_dir / "plan_complete.json", {
        "plan_sha256": audit.calibration.sha256(args.output_dir / "plan.json"),
        "code_sha256": audit.calibration.sha256(Path(__file__)),
        "expected_new_seeds": [43, 44],
        "model_training_performed_locally": False, "server_access_performed": False,
    })
    print("Fixed training seeds: 42 (reuse), 43 and 44 (fresh training).")
    print("Query roles, model recipe and original training release remain unchanged.")
    print(f"Saved: {args.output_dir / 'plan.json'}")


if __name__ == "__main__":
    main(sys.argv[1:])
