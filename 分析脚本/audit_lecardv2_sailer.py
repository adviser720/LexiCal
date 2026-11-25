"""Read-only audit and metric reconstruction of the independent v2 SAILER run."""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path, PurePosixPath
import statistics
import sys
from types import SimpleNamespace


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "lecardv2_sailer_20261118"
RESULTS = ROOT / "待核查结果"
sys.path.insert(0, str(RELEASE))
import run_sailer_lecardv2 as runner
import audit_lecardv2_disjoint_validation as metric_audit


cv, read, sha, require = runner.cv, runner.read, runner.sha256, runner.require
compare = metric_audit.compare_tree
METRICS = tuple(runner.MAIN_METRICS)
BASE_FILES = ("manifest.json", "query_roles.json", "data_preflight.json",
              "model_record.json", "protocol_frozen.json", "model_preflight.json",
              "environment.json")
ROLE_FILES = tuple(f"fold_1/{role}_{suffix}.json"
                   for role in runner.SCORE_ROLES for suffix in ("scores", "scoring_complete"))
FILES = (*BASE_FILES, "result.json", "complete.json", *ROLE_FILES)
DEFAULT_SOURCE = RESULTS / "lecardv2_sailer_20261118"
DEFAULT_OUTPUT = RESULTS / "lecardv2_sailer_audit_20261118"
SEED_PROOF = RESULTS / "lecardv2_seed_repeats_analysis_20261118" / "analysis.json"
SEED_PROOF_SHA = "6060c9a9ea9234d1ace88a9847b21b3fe6d0646c67adcbd9b5dbc2ec1921872d"


def verify_hashes(paths, expected):
    require(set(paths) == set(expected), "Fingerprint coverage differs")
    for name, path in paths.items():
        require(sha(path) == expected[name], f"File fingerprint changed: {name}")


def independent_rows(scores, groups, cosine=False):
    require(set(scores) == set(groups), "Query score coverage differs")
    rows = {}
    for qid, items in groups.items():
        if cosine:
            require(all(type(v) in (int, float) and math.isfinite(v)
                        and -1.00001 <= v <= 1.00001 for v in scores[qid].values()),
                    f"Invalid cosine scores: {qid}")
        rows[qid] = metric_audit.independent_metrics(scores[qid], items)
    return rows


def verify_metrics(record, scores, groups, cosine=False):
    aggregate, rows = runner.calibration.measure(scores, groups)
    compare(record, {"test_metrics": aggregate, "test_per_query_metrics": rows}, "metrics")
    independent = independent_rows(scores, groups, cosine)
    for qid in groups:
        require(rows[qid]["candidate_count"] == len(groups[qid]), "Candidate count differs")
        for metric in METRICS:
            metric_audit.close(rows[qid][metric], independent[qid][metric],
                               f"independent/{qid}/{metric}")
    means = {m: statistics.mean(row[m] for row in independent.values()) for m in METRICS}
    for m in METRICS:
        metric_audit.close(means[m], aggregate[m], f"independent mean/{m}")
    return means, independent


def verify_inference(record, ids, environment, sample=False):
    require(record["environment"] == environment and record["training_performed"] is False
            and record["full_evaluation_performed"] is (not sample),
            "Inference environment or policy differs")
    require(record["encoded_case_count"] == len(ids)
            and record["case_ids_sha256"] == cv.object_hash(ids)
            and record["embedding_dimension"] == 768
            and record["max_encoded_tokens"] == 512, "Encoded case identity/shape differs")
    loading = record["model_loading"]
    compare(loading, runner.checkpoint.audit_loading_info({
        "missing_keys": loading["missing_keys"],
        "unexpected_keys": loading["unused_pretraining_keys"],
    }), "Encoder loading")
    for name in ("load_seconds", "encode_seconds", *(("pair_scoring_seconds",) if not sample else ())):
        value = record[name]
        require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
                f"Invalid recorded timing: {name}")


def audit(source, data_root, cases, model_dir):
    paths = {name: source / name for name in FILES}
    hashes = {name: sha(path) for name, path in paths.items()}
    docs = {name: read(path) for name, path in paths.items()}
    manifest, result = docs["manifest.json"], docs["result.json"]
    require(set(docs["complete.json"]["artifact_sha256"]) == set(BASE_FILES) | set(ROLE_FILES),
            "Unexpected completed artifact paths")
    runner.verify_completed(source, manifest["run_id"])
    require(Path(runner.__file__).resolve() == RELEASE / "run_sailer_lecardv2.py",
            "Wrong SAILER entry module")
    runtime_paths = {name: RELEASE / name for name in runner.CODE_FILES}
    verify_hashes(runtime_paths, manifest["code_sha256"])
    args = SimpleNamespace(
        data_dir=data_root, cases=cases, score_cache=data_root / "lecardv2_expert_router_score_cache.json",
        reference_manifest=RELEASE / "reference_manifest.json",
        reference_split=RELEASE / "reference_split.json", model_dir=model_dir,
        output_dir=ROOT / "tmp" / "sailer_audit_input_mapping_only",
        batch_size=16, check_cases=8, dry_run=True, download_model=False,
    )
    groups, reference, local_sources = runner.load_inputs(args)
    require(set(manifest["sources"]) == set(local_sources), "Source coverage differs")
    for name, record in manifest["sources"].items():
        require(record["sha256"] == local_sources[name]["sha256"], f"Original source differs: {name}")
        require(PurePosixPath(record["path"]).is_absolute(), f"Invalid recorded server path: {name}")
    preparation = read(RESULTS / "lecardv2_sailer_release_20261118" / "release.json")
    preflight_root = ROOT / "tmp" / "lecardv2_sailer_data_preflight_20261118"
    require(sha(preflight_root / "manifest.json")
            == preparation["preflight_artifact_sha256"]["manifest.json"], "Local protocol template changed")
    expected = copy.deepcopy(read(preflight_root / "manifest.json"))
    expected["sources"] = manifest["sources"]
    expected["settings"].update(model_dir="/home/lijianyi/models/SAILER_zh_7b6bd0c", device="cuda")
    expected["run_id"] = cv.object_hash({k: v for k, v in expected.items() if k != "run_id"})
    compare(manifest, expected, "Frozen protocol manifest")
    require(manifest["fold"] == reference["fold"], "Original roles differ")
    roles = reference["fold"]["roles"]
    compare(docs["query_roles.json"], {
        "run_id": manifest["run_id"], "fold": reference["fold"],
        "role_candidate_qrels_sha256": {
            role: cv.object_hash({q: groups[q] for q in ids}) for role, ids in roles.items()},
    }, "Query roles")
    texts, counts = runner.read_texts(cases, groups, roles)
    compare(docs["data_preflight.json"], {
        "run_id": manifest["run_id"], "data_and_roles_verified": True,
        "source_bytes_match_original_run": True, **counts,
        "model_loaded": False, "gpu_checked": False, "training_performed": False,
    }, "Initial data snapshot")
    files = runner.checkpoint.verify_official_files(model_dir)
    model = {"run_id": manifest["run_id"], "model_id": runner.checkpoint.MODEL_ID,
             "revision": runner.checkpoint.REVISION, "files": files, "files_sha256": cv.object_hash(files)}
    compare(docs["model_record.json"], model, "Official model records")
    frozen_names = ("manifest.json", "query_roles.json", "data_preflight.json", "model_record.json")
    compare(docs["protocol_frozen.json"], {
        "run_id": manifest["run_id"], "fixed_before_test_inference": True,
        "selection_performed": False, "artifact_sha256": {name: hashes[name] for name in frozen_names},
    }, "Frozen barrier")
    environment = docs["environment.json"]
    require(environment["device"] == "cuda" and environment["transformers"] == "4.57.6"
            and environment["torch"].split("+")[0].startswith("2.")
            and int(environment["torch"].split(".")[1]) >= 6
            and environment["cuda"] and environment["gpu"], "Recorded environment differs")
    smoke = docs["model_preflight.json"]
    require(smoke["run_id"] == manifest["run_id"]
            and smoke["model_files_sha256"] == model["files_sha256"], "Smoke identity differs")
    union = {cid: text for table in texts.values() for cid, text in table.items()}
    ids = sorted(union, key=runner.evaluation.candidate_id_sort_key)
    longest = sorted(ids, key=lambda cid: (-len(union[cid]), runner.evaluation.candidate_id_sort_key(cid)))
    sample_ids = list(dict.fromkeys(ids[:4] + longest))[:8]
    require(smoke["sample_case_ids"] == sample_ids, "Smoke sample selection differs")
    verify_inference(smoke, sample_ids, environment, sample=True)
    evaluated, independent, timings = {}, {}, {}
    for role in runner.SCORE_ROLES:
        subset = {q: groups[q] for q in roles[role]}
        cache = docs[f"fold_1/{role}_scores.json"]
        identity = {
            "protocol": runner.PROTOCOL, "run_id": manifest["run_id"], "role": role,
            "reference_run_id": reference["run_id"], "training_seed": None,
            "model_files_sha256": model["files_sha256"],
            "raw_text_sha256": counts["role_text_sha256"][role],
            "candidate_qrels_sha256": cv.object_hash(subset),
        }
        compare(cache, runner.score_record(cache["scores"][runner.METHOD], subset, identity,
                                          cache["inference"]), f"{role} score cache")
        compare(docs[f"fold_1/{role}_scoring_complete.json"], {
            "identity": identity, "score_sha256": hashes[f"fold_1/{role}_scores.json"],
        }, f"{role} completion")
        verify_inference(cache["inference"], list(texts[role]), environment)
        aggregate, rows = runner.calibration.measure(cache["scores"][runner.METHOD], subset)
        evaluated[role] = {"query_ids": list(subset), "metrics": aggregate, "per_query_metrics": rows}
        _, independent[role] = verify_metrics({
            "test_metrics": aggregate, "test_per_query_metrics": rows},
            cache["scores"][runner.METHOD], subset, cosine=True)
        timings[role] = {k: cache["inference"][k] for k in (
            "load_seconds", "encode_seconds", "pair_scoring_seconds", "encoded_case_count")}
    expected_result = {
        "complete": True, "protocol": runner.PROTOCOL, "run_id": manifest["run_id"],
        "reference_run_id": reference["run_id"], "reference_protocol": runner.REFERENCE_PROTOCOL,
        "training_performed": False, "independent_training_runs": 0, "test_used_for_selection": False,
        "test_query_ids": roles["test"], "unique_test_query_count": 160,
        "calibration_query_ids": roles["calibration"],
        "methods": {runner.METHOD: {"test_metrics": evaluated["test"]["metrics"],
                                  "test_per_query_metrics": evaluated["test"]["per_query_metrics"]}},
        "calibration": evaluated["calibration"], "model": model,
        "uncertainty": "One fixed model and test split. No fold SD, training-seed SD or CI.",
        "limitations": manifest["limitations"],
        "artifact_sha256": {name: hashes[name] for name in (*BASE_FILES, *ROLE_FILES)},
    }
    compare(result, expected_result, "Full result reconstruction")
    verify_hashes(paths, hashes)
    source_paths = {name: Path(row["path"]) for name, row in local_sources.items()}
    source_hashes = {name: row["sha256"] for name, row in local_sources.items()}
    verify_hashes(source_paths, source_hashes)
    return {
        "audit_passed": True, "run_id": manifest["run_id"], "reference_run_id": reference["run_id"],
        "all_13_result_files_byte_verified": True, "fixed_roles_and_candidate_qrels_verified": True,
        "independent_main_metric_checks_passed": True, "full_result_reconstructed": True,
        "local_official_model_files_byte_verified": True, "server_model_bytes_independently_read": False,
        "model_forward_performed_locally": False, "recorded_environment": environment,
        "test_metrics": {m: evaluated["test"]["metrics"][m] for m in METRICS},
        "calibration_metrics": {m: evaluated["calibration"]["metrics"][m] for m in METRICS},
        "test_query_ids": roles["test"], "independent_per_query_metrics": independent,
        "recorded_timings": timings,
        "timing_scope": "Role loading, encoding and pair scoring only; excludes hash checks, "
                        "data parsing, I/O, other overhead and prior smoke. Not total wall time.",
        "input_sha256": hashes, "input_paths": {name: str(path.resolve()) for name, path in paths.items()},
        "original_source_sha256": source_hashes,
        "original_source_paths": {name: str(path.resolve()) for name, path in source_paths.items()},
        "runtime_code_sha256": {str(path): sha(path) for path in runtime_paths.values()},
        "audit_code_sha256": sha(Path(__file__)),
        "independent_metric_code_sha256": sha(Path(metric_audit.__file__)),
        "limitations": manifest["limitations"] + [
            "Recorded environment/loading evidence is internally checked, not independent server observation.",
            "File consistency cannot exclude all unrecorded test use.",
        ],
    }, groups


def verified_baselines(groups, queries):
    require(sha(SEED_PROOF) == SEED_PROOF_SHA, "Three-seed summary changed")
    proof = read(SEED_PROOF)
    require(proof["complete"] and proof["training_seeds"] == [42, 43, 44]
            and proof["batch_size"] == 96 and proof["unique_test_query_count"] == 160,
            "Incompatible baseline seed summary")
    paths = {name: Path(path) for name, path in proof["input_paths"].items()}
    verify_hashes(paths, proof["input_sha256"])
    verify_hashes({p: Path(p) for p in proof["code_sha256"]}, proof["code_sha256"])
    require(sha(ROOT / "分析脚本" / "summarize_lecardv2_seed_repeats.py")
            == proof["summary_code_sha256"], "Seed summary code changed")
    table, per_seed, paired = {}, {}, {}
    subset = {q: groups[q] for q in queries}
    for seed in (42, 43, 44):
        result = read(paths[f"seed{seed}/result.json"])
        manifest = read(paths[f"seed{seed}/manifest.json"])
        require(manifest["fold"]["roles"]["test"] == result["test_query_ids"] == queries,
                "Paired baseline query roles differ")
        require(result["selection"]["method"] == "fusion_bm25_charge_jaccard"
                and result["test_used_for_selection"] is False, "Baseline selection differs")
        cache = read(paths[f"seed{seed}/fold_1/test_scores.json"])["scores"]
        cv.validate_scores(cache, subset, runner.calibration.EXPERTS)
        norms = runner.calibration.normalized_scores(cache, subset)
        per_seed[str(seed)] = {}
        for name, record in result["methods"].items():
            score = (cache[runner.calibration.SINGLES[name]] if name in runner.calibration.SINGLES
                     else runner.calibration.fuse(norms, subset, record["cache_weights"]))
            means, rows = verify_metrics({
                "test_metrics": record["test_metrics"],
                "test_per_query_metrics": record["test_per_query_metrics"]}, score, subset)
            compare(means, proof["per_seed"][str(seed)]["metrics"][name], "Prior seed metrics")
            per_seed[str(seed)][name] = means
            if seed == 42 and name in ("bm25", "fusion_bm25_charge_jaccard"):
                paired[name] = rows
            if seed != 42 and name in paired:
                compare(rows, paired[name], "Untrained deterministic baseline across seeds")
    for name in per_seed["42"]:
        table[name] = {}
        for metric in METRICS:
            values = [per_seed[str(seed)][name][metric] for seed in (42, 43, 44)]
            table[name][metric] = {"mean": statistics.mean(values), "sample_sd": statistics.stdev(values)}
            for key in ("mean", "sample_sd"):
                metric_audit.close(table[name][metric][key], proof["summary"][name][metric][key],
                                   f"Seed summary/{name}/{metric}/{key}")
    verify_hashes(paths, proof["input_sha256"])
    return {"three_seed_summary_sha256": SEED_PROOF_SHA, "summary": table,
            "per_seed": per_seed, "paired_baselines": paired,
            "n_unique_queries": 160, "baseline_cache_metrics_recomputed": True}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source_dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--data_root", type=Path, default=RESULTS)
    parser.add_argument("--cases", type=Path,
                        default=RESULTS / "lecardv2_rank_splits_metadata_20261118" / "cases.jsonl")
    parser.add_argument("--model_dir", type=Path, default=ROOT / "tmp" / "SAILER_zh_7b6bd0c")
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing audit")
    report, groups = audit(args.source_dir, args.data_root, args.cases, args.model_dir)
    report["baseline_comparison"] = verified_baselines(groups, report["test_query_ids"])
    args.output_dir.mkdir(parents=True, exist_ok=False)
    cv.save_json(args.output_dir / "audit.json", report)
    cv.save_json(args.output_dir / "complete.json", {
        "audit_complete": True, "audit_sha256": sha(args.output_dir / "audit.json")})
    print("SAILER 13-file audit and independent metric reconstruction passed.")
    print("All three baseline seeds reverified; same 160 queries; no training.")
    print("SAILER:", report["test_metrics"])
    print("Recorded role timings:", report["recorded_timings"])
    print("Saved:", args.output_dir)


if __name__ == "__main__":
    main()
