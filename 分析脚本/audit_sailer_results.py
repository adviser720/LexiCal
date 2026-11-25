"""Read-only audit of the locked-pool SAILER evaluation and recorded timings."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RELEASE = ROOT / "lecard_sailer_20261114"
sys.path.insert(0, str(RELEASE))
import eval_sailer_locked_cv as runner
from audit_node_interaction_summary import audit_summary, close


cv = runner.cv
read = runner.read_json
require = runner.require
METRICS = cv.calibration.MAIN_METRICS
FILES = ("summary.json", "score_cache.json", "scoring_complete.json", "manifest.json",
         "data_preflight.json", "model_record.json", "model_preflight.json")
TARGET = "lexical_calibrated"


def verified_transfer(path, expected):
    actual = runner.sha256(path)
    if actual == expected:
        return {"local_sha256": actual, "recorded_sha256": expected, "match": "exact_bytes"}
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for line in stream:
            digest.update(line.replace(b"\r\n", b"\n"))
    require(digest.hexdigest() == expected, f"Content fingerprint differs: {path}")
    return {"local_sha256": actual, "recorded_sha256": expected,
            "match": "CRLF_to_LF_only", "lf_sha256": digest.hexdigest()}


def independent_metrics(scores, items):
    require(len(items) == len({cid for cid, _, _ in items}), "Duplicate candidates")
    require(set(scores) == {cid for cid, _, _ in items}, "Candidate score coverage differs")
    require(all(type(value) in (int, float) and math.isfinite(value)
                and -1.00001 <= value <= 1.00001 for value in scores.values()),
            "Nonfinite or invalid cosine score")

    def key(item):
        cid = item[0]
        suffix = cid.rsplit("_", 1)[-1]
        tie = (0, int(suffix), cid) if suffix.isdecimal() else (1, 0, cid)
        return (-scores[cid], tie)

    ordered = sorted(items, key=key)
    grades = [rel for _, _, rel in ordered]
    positives = sum(rel > 0 for rel in grades)
    require(positives > 0, "Query has no relevant candidates")
    hits, contributions = 0, []
    for rank, rel in enumerate(grades, 1):
        if rel > 0:
            hits += 1
            contributions.append(hits / rank)
    result = {"map": math.fsum(contributions) / positives, "candidate_count": len(items)}
    ideal = sorted(grades, reverse=True)
    for k in (10, 20, 30):
        dcg = math.fsum((2 ** rel - 1) / math.log2(rank + 1)
                       for rank, rel in enumerate(grades[:k], 1))
        idcg = math.fsum((2 ** rel - 1) / math.log2(rank + 1)
                        for rank, rel in enumerate(ideal[:k], 1))
        result[f"ndcg@{k}"] = dcg / idcg
    return result


def compare_tree(actual, expected, location="root"):
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and set(actual) == set(expected),
                f"Record keys differ: {location}")
        for key in expected:
            compare_tree(actual[key], expected[key], f"{location}/{key}")
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(type(actual) in (int, float), f"Invalid numeric field: {location}")
        close(actual, expected, location)
    else:
        require(actual == expected, f"Record value differs: {location}")


def effective_fold_hashes(manifest, groups, original, cases_path):
    states = {}
    for fold in manifest["folds"]:
        role_files = {}
        for role, ids in fold["roles"].items():
            digest = hashlib.sha256()
            for qid in ids:
                for row in original[qid]:
                    digest.update((json.dumps(row, ensure_ascii=False, allow_nan=False)
                                   + "\n").encode("utf-8"))
            role_files[f"{role}_pairs.jsonl"] = digest.hexdigest()
        sets = {}
        for name, roles in (("training_cases.jsonl", ("train", "early_stop")),
                            ("scoring_cases.jsonl", ("calibration", "test"))):
            ids = [qid for role in roles for qid in fold["roles"][role]]
            sets[name] = (cv.needed_cases(groups, ids), hashlib.sha256())
        states[fold["fold_index"]] = (fold, role_files, sets)
    for row in cv.case_rows(cases_path):
        payload = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8")
        for _, _, sets in states.values():
            for needed, digest in sets.values():
                if row["case_id"] in needed:
                    digest.update(payload)
    records = {}
    for index, (fold, files, sets) in states.items():
        files.update({name: digest.hexdigest() for name, (_, digest) in sets.items()})
        record = {"fold": fold, "files": {name: files[name] for name in sorted(files)}}
        payload = (json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False)
                   + "\n").encode("utf-8")
        actual = hashlib.sha256(payload).hexdigest()
        require(actual == manifest["reference_split_sha256"][str(index)],
                f"Effective fold data differs: fold {index}")
        records[str(index)] = actual
    return records


def verify_cache(cache, identity, groups):
    expected = runner.score_record(cache["scores"], groups, identity, cache["inference"])
    require(cache == expected, "Score-cache identities, qrels or policy differ")
    return {qid: independent_metrics(cache["scores"][qid], items)
            for qid, items in groups.items()}


def audit_metrics(summary, manifest, cache, model, groups, independent):
    require(summary["protocol"] == runner.PROTOCOL and summary["run_id"] == manifest["run_id"],
            "Summary run/protocol mismatch")
    require(summary["complete"] is True and summary["completed_folds"] == 5
            and summary["query_count"] == 107 and len(summary["folds"]) == 5,
            "Expected five complete folds and 107 queries")
    require(summary["training_performed"] is False and summary["independent_training_runs"] == 0,
            "Incorrect training claim")
    require(summary["model"] == model, "Summary model identity differs")
    require(set(summary["summary"]) == set(summary["out_of_fold_per_query_metrics"]) == {runner.METHOD},
            "Unexpected methods")
    result_folds = {row["provenance"]["fold_index"]: row for row in summary["folds"]}
    require(set(result_folds) == {1, 2, 3, 4, 5}, "Duplicate or missing folds")
    pooled, means = {}, {metric: [] for metric in METRICS}
    for fold in manifest["folds"]:
        index, ids = fold["fold_index"], fold["roles"]["test"]
        actual = result_folds[index]
        provenance = {"protocol": runner.PROTOCOL, "run_id": manifest["run_id"],
                      "fold_index": index,
                      "split_manifest_sha256": manifest["reference_split_sha256"][str(index)],
                      "model_files_sha256": model["files_sha256"], "training_seed": None}
        require(actual["provenance"] == provenance and actual["test_query_ids"] == ids
                and actual["training_performed"] is False, "Fold identity differs")
        subset = {qid: groups[qid] for qid in ids}
        metrics, rows = cv.calibration.measure(cache["scores"], subset)
        compare_tree(actual["methods"], {runner.METHOD: {
            "test_metrics": metrics, "test_per_query_metrics": rows}}, f"fold{index}")
        require(not set(pooled) & set(rows), "Repeated out-of-fold query")
        for qid, row in rows.items():
            for metric, value in independent[qid].items():
                close(row[metric], value, f"independent/{qid}/{metric}")
        pooled.update(rows)
        for metric in METRICS:
            means[metric].append(statistics.mean(independent[qid][metric] for qid in ids))
    require(set(pooled) == set(groups), "Incomplete out-of-fold query coverage")
    compare_tree(summary["out_of_fold_per_query_metrics"][runner.METHOD], pooled, "pooled")
    recomputed = {}
    for metric in METRICS:
        recomputed[metric] = {
            "fold_mean": statistics.mean(means[metric]), "fold_std": statistics.stdev(means[metric]),
            "pooled_query_mean": statistics.mean(row[metric] for row in independent.values())}
    compare_tree(summary["summary"][runner.METHOD], recomputed, "summary")
    return recomputed


def audit(args):
    documents = {name: read(args.results_dir / name) for name in FILES}
    manifest, summary = documents["manifest.json"], documents["summary.json"]
    cache, marker = documents["score_cache.json"], documents["scoring_complete.json"]
    data, model = documents["data_preflight.json"], documents["model_record.json"]
    smoke = documents["model_preflight.json"]
    require(manifest["run_id"] == cv.object_hash(
        {key: value for key, value in manifest.items() if key != "run_id"}), "Run content hash differs")
    require(manifest["protocol"] == runner.PROTOCOL, "Unexpected protocol")
    groups, original, _ = cv.load_inputs(args.data_dir)
    ref, splits = runner.locked.read_reference(
        RELEASE / "reference_manifest.json", RELEASE / "reference_summary.json", groups)
    require(manifest["reference"]["run_id"] == ref["run_id"]
            and manifest["folds"] == ref["folds"], "Reference plan differs")
    require(manifest["reference_split_sha256"] == {str(k): v for k, v in splits.items()},
            "Reference split fingerprints differ")
    transfers = {}
    for name, key in (("reference_manifest.json", "manifest_sha256"),
                      ("reference_summary.json", "summary_sha256")):
        transfers[name] = verified_transfer(RELEASE / name, manifest["reference"][key])
    require(set(manifest["code_sha256"]) == set(runner.CODE_FILES), "Runtime modules differ")
    for name in runner.CODE_FILES:
        transfers[f"code/{name}"] = verified_transfer(RELEASE / name, manifest["code_sha256"][name])
    source_names = {"cases.jsonl", "train_pairs.jsonl", "val_pairs.jsonl",
                    "test_pairs.jsonl", "split_report.json"}
    require(set(manifest["sources"]) == source_names, "Unexpected data source files")
    for name in sorted(source_names - {"split_report.json"}):
        transfers[f"data/{name}"] = verified_transfer(args.data_dir / name, manifest["sources"][name]["sha256"])
    # The local preparation report was regenerated on Windows, unlike the input rows.
    # Keep this provenance limitation separate from the independently checked ranking data.
    name = "split_report.json"
    require(manifest["sources"][name]["sha256"] == ref["sources"][name]["sha256"],
            "Server preparation-report identity differs from the locked reference")
    try:
        transfers[f"data/{name}"] = verified_transfer(args.data_dir / name, manifest["sources"][name]["sha256"])
    except ValueError:
        transfers[f"data/{name}"] = {
            "local_sha256": runner.sha256(args.data_dir / name),
            "recorded_sha256": manifest["sources"][name]["sha256"],
            "match": "not_byte_verified_local_regenerated_report",
            "server_recorded_hash_matches_locked_reference": True,
            "local_candidate_counts_checked_against_actual_pairs": True,
        }
    require(manifest["metric_protocol"] == ref["metric_protocol"]
            and manifest["tie_policy"] == cv.evaluation.SCORE_TIE_POLICY, "Metric protocol differs")
    require(manifest["model_id"] == runner.checkpoint.MODEL_ID
            and manifest["model_revision"] == runner.checkpoint.REVISION
            and manifest["author_code_revision"] == runner.checkpoint.AUTHOR_CODE_REVISION,
            "Model revision differs")
    files = runner.checkpoint.verify_official_files(args.local_model_dir)
    require(model["run_id"] == manifest["run_id"] and model["model_id"] == manifest["model_id"]
            and model["revision"] == manifest["model_revision"] and model["files"] == files
            and model["files_sha256"] == cv.object_hash(files), "Model record differs from pinned files")
    fold_hashes = effective_fold_hashes(manifest, groups, original, args.data_dir / "cases.jsonl")
    texts = runner.raw_texts(args.data_dir / "cases.jsonl", groups)
    expected_data = {"run_id": manifest["run_id"], "data_and_roles_verified": True,
                     "query_count": len(groups), "pair_count": sum(map(len, groups.values())),
                     "unique_case_count": len(texts), "raw_text_sha256": cv.object_hash(texts),
                     "training_performed": False, "model_loaded": False, "gpu_checked": False}
    require(data == expected_data and data["query_count"] == manifest["query_count"] == 107
            and data["pair_count"] == manifest["pair_count"] == 10718
            and len(texts) == 9195, "Data/text preflight mismatch")
    identity = {"run_id": manifest["run_id"], "model_files_sha256": model["files_sha256"],
                "raw_text_sha256": data["raw_text_sha256"]}
    require(marker["identity"] == identity and smoke["identity"] == identity, "Identity mismatch")
    require(marker["sha256"] == summary["artifact_sha256"]["score_cache.json"], "Cache markers differ")
    transfers["score_cache.json"] = verified_transfer(args.results_dir / "score_cache.json", marker["sha256"])
    independent = verify_cache(cache, identity, groups)
    inference = cache["inference"]
    for record in (inference, smoke):
        loading = record["model_loading"]
        require(loading["encoder_weights_complete"] is True and not loading["missing_keys"],
                "Encoder weights missing")
        runner.checkpoint.audit_loading_info({
            "missing_keys": loading["missing_keys"], "unexpected_keys": loading["unused_pretraining_keys"]})
        require(record["training_performed"] is False and record["embedding_dimension"] == 768
                and record["zero_or_nonfinite_vectors"] is False and record["max_encoded_tokens"] <= 512,
                "Invalid inference record")
        for key in ("load_seconds", "encode_seconds"):
            require(math.isfinite(record[key]) and record[key] >= 0, "Invalid elapsed time")
    require(inference["encoded_case_count"] == len(texts)
            and inference["case_ids_sha256"] == cv.object_hash(list(texts)), "Encoded case coverage differs")
    require(smoke["encoded_case_count"] == len(smoke["sample_case_ids"]) == 8
            and len(set(smoke["sample_case_ids"])) == 8
            and set(smoke["sample_case_ids"]) <= set(texts)
            and smoke["case_ids_sha256"] == cv.object_hash(smoke["sample_case_ids"])
            and smoke["full_evaluation_performed"] is False, "Smoke record differs")
    recomputed = audit_metrics(summary, manifest, cache, model, groups, independent)
    target = read(args.lexical_summary)
    target_folds = audit_summary(target)
    for fold in manifest["folds"]:
        current = target_folds[fold["fold_index"]]
        require(current["provenance"]["split_manifest_sha256"] == fold_hashes[str(fold["fold_index"])]
                and current["test_query_ids"] == fold["roles"]["test"], "LexiCal paired split differs")
        for qid in fold["roles"]["test"]:
            require(current["methods"][TARGET]["test_per_query_metrics"][qid]["candidate_count"]
                    == len(groups[qid]), "LexiCal candidate count differs")
    return {
        "audit_passed": True, "run_id": manifest["run_id"],
        "all_source_files_byte_verified": all(
            row["match"] in ("exact_bytes", "CRLF_to_LF_only") for row in transfers.values()),
        "scope": "Recomputed metrics from cached scores, pinned local model-file verification, "
                 "recorded runtime and reconstructed effective fold data; no model re-inference.",
        "no_training_or_significance_test_performed": True,
        "query_count": len(groups), "pair_count": data["pair_count"], "unique_case_count": len(texts),
        "candidate_case_count": len({cid for items in groups.values() for cid, _, _ in items}),
        "input_sha256": {name: runner.sha256(args.results_dir / name) for name in FILES},
        "lexical_summary_sha256": runner.sha256(args.lexical_summary),
        "lexical_run_id": target["run_id"], "locked_reference_run_id": ref["run_id"],
        "reference_and_current_lexical_have_identical_effective_fold_data": True,
        "file_checks": transfers, "effective_fold_sha256": fold_hashes,
        "recomputed_metrics": recomputed,
        "lexical_metrics": target["summary"][TARGET],
        "sailer_minus_lexical": {m: recomputed[m]["fold_mean"] - target["summary"][TARGET][m]["fold_mean"]
                               for m in METRICS},
        "inference_record": inference,
        "exact_score_tie_queries": sum(len(set(scores.values())) < len(scores)
                                       for scores in cache["scores"].values()),
        "uncertainty": "Sample SD across the five fixed test folds; not seed SD or a confidence interval",
        "limitations": [
            "The local preparation report may be regenerated; see file_checks. All four "
            "actual case/pair files and effective folds are verified independently.",
            "Public pretraining corpus overlap is not independently excluded.",
            "Zero-shot raw_text input differs from supervised metadata-aware baselines.",
            "Recorded encoder/scoring times do not include all data audit, I/O and metric computation.",
            "This audit does not test significance or establish equivalence.",
        ],
        "audit_code_sha256": runner.sha256(Path(__file__)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--local_model_dir", type=Path, required=True)
    parser.add_argument("--lexical_summary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), "Refusing to overwrite an audit")
    report = audit(args)
    cv.save_json(args.output, report)
    print("PASS: input identities, complete candidate pools, effective folds and all recorded metrics.")
    for metric, row in report["recomputed_metrics"].items():
        print(f"{metric}: {row['fold_mean']:.9f} +/- {row['fold_std']:.9f}; "
              f"SAILER - LexiCal = {report['sailer_minus_lexical'][metric]:+.9f}")
    print("Inference seconds:", report["inference_record"]["encode_seconds"])
    print("Audit:", args.output)


if __name__ == "__main__":
    main()
