"""Check frozen lexical score reconstruction before any GPU cost benchmark."""

from __future__ import annotations

import argparse
import contextlib
import io
import math
from pathlib import Path
import sys

import run_lecard_cost_benchmark as benchmark


HERE = Path(__file__).resolve().parent


def compare_maps(actual, expected, tolerance=1e-12):
    benchmark.require(set(actual) == set(expected), "Query coverage differs")
    differences = []
    for qid, rows in expected.items():
        benchmark.require(set(actual[qid]) == set(rows), f"Candidate coverage differs: {qid}")
        for cid, value in rows.items():
            score = actual[qid][cid]
            benchmark.require(math.isfinite(score) and math.isfinite(value), "Nonfinite lexical score")
            differences.append({
                "query_id": qid, "candidate_id": cid, "reconstructed": score,
                "frozen": value, "absolute_difference": abs(score - value),
            })
    benchmark.require(bool(differences), "No scores to compare")
    failures = [row for row in differences if row["absolute_difference"] > tolerance]
    return {
        "passed": not failures, "tolerance": tolerance,
        "query_count": len(expected), "pair_count": len(differences),
        "mismatch_count": len(failures),
        "max_absolute_difference": max(row["absolute_difference"] for row in differences),
        "largest_differences": sorted(differences,
                                      key=lambda row: (-row["absolute_difference"],
                                                       row["query_id"], row["candidate_id"]))[:10],
    }


def verify_package():
    marker = benchmark.read(HERE / "lexical_preflight_package.json")
    for name, digest in marker["file_sha256"].items():
        benchmark.require(benchmark.sha(HERE / name) == digest, f"Preflight package changed: {name}")
    return benchmark.verify_package()[0]


def check_inputs(args, reference):
    hashes = {}
    names = ("manifest.json", "summary.json")
    names += tuple(f"fold_{i}/{name}" for i in range(1, 6)
                   for name in ("test_pairs.jsonl", "test_scores.json", "calibration.json"))
    for name in names:
        path = args.run_dir / name
        digest = benchmark.sha(path)
        benchmark.require(digest == reference["run_files"][name], f"Wrong frozen run file: {path}")
        hashes[str(path.resolve())] = digest
    for name, expected in reference["data_files"].items():
        path = args.data_dir / name
        digest = benchmark.sha(path)
        benchmark.require(digest == expected, f"Original server data hash differs: {path}")
        hashes[str(path.resolve())] = digest
    return hashes


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run_dir", type=Path, required=True)
    parser.add_argument("--data_dir", type=Path, required=True)
    parser.add_argument("--output_dir", type=Path, required=True)
    args = parser.parse_args(argv)
    benchmark.require(not args.output_dir.exists(), "Use a new preflight output directory")
    for root in (args.run_dir, args.data_dir):
        benchmark.require(not args.output_dir.resolve().is_relative_to(root.resolve()),
                          "Output must be outside the original data and run")
    reference = verify_package()
    hashes = check_inputs(args, reference)
    import numpy as np
    import sklearn
    import run_lecard_nested_cv as cv
    from threadpoolctl import threadpool_info, threadpool_limits
    versions = benchmark.software()
    versions["actual_numpy_version"] = np.__version__
    versions["actual_sklearn_version"] = sklearn.__version__
    versions["python_executable"] = sys.executable
    print(f"Python={versions['python']}; NumPy={np.__version__}; "
          f"scikit-learn={sklearn.__version__}", flush=True)
    texts, charges = {}, {}
    for row in cv.case_rows(args.data_dir / "cases.jsonl"):
        cid = row["case_id"]
        benchmark.require(cid not in texts, f"Duplicate case: {cid}")
        texts[cid] = (row["raw_text"] if reference["lexical_text_mode"] == "raw_text"
                      else cv.evaluation.build_case_text(row))
        charges[cid] = cv.evaluation.extract_charge_set(row)
    print(f"Cases={len(texts)}; global candidate corpus="
          f"{len(reference['lexical_candidate_ids'])}; reconstructing lexical scores...", flush=True)
    checks = []
    with threadpool_limits(limits=1):
        index = benchmark.LexicalIndex(texts, reference["lexical_candidate_ids"])
        for fold in reference["folds"]:
            base = args.run_dir / f"fold_{fold['index']}"
            groups = cv.calibration.load_pairs(base / "test_pairs.jsonl")
            frozen = benchmark.read(base / "test_scores.json")["scores"]
            check = {
                "fold_index": fold["index"],
                "tfidf": compare_maps(index.score(groups), frozen["tfidf"]),
                "charge": compare_maps(cv.evaluation.build_charge_scores(
                    groups, list(groups), charges, "jaccard"), frozen["charge"]),
            }
            checks.append(check)
            print(f"Fold {fold['index']}: TF-IDF mismatches={check['tfidf']['mismatch_count']}, "
                  f"max_diff={check['tfidf']['max_absolute_difference']:.12g}; "
                  f"Charge mismatches={check['charge']['mismatch_count']}", flush=True)
        versions["threadpools"] = threadpool_info()
    configuration = io.StringIO()
    with contextlib.redirect_stdout(configuration):
        np.show_config()
    versions["numpy_build_configuration"] = configuration.getvalue()
    for path, digest in hashes.items():
        benchmark.require(benchmark.sha(path) == digest, f"Source changed during preflight: {path}")
    state = {"candidate_ids": index.ids,
             "vocabulary": {term: int(position) for term, position in index.vectorizer.vocabulary_.items()},
             "idf": index.vectorizer.idf_.tolist(),
             "params": {"analyzer": "char", "ngram_range": [2, 2],
                        "max_features": 50000, "sublinear_tf": True}}
    passed = all(check[method]["passed"] for check in checks for method in ("tfidf", "charge"))
    report = {
        "diagnostic_complete": True, "lexical_reproduction_passed": passed,
        "ready_for_gpu_model_precheck": passed, "benchmark_complete": False,
        "model_loaded": False, "gpu_checked": False, "training_performed": False,
        "ranking_evaluation_performed": False,
        "reference_sha256": benchmark.sha(HERE / "reference.json"), "input_sha256": hashes,
        "preflight_package_sha256": benchmark.sha(HERE / "lexical_preflight_package.json"),
        "lexical_text_mode": reference["lexical_text_mode"], "case_count": len(texts),
        "global_candidate_count": len(index.ids), "feature_count": len(index.vectorizer.vocabulary_),
        "checks": checks, "software": versions, "sources_unchanged": True,
        "vocabulary_object_sha256": benchmark.object_hash(state["vocabulary"]),
        "idf_object_sha256": benchmark.object_hash(state["idf"]),
        "scope": "CPU score reconstruction diagnostic, not timing, new ranking results or parameter selection",
    }
    benchmark.save(args.output_dir / "preflight.json", report)
    benchmark.save(args.output_dir / "tfidf_vectorizer_state.json", state)
    benchmark.save(args.output_dir / "complete.json", {
        "diagnostic_complete": True, "lexical_reproduction_passed": passed,
        "benchmark_complete": False,
        "artifact_sha256": {name: benchmark.sha(args.output_dir / name)
                            for name in ("preflight.json", "tfidf_vectorizer_state.json")},
    })
    print(f"Lexical reconstruction {'PASSED' if passed else 'DID NOT MATCH'}. "
          "No GPU/model, training or timing performed.", flush=True)
    print(f"Copy the full diagnostic output for review: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
