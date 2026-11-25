"""Evaluate three fixed SAILER/label fusion families from audited local caches."""

from __future__ import annotations

import argparse
import platform
import statistics
import sys
import time
from pathlib import Path

import analyze_sailer_statistics as sources


audit = sources.audit
cv, read, require = audit.cv, audit.read, audit.require
METRICS = audit.METRICS
EXPERTS = ("sailer", "charge", "lse")
FAMILIES = {
    "sailer_charge": ("sailer", "charge"),
    "sailer_lse": ("sailer", "lse"),
    "sailer_charge_lse": ("sailer", "charge", "lse"),
}
LABELS = {
    "sailer": "SAILER",
    "sailer_charge": "SAILER + Charge",
    "sailer_lse": "SAILER + LSE",
    "sailer_charge_lse": "SAILER + Charge + LSE",
}
STEP, METRIC = 0.05, "ndcg@10"
ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "\u5f85\u6838\u67e5\u7ed3\u679c"


def experiment_plan():
    return {
        "experiment": "SAILER legal-label evidence extension",
        "status": "Exploratory extension proposed after inspecting the SAILER baseline "
                  "comparison; not a preregistered or independent confirmatory evaluation.",
        "methods": list(LABELS),
        "families": {name: list(experts) for name, experts in FAMILIES.items()},
        "scope": "All three families reported separately; no best-on-test method alias; "
                 "does not replace or rename original LexiCal.",
        "splits": "Original five outer folds; 10 calibration queries per fold, disjoint "
                  "from that fold's LSE training, early stopping and test queries.",
        "calibration_metric": METRIC,
        "weight_step": STEP,
        "grid_counts": {"sailer_charge": 21, "sailer_lse": 21, "sailer_charge_lse": 231},
        "weights": "Nonnegative simplex grid including zero/one endpoints; SAILER is "
                   "allowed a zero selected weight and all effective zeros are reported.",
        "normalization": "Per-query minmax over the supplied candidate pool; a score "
                         "range <= 1e-12 becomes zero, matching the existing evaluation.",
        "grid_ties": "First exact maximum in ascending SAILER weight, then ascending "
                     "Charge weight for three experts; inherited grid/arithmetic.",
        "ranking_ties": cv.evaluation.SCORE_TIE_POLICY,
        "test_for_weight_selection": False,
        "calibration_barrier": "All five selections saved and hashed before computing "
                               "any new fusion test metrics.",
        "metrics": list(METRICS),
        "metric_protocol": {"map": "relevance > 0", "ndcg_gain": "2**relevance - 1"},
        "uncertainty": "Mean and sample SD of five outer-fold means, not training-seed "
                       "SD or standard error; also report pooled query means.",
        "new_training": False,
        "statistical_tests": "None in this descriptive extension; no significance claim.",
        "limitations": [
            "One existing LSE training seed; no retraining uncertainty estimated.",
            "SAILER is frozen zero-shot; fusion adds target-data-trained LSE and/or "
            "charge metadata. This is not a matched-information architecture ablation.",
            "The same small calibration sets are reused; no new independent test set.",
            "Public SAILER pretraining overlap is not independently excluded.",
            "Given candidate-pool ranking, not full-corpus retrieval.",
            "Source audit verified actual case/pair content, including CRLF-to-LF "
            "transfers; the regenerated preparation report is not byte-identical.",
        ],
    }


def validate_old_cache(cache, result, groups):
    expected = {
        "provenance": result["provenance"],
        "checkpoint_sha256": result["training"]["checkpoint_sha256"],
    }
    require(cache["identity"] == expected, "Evidence cache/model identity mismatch")
    require(set(cache["scores"]) == {"bm25", "tfidf", "charge", "lse"},
            "Unexpected original expert set")
    cv.validate_scores(cache["scores"], groups, ("bm25", "tfidf", "charge", "lse"))


def read_evidence(target, manifest, sailer_cache, evidence_dir, hashes):
    groups = {
        q: [(r["candidate_id"], r["label"], r["relevance"]) for r in rows]
        for q, rows in sailer_cache["qrels"].items()
    }
    cv.validate_folds(manifest["folds"], set(groups))
    require([f["fold_index"] for f in manifest["folds"]] == list(range(1, 6)),
            "Unexpected fold order")
    target_folds = {r["provenance"]["fold_index"]: r for r in target["folds"]}
    bundles = []
    for fold in manifest["folds"]:
        index, roles = fold["fold_index"], fold["roles"]
        result = target_folds[index]
        require(len(roles["calibration"]) == len(roles["early_stop"]) == 10,
                "Changed calibration or early-stopping query count")
        require(result["test_query_ids"] == roles["test"]
                and result["provenance"]["split_manifest_sha256"]
                == manifest["reference_split_sha256"][str(index)], "Fold pairing mismatch")
        directory = evidence_dir / f"fold_{index}"
        documents = {}
        for name in ("calibration.json", "calibration_scores.json", "test_scores.json"):
            path = directory / name
            digest = cv.calibration.sha256(path)
            require(digest == result["artifact_sha256"][name], f"Changed evidence cache: {path}")
            hashes[f"evidence/fold_{index}/{name}"] = digest
            documents[name] = read(path)
        old = documents["calibration.json"]
        require(old["identity"] == {
            **documents["calibration_scores.json"]["identity"],
            "calibration_scores_sha256": result["artifact_sha256"]["calibration_scores.json"],
        }, "Original calibration identity mismatch")
        require(old["selection"]["uses_test_results"] is False
                and old["selection"]["metric"] == METRIC
                and old["selection"]["selected_method"] == result["selected_method"],
                "Original selection metadata mismatch")
        bundle = {"fold_index": index, "roles": roles, "lse_provenance": result["provenance"],
                  "lse_checkpoint_sha256": result["training"]["checkpoint_sha256"]}
        for split in ("calibration", "test"):
            subset = {q: groups[q] for q in roles[split]}
            cache = documents[f"{split}_scores.json"]
            validate_old_cache(cache, result, subset)
            reproduced = cv.evaluate_frozen(old["selection"], cache["scores"], subset)
            references = result["methods"] if split == "test" else old["selection"]["methods"]
            for name, expected in references.items():
                key = "test_metrics" if split == "test" else "val_metrics"
                audit.compare_tree(reproduced[name]["test_metrics"], expected[key],
                                   f"fold{index}/{split}/{name}")
                if split == "test":
                    audit.compare_tree(reproduced[name]["test_per_query_metrics"],
                                       expected["test_per_query_metrics"], f"fold{index}/{name}/rows")
            combined = {
                "sailer": {q: sailer_cache["scores"][q] for q in subset},
                "charge": cache["scores"]["charge"], "lse": cache["scores"]["lse"],
            }
            cv.validate_scores(combined, subset, EXPERTS)
            bundle[split] = {"groups": subset, "scores": combined}
        bundles.append(bundle)
        print(f"Fold {index}: identities/coverage and original metrics verified.", flush=True)
    return bundles


def normalized(scores, groups):
    require(set(scores) == set(EXPERTS), "Unexpected extension expert set")
    cv.validate_scores(scores, groups, EXPERTS)
    return {name: cv.evaluation.minmax_normalize_scores(scores[name], groups) for name in EXPERTS}


def calibrate(scores, groups):
    """Only calibration queries/scores/qrels enter model selection."""
    norms = normalized(scores, groups)
    baseline_metrics, baseline_rows = cv.calibration.measure(scores["sailer"], groups)
    methods = {"sailer": {"val_metrics": baseline_metrics, "val_per_query_metrics": baseline_rows}}
    for name, experts in FAMILIES.items():
        grid, best = [], None
        for weights in cv.calibration.weight_grid(experts, STEP):
            fused = cv.calibration.fuse(norms, groups, weights)
            metrics = cv.evaluation.evaluate_score_maps(fused, groups, list(groups))
            row = {"weights": weights, "val_metrics": metrics}
            grid.append(row)
            if best is None or metrics[METRIC] > best["val_metrics"][METRIC]:
                best = row
        require(len(grid) == experiment_plan()["grid_counts"][name], "Unexpected weight grid")
        metrics, rows = cv.calibration.measure(cv.calibration.fuse(norms, groups, best["weights"]), groups)
        audit.compare_tree(metrics, best["val_metrics"], f"{name}/chosen calibration")
        methods[name] = {
            "weights": best["weights"], "val_metrics": metrics, "val_per_query_metrics": rows,
            "validation_grid": grid,
            "exact_best_grid_tie_count": sum(r["val_metrics"][METRIC] == metrics[METRIC] for r in grid),
            "zero_weight_experts": [e for e, w in best["weights"].items() if w == 0],
        }
    return {"calibration_query_ids": list(groups), "metric": METRIC,
            "uses_test_results": False, "methods": methods}


def verify_selection(selection):
    require(selection["uses_test_results"] is False and selection["metric"] == METRIC,
            "Changed calibration policy")
    require(list(selection["methods"]) == list(LABELS), "Missing or unexpected methods")
    for name, experts in FAMILIES.items():
        record = selection["methods"][name]
        expected = list(cv.calibration.weight_grid(experts, STEP))
        require([r["weights"] for r in record["validation_grid"]] == expected,
                "Changed validation grid")
        best = max(record["validation_grid"], key=lambda r: r["val_metrics"][METRIC])
        require(record["weights"] == best["weights"], "Frozen weights are not first validation maximum")
        audit.compare_tree(record["val_metrics"], best["val_metrics"], "frozen calibration metric")
        require(record["zero_weight_experts"] == [e for e, w in best["weights"].items() if w == 0],
                "Incorrect zero-weight record")


def evaluate_frozen(selection, scores, groups):
    verify_selection(selection)
    require(not set(selection["calibration_query_ids"]) & set(groups),
            "Calibration and test queries overlap")
    norms = normalized(scores, groups)
    results = {}
    for name, choice in selection["methods"].items():
        values = (scores["sailer"] if name == "sailer"
                  else cv.calibration.fuse(norms, groups, choice["weights"]))
        metrics, rows = cv.calibration.measure(values, groups)
        for qid, items in groups.items():
            independent = audit.independent_metrics(values[qid], items)
            for metric, value in independent.items():
                audit.close(rows[qid][metric], value, f"independent/{name}/{qid}/{metric}")
        results[name] = {"test_metrics": metrics, "test_per_query_metrics": rows,
                         "test_scores": values}
    return results


def freeze_selections(bundles, output, plan_hash):
    paths = []
    for bundle in bundles:
        index = bundle["fold_index"]
        split = bundle["calibration"]
        selection = calibrate(split["scores"], split["groups"])
        verify_selection(selection)
        record = {
            "fold_index": index, "plan_sha256": plan_hash,
            "lse_provenance": bundle["lse_provenance"],
            "lse_checkpoint_sha256": bundle["lse_checkpoint_sha256"],
            "selection": selection,
        }
        path = output / f"fold_{index}_calibration.json"
        cv.save_json(path, record)
        paths.append(path)
        weights = {name: selection["methods"][name]["weights"] for name in FAMILIES}
        print(f"Fold {index}: calibration frozen: {weights}", flush=True)
    marker = {"plan_sha256": plan_hash, "all_calibration_completed_before_extension_test": True,
              "sha256": {path.name: cv.calibration.sha256(path) for path in paths}}
    cv.save_json(output / "calibration_complete.json", marker)
    return marker


def evaluate_all(bundles, baseline, output, barrier):
    require(read(output / "calibration_complete.json") == barrier, "Calibration barrier changed")
    require(barrier["all_calibration_completed_before_extension_test"] is True
            and set(barrier["sha256"]) == {f"fold_{i}_calibration.json" for i in range(1, 6)},
            "Incomplete calibration barrier")
    records = {}
    for name, digest in barrier["sha256"].items():
        require(cv.calibration.sha256(output / name) == digest, "Frozen selection file changed")
        record = read(output / name)
        require(record["plan_sha256"] == barrier["plan_sha256"], "Calibration plan hash mismatch")
        records[record["fold_index"]] = record
    folds, pooled = [], {name: {} for name in LABELS}
    for bundle in bundles:
        index, split = bundle["fold_index"], bundle["test"]
        record = records[index]
        require(record["lse_provenance"] == bundle["lse_provenance"]
                and record["lse_checkpoint_sha256"] == bundle["lse_checkpoint_sha256"]
                and record["selection"]["calibration_query_ids"] == bundle["roles"]["calibration"],
                "Frozen fold identity mismatch")
        methods = evaluate_frozen(record["selection"], split["scores"], split["groups"])
        for qid, values in methods["sailer"]["test_per_query_metrics"].items():
            audit.compare_tree(values, baseline["out_of_fold_per_query_metrics"][sources.BASELINE][qid],
                               f"unchanged SAILER/{qid}")
        path = output / f"fold_{index}_test.json"
        cv.save_json(path, {"fold_index": index, "selection_sha256": barrier["sha256"][
            f"fold_{index}_calibration.json"], "test_query_ids": list(split["groups"]), "methods": methods})
        compact = {}
        for name, values in methods.items():
            require(not set(pooled[name]) & set(values["test_per_query_metrics"]), "Repeated test query")
            pooled[name].update(values["test_per_query_metrics"])
            compact[name] = {"weights": record["selection"]["methods"][name].get("weights"),
                             "test_metrics": values["test_metrics"]}
        folds.append({"fold_index": index, "test_query_ids": list(split["groups"]),
                      "test_artifact_sha256": cv.calibration.sha256(path), "methods": compact})
        print(f"Fold {index}: frozen test evaluation and independent metrics verified.", flush=True)
    reference_ids = set(baseline["out_of_fold_per_query_metrics"][sources.BASELINE])
    require(all(set(rows) == reference_ids and len(rows) == 107 for rows in pooled.values()),
            "Incomplete test query coverage")
    summary = {
        name: {metric: {
            "fold_mean": statistics.mean(f["methods"][name]["test_metrics"][metric] for f in folds),
            "fold_std": statistics.stdev(f["methods"][name]["test_metrics"][metric] for f in folds),
            "pooled_query_mean": statistics.mean(r[metric] for r in pooled[name].values()),
        } for metric in METRICS}
        for name in LABELS
    }
    audit.compare_tree(summary["sailer"], baseline["summary"][sources.BASELINE], "SAILER summary")
    differences = {
        name: {metric: {
            "delta_fold_mean": summary[name][metric]["fold_mean"] - summary["sailer"][metric]["fold_mean"],
            "relative_change_percent": 100 * (
                summary[name][metric]["fold_mean"] / summary["sailer"][metric]["fold_mean"] - 1),
            "query_wins": sum(pooled[name][q][metric] - pooled["sailer"][q][metric] > 1e-12 for q in reference_ids),
            "query_ties": sum(abs(pooled[name][q][metric] - pooled["sailer"][q][metric]) <= 1e-12 for q in reference_ids),
            "query_losses": sum(pooled[name][q][metric] - pooled["sailer"][q][metric] < -1e-12 for q in reference_ids),
        } for metric in METRICS}
        for name in FAMILIES
    }
    return {"summary": summary, "folds": folds, "out_of_fold_per_query_metrics": pooled,
            "descriptive_differences_vs_sailer": differences}


def write_table(output, result):
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Label evidence on SAILER (LeCaRD).}",
        r"\label{tab:sailer_label_extension}", r"\scriptsize",
        r"\setlength{\tabcolsep}{2pt}", r"\begin{tabular}{@{}lcccc@{}}", r"\toprule",
        r"Method & MAP & N@10 & N@20 & N@30 \\", r"\midrule",
    ]
    for name, label in LABELS.items():
        values = result["summary"][name]
        lines.append(label + " & " + " & ".join(
            f"${values[m]['fold_mean']:.4f}\\pm{values[m]['fold_std']:.4f}$" for m in METRICS) + r" \\")
    lines.extend([
        r"\bottomrule", r"\end{tabular}", r"\par\smallskip",
        r"\begin{minipage}{\columnwidth}\scriptsize",
        r"Mean $\pm$ sample SD across five outer folds. N@k: NDCG@k. "
        r"Charge: charge-set Jaccard. Weights are calibrated on 10 held-out queries "
        r"per fold using NDCG@10; all three fusion families are reported. "
        r"This exploratory extension does not replace the original LexiCal.",
        r"\end{minipage}",
        r"\Description{SAILER and three separately validation-calibrated label-evidence "
        r"extensions on the same 107 LeCaRD queries and supplied candidate pools.}",
        r"\end{table}",
    ])
    (output / "table.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lexical_summary", type=Path, default=RESULTS / "summary.json")
    parser.add_argument("--sailer_dir", type=Path, default=RESULTS / "lecard_sailer_20261114_r2")
    parser.add_argument("--source_audit", type=Path, default=RESULTS / "lecard_sailer_audit_20261115/audit.json")
    parser.add_argument("--evidence_dir", type=Path, default=RESULTS / "lecard_cv_calibration")
    parser.add_argument("--output_dir", type=Path, default=RESULTS / "lecard_sailer_evidence_fusion_20261115")
    args = parser.parse_args(argv)
    require(not args.output_dir.exists(), "Refusing to overwrite an existing experiment")
    start = time.perf_counter()
    target, baseline, _, _, hashes, proof = sources.read_inputs(
        args.lexical_summary, args.sailer_dir, args.source_audit)
    manifest, cache = read(args.sailer_dir / "manifest.json"), read(args.sailer_dir / "score_cache.json")
    bundles = read_evidence(target, manifest, cache, args.evidence_dir, hashes)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    plan = experiment_plan()
    plan.update(input_sha256=hashes, source_run_ids={"sailer": baseline["run_id"], "lse": target["run_id"]})
    plan_path = args.output_dir / "experiment_plan.json"
    cv.save_json(plan_path, plan)
    plan_hash = cv.calibration.sha256(plan_path)
    barrier = freeze_selections(bundles, args.output_dir, plan_hash)
    require(cv.calibration.sha256(plan_path) == plan_hash, "Plan changed before evaluation")
    result = evaluate_all(bundles, baseline, args.output_dir, barrier)
    result.update(
        complete=True, query_count=107, completed_folds=5, audit_passed=True,
        experiment_plan=plan, experiment_plan_sha256=plan_hash,
        calibration_barrier_sha256=cv.calibration.sha256(args.output_dir / "calibration_complete.json"),
        input_paths={k: str(v.resolve()) for k, v in vars(args).items() if k != "output_dir"},
        all_source_files_byte_verified=proof["all_source_files_byte_verified"],
        code_sha256={str(Path(m.__file__).resolve()): cv.calibration.sha256(Path(m.__file__))
                     for m in (sys.modules[__name__], sources, audit, cv, cv.calibration, cv.evaluation)},
        software={"python": platform.python_version()}, elapsed_seconds=time.perf_counter() - start,
        training_performed=False, model_inference_performed=False,
    )
    cv.save_json(args.output_dir / "summary.json", result)
    write_table(args.output_dir, result)
    cv.save_json(args.output_dir / "complete.json", {
        "summary_sha256": cv.calibration.sha256(args.output_dir / "summary.json"),
        "table_sha256": cv.calibration.sha256(args.output_dir / "table.tex"),
        "experiment_plan_sha256": plan_hash,
    })
    for name, label in LABELS.items():
        print(label + ": " + "; ".join(
            f"{m}={result['summary'][name][m]['fold_mean']:.6f} +/- "
            f"{result['summary'][name][m]['fold_std']:.6f}" for m in METRICS), flush=True)
    print(f"Elapsed: {result['elapsed_seconds']:.1f}s. Outputs: {args.output_dir}", flush=True)


if __name__ == "__main__":
    main()
