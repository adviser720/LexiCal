"""Recalibrate cached evidence scores on validation, then evaluate frozen choices."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import eval_fusion as evaluation


EXPERTS = ("bm25", "charge", "lse")
MAIN_METRICS = ("map", "ndcg@10", "ndcg@20", "ndcg@30")
SINGLES = {"bm25": "bm25", "charge_jaccard": "charge", "model": "lse"}
FUSIONS = {
    "fusion_bm25_charge_jaccard": ("bm25", "charge"),
    "fusion_bm25_model": ("bm25", "lse"),
    "fusion_bm25_charge_jaccard_model": EXPERTS,
}
WEIGHT_NAMES = {"bm25": "bm25", "charge": "charge_jaccard", "lse": "model"}


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key: {key}")
        result[key] = value
    return result


def read_json(path):
    with Path(path).open(encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique_object)


def load_pairs(path):
    groups = defaultdict(list)
    seen = set()
    with Path(path).open(encoding="utf-8-sig") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            row = json.loads(line, object_pairs_hook=unique_object)
            qid, cid = row["case_id_a"], row["case_id_b"]
            if not isinstance(qid, str) or not isinstance(cid, str) or not qid or not cid:
                raise ValueError(f"Invalid pair IDs at line {line_number}")
            if (qid, cid) in seen:
                raise ValueError(f"Duplicate pair: {qid}/{cid}")
            seen.add((qid, cid))
            rel = float(row["relevance"])
            label = row["label"]
            if not math.isfinite(rel) or rel not in (0, 1, 2, 3):
                raise ValueError(f"Expected relevance in 0..3: {qid}/{cid}")
            if label not in (0, 1) or label != int(rel > 0):
                raise ValueError(f"Binary label does not equal relevance > 0: {qid}/{cid}")
            groups[qid].append((cid, int(label), rel))
    if not groups:
        raise ValueError("Pair file is empty")
    if any(not any(rel > 0 for _, _, rel in items) for items in groups.values()):
        raise ValueError("This audited protocol requires a relevant candidate for each query")
    return dict(groups)


def validate_scores(scores, groups):
    for expert in EXPERTS:
        if expert not in scores or set(scores[expert]) != set(groups):
            raise ValueError(f"Query coverage mismatch: {expert}")
        for qid, items in groups.items():
            expected = {cid for cid, _, _ in items}
            if set(scores[expert][qid]) != expected:
                raise ValueError(f"Candidate coverage mismatch: {expert}/{qid}")
            for value in scores[expert][qid].values():
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"Score must be numeric: {expert}/{qid}")
                if not math.isfinite(value):
                    raise ValueError(f"Score must be finite: {expert}/{qid}")


def validate_split_ids(cache, groups):
    query_sets = {name: set(value) for name, value in groups.items()}
    if "train" in cache["splits"]:
        train = cache["splits"]["train"]
        for expert in EXPERTS:
            if expert not in train:
                raise ValueError(f"Train cache is missing expert {expert}")
        query_sets["train"] = set(train["bm25"])
        if any(set(train[expert]) != query_sets["train"] for expert in EXPERTS):
            raise ValueError("Train experts have different query IDs")
    names = list(query_sets)
    for index, left in enumerate(names):
        for right in names[index + 1:]:
            if query_sets[left] & query_sets[right]:
                raise ValueError(f"Query overlap: {left}/{right}")
    return {name: len(ids) for name, ids in query_sets.items()}


def normalized_scores(scores, groups):
    return {
        expert: evaluation.minmax_normalize_scores(scores[expert], groups)
        for expert in EXPERTS
    }


def weight_grid(experts, step):
    alphas = evaluation.generate_alphas(step)
    if len(experts) == 2:
        for alpha in alphas:
            yield {experts[0]: alpha, experts[1]: round(1.0 - alpha, 6)}
    else:
        for first in alphas:
            for second in alphas:
                if first + second <= 1.0 + 1e-9:
                    yield {
                        experts[0]: first,
                        experts[1]: second,
                        experts[2]: round(1.0 - first - second, 6),
                    }


def fuse(norms, groups, weights):
    # Keep the same score arithmetic as the original experiment.
    experts = tuple(weights)
    if len(experts) == 2:
        return evaluation.fuse_score_maps(
            norms[experts[0]], norms[experts[1]], groups, weights[experts[0]]
        )
    return evaluation.fuse_three_score_maps(
        norms[experts[0]], norms[experts[1]], norms[experts[2]],
        groups, weights[experts[0]], weights[experts[1]],
    )


def measure(scores, groups):
    per_query = evaluation.evaluate_score_maps_per_query(scores, groups, list(groups))
    if not per_query:
        raise ValueError("No valid queries")
    keys = next(iter(per_query.values()))
    metrics = {
        key: sum(row[key] for row in per_query.values()) / len(per_query)
        for key in keys if key != "candidate_count"
    }
    metrics["valid_query_count"] = len(per_query)
    metrics["avg_candidates_per_query"] = (
        sum(row["candidate_count"] for row in per_query.values()) / len(per_query)
    )
    return metrics, per_query


def calibrate(val_scores, val_groups, step=0.05, metric="ndcg@10"):
    """Selection has no test-score or test-label arguments."""
    if not math.isfinite(step) or not 0 < step <= 1:
        raise ValueError("alpha_step must be finite and in (0, 1]")
    if metric not in MAIN_METRICS:
        raise ValueError(f"Unsupported calibration metric: {metric}")
    validate_scores(val_scores, val_groups)
    norms = normalized_scores(val_scores, val_groups)
    methods = {}
    for name, expert in SINGLES.items():
        metrics, per_query = measure(val_scores[expert], val_groups)
        methods[name] = {"val_metrics": metrics, "val_per_query_metrics": per_query}
    for name, experts in FUSIONS.items():
        curve = []
        best = None
        for weights in weight_grid(experts, step):
            scores = fuse(norms, val_groups, weights)
            metrics = evaluation.evaluate_score_maps(scores, val_groups, list(val_groups))
            entry = {"weights": weights, "val_metrics": metrics}
            curve.append(entry)
            if best is None or metrics[metric] > best["val_metrics"][metric]:
                best = entry
        best_scores = fuse(norms, val_groups, best["weights"])
        best_metrics, per_query = measure(best_scores, val_groups)
        methods[name] = {
            "cache_weights": best["weights"],
            "best_weights": {WEIGHT_NAMES[key]: value for key, value in best["weights"].items()},
            "best_val_metric": metric,
            "best_val_metric_value": best_metrics[metric],
            "val_metrics": best_metrics,
            "val_per_query_metrics": per_query,
            "score_normalization": "per-query minmax",
            "validation_grid": curve,
            "exact_best_grid_tie_count": sum(
                entry["val_metrics"][metric] == best["val_metrics"][metric] for entry in curve
            ),
        }
        if len(experts) == 2:
            methods[name]["best_alpha"] = best["weights"][experts[0]]
    selected = max(methods, key=lambda name: methods[name]["val_metrics"][metric])
    return methods, {
        "method": selected,
        "metric": metric,
        "val_metric_value": methods[selected]["val_metrics"][metric],
        "scope": "BM25, Charge-Jaccard, LSE and the three specified BM25 fusion families only",
        "configuration_tie_rule": "first maximum in deterministic grid/method order",
        "uses_test_results": False,
    }


def evaluate_frozen_choices(methods, test_scores, test_groups):
    validate_scores(test_scores, test_groups)
    norms = normalized_scores(test_scores, test_groups)
    for name, result in methods.items():
        scores = (
            test_scores[SINGLES[name]] if name in SINGLES
            else fuse(norms, test_groups, result["cache_weights"])
        )
        metrics, per_query = measure(scores, test_groups)
        result["test_metrics"] = metrics
        result["test_per_query_metrics"] = per_query


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_summary(groups):
    return {
        "queries": len(groups),
        "pairs": sum(len(items) for items in groups.values()),
        "relevance_counts": dict(Counter(
            int(rel) for items in groups.values() for _, _, rel in items
        )),
        "query_ids": sorted(groups, key=evaluation.candidate_id_sort_key),
    }


def historical_comparison(methods, historical):
    comparisons = {}
    for name, result in methods.items():
        if name not in historical:
            continue
        old = historical[name]
        if set(old.get("test_per_query_metrics", {})) != set(result["test_per_query_metrics"]):
            raise ValueError(f"Historical test query coverage mismatch: {name}")
        for qid, row in result["test_per_query_metrics"].items():
            if old["test_per_query_metrics"][qid]["candidate_count"] != row["candidate_count"]:
                raise ValueError(f"Historical candidate count mismatch: {name}/{qid}")
        comparisons[name] = {
            "historical_best_weights": old.get("best_weights"),
            "historical_best_alpha": old.get("best_alpha"),
            "test_metrics": {
                metric: {
                    "historical": old["test_metrics"][metric],
                    "corrected": result["test_metrics"][metric],
                    "delta": result["test_metrics"][metric] - old["test_metrics"][metric],
                }
                for metric in MAIN_METRICS
            },
        }
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--score_cache", type=Path, required=True)
    parser.add_argument("--val_pairs", type=Path, required=True)
    parser.add_argument("--test_pairs", type=Path, required=True)
    parser.add_argument("--historical_results", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--alpha_step", type=float, default=0.05)
    parser.add_argument("--fusion_metric", choices=MAIN_METRICS, default="ndcg@10")
    args = parser.parse_args()
    inputs = {
        "score_cache": args.score_cache,
        "val_pairs": args.val_pairs,
        "test_pairs": args.test_pairs,
    }
    if args.historical_results:
        inputs["historical_results"] = args.historical_results
    inputs["evaluator"] = Path(evaluation.__file__)
    inputs["recalibration_script"] = Path(__file__)
    if args.output.exists() or args.output.resolve() in {path.resolve() for path in inputs.values()}:
        parser.error("Refusing to overwrite an existing file; choose a new output path")
    sources = {key: {"filename": path.name, "sha256": sha256(path)} for key, path in inputs.items()}
    cache = read_json(args.score_cache)
    groups = {split: load_pairs(getattr(args, f"{split}_pairs")) for split in ("val", "test")}
    split_ids = validate_split_ids(cache, groups)
    for split in groups:
        validate_scores(cache["splits"][split], groups[split])
    print("Calibrating on validation only; no training or encoder inference.", flush=True)
    methods, selection = calibrate(
        cache["splits"]["val"], groups["val"], args.alpha_step, args.fusion_metric
    )
    print(f"Frozen validation choice: {selection['method']}", flush=True)
    evaluate_frozen_choices(methods, cache["splits"]["test"], groups["test"])
    report = {
        "mode": "cached_recalibration",
        "metadata": {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "sources": sources,
            "tie_policy": evaluation.SCORE_TIE_POLICY,
            "tie_equality": "exact float equality, no rounding before ranking",
            "official_tie_policy_claimed": False,
            "metric_protocol": {
                "map_relevance": "relevance > 0",
                "ndcg_gain": "2**relevance - 1",
                "ndcg_discount": "log2(rank + 1), rank starts at 1",
                "aggregation": "arithmetic query mean",
                "changed_from_historical": "score-tie order only",
            },
            "alpha_step": args.alpha_step,
            "split_query_counts": split_ids,
            "cached_query_sets_disjoint": True,
            "checkpoint_training_isolation_verified": False,
            "test_evaluations": "one frozen configuration per reported method; no test grid",
            "uncertainty": "point estimates only; no new seed or interval experiment",
            "limitations": [
                "No TF-IDF, Dense Retriever or Cross-Encoder scores in this cache.",
                "Lexical backbone selection is not rerun.",
                "Cache provenance does not establish checkpoint training isolation.",
                "This is candidate-pool ranking, not full-corpus retrieval.",
            ],
        },
        "splits": {split: split_summary(value) for split, value in groups.items()},
        "selection": selection,
        **methods,
    }
    if args.historical_results:
        report["comparison_to_historical"] = historical_comparison(
            methods, read_json(args.historical_results)
        )
    for key, path in inputs.items():
        if sources[key]["sha256"] != sha256(path):
            raise RuntimeError(f"Input changed during evaluation: {key}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")
    for name, result in methods.items():
        values = "  ".join(f"{metric}={result['test_metrics'][metric]:.6f}" for metric in MAIN_METRICS)
        print(f"{name}: {values}", flush=True)
        if "best_weights" in result:
            print(f"  weights={result['best_weights']}", flush=True)
    print(f"Saved: {args.output}", flush=True)


if __name__ == "__main__":
    main()
