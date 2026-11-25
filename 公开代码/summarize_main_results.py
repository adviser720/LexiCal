"""
Summarize one or more fusion result json files into Markdown / CSV tables.

Supports outputs produced by eval_fusion.py in:
1. standard mode
2. k-fold mode

Example:
  python summarize_fusion_results.py \
    --inputs /path/fusion_results_kfold_rawtext.json \
             /path/fusion_results_kfold_v1.json \
             /path/fusion_results_kfold_elements.json \
    --labels raw_text raw_text+charges raw_text+elements \
    --markdown_output /path/fusion_summary.md \
    --csv_output /path/fusion_summary.csv
"""

from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_METRICS = ["p@5", "p@10", "map", "ndcg@10", "ndcg@20", "ndcg@30"]
PAPER_METRICS = ["map", "ndcg@10", "ndcg@20", "ndcg@30"]
LEXICAL_KEYS = [("bm25", "BM25"), ("tfidf", "TF-IDF"), ("dense", "Dense")]
CHARGE_RULE_KEYS = [
    ("charge_exact", "Charge-Exact"),
    ("charge_overlap", "Charge-Overlap"),
    ("charge_jaccard", "Charge-Jaccard"),
]
CHARGE_FUSION_KEYS = [
    ("fusion_tfidf_charge_jaccard", "TF-IDF+Charge-Jaccard"),
    ("fusion_bm25_charge_jaccard", "BM25+Charge-Jaccard"),
    ("fusion_dense_charge_jaccard", "Dense+Charge-Jaccard"),
]
THREE_WAY_FUSION_KEYS = [
    ("fusion_tfidf_charge_jaccard_model", "TF-IDF+Charge-Jaccard+LSE"),
    ("fusion_bm25_charge_jaccard_model", "BM25+Charge-Jaccard+LSE"),
    ("fusion_dense_charge_jaccard_model", "Dense+Charge-Jaccard+LSE"),
]
MODEL_KEYS = [
    ("model", "LSE"),
    ("cross_encoder", "Cross-Encoder"),
    ("fusion_tfidf_model", "TF-IDF+LSE"),
    ("fusion_bm25_model", "BM25+LSE"),
    ("fusion_dense_model", "Dense+LSE"),
]

PAPER_METHOD_ORDER = [
    ("bm25", "BM25"),
    ("tfidf", "TF-IDF"),
    ("dense", "Dense Retriever"),
    ("cross_encoder", "Cross-Encoder"),
    ("model", "LSE"),
    ("fusion_bm25_model", "LexiCal-B"),
    ("fusion_dense_model", "LexiCal-D"),
    ("fusion_tfidf_model", "LexiCal-T"),
    ("charge_jaccard", "Charge-Jaccard"),
    ("fusion_bm25_charge_jaccard", "BM25 + Charge-Jaccard"),
    ("fusion_tfidf_charge_jaccard", "TF-IDF + Charge-Jaccard"),
    ("fusion_dense_charge_jaccard", "Dense + Charge-Jaccard"),
    ("fusion_bm25_charge_jaccard_model", "BM25 + Charge-Jaccard + LSE"),
    ("fusion_tfidf_charge_jaccard_model", "TF-IDF + Charge-Jaccard + LSE"),
    ("fusion_dense_charge_jaccard_model", "Dense + Charge-Jaccard + LSE"),
]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_label(path: str) -> str:
    stem = Path(path).stem.lower()
    if "charges" in stem:
        return "raw_text+charges"
    if "elements" in stem:
        return "raw_text+elements"
    if "rawtext" in stem or "raw_text" in stem:
        return "raw_text"
    return Path(path).stem


def fmt_stat(block: Dict[str, Any], metric: str) -> str:
    value = block.get(metric)
    if isinstance(value, dict) and "mean" in value:
        mean = float(value["mean"])
        std = float(value.get("std", 0.0))
        return f"{mean:.4f}±{std:.4f}"
    if isinstance(value, (int, float)):
        return f"{float(value):.4f}"
    return ""


def extract_metric_block(result: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
    mode = result.get("mode")

    if mode == "kfold":
        summary = result.get("summary", {})
        block = summary.get(key)
        if isinstance(block, dict):
            return block
        return None

    entry = result.get(key)
    if not isinstance(entry, dict):
        return None

    if "test_metrics" in entry and isinstance(entry["test_metrics"], dict):
        return entry["test_metrics"]
    return None


def build_rows(results: List[Tuple[str, Dict[str, Any]]], metrics: Optional[List[str]] = None) -> List[Dict[str, str]]:
    metrics = metrics or DEFAULT_METRICS
    rows: List[Dict[str, str]] = []

    if results:
        _, first_result = results[0]
        for key, name in LEXICAL_KEYS + CHARGE_RULE_KEYS:
            block = extract_metric_block(first_result, key)
            if not block:
                continue
            row = {"Method": name}
            for metric in metrics:
                row[metric] = fmt_stat(block, metric)
            rows.append(row)

    for label, result in results:
        for key, prefix in CHARGE_FUSION_KEYS + MODEL_KEYS + THREE_WAY_FUSION_KEYS:
            block = extract_metric_block(result, key)
            if not block:
                continue
            method_name = f"{prefix}({label})"
            row = {"Method": method_name}
            for metric in metrics:
                row[metric] = fmt_stat(block, metric)
            rows.append(row)

    return rows


def find_metric_block(results: List[Tuple[str, Dict[str, Any]]], key: str) -> Optional[Dict[str, Any]]:
    for _, result in results:
        block = extract_metric_block(result, key)
        if block:
            return block
    return None


def build_paper_rows(
    results: List[Tuple[str, Dict[str, Any]]],
    methods: Optional[List[str]] = None,
    metrics: Optional[List[str]] = None,
) -> List[Dict[str, str]]:
    metric_names = metrics or PAPER_METRICS
    selected = set(methods) if methods else None
    rows: List[Dict[str, str]] = []

    for key, display_name in PAPER_METHOD_ORDER:
        if selected is not None and key not in selected and display_name not in selected:
            continue
        block = find_metric_block(results, key)
        if not block:
            continue
        row = {"Method": display_name}
        for metric in metric_names:
            row[metric] = fmt_stat(block, metric)
        rows.append(row)

    return rows


def rows_to_markdown(rows: List[Dict[str, str]], metrics: Optional[List[str]] = None) -> str:
    headers = ["Method"] + (metrics or DEFAULT_METRICS)
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row.get(h, "") for h in headers) + " |")
    return "\n".join(lines) + "\n"


def write_csv(rows: List[Dict[str, str]], path: str, metrics: Optional[List[str]] = None) -> None:
    headers = ["Method"] + (metrics or DEFAULT_METRICS)
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def collect_per_query_metrics(result: Dict[str, Any], key: str, metric: str) -> Dict[str, float]:
    per_query: Dict[str, float] = {}

    if result.get("mode") == "standard":
        block = result.get(key, {})
        if not isinstance(block, dict):
            return per_query
        query_metrics = block.get("test_per_query_metrics", {})
        if not isinstance(query_metrics, dict):
            return per_query
        for qid, metrics in query_metrics.items():
            if not isinstance(metrics, dict):
                continue
            value = metrics.get(metric)
            if isinstance(value, (int, float)):
                per_query[str(qid)] = float(value)
        return per_query

    if result.get("mode") != "kfold":
        return per_query

    for fold in result.get("folds", []):
        if not isinstance(fold, dict):
            continue
        fold_index = fold.get("fold_index", "x")
        block = fold.get(key, {})
        if not isinstance(block, dict):
            continue
        query_metrics = block.get("test_per_query_metrics", {})
        if not isinstance(query_metrics, dict):
            continue
        for qid, metrics in query_metrics.items():
            if not isinstance(metrics, dict):
                continue
            value = metrics.get(metric)
            if isinstance(value, (int, float)):
                per_query[f"{fold_index}:{qid}"] = float(value)

    return per_query


def paired_randomization_pvalue(
    baseline_values: List[float],
    target_values: List[float],
    iterations: int = 20000,
    seed: int = 42,
) -> float:
    diffs = [target - baseline for baseline, target in zip(baseline_values, target_values)]
    if not diffs:
        return 1.0

    observed = abs(sum(diffs) / len(diffs))
    if observed == 0:
        return 1.0

    rng = random.Random(seed)
    extreme = 0
    for _ in range(iterations):
        signed_sum = 0.0
        for diff in diffs:
            signed_sum += diff if rng.random() < 0.5 else -diff
        sampled = abs(signed_sum / len(diffs))
        if sampled >= observed:
            extreme += 1

    return (extreme + 1) / (iterations + 1)


def pvalue_mark(pvalue: float) -> str:
    if pvalue < 0.001:
        return "***"
    if pvalue < 0.01:
        return "**"
    if pvalue < 0.05:
        return "*"
    return "n.s."


def append_significance_comparison(
    rows: List[Dict[str, str]],
    input_label: str,
    comparison_name: str,
    baseline: Dict[str, float],
    target: Dict[str, float],
    metric: str,
) -> None:
    shared_qids = sorted(set(baseline) & set(target))
    if not shared_qids:
        return

    base_values = [baseline[qid] for qid in shared_qids]
    target_values = [target[qid] for qid in shared_qids]
    diffs = [target - base for base, target in zip(base_values, target_values)]
    mean_base = sum(base_values) / len(base_values)
    mean_target = sum(target_values) / len(target_values)
    mean_delta = sum(diffs) / len(diffs)
    wins = sum(1 for d in diffs if d > 1e-12)
    ties = sum(1 for d in diffs if abs(d) <= 1e-12)
    losses = sum(1 for d in diffs if d < -1e-12)
    pvalue = paired_randomization_pvalue(base_values, target_values)

    rows.append(
        {
            "Input": input_label,
            "Comparison": comparison_name,
            "Metric": metric,
            "N": str(len(shared_qids)),
            "Baseline": f"{mean_base:.4f}",
            "Target": f"{mean_target:.4f}",
            "Delta": f"{mean_delta:+.4f}",
            "Win/Tie/Loss": f"{wins}/{ties}/{losses}",
            "p-value": f"{pvalue:.6f}",
            "Sig.": pvalue_mark(pvalue),
        }
    )


def build_significance_rows(results: List[Tuple[str, Dict[str, Any]]]) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    comparisons = [
        ("TF-IDF", "tfidf", "TF-IDF+LSE", "fusion_tfidf_model"),
        ("BM25", "bm25", "BM25+LSE", "fusion_bm25_model"),
        ("Dense", "dense", "Dense+LSE", "fusion_dense_model"),
        ("TF-IDF", "tfidf", "TF-IDF+Charge-Jaccard", "fusion_tfidf_charge_jaccard"),
        ("BM25", "bm25", "BM25+Charge-Jaccard", "fusion_bm25_charge_jaccard"),
        ("Dense", "dense", "Dense+Charge-Jaccard", "fusion_dense_charge_jaccard"),
        ("TF-IDF+Charge-Jaccard", "fusion_tfidf_charge_jaccard", "TF-IDF+LSE", "fusion_tfidf_model"),
        ("BM25+Charge-Jaccard", "fusion_bm25_charge_jaccard", "BM25+LSE", "fusion_bm25_model"),
        ("Dense+Charge-Jaccard", "fusion_dense_charge_jaccard", "Dense+LSE", "fusion_dense_model"),
        (
            "TF-IDF+Charge-Jaccard",
            "fusion_tfidf_charge_jaccard",
            "TF-IDF+Charge-Jaccard+LSE",
            "fusion_tfidf_charge_jaccard_model",
        ),
        (
            "BM25+Charge-Jaccard",
            "fusion_bm25_charge_jaccard",
            "BM25+Charge-Jaccard+LSE",
            "fusion_bm25_charge_jaccard_model",
        ),
        (
            "Dense+Charge-Jaccard",
            "fusion_dense_charge_jaccard",
            "Dense+Charge-Jaccard+LSE",
            "fusion_dense_charge_jaccard_model",
        ),
        (
            "TF-IDF+LSE",
            "fusion_tfidf_model",
            "TF-IDF+Charge-Jaccard+LSE",
            "fusion_tfidf_charge_jaccard_model",
        ),
        (
            "BM25+LSE",
            "fusion_bm25_model",
            "BM25+Charge-Jaccard+LSE",
            "fusion_bm25_charge_jaccard_model",
        ),
        (
            "Dense+LSE",
            "fusion_dense_model",
            "Dense+Charge-Jaccard+LSE",
            "fusion_dense_charge_jaccard_model",
        ),
        ("TF-IDF", "tfidf", "Cross-Encoder", "cross_encoder"),
        ("BM25", "bm25", "Cross-Encoder", "cross_encoder"),
        ("Dense", "dense", "Cross-Encoder", "cross_encoder"),
        ("Cross-Encoder", "cross_encoder", "TF-IDF+LSE", "fusion_tfidf_model"),
        ("Cross-Encoder", "cross_encoder", "BM25+LSE", "fusion_bm25_model"),
        ("LSE", "model", "TF-IDF+LSE", "fusion_tfidf_model"),
    ]

    for label, result in results:
        if result.get("mode") not in ("kfold", "standard"):
            continue
        for base_name, base_key, target_name, target_key in comparisons:
            for metric in DEFAULT_METRICS:
                baseline = collect_per_query_metrics(result, base_key, metric)
                target = collect_per_query_metrics(result, target_key, metric)
                append_significance_comparison(
                    rows,
                    label,
                    f"{target_name} vs {base_name}",
                    baseline,
                    target,
                    metric,
                )

    cross_entries = [
        (label, result)
        for label, result in results
        if collect_per_query_metrics(result, "cross_encoder", DEFAULT_METRICS[0])
    ]
    target_entries = [
        ("TF-IDF+LSE", "fusion_tfidf_model"),
        ("BM25+LSE", "fusion_bm25_model"),
        ("Dense+LSE", "fusion_dense_model"),
    ]

    for cross_label, cross_result in cross_entries:
        for target_label, target_result in results:
            for target_name, target_key in target_entries:
                for metric in DEFAULT_METRICS:
                    baseline = collect_per_query_metrics(cross_result, "cross_encoder", metric)
                    target = collect_per_query_metrics(target_result, target_key, metric)
                    append_significance_comparison(
                        rows,
                        f"{target_label} vs {cross_label}",
                        f"{target_name} vs Cross-Encoder",
                        baseline,
                        target,
                        metric,
                    )

    return rows


def significance_rows_to_markdown(rows: List[Dict[str, str]]) -> str:
    if not rows:
        return ""
    headers = ["Input", "Comparison", "Metric", "N", "Baseline", "Target", "Delta", "Win/Tie/Loss", "p-value", "Sig."]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row.get(h, "") for h in headers) + " |")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize fusion result json files into table formats")
    parser.add_argument("--inputs", nargs="+", required=True, help="fusion result json files")
    parser.add_argument("--labels", nargs="*", default=None, help="labels aligned with inputs, e.g. raw_text raw_text+charges")
    parser.add_argument("--markdown_output", default=None, help="optional markdown output path")
    parser.add_argument("--csv_output", default=None, help="optional csv output path")
    parser.add_argument("--significance_output", default=None, help="optional markdown path for paired significance tests")
    parser.add_argument(
        "--paper_table",
        action="store_true",
        help="write paper-style main result table with unified LexiCal method names",
    )
    parser.add_argument(
        "--metrics",
        nargs="*",
        default=None,
        help="metrics to include in the output table; default is p@5 p@10 map ndcg@10 ndcg@20 ndcg@30, or map ndcg@10 ndcg@20 ndcg@30 with --paper_table",
    )
    parser.add_argument(
        "--paper_methods",
        nargs="*",
        default=None,
        help="optional paper-table method keys/names to include, preserving the built-in order",
    )
    args = parser.parse_args()

    if args.labels is not None and len(args.labels) not in (0, len(args.inputs)):
        raise ValueError("labels must be omitted or have the same length as inputs")

    labels = args.labels if args.labels else [infer_label(path) for path in args.inputs]
    loaded = [(label, load_json(path)) for label, path in zip(labels, args.inputs)]
    output_metrics = args.metrics or (PAPER_METRICS if args.paper_table else DEFAULT_METRICS)
    rows = (
        build_paper_rows(loaded, methods=args.paper_methods, metrics=output_metrics)
        if args.paper_table
        else build_rows(loaded, metrics=output_metrics)
    )
    markdown = rows_to_markdown(rows, metrics=output_metrics)
    significance_rows = build_significance_rows(loaded)
    significance_markdown = significance_rows_to_markdown(significance_rows)

    print(markdown, end="")
    if significance_markdown:
        print("\nSignificance tests (paired randomization test; * p<0.05, ** p<0.01, *** p<0.001)\n")
        print(significance_markdown, end="")
    else:
        print("\nNo per-query metrics found; re-run eval_fusion.py after this update to enable significance tests.")

    if args.markdown_output:
        with open(args.markdown_output, "w", encoding="utf-8") as f:
            f.write(markdown)
        print(f"Markdown saved to: {args.markdown_output}")

    if args.csv_output:
        write_csv(rows, args.csv_output, metrics=output_metrics)
        print(f"CSV saved to: {args.csv_output}")

    if args.significance_output:
        with open(args.significance_output, "w", encoding="utf-8") as f:
            f.write("# Significance tests\n\n")
            f.write("Paired randomization test on query-level metrics. * p<0.05, ** p<0.01, *** p<0.001.\n\n")
            f.write(significance_markdown or "No per-query metrics found.\n")
        print(f"Significance tests saved to: {args.significance_output}")


if __name__ == "__main__":
    main()
