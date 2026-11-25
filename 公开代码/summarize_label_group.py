"""
Summarize retrieval metrics by query charge-count groups.

This script consumes eval_fusion.py result JSON and cases.jsonl, then reports
per-query metrics grouped by the number of charges on the query case.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


DEFAULT_METHODS = [
    "bm25",
    "tfidf",
    "dense",
    "charge_jaccard",
    "fusion_bm25_charge_jaccard",
    "fusion_tfidf_charge_jaccard",
    "fusion_dense_charge_jaccard",
    "model",
    "fusion_bm25_model",
    "fusion_tfidf_model",
    "fusion_dense_model",
    "fusion_bm25_charge_jaccard_model",
    "fusion_tfidf_charge_jaccard_model",
    "fusion_dense_charge_jaccard_model",
]
DEFAULT_METRICS = ["map", "ndcg@10", "ndcg@20", "ndcg@30", "p@5", "p@10"]
GROUP_ORDER = ["no_charge", "single_charge", "multi_charge", "unknown_case"]
GROUP_LABELS = {
    "no_charge": "No Charge",
    "single_charge": "Single Charge",
    "multi_charge": "Multi Charge",
    "unknown_case": "Unknown Case",
}
DELTA_COMPARISONS = [
    ("fusion_bm25_charge_jaccard", "bm25"),
    ("fusion_bm25_model", "bm25"),
    ("fusion_bm25_charge_jaccard_model", "fusion_bm25_charge_jaccard"),
    ("fusion_tfidf_model", "tfidf"),
    ("fusion_tfidf_charge_jaccard_model", "fusion_tfidf_charge_jaccard"),
    ("fusion_dense_model", "dense"),
    ("fusion_dense_charge_jaccard_model", "fusion_dense_charge_jaccard"),
]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def normalize_case_id(value: Any) -> str:
    return str(value or "").strip()


def candidate_case_ids(qid: str) -> List[str]:
    qid = normalize_case_id(qid)
    candidates = [qid]
    if ":" in qid:
        candidates.append(qid.split(":", 1)[1])
    if qid.startswith("q_"):
        candidates.append(qid[2:])
    else:
        candidates.append(f"q_{qid}")
    if qid.startswith("query_"):
        candidates.append(qid[6:])
    else:
        candidates.append(f"query_{qid}")
    return list(dict.fromkeys(candidates))


def load_case_charges(path: str) -> Dict[str, List[str]]:
    case_charges: Dict[str, List[str]] = {}
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            case_id = normalize_case_id(row.get("case_id") or row.get("id") or row.get("_id"))
            if not case_id:
                continue
            charges = row.get("charges", [])
            if charges is None:
                charges = []
            if not isinstance(charges, list):
                charges = [charges]
            clean_charges = [str(x).strip() for x in charges if str(x).strip()]
            case_charges[case_id] = clean_charges
    return case_charges


def find_query_charges(qid: str, case_charges: Dict[str, List[str]]) -> Optional[List[str]]:
    for candidate in candidate_case_ids(qid):
        if candidate in case_charges:
            return case_charges[candidate]
    return None


def charge_group(charges: Optional[List[str]]) -> str:
    if charges is None:
        return "unknown_case"
    if len(charges) == 0:
        return "no_charge"
    if len(charges) == 1:
        return "single_charge"
    return "multi_charge"


def iter_method_per_query(result: Dict[str, Any], method: str) -> Iterable[Tuple[str, Dict[str, float]]]:
    if result.get("mode") == "standard":
        block = result.get(method, {})
        query_metrics = block.get("test_per_query_metrics", {}) if isinstance(block, dict) else {}
        if isinstance(query_metrics, dict):
            for qid, metrics in query_metrics.items():
                if isinstance(metrics, dict):
                    yield str(qid), metrics
        return

    if result.get("mode") == "kfold":
        for fold in result.get("folds", []):
            if not isinstance(fold, dict):
                continue
            fold_index = fold.get("fold_index", "x")
            block = fold.get(method, {})
            query_metrics = block.get("test_per_query_metrics", {}) if isinstance(block, dict) else {}
            if not isinstance(query_metrics, dict):
                continue
            for qid, metrics in query_metrics.items():
                if isinstance(metrics, dict):
                    yield f"{fold_index}:{qid}", metrics


def mean(values: List[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def build_group_rows(
    result: Dict[str, Any],
    case_charges: Dict[str, List[str]],
    methods: List[str],
    metrics: List[str],
) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Dict[str, Dict[str, float]]]], Dict[str, int]]:
    rows: List[Dict[str, Any]] = []
    grouped_values: Dict[str, Dict[str, Dict[str, List[float]]]] = {}
    group_counts: Dict[str, int] = {key: 0 for key in GROUP_ORDER}

    # Count groups from the first available method so query counts are not
    # inflated by the number of methods.
    counted = False
    for method in methods:
        items = list(iter_method_per_query(result, method))
        if not items:
            continue
        if not counted:
            for qid, _ in items:
                charges = find_query_charges(qid, case_charges)
                group_counts[charge_group(charges)] += 1
            counted = True

        for qid, query_metrics in items:
            charges = find_query_charges(qid, case_charges)
            group = charge_group(charges)
            grouped_values.setdefault(group, {}).setdefault(method, {})
            for metric in metrics:
                value = query_metrics.get(metric)
                if isinstance(value, (int, float)):
                    grouped_values[group][method].setdefault(metric, []).append(float(value))

    summarized: Dict[str, Dict[str, Dict[str, Dict[str, float]]]] = {}
    for group in GROUP_ORDER:
        if group not in grouped_values:
            continue
        for method in methods:
            metric_values = grouped_values[group].get(method, {})
            if not metric_values:
                continue
            summarized.setdefault(group, {}).setdefault(method, {})
            query_count = max((len(v) for v in metric_values.values()), default=0)
            row: Dict[str, Any] = {
                "Group": GROUP_LABELS[group],
                "Method": method,
                "Query Count": query_count,
            }
            for metric in metrics:
                value = mean(metric_values.get(metric, []))
                row[metric] = value
                if value is not None:
                    summarized[group][method][metric] = value
            rows.append(row)

    return rows, summarized, group_counts


def build_delta_rows(
    summarized: Dict[str, Dict[str, Dict[str, Dict[str, float]]]],
    metrics: List[str],
) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for group in GROUP_ORDER:
        method_blocks = summarized.get(group, {})
        if not method_blocks:
            continue
        for target, baseline in DELTA_COMPARISONS:
            if target not in method_blocks or baseline not in method_blocks:
                continue
            for metric in metrics:
                base_value = method_blocks[baseline].get(metric)
                target_value = method_blocks[target].get(metric)
                if base_value is None or target_value is None:
                    continue
                rows.append(
                    {
                        "Group": GROUP_LABELS[group],
                        "Comparison": f"{target} vs {baseline}",
                        "Metric": metric,
                        "Baseline": base_value,
                        "Target": target_value,
                        "Delta": target_value - base_value,
                    }
                )
    return rows


def fmt_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def rows_to_markdown(rows: List[Dict[str, Any]], metrics: List[str]) -> str:
    headers = ["Group", "Method", "Query Count"] + metrics
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(fmt_value(row.get(h)) for h in headers) + " |")
    return "\n".join(lines) + "\n"


def delta_rows_to_markdown(rows: List[Dict[str, Any]]) -> str:
    headers = ["Group", "Comparison", "Metric", "Baseline", "Target", "Delta"]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        rendered = []
        for header in headers:
            value = row.get(header)
            if header == "Delta" and isinstance(value, float):
                rendered.append(f"{value:+.4f}")
            else:
                rendered.append(fmt_value(value))
        lines.append("| " + " | ".join(rendered) + " |")
    return "\n".join(lines) + "\n"


def write_csv(rows: List[Dict[str, Any]], delta_rows: List[Dict[str, Any]], metrics: List[str], path: str) -> None:
    with open(path, "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["section", "group", "method_or_comparison", "query_count", "metric", "value"])
        for row in rows:
            for metric in metrics:
                value = row.get(metric)
                if value is not None:
                    writer.writerow(["metric", row["Group"], row["Method"], row["Query Count"], metric, f"{value:.8f}"])
        for row in delta_rows:
            writer.writerow(
                [
                    "delta",
                    row["Group"],
                    row["Comparison"],
                    "",
                    row["Metric"],
                    f"{row['Delta']:.8f}",
                ]
            )


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize retrieval metrics by query charge count")
    parser.add_argument("--results_json", required=True, help="eval_fusion.py result JSON")
    parser.add_argument("--cases_jsonl", required=True, help="cases.jsonl with case_id and charges")
    parser.add_argument("--methods", nargs="*", default=DEFAULT_METHODS, help="method keys to summarize")
    parser.add_argument("--metrics", nargs="*", default=DEFAULT_METRICS, help="metrics to summarize")
    parser.add_argument("--markdown_output", default=None, help="optional markdown output path")
    parser.add_argument("--csv_output", default=None, help="optional CSV output path")
    args = parser.parse_args()

    result = load_json(args.results_json)
    case_charges = load_case_charges(args.cases_jsonl)
    rows, summarized, group_counts = build_group_rows(result, case_charges, args.methods, args.metrics)
    delta_rows = build_delta_rows(summarized, args.metrics)

    print(f"Loaded {len(case_charges)} cases from {args.cases_jsonl}")
    print(f"Analyzing methods: {args.methods}")
    print(f"Metrics: {args.metrics}")
    print("Query group counts:")
    for group in GROUP_ORDER:
        print(f"  {GROUP_LABELS[group]}: {group_counts.get(group, 0)}")
    if group_counts.get("unknown_case", 0):
        print("[warning] Some query ids were not found in cases_jsonl. Check q_ prefix / case_id format.")

    markdown = (
        "# Retrieval Metrics by Query Charge Count\n\n"
        + rows_to_markdown(rows, args.metrics)
        + "\n# Delta: Target vs Baseline by Charge Group\n\n"
        + delta_rows_to_markdown(delta_rows)
    )
    print("\n" + markdown, end="")

    if args.markdown_output:
        output_path = Path(args.markdown_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(markdown, encoding="utf-8")
        print(f"\nMarkdown saved to: {args.markdown_output}")
    if args.csv_output:
        output_path = Path(args.csv_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        write_csv(rows, delta_rows, args.metrics, args.csv_output)
        print(f"CSV saved to: {args.csv_output}")


if __name__ == "__main__":
    main()
