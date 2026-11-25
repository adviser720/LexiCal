"""
Summarize train_lse.py test_report.json files into ablation tables.

This script is for the priority experiments that are not covered by
eval_fusion.py result files:
  1. counterfactual negative ablation
  2. ranking loss / QueryBatchSampler ablation

Example:
  python summarize_training_ablation_results.py \
    --inputs checkpoints/lse_model_raw_text+charges/test_report.json \
             checkpoints/lse_model_raw_text+charges_no_counterfactual/test_report.json \
    --labels full no_counterfactual \
    --markdown_output results/negative_ablation.md
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_METRICS = ["map", "ndcg@10", "ndcg@20", "ndcg@30", "cf_error_rate", "cf_rank_error_rate"]
DEFAULT_CONFIG_FIELDS = [
    "input_mode",
    "train_negative_setting",
    "val_negative_setting",
    "test_negative_setting",
    "use_query_batch_sampler",
    "lambda_ranking",
    "lambda_match",
]


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def infer_label(path: str) -> str:
    parent = Path(path).parent.name
    if parent:
        return parent
    return Path(path).stem


def metric_value(report: Dict[str, Any], metric: str) -> Optional[float]:
    metrics = report.get("test_metrics", {})
    if not isinstance(metrics, dict):
        return None
    value = metrics.get(metric)
    if isinstance(value, (int, float)):
        return float(value)
    return None


def fmt_value(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:.4f}"


def fmt_delta(value: Optional[float]) -> str:
    if value is None:
        return ""
    return f"{value:+.4f}"


def build_absolute_rows(
    reports: List[Tuple[str, Dict[str, Any]]],
    metrics: List[str],
    config_fields: List[str],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for label, report in reports:
        row = {"Setting": label}
        for field in config_fields:
            value = report.get(field, "")
            row[field] = str(value)
        for metric in metrics:
            row[metric] = fmt_value(metric_value(report, metric))
        rows.append(row)
    return rows


def build_delta_rows(
    reports: List[Tuple[str, Dict[str, Any]]],
    metrics: List[str],
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for idx in range(len(reports) - 1):
        base_label, base_report = reports[idx]
        target_label, target_report = reports[idx + 1]
        row = {"Comparison": f"{target_label} - {base_label}"}
        for metric in metrics:
            base = metric_value(base_report, metric)
            target = metric_value(target_report, metric)
            row[metric] = fmt_delta(None if base is None or target is None else target - base)
        rows.append(row)
    return rows


def rows_to_markdown(rows: List[Dict[str, str]], headers: List[str]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(row.get(header, "") for header in headers) + " |")
    return "\n".join(lines) + "\n"


def write_csv(rows: List[Dict[str, str]], headers: List[str], path: str) -> None:
    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize train_lse.py test_report ablations")
    parser.add_argument("--inputs", nargs="+", required=True, help="test_report.json files in ablation order")
    parser.add_argument("--labels", nargs="*", default=None, help="labels aligned with inputs")
    parser.add_argument("--metrics", nargs="+", default=DEFAULT_METRICS, help="metrics to include")
    parser.add_argument(
        "--config_fields",
        nargs="*",
        default=DEFAULT_CONFIG_FIELDS,
        help="test_report config fields to include in the absolute table",
    )
    parser.add_argument("--markdown_output", default=None, help="optional markdown output path")
    parser.add_argument("--csv_output", default=None, help="optional absolute-metric csv path")
    parser.add_argument("--delta_csv_output", default=None, help="optional adjacent-delta csv path")
    args = parser.parse_args()

    if args.labels is not None and len(args.labels) not in (0, len(args.inputs)):
        raise ValueError("labels must be omitted or have the same length as inputs")

    labels = args.labels if args.labels else [infer_label(path) for path in args.inputs]
    reports = [(label, load_json(path)) for label, path in zip(labels, args.inputs)]

    absolute_rows = build_absolute_rows(reports, args.metrics, args.config_fields)
    delta_rows = build_delta_rows(reports, args.metrics)

    absolute_headers = ["Setting"] + args.config_fields + args.metrics
    delta_headers = ["Comparison"] + args.metrics

    markdown = (
        "# Training ablation summary\n\n"
        "## Absolute metrics\n\n"
        + rows_to_markdown(absolute_rows, absolute_headers)
        + "\n## Adjacent deltas\n\n"
        + rows_to_markdown(delta_rows, delta_headers)
    )
    print(markdown, end="")

    if args.markdown_output:
        output_path = Path(args.markdown_output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(markdown)
        print(f"Markdown saved to: {output_path}")

    if args.csv_output:
        write_csv(absolute_rows, absolute_headers, args.csv_output)
        print(f"CSV saved to: {args.csv_output}")

    if args.delta_csv_output:
        write_csv(delta_rows, delta_headers, args.delta_csv_output)
        print(f"Delta CSV saved to: {args.delta_csv_output}")


if __name__ == "__main__":
    main()
