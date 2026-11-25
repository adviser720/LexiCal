"""
Train and evaluate a BERT-style cross-encoder reranker for legal case retrieval.

The model scores a pair as:
  [CLS] query_case [SEP] candidate_case [SEP] -> encoder -> linear score

This script is intended as a neural reranking baseline for LexiCal experiments.
It supports both standard train/val/test splits and query-level k-fold evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from eval_fusion import (
    build_case_text,
    evaluate_score_maps,
    evaluate_score_maps_per_query,
    get_valid_queries,
    load_case_map,
    load_query_groups,
    make_query_folds,
    merge_query_groups,
    print_style_metrics,
    subset_query_groups,
    summarize_metric_dicts,
)


PairGroups = Dict[str, List[Tuple[str, int, float]]]


def set_seed(seed: int) -> None:
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)


def trim_text(text: str, max_chars: int) -> str:
    text = str(text or "").strip()
    if max_chars <= 0 or len(text) <= max_chars:
        return text
    return text[:max_chars]


class CrossEncoderPairDataset(Dataset):
    def __init__(
        self,
        query_groups: PairGroups,
        qids: Iterable[str],
        case_texts: Dict[str, str],
        max_chars_per_case: int,
    ):
        self.case_texts = case_texts
        self.max_chars_per_case = max_chars_per_case
        self.examples: List[Dict[str, Any]] = []
        qid_set = set(qids)
        for qid, items in query_groups.items():
            if qid not in qid_set:
                continue
            for cid, label, relevance in items:
                self.examples.append(
                    {
                        "qid": qid,
                        "cid": cid,
                        "label": float(label),
                        "relevance": float(relevance),
                    }
                )

    def __len__(self) -> int:
        return len(self.examples)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        item = self.examples[idx]
        qid = item["qid"]
        cid = item["cid"]
        return {
            "qid": qid,
            "cid": cid,
            "text_a": trim_text(self.case_texts.get(qid, ""), self.max_chars_per_case),
            "text_b": trim_text(self.case_texts.get(cid, ""), self.max_chars_per_case),
            "label": item["label"],
            "relevance": item["relevance"],
        }


def make_collate_fn(tokenizer, max_length: int):
    def collate(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
        encoded = tokenizer(
            [item["text_a"] for item in batch],
            [item["text_b"] for item in batch],
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        encoded["labels"] = torch.tensor([item["label"] for item in batch], dtype=torch.float)
        encoded["qids"] = [item["qid"] for item in batch]
        encoded["cids"] = [item["cid"] for item in batch]
        return encoded

    return collate


def load_cross_encoder(model_name_or_path: str, device: torch.device, num_labels: int = 1):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    local_files_only = os.path.exists(model_name_or_path)
    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path, local_files_only=local_files_only)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name_or_path,
        num_labels=num_labels,
        local_files_only=local_files_only,
        ignore_mismatched_sizes=True,
    )
    model.to(device)
    return tokenizer, model


def model_logits(model, batch: Dict[str, Any], device: torch.device) -> torch.Tensor:
    inputs = {
        key: value.to(device)
        for key, value in batch.items()
        if key not in ("labels", "qids", "cids") and isinstance(value, torch.Tensor)
    }
    outputs = model(**inputs)
    return outputs.logits.view(-1)


@torch.no_grad()
def score_query_groups(
    model,
    tokenizer,
    case_texts: Dict[str, str],
    query_groups: PairGroups,
    valid_queries: List[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
    max_chars_per_case: int,
) -> Dict[str, Dict[str, float]]:
    dataset = CrossEncoderPairDataset(query_groups, valid_queries, case_texts, max_chars_per_case)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=make_collate_fn(tokenizer, max_length))
    model.eval()
    score_maps: Dict[str, Dict[str, float]] = {}
    for batch in tqdm(loader, desc="score", leave=False):
        logits = model_logits(model, batch, device)
        for qid, cid, score in zip(batch["qids"], batch["cids"], logits.detach().cpu().tolist()):
            score_maps.setdefault(str(qid), {})[str(cid)] = float(score)
    return score_maps


def evaluate_cross_encoder(
    name: str,
    model,
    tokenizer,
    case_texts: Dict[str, str],
    query_groups: PairGroups,
    valid_queries: List[str],
    device: torch.device,
    batch_size: int,
    max_length: int,
    max_chars_per_case: int,
) -> Tuple[Dict[str, float], Dict[str, Dict[str, float]], Dict[str, Dict[str, float]]]:
    scores = score_query_groups(
        model,
        tokenizer,
        case_texts,
        query_groups,
        valid_queries,
        device,
        batch_size,
        max_length,
        max_chars_per_case,
    )
    metrics = evaluate_score_maps(scores, query_groups, valid_queries)
    per_query = evaluate_score_maps_per_query(scores, query_groups, valid_queries)
    print_style_metrics(name, metrics)
    # Explicitly print NDCG@20 and NDCG@30 for cross-encoder output
    ndcg20 = metrics.get("ndcg@20", -1.0)
    ndcg30 = metrics.get("ndcg@30", -1.0)
    print(f"  NDCG@20={ndcg20:.4f}  NDCG@30={ndcg30:.4f}")
    return metrics, per_query, scores


def train_one_epoch(
    model,
    tokenizer,
    case_texts: Dict[str, str],
    train_groups: PairGroups,
    train_qids: List[str],
    device: torch.device,
    optimizer,
    scaler,
    batch_size: int,
    max_length: int,
    max_chars_per_case: int,
    accumulation_steps: int,
    no_amp: bool,
) -> float:
    dataset = CrossEncoderPairDataset(train_groups, train_qids, case_texts, max_chars_per_case)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=make_collate_fn(tokenizer, max_length))
    criterion = torch.nn.BCEWithLogitsLoss()
    model.train()
    optimizer.zero_grad(set_to_none=True)
    total_loss = 0.0
    step_count = 0

    for step, batch in enumerate(tqdm(loader, desc="train", leave=False), 1):
        labels = batch["labels"].to(device)
        with torch.cuda.amp.autocast(enabled=(not no_amp and device.type == "cuda")):
            logits = model_logits(model, batch, device)
            loss = criterion(logits, labels)
            loss = loss / max(accumulation_steps, 1)

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        if step % accumulation_steps == 0 or step == len(loader):
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        total_loss += float(loss.detach().cpu()) * max(accumulation_steps, 1)
        step_count += 1

    return total_loss / max(step_count, 1)


def save_model(model, tokenizer, output_dir: str, meta: Dict[str, Any]) -> None:
    os.makedirs(output_dir, exist_ok=True)
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    with open(os.path.join(output_dir, "cross_encoder_meta.json"), "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def split_train_val_qids(qids: List[str], val_ratio: float, seed: int) -> Tuple[List[str], List[str]]:
    shuffled = list(qids)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_size = max(1, int(round(len(shuffled) * val_ratio))) if len(shuffled) > 1 else 0
    val_qids = shuffled[:val_size]
    train_qids = shuffled[val_size:]
    if not train_qids:
        train_qids, val_qids = shuffled, []
    return train_qids, val_qids


def train_with_validation(
    args,
    model,
    tokenizer,
    case_texts: Dict[str, str],
    train_groups: PairGroups,
    train_qids: List[str],
    val_groups: PairGroups,
    val_qids: List[str],
    device: torch.device,
    output_dir: str,
    run_name: str,
    run_metadata: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = torch.cuda.amp.GradScaler(enabled=(not args.no_amp and device.type == "cuda"))
    best_metric = float("-inf")
    best_epoch = 0
    no_improve = 0
    history: List[Dict[str, Any]] = []
    best_dir = os.path.join(output_dir, "best_model")

    for epoch in range(1, args.epochs + 1):
        print("\n" + "=" * 60)
        print(f"{run_name} Epoch {epoch}")
        print("=" * 60)
        train_loss = train_one_epoch(
            model,
            tokenizer,
            case_texts,
            train_groups,
            train_qids,
            device,
            optimizer,
            scaler,
            args.batch_size,
            args.max_length,
            args.max_chars_per_case,
            args.accumulation_steps,
            args.no_amp,
        )
        print(f"  train_loss={train_loss:.6f}")

        if val_qids:
            val_metrics, _, _ = evaluate_cross_encoder(
                f"Cross-Encoder(val,e{epoch})",
                model,
                tokenizer,
                case_texts,
                val_groups,
                val_qids,
                device,
                args.eval_batch_size,
                args.max_length,
                args.max_chars_per_case,
            )
            metric_value = float(val_metrics.get(args.primary_metric, float("-inf")))
        else:
            val_metrics = {}
            metric_value = -train_loss

        if not math.isfinite(train_loss) or not math.isfinite(metric_value):
            raise ValueError("Nonfinite training loss or validation selection metric")
        history.append({"epoch": epoch, "train_loss": train_loss, "val_metrics": val_metrics})
        if metric_value > best_metric:
            best_metric = metric_value
            best_epoch = epoch
            no_improve = 0
            save_model(
                model,
                tokenizer,
                best_dir,
                {
                    "model_name": args.model_name,
                    "best_epoch": best_epoch,
                    "primary_metric": args.primary_metric,
                    "best_metric": best_metric,
                    "max_length": args.max_length,
                    "max_chars_per_case": args.max_chars_per_case,
                    **({"run_provenance": run_metadata} if run_metadata is not None else {}),
                },
            )
            print(f"  saved best model to: {best_dir}")
        else:
            no_improve += 1
            print(f"  no improvement: {no_improve}/{args.patience}")
        if run_metadata is not None:
            from run_lecard_nested_cv import save_json

            save_json(Path(output_dir) / "history.json", {
                "run_provenance": run_metadata,
                "history": history,
                "best_epoch": best_epoch,
                "best_metric": best_metric,
            })
        if no_improve > 0:
            if no_improve >= args.patience:
                print("  early stopping")
                break

    tokenizer, best_model = load_cross_encoder(best_dir, device)
    return {
        "best_model_dir": best_dir,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "history": history,
        "model": best_model,
        "tokenizer": tokenizer,
    }


def run_standard(args, case_texts: Dict[str, str]) -> Dict[str, Any]:
    device = resolve_device(args.device)
    tokenizer, model = load_cross_encoder(args.model_name, device)
    train_groups = load_query_groups(args.train_pairs)
    val_groups = load_query_groups(args.val_pairs)
    test_groups = load_query_groups(args.test_pairs)
    train_qids = get_valid_queries(train_groups)
    val_qids = get_valid_queries(val_groups)
    test_qids = get_valid_queries(test_groups)

    print(f"train_query_count={len(train_qids)} val_query_count={len(val_qids)} test_query_count={len(test_qids)}")
    train_state = train_with_validation(
        args,
        model,
        tokenizer,
        case_texts,
        train_groups,
        train_qids,
        val_groups,
        val_qids,
        device,
        args.output_dir,
        "standard",
    )
    best_model = train_state["model"]
    best_tokenizer = train_state["tokenizer"]
    test_metrics, test_per_query, _ = evaluate_cross_encoder(
        "Cross-Encoder(test)",
        best_model,
        best_tokenizer,
        case_texts,
        test_groups,
        test_qids,
        device,
        args.eval_batch_size,
        args.max_length,
        args.max_chars_per_case,
    )
    val_metrics, val_per_query, _ = evaluate_cross_encoder(
        "Cross-Encoder(val)",
        best_model,
        best_tokenizer,
        case_texts,
        val_groups,
        val_qids,
        device,
        args.eval_batch_size,
        args.max_length,
        args.max_chars_per_case,
    )
    return {
        "mode": "standard",
        "cross_encoder": {
            "model_name": args.model_name,
            "checkpoint": train_state["best_model_dir"],
            "best_epoch": train_state["best_epoch"],
            "val_metrics": val_metrics,
            "val_per_query_metrics": val_per_query,
            "test_metrics": test_metrics,
            "test_per_query_metrics": test_per_query,
        },
    }


def run_kfold(args, case_texts: Dict[str, str]) -> Dict[str, Any]:
    device = resolve_device(args.device)
    pair_paths = [path for path in [args.train_pairs, args.val_pairs, args.test_pairs] if path]
    pooled_groups = merge_query_groups([load_query_groups(path) for path in pair_paths])
    pooled_qids = get_valid_queries(pooled_groups)
    folds = make_query_folds(pooled_qids, args.kfolds, args.kfold_seed)
    print(f"kfold_pool_query_count={len(pooled_qids)} kfolds={args.kfolds}")

    fold_results: List[Dict[str, Any]] = []
    for fold_index, test_qids in enumerate(folds, 1):
        print("\n" + "#" * 60)
        print(f"Fold {fold_index}/{args.kfolds}")
        print("#" * 60)
        tune_qids = [qid for qid in pooled_qids if qid not in set(test_qids)]
        train_qids, val_qids = split_train_val_qids(tune_qids, args.fold_val_ratio, args.kfold_seed + fold_index)
        train_groups = subset_query_groups(pooled_groups, train_qids)
        val_groups = subset_query_groups(pooled_groups, val_qids)
        test_groups = subset_query_groups(pooled_groups, test_qids)
        print(f"  train_query_count={len(train_qids)} val_query_count={len(val_qids)} test_query_count={len(test_qids)}")

        tokenizer, model = load_cross_encoder(args.model_name, device)
        fold_output_dir = os.path.join(args.output_dir, f"fold_{fold_index}")
        train_state = train_with_validation(
            args,
            model,
            tokenizer,
            case_texts,
            train_groups,
            train_qids,
            val_groups,
            val_qids,
            device,
            fold_output_dir,
            f"fold {fold_index}",
        )
        best_model = train_state["model"]
        best_tokenizer = train_state["tokenizer"]
        test_valid_qids = get_valid_queries(test_groups)
        test_metrics, test_per_query, _ = evaluate_cross_encoder(
            f"Cross-Encoder(fold{fold_index})",
            best_model,
            best_tokenizer,
            case_texts,
            test_groups,
            test_valid_qids,
            device,
            args.eval_batch_size,
            args.max_length,
            args.max_chars_per_case,
        )
        fold_results.append(
            {
                "fold_index": fold_index,
                "test_query_ids": list(test_qids),
                "cross_encoder": {
                    "model_name": args.model_name,
                    "checkpoint": train_state["best_model_dir"],
                    "best_epoch": train_state["best_epoch"],
                    "test_metrics": test_metrics,
                    "test_per_query_metrics": test_per_query,
                },
            }
        )

    summary = summarize_metric_dicts(
        [fold["cross_encoder"]["test_metrics"] for fold in fold_results if "cross_encoder" in fold]
    )
    return {
        "mode": "kfold",
        "kfolds": args.kfolds,
        "kfold_seed": args.kfold_seed,
        "fold_val_ratio": args.fold_val_ratio,
        "folds": fold_results,
        "summary": {"cross_encoder": summary},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a BERT cross-encoder reranker baseline")
    parser.add_argument("--cases_jsonl", required=True)
    parser.add_argument("--train_pairs", required=True)
    parser.add_argument("--val_pairs", required=True)
    parser.add_argument("--test_pairs", required=True)
    parser.add_argument("--model_name", required=True, help="local or HuggingFace encoder path")
    parser.add_argument("--output_dir", required=True, help="directory for checkpoints")
    parser.add_argument("--output", required=True, help="result json path")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--max_chars_per_case", type=int, default=1200)
    parser.add_argument("--accumulation_steps", type=int, default=1)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--primary_metric", default="ndcg@10")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no_amp", action="store_true")
    parser.add_argument("--kfolds", type=int, default=0)
    parser.add_argument("--kfold_seed", type=int, default=42)
    parser.add_argument("--fold_val_ratio", type=float, default=0.15)
    args = parser.parse_args()

    set_seed(args.seed)
    print("=" * 60)
    print("Cross-Encoder Reranker Baseline")
    print("=" * 60)
    print(f"model_name: {args.model_name}")
    print(f"output_dir: {args.output_dir}")
    print(f"output: {args.output}")

    case_map = load_case_map(args.cases_jsonl)
    case_texts = {case_id: build_case_text(case) for case_id, case in case_map.items()}
    print(f"cases loaded: {len(case_texts)}")

    if args.kfolds > 1:
        results = run_kfold(args, case_texts)
    else:
        results = run_standard(args, case_texts)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"Results saved to: {args.output}")


if __name__ == "__main__":
    main()
