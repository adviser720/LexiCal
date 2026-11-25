"""
Evaluate lexical baselines and optional lexical+LSE fusion on a pair split.

This script keeps the original BM25 / TF-IDF evaluation workflow and adds:
1. Optional model scoring from a LSE checkpoint.
2. Optional alpha sweep on val_pairs for lexical + LSE score fusion.

Typical use cases:
  - Only evaluate lexical baselines on test_pairs.
  - Evaluate model-only scores from a checkpoint.
  - Tune alpha on val_pairs, then report BM25+LSE / TF-IDF+LSE on test_pairs.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent
DATA_ROOT = Path(os.environ.get("LEXICAL_DATA_ROOT", PROJECT_ROOT / "data"))
CASES_PATH = str(DATA_ROOT / "splits" / "pairs" / "cases.jsonl")
TEST_PAIRS_PATH = str(DATA_ROOT / "splits" / "pairs" / "test_pairs.jsonl")
OUTPUT_PATH = str(PROJECT_ROOT / "results" / "fusion_results.json")

BM25_K1 = 1.5
BM25_B = 0.75
VALID_INPUT_MODES = [
    "raw_text",
    "raw_text+charges",
    "raw_text+elements",
    "raw_text+elements+skeletons",
    "full_graph",
]


def candidate_path_roots() -> List[Path]:
    roots = [
        Path.cwd(),
        Path(__file__).resolve().parent,
        Path(__file__).resolve().parent.parent,
        Path(__file__).resolve().parent.parent.parent,
        Path.home(),
    ]
    unique_roots: List[Path] = []
    seen = set()
    for root in roots:
        key = str(root)
        if key not in seen:
            seen.add(key)
            unique_roots.append(root)
    return unique_roots


def path_candidates(path_str: str) -> List[Path]:
    path = Path(path_str).expanduser()
    candidates: List[Path] = []
    if path.is_absolute():
        candidates.append(path)
    else:
        candidates.extend(root / path for root in candidate_path_roots())

    if path.name != "best.pt":
        candidates.extend(candidate / "best.pt" for candidate in list(candidates))

    parts = path.parts
    if "checkpoints" in parts:
        checkpoint_index = parts.index("checkpoints")
        checkpoint_suffix = Path(*parts[checkpoint_index:])
        candidates.extend(root / checkpoint_suffix for root in candidate_path_roots())
        if len(parts) >= checkpoint_index + 3:
            exp_name = parts[checkpoint_index + 1]
            candidates.extend(root / "checkpoints" / exp_name / "best.pt" for root in candidate_path_roots())

    unique_candidates: List[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)
    return unique_candidates


def resolve_existing_path(path_str: str) -> Path:
    candidates = path_candidates(path_str)
    for candidate in candidates:
        if candidate.exists():
            return candidate
    path = Path(path_str).expanduser()
    exp_name = path.parent.name if path.name == "best.pt" else path.name
    for root in candidate_path_roots():
        checkpoints_root = root / "checkpoints"
        if not checkpoints_root.is_dir():
            continue
        direct_best = checkpoints_root / exp_name / "best.pt"
        if direct_best.exists():
            return direct_best
        for best_path in checkpoints_root.rglob("best.pt"):
            if best_path.parent.name == exp_name:
                return best_path
    return candidates[0]


def format_path_search_message(path_str: str) -> str:
    candidates = path_candidates(path_str)
    path = Path(path_str).expanduser()
    exp_name = path.parent.name if path.name == "best.pt" else path.name
    search_dirs = [
        root / "checkpoints" / exp_name / "best.pt"
        for root in candidate_path_roots()
    ]
    all_candidates = candidates + search_dirs
    unique_candidates: List[Path] = []
    seen = set()
    for candidate in all_candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)
    return "\n".join(f"    - {candidate}" for candidate in unique_candidates)


def checkpoint_fallback_candidates(path_str: str) -> List[Path]:
    candidates: List[Path] = []
    for candidate in path_candidates(path_str):
        if candidate.name == "best.pt":
            candidates.extend([candidate.parent / "latest.pt", candidate.parent / "final.pt"])
        else:
            candidates.extend([candidate / "latest.pt", candidate / "final.pt"])

    path = Path(path_str).expanduser()
    exp_name = path.parent.name if path.name in {"best.pt", "latest.pt", "final.pt"} else path.name
    if "checkpoints" in path.parts:
        checkpoint_index = path.parts.index("checkpoints")
        if len(path.parts) > checkpoint_index + 1:
            exp_name = path.parts[checkpoint_index + 1]

    for root in candidate_path_roots():
        candidates.extend(
            [
                root / "checkpoints" / exp_name / "latest.pt",
                root / "checkpoints" / exp_name / "final.pt",
            ]
        )

    unique_candidates: List[Path] = []
    seen = set()
    for candidate in candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)
    return unique_candidates


def resolve_checkpoint_path(checkpoint_path: str, repair_missing_best: bool = True) -> Path:
    resolved = resolve_existing_path(checkpoint_path)
    if resolved.exists():
        return resolved

    for fallback in checkpoint_fallback_candidates(checkpoint_path):
        if not fallback.exists():
            continue
        if repair_missing_best:
            best_path = fallback.parent / "best.pt"
            if not best_path.exists():
                try:
                    import torch

                    checkpoint_obj = torch.load(str(fallback), map_location="cpu", weights_only=False)
                    torch.save(checkpoint_obj, str(best_path))
                    print(f"  [repair] generated missing best.pt from {fallback}: {best_path}")
                    return best_path
                except Exception as exc:
                    print(f"  [warning] failed to generate best.pt from {fallback}: {exc}")
        print(f"  [warning] best.pt not found; using fallback checkpoint: {fallback}")
        return fallback

    return resolved


def format_checkpoint_search_message(path_str: str) -> str:
    all_candidates = path_candidates(path_str) + checkpoint_fallback_candidates(path_str)
    unique_candidates: List[Path] = []
    seen = set()
    for candidate in all_candidates:
        key = str(candidate)
        if key not in seen:
            seen.add(key)
            unique_candidates.append(candidate)
    return "\n".join(f"    - {candidate}" for candidate in unique_candidates)


try:
    import jieba

    def tokenize(text: str) -> List[str]:
        return list(jieba.cut(text))

    print("[tokenize] using jieba")
except ImportError:
    def tokenize(text: str) -> List[str]:
        chars = re.findall(r"[\u4e00-\u9fff]", text)
        tokens = []
        for i, ch in enumerate(chars):
            tokens.append(ch)
            if i + 1 < len(chars):
                tokens.append(ch + chars[i + 1])
        return tokens

    print("[tokenize] jieba not found, fallback to char 2-gram")


def build_case_text(case: Dict[str, Any]) -> str:
    parts: List[str] = []

    raw_text = case.get("raw_text") or case.get("text") or ""
    if raw_text:
        parts.append(str(raw_text))

    charges = case.get("charges", [])
    if charges:
        parts.append(" ".join(str(c) for c in charges))

    for elem in case.get("constitutive_elements", []):
        if not isinstance(elem, dict):
            continue
        name = elem.get("element_name") or elem.get("name") or ""
        evidence = elem.get("evidence") or ""
        if name:
            parts.append(str(name))
        if evidence:
            parts.append(str(evidence))

    for sk in case.get("skeletons", []):
        if not isinstance(sk, dict):
            continue
        path = sk.get("path", [])
        if path:
            parts.append(" -> ".join(str(p) for p in path))

    for law in case.get("laws", []):
        if not isinstance(law, dict):
            continue
        article = law.get("article") or ""
        if article:
            parts.append(str(article))

    return " ".join(parts)


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.corpus_size = 0
        self.avgdl = 0.0
        self.doc_freqs: List[Counter] = []
        self.idf: Dict[str, float] = {}
        self.doc_len: List[int] = []

    def fit(self, corpus: List[List[str]]) -> None:
        self.corpus_size = len(corpus)
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / max(self.corpus_size, 1)

        df: Counter = Counter()
        for doc in corpus:
            for term in set(doc):
                df[term] += 1

        for term, freq in df.items():
            self.idf[term] = math.log(1 + (self.corpus_size - freq + 0.5) / (freq + 0.5))

    def score_one(self, query: List[str], doc_index: int) -> float:
        score = 0.0
        doc_freqs = self.doc_freqs[doc_index]
        doc_len = self.doc_len[doc_index]

        for term in sorted(set(query)):
            if term not in self.idf:
                continue
            tf = doc_freqs.get(term, 0)
            if tf == 0:
                continue
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1e-10))
            score += self.idf[term] * numerator / denominator
        return score


def compute_ranking_metrics(scores: List[float], labels: List[int], relevances: Optional[List[float]] = None) -> Dict[str, float]:
    metrics: Dict[str, float] = {}
    if relevances is None:
        relevances = [float(x) for x in labels]
    binary_rels = [1 if float(r) > 0 else 0 for r in relevances]

    for k in [5, 10]:
        topk = binary_rels[:min(k, len(binary_rels))]
        metrics[f"p@{k}"] = sum(topk) / k

    mrr = 0.0
    for rank, rel in enumerate(binary_rels, 1):
        if rel == 1:
            mrr = 1.0 / rank
            break
    metrics["mrr"] = mrr

    total_pos = sum(binary_rels)
    for k in [1, 3, 5, 10]:
        topk = binary_rels[:min(k, len(binary_rels))]
        metrics[f"recall@{k}"] = sum(topk) / max(total_pos, 1)

    precisions_at_pos = []
    pos_encountered = 0
    for rank, rel in enumerate(binary_rels, 1):
        if rel == 1:
            pos_encountered += 1
            precisions_at_pos.append(pos_encountered / rank)
    metrics["map"] = sum(precisions_at_pos) / max(total_pos, 1)

    for k in [10, 20, 30]:
        topk = [max(float(r), 0.0) for r in relevances[:min(k, len(relevances))]]
        dcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(topk))
        ideal = sorted([max(float(r), 0.0) for r in relevances], reverse=True)[:min(k, len(relevances))]
        idcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
        metrics[f"ndcg@{k}"] = dcg / max(idcg, 1e-10)

    mr = 0.0
    for rank, rel in enumerate(binary_rels, 1):
        if rel == 1:
            mr = float(rank)
            break
    metrics["mr"] = mr if mr > 0 else float(len(binary_rels) + 1)

    pos_scores = [s for s, rel in zip(scores, relevances) if rel > 0]
    neg_scores = [s for s, rel in zip(scores, relevances) if rel <= 0]
    if pos_scores and neg_scores:
        correct = sum(1 for ps in pos_scores for ns in neg_scores if ps > ns)
        total = len(pos_scores) * len(neg_scores)
        metrics["triplet_acc"] = correct / max(total, 1)
        metrics["triplet_pair_count"] = total
    else:
        metrics["triplet_acc"] = -1.0
        metrics["triplet_pair_count"] = 0

    return metrics


def print_style_metrics(name: str, metrics: Dict[str, float]) -> None:
    print(f"\n  --- {name} ---")
    print(f"  valid_query_count={metrics.get('valid_query_count', 0)}")
    print(
        "  LeCaRD-style metrics: "
        + "  ".join(
            f"{key}={metrics.get(key, -1):.4f}"
            for key in ["p@5", "p@10", "map", "ndcg@10", "ndcg@20", "ndcg@30"]
        )
    )
    print(
        "  CaseEncoder-style metrics: "
        + "  ".join(
            f"{key}={metrics.get(key, -1):.4f}"
            for key in ["ndcg@10", "ndcg@20", "ndcg@30"]
        )
    )
    print(
        "  EMV-style metrics: "
        + "  ".join(
            f"{key}={metrics.get(key, -1):.4f}"
            for key in ["triplet_acc", "mr"]
        )
    )
    print(
        "  MRR={mrr:.4f}  Recall@1={r1:.4f}  Recall@3={r3:.4f}  Recall@5={r5:.4f}  Recall@10={r10:.4f}".format(
            mrr=metrics.get("mrr", -1.0),
            r1=metrics.get("recall@1", -1.0),
            r3=metrics.get("recall@3", -1.0),
            r5=metrics.get("recall@5", -1.0),
            r10=metrics.get("recall@10", -1.0),
        )
    )


def load_case_map(cases_path: str) -> Dict[str, Dict[str, Any]]:
    case_map: Dict[str, Dict[str, Any]] = {}
    with open(cases_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            case = json.loads(line)
            case_id = case.get("case_id", "")
            if case_id:
                case_map[case_id] = case
    return case_map


def normalize_charge_value(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, dict):
        for key in ["name", "charge", "accusation", "罪名"]:
            if value.get(key):
                return str(value.get(key)).strip()
        return ""
    text = str(value).strip()
    text = re.sub(r"[\s,，;；、]+", "", text)
    return text


def extract_charge_set(case: Dict[str, Any]) -> Set[str]:
    charges: Set[str] = set()
    raw_values: List[Any] = []

    for key in ["charges", "charge", "accusation", "accusations"]:
        value = case.get(key)
        if value is None:
            continue
        if isinstance(value, list):
            raw_values.extend(value)
        else:
            raw_values.append(value)

    meta = case.get("meta")
    if isinstance(meta, dict):
        for key in ["charges", "charge", "accusation", "accusations"]:
            value = meta.get(key)
            if value is None:
                continue
            if isinstance(value, list):
                raw_values.extend(value)
            else:
                raw_values.append(value)

    for value in raw_values:
        charge = normalize_charge_value(value)
        if charge:
            charges.add(charge)
    return charges


def build_case_charges(case_map: Dict[str, Dict[str, Any]]) -> Dict[str, Set[str]]:
    return {case_id: extract_charge_set(case) for case_id, case in case_map.items()}


def charge_similarity(query_charges: Set[str], doc_charges: Set[str], mode: str) -> float:
    if not query_charges or not doc_charges:
        return 0.0
    intersection = query_charges & doc_charges
    if mode == "exact":
        return 1.0 if query_charges == doc_charges else 0.0
    if mode == "overlap":
        return 1.0 if intersection else 0.0
    if mode == "jaccard":
        union = query_charges | doc_charges
        return len(intersection) / max(len(union), 1)
    raise ValueError(f"unknown charge similarity mode: {mode}")


def build_charge_scores(
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    valid_queries: List[str],
    case_charges: Dict[str, Set[str]],
    mode: str,
) -> Dict[str, Dict[str, float]]:
    score_maps: Dict[str, Dict[str, float]] = {}
    for qid in valid_queries:
        query_charges = case_charges.get(qid, set())
        q_scores: Dict[str, float] = {}
        for cid, _, _ in query_groups.get(qid, []):
            q_scores[cid] = charge_similarity(query_charges, case_charges.get(cid, set()), mode)
        score_maps[qid] = q_scores
    return score_maps


def load_query_groups(pairs_path: str) -> Dict[str, List[Tuple[str, int, float]]]:
    query_groups: Dict[str, List[Tuple[str, int, float]]] = defaultdict(list)
    with open(pairs_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            pair = json.loads(line)
            qid = pair.get("case_id_a", "")
            cid = pair.get("case_id_b", "")
            label = int(pair.get("label", 0))
            relevance = float(pair.get("relevance", label))
            if qid and cid:
                query_groups[qid].append((cid, label, relevance))
    return query_groups


def get_valid_queries(query_groups: Dict[str, List[Tuple[str, int, float]]]) -> List[str]:
    return [qid for qid, items in query_groups.items() if any(rel > 0 for _, _, rel in items)]


def subset_query_groups(
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    qids: Iterable[str],
) -> Dict[str, List[Tuple[str, int, float]]]:
    qid_set = set(qids)
    return {qid: list(query_groups[qid]) for qid in query_groups if qid in qid_set}


def merge_query_groups(
    group_maps: List[Dict[str, List[Tuple[str, int, float]]]],
) -> Dict[str, List[Tuple[str, int, float]]]:
    merged: Dict[str, List[Tuple[str, int, float]]] = {}
    duplicate_qids = set()
    for group_map in group_maps:
        for qid, items in group_map.items():
            if qid in merged:
                duplicate_qids.add(qid)
                merged[qid].extend(items)
            else:
                merged[qid] = list(items)
    if duplicate_qids:
        print(f"[warning] duplicated query ids across pair files: {len(duplicate_qids)}")
    return merged


def make_query_folds(valid_queries: List[str], kfolds: int, seed: int) -> List[List[str]]:
    if kfolds <= 1:
        raise ValueError(f"kfolds must be > 1, got {kfolds}")
    if len(valid_queries) < kfolds:
        raise ValueError(f"valid_query_count ({len(valid_queries)}) is smaller than kfolds ({kfolds})")

    shuffled = list(valid_queries)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    folds: List[List[str]] = [[] for _ in range(kfolds)]
    for idx, qid in enumerate(shuffled):
        folds[idx % kfolds].append(qid)
    return folds


def summarize_metric_dicts(metric_dicts: List[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    if not metric_dicts:
        return {}

    numeric_keys = set()
    for metrics in metric_dicts:
        for key, value in metrics.items():
            if isinstance(value, (int, float)):
                numeric_keys.add(key)

    summary: Dict[str, Dict[str, float]] = {}
    for key in sorted(numeric_keys):
        values = [float(metrics[key]) for metrics in metric_dicts if key in metrics and isinstance(metrics[key], (int, float))]
        if not values:
            continue
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        summary[key] = {
            "mean": mean,
            "std": math.sqrt(var),
        }
    return summary


def print_metric_summary(name: str, summary: Dict[str, Dict[str, float]]) -> None:
    if not summary:
        return
    keys = ["p@5", "p@10", "map", "ndcg@10", "ndcg@20", "ndcg@30", "triplet_acc", "mr"]
    parts = []
    for key in keys:
        stats = summary.get(key)
        if not stats:
            continue
        parts.append(f"{key}={stats['mean']:.4f}±{stats['std']:.4f}")
    print(f"\n  --- {name} summary ---")
    print("  " + "  ".join(parts))


def print_split_stats(name: str, query_groups: Dict[str, List[Tuple[str, int, float]]], valid_queries: List[str]) -> None:
    query_set = set(query_groups.keys())
    candidate_set = {cid for items in query_groups.values() for cid, _, _ in items}
    total_pairs = sum(len(items) for items in query_groups.values())
    avg_candidates = sum(len(query_groups[qid]) for qid in valid_queries) / max(len(valid_queries), 1)

    print(f"\n[{name}]")
    print(f"  query_count: {len(query_set)}")
    print(f"  valid_query_count: {len(valid_queries)}")
    print(f"  candidate_case_count: {len(candidate_set)}")
    print(f"  pair_count: {total_pairs}")
    print(f"  avg_candidates_per_query: {avg_candidates:.2f}")

    if avg_candidates < 10:
        print("  [warning] avg_candidates_per_query is low; P@10 / NDCG@10 may be unstable")
    if len(valid_queries) < 100:
        print("  [warning] valid_query_count is low; ranking metrics may have high variance")


SCORE_TIE_POLICY = "score descending; numeric candidate-ID suffix ascending; full ID ascending"


def candidate_id_sort_key(candidate_id: str) -> Tuple[int, int, str]:
    text = str(candidate_id)
    suffix = text.rsplit("_", 1)[-1]
    return (0, int(suffix), text) if suffix.isdecimal() else (1, 0, text)


def rank_scored_candidates(
    score_map: Dict[str, float],
    items: List[Tuple[str, int, float]],
) -> List[Tuple[float, str, int, float]]:
    """Resolve exact score ties by ID, never by judgments or pair-file order."""
    ranked = [
        (float(score_map.get(cid, -1e9)), cid, int(label), float(relevance))
        for cid, label, relevance in items
    ]
    if any(not math.isfinite(row[0]) for row in ranked):
        raise ValueError("Ranking scores must be finite")
    return sorted(ranked, key=lambda row: (-row[0], candidate_id_sort_key(row[1])))


def evaluate_score_maps(
    score_maps: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    valid_queries: List[str],
) -> Dict[str, float]:
    metrics_sum: Dict[str, float] = defaultdict(float)
    query_count = 0
    total_candidates = 0

    for qid in valid_queries:
        items = query_groups.get(qid, [])
        if not items:
            continue

        score_map = score_maps.get(qid, {})
        sorted_pairs = rank_scored_candidates(score_map, items)

        scores = [s for s, _, _, _ in sorted_pairs]
        labels = [l for _, _, l, _ in sorted_pairs]
        relevances = [r for _, _, _, r in sorted_pairs]

        q_metrics = compute_ranking_metrics(scores, labels, relevances)
        for key, value in q_metrics.items():
            if isinstance(value, (int, float)):
                metrics_sum[key] += value
        query_count += 1
        total_candidates += len(items)

    if query_count == 0:
        return {"error": "no_valid_queries"}  # type: ignore[return-value]

    avg = {key: value / query_count for key, value in metrics_sum.items()}
    avg["valid_query_count"] = query_count
    avg["avg_candidates_per_query"] = total_candidates / max(query_count, 1)
    return avg


def evaluate_score_maps_per_query(
    score_maps: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    valid_queries: List[str],
) -> Dict[str, Dict[str, float]]:
    """Return ranking metrics for each query, used for paired significance tests."""
    per_query: Dict[str, Dict[str, float]] = {}

    for qid in valid_queries:
        items = query_groups.get(qid, [])
        if not items:
            continue

        score_map = score_maps.get(qid, {})
        sorted_pairs = rank_scored_candidates(score_map, items)

        scores = [s for s, _, _, _ in sorted_pairs]
        labels = [l for _, _, l, _ in sorted_pairs]
        relevances = [r for _, _, _, r in sorted_pairs]

        metrics = compute_ranking_metrics(scores, labels, relevances)
        per_query[qid] = {
            key: float(value)
            for key, value in metrics.items()
            if isinstance(value, (int, float))
        }
        per_query[qid]["candidate_count"] = float(len(items))

    return per_query


def shorten_text(text: str, max_chars: int = 180) -> str:
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def case_summary(case_map: Dict[str, Dict[str, Any]], case_id: str) -> Dict[str, Any]:
    case = case_map.get(case_id, {})
    text = case.get("raw_text") or case.get("text") or case.get("fact") or ""
    return {
        "case_id": case_id,
        "case_name": case.get("case_name") or case.get("title") or "",
        "charges": case.get("charges", []),
        "text": shorten_text(text),
    }


def rank_query_items(
    query_id: str,
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    primary_scores: Dict[str, Dict[str, float]],
    case_map: Dict[str, Dict[str, Any]],
    topk: int,
    secondary_scores: Optional[Dict[str, Dict[str, float]]] = None,
    primary_name: str = "score",
    secondary_name: str = "other_score",
) -> List[Dict[str, Any]]:
    items = query_groups.get(query_id, [])
    primary_map = primary_scores.get(query_id, {})
    secondary_map = secondary_scores.get(query_id, {}) if secondary_scores is not None else {}

    ranked = rank_scored_candidates(primary_map, items)

    rows: List[Dict[str, Any]] = []
    for rank, (score, cid, label, relevance) in enumerate(ranked[:topk], 1):
        row = {
            "rank": rank,
            "case_id": cid,
            "label": label,
            "relevance": relevance,
            primary_name: score,
            "case": case_summary(case_map, cid),
        }
        if secondary_scores is not None:
            row[secondary_name] = float(secondary_map.get(cid, -1e9))
        rows.append(row)

    return rows


def build_case_analysis_entries(
    fold_index: int,
    test_query_groups: Dict[str, List[Tuple[str, int, float]]],
    test_valid_queries: List[str],
    case_map: Dict[str, Dict[str, Any]],
    baseline_scores: Dict[str, Dict[str, float]],
    target_scores: Dict[str, Dict[str, float]],
    baseline_per_query: Dict[str, Dict[str, float]],
    target_per_query: Dict[str, Dict[str, float]],
    metric: str,
    top_queries: int,
    topk: int,
    direction: str = "improved",
    baseline_score_name: str = "baseline_score",
    target_score_name: str = "fused_score",
) -> List[Dict[str, Any]]:
    candidates = []
    for qid in test_valid_queries:
        if qid not in baseline_per_query or qid not in target_per_query:
            continue
        before = baseline_per_query[qid].get(metric)
        after = target_per_query[qid].get(metric)
        if not isinstance(before, (int, float)) or not isinstance(after, (int, float)):
            continue
        candidates.append((float(after) - float(before), qid, float(before), float(after)))

    if direction == "regressed":
        candidates.sort(key=lambda x: x[0])
    else:
        candidates.sort(key=lambda x: x[0], reverse=True)
    entries: List[Dict[str, Any]] = []

    for delta, qid, before, after in candidates[:top_queries]:
        entries.append(
            {
                "analysis_direction": direction,
                "fold_index": fold_index,
                "query_id": qid,
                "metric": metric,
                "baseline_metric": before,
                "target_metric": after,
                "delta": delta,
                "query_case": case_summary(case_map, qid),
                "baseline_top": rank_query_items(
                    qid,
                    test_query_groups,
                    baseline_scores,
                    case_map,
                    topk,
                    secondary_scores=target_scores,
                    primary_name=baseline_score_name,
                    secondary_name=target_score_name,
                ),
                "target_top": rank_query_items(
                    qid,
                    test_query_groups,
                    target_scores,
                    case_map,
                    topk,
                    secondary_scores=baseline_scores,
                    primary_name=target_score_name,
                    secondary_name=baseline_score_name,
                ),
            }
        )

    return entries


def fused_test_scores_from_block(
    baseline_scores: Dict[str, Dict[str, float]],
    model_scores: Dict[str, Dict[str, float]],
    test_query_groups: Dict[str, List[Tuple[str, int, float]]],
    fusion_block: Dict[str, Any],
) -> Dict[str, Dict[str, float]]:
    alpha = float(fusion_block.get("best_alpha", 0.5))
    return fuse_score_maps(
        minmax_normalize_scores(baseline_scores, test_query_groups),
        minmax_normalize_scores(model_scores, test_query_groups),
        test_query_groups,
        alpha,
    )


def build_selected_case_analysis_entries(
    args,
    fold_index: int,
    test_query_groups: Dict[str, List[Tuple[str, int, float]]],
    test_valid_queries: List[str],
    case_map: Dict[str, Dict[str, Any]],
    model_scores: Dict[str, Dict[str, float]],
    baseline_scores_by_name: Dict[str, Dict[str, Dict[str, float]]],
    baseline_per_query_by_name: Dict[str, Dict[str, Dict[str, float]]],
    fusion_blocks_by_name: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    baseline = args.case_analysis_baseline
    baseline_scores = baseline_scores_by_name.get(baseline)
    baseline_per_query = baseline_per_query_by_name.get(baseline)
    fusion_block = fusion_blocks_by_name.get(baseline)

    if baseline_scores is None or baseline_per_query is None or not fusion_block:
        print(f"  [warning] skipped case analysis: baseline '{baseline}' is unavailable")
        return []

    target_scores = fused_test_scores_from_block(baseline_scores, model_scores, test_query_groups, fusion_block)
    target_per_query = fusion_block.get("test_per_query_metrics")
    if not isinstance(target_per_query, dict):
        target_per_query = evaluate_score_maps_per_query(target_scores, test_query_groups, test_valid_queries)

    display_names = {
        "tfidf": ("TF-IDF", "TF-IDF+LSE", "tfidf_score", "fused_score"),
        "bm25": ("BM25", "BM25+LSE", "bm25_score", "fused_score"),
        "dense": ("Dense", "Dense+LSE", "dense_score", "fused_score"),
    }
    _, _, baseline_score_name, target_score_name = display_names.get(
        baseline, (baseline.upper(), f"{baseline.upper()}+LSE", "baseline_score", "fused_score")
    )

    return build_case_analysis_entries(
        fold_index,
        test_query_groups,
        test_valid_queries,
        case_map,
        baseline_scores,
        target_scores,
        baseline_per_query,
        target_per_query,
        args.case_analysis_metric,
        args.case_analysis_queries,
        args.case_analysis_topk,
        args.case_analysis_direction,
        baseline_score_name=baseline_score_name,
        target_score_name=target_score_name,
    )


def case_analysis_display_names(baseline: str) -> Tuple[str, str]:
    names = {
        "tfidf": ("TF-IDF", "TF-IDF+LSE"),
        "bm25": ("BM25", "BM25+LSE"),
        "dense": ("Dense", "Dense+LSE"),
    }
    return names.get(baseline, (baseline.upper(), f"{baseline.upper()}+LSE"))


def build_bm25_scores(
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    valid_queries: List[str],
    case_tokens: Dict[str, List[str]],
) -> Dict[str, Dict[str, float]]:
    all_candidate_ids = sorted({cid for items in query_groups.values() for cid, _, _ in items})
    bm25_corpus = [case_tokens.get(cid, []) for cid in all_candidate_ids]
    doc_index = {cid: idx for idx, cid in enumerate(all_candidate_ids)}

    bm25 = BM25(k1=BM25_K1, b=BM25_B)
    bm25.fit(bm25_corpus)

    scores_by_query: Dict[str, Dict[str, float]] = {}
    for qid in valid_queries:
        query_tokens = case_tokens.get(qid, [])
        if not query_tokens:
            continue
        score_map: Dict[str, float] = {}
        for cid, _, _ in query_groups[qid]:
            score_map[cid] = bm25.score_one(query_tokens, doc_index[cid])
        scores_by_query[qid] = score_map
    return scores_by_query


def build_tfidf_scores(
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    valid_queries: List[str],
    case_texts: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity

    all_candidate_ids = sorted({cid for items in query_groups.values() for cid, _, _ in items})
    doc_texts = [case_texts.get(cid, "") for cid in all_candidate_ids]
    doc_index = {cid: idx for idx, cid in enumerate(all_candidate_ids)}

    vectorizer = TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 2),
        max_features=50000,
        sublinear_tf=True,
    )
    tfidf_matrix = vectorizer.fit_transform(doc_texts)

    scores_by_query: Dict[str, Dict[str, float]] = {}
    for qid in valid_queries:
        query_text = case_texts.get(qid, "")
        if not query_text.strip():
            continue
        query_vec = vectorizer.transform([query_text])
        cids = [cid for cid, _, _ in query_groups[qid]]
        indices = [doc_index[cid] for cid in cids]
        sims = cosine_similarity(query_vec, tfidf_matrix[indices])[0].tolist()
        scores_by_query[qid] = {cid: float(score) for cid, score in zip(cids, sims)}
    return scores_by_query


def load_dense_encoder(model_name: str, device_arg: str = "auto"):
    import json
    import torch
    from transformers import AutoModel, AutoTokenizer, BertModel, BertTokenizer

    if device_arg == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = device_arg

    resolved_model_path = resolve_existing_path(model_name)
    if resolved_model_path.exists() and str(resolved_model_path) != model_name:
        print(f"  dense model path resolved: {model_name} -> {resolved_model_path}")
        model_name = str(resolved_model_path)

    model_path = Path(model_name)
    local_files_only = model_path.is_dir()
    config_obj = {}
    if model_path.is_dir():
        config_path = model_path / "config.json"
        transformer_dir = model_path / "0_Transformer"
        if transformer_dir.is_dir():
            use_transformer_dir = not config_path.exists()
            if config_path.exists():
                try:
                    with open(config_path, "r", encoding="utf-8") as f:
                        config_obj = json.load(f)
                    use_transformer_dir = not config_obj.get("model_type")
                except (OSError, json.JSONDecodeError):
                    use_transformer_dir = True
            if use_transformer_dir:
                print(f"  dense model looks like sentence-transformers format; using {transformer_dir}")
                model_name = str(transformer_dir)
                model_path = Path(model_name)
                config_path = model_path / "config.json"

        if config_path.exists():
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    config_obj = json.load(f)
            except (OSError, json.JSONDecodeError):
                config_obj = {}
            print(f"  dense config: {config_path}")
            print(f"  dense config model_type: {config_obj.get('model_type')}")

    is_local_bert = False
    if model_path.is_dir():
        architectures = config_obj.get("architectures") or []
        is_local_bert = (
            config_obj.get("model_type") == "bert"
            or "BertModel" in architectures
        )

    if is_local_bert:
        if not (model_path / "vocab.txt").exists():
            existing_files = sorted(p.name for p in model_path.iterdir() if p.is_file())
            raise FileNotFoundError(
                f"Local BERT dense model requires vocab.txt, but it was not found in {model_path}. "
                f"Existing files: {existing_files}"
            )
        print("  dense local BERT detected; using BertTokenizer/BertModel")
        tokenizer = BertTokenizer.from_pretrained(model_name, local_files_only=True)
        model = BertModel.from_pretrained(model_name, local_files_only=True).to(device)
        model.eval()
        return tokenizer, model, device

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=local_files_only)
        model = AutoModel.from_pretrained(model_name, local_files_only=local_files_only).to(device)
    except ValueError as exc:
        if not model_path.is_dir():
            raise
        if not (model_path / "vocab.txt").exists():
            existing_files = sorted(p.name for p in model_path.iterdir() if p.is_file())
            raise FileNotFoundError(
                f"Auto dense model loading failed and vocab.txt was not found in {model_path}. "
                f"Existing files: {existing_files}. Original error: {exc}"
            ) from exc
        print("  [warning] AutoModel failed; falling back to BertTokenizer/BertModel for local dense model")
        print(f"  [warning] original error: {exc}")
        tokenizer = BertTokenizer.from_pretrained(model_name, local_files_only=True)
        model = BertModel.from_pretrained(model_name, local_files_only=True).to(device)
    model.eval()
    return tokenizer, model, device


def dense_mean_pool(last_hidden_state, attention_mask):
    import torch

    mask = attention_mask.unsqueeze(-1).to(last_hidden_state.dtype)
    pooled = (last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1e-12)
    return torch.nn.functional.normalize(pooled, p=2, dim=1)


def encode_dense_texts(
    case_ids: List[str],
    case_texts: Dict[str, str],
    tokenizer,
    model,
    device: str,
    batch_size: int,
    max_length: int,
) -> Dict[str, Any]:
    import torch

    embeddings: Dict[str, Any] = {}
    with torch.no_grad():
        for start in range(0, len(case_ids), batch_size):
            batch_ids = case_ids[start:start + batch_size]
            texts = [case_texts.get(case_id, "") for case_id in batch_ids]
            encoded = tokenizer(
                texts,
                max_length=max_length,
                padding=True,
                truncation=True,
                return_tensors="pt",
            )
            encoded = {key: value.to(device) for key, value in encoded.items()}
            outputs = model(**encoded)
            batch_embeddings = dense_mean_pool(outputs.last_hidden_state, encoded["attention_mask"]).cpu()
            for case_id, embedding in zip(batch_ids, batch_embeddings):
                embeddings[case_id] = embedding
    return embeddings


def build_dense_scores(
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    valid_queries: List[str],
    case_texts: Dict[str, str],
    tokenizer,
    model,
    device: str,
    batch_size: int,
    max_length: int,
) -> Dict[str, Dict[str, float]]:
    import torch

    needed_case_ids = set(valid_queries)
    for qid in valid_queries:
        for cid, _, _ in query_groups.get(qid, []):
            needed_case_ids.add(cid)

    case_ids = sorted(needed_case_ids)
    print(f"  dense encoding cases: {len(case_ids)}")
    embeddings = encode_dense_texts(case_ids, case_texts, tokenizer, model, device, batch_size, max_length)

    scores_by_query: Dict[str, Dict[str, float]] = {}
    for qid in valid_queries:
        if qid not in embeddings:
            continue
        cids = [cid for cid, _, _ in query_groups.get(qid, []) if cid in embeddings]
        if not cids:
            continue
        query_embedding = embeddings[qid]
        candidate_embeddings = torch.stack([embeddings[cid] for cid in cids])
        sims = torch.mv(candidate_embeddings, query_embedding).tolist()
        scores_by_query[qid] = {cid: float(score) for cid, score in zip(cids, sims)}
    return scores_by_query


def resolve_model_input_mode(checkpoint_obj: Any, explicit_input_mode: Optional[str]) -> str:
    if explicit_input_mode:
        return explicit_input_mode
    if isinstance(checkpoint_obj, dict):
        if checkpoint_obj.get("input_mode"):
            return str(checkpoint_obj["input_mode"])
        config_block = checkpoint_obj.get("config")
        if isinstance(config_block, dict) and config_block.get("input_mode"):
            return str(config_block["input_mode"])
    return "full_graph"


def resolve_node_interaction(checkpoint_obj: Any) -> str:
    if not isinstance(checkpoint_obj, dict):
        return "full"
    config_block = checkpoint_obj.get("config", {})
    values = [checkpoint_obj.get("node_interaction")]
    if isinstance(config_block, dict):
        values.append(config_block.get("node_interaction"))
    values = [value for value in values if value is not None]
    if any(value not in ("full", "none") for value in values) or len(set(values)) > 1:
        raise ValueError("Invalid or conflicting checkpoint node_interaction metadata")
    return values[0] if values else "full"


def resolve_case_representation(checkpoint_obj: Any) -> str:
    if not isinstance(checkpoint_obj, dict):
        return "nodes"
    config_block = checkpoint_obj.get("config", {})
    values = [checkpoint_obj.get("case_representation")]
    if isinstance(config_block, dict):
        values.append(config_block.get("case_representation"))
    values = [value for value in values if value is not None]
    if any(value not in ("nodes", "flat_concat") for value in values) or len(set(values)) > 1:
        raise ValueError("Invalid or conflicting checkpoint case_representation metadata")
    return values[0] if values else "nodes"


def resolve_flat_max_seq_len(checkpoint_obj: Any) -> int:
    if not isinstance(checkpoint_obj, dict):
        return 256
    config_block = checkpoint_obj.get("config", {})
    values = [checkpoint_obj.get("flat_max_seq_len")]
    if isinstance(config_block, dict):
        values.append(config_block.get("flat_max_seq_len"))
    values = [value for value in values if value is not None]
    if any(type(value) is not int or not 2 <= value <= 512 for value in values) or len(set(values)) > 1:
        raise ValueError("Invalid or conflicting checkpoint flat_max_seq_len metadata")
    return values[0] if values else 256


def validate_case_layout(checkpoint_obj: Any, config):
    representation = getattr(config, "CASE_REPRESENTATION", "nodes")
    if resolve_case_representation(checkpoint_obj) != representation:
        raise ValueError("Checkpoint has a different case representation")
    if (representation == "flat_concat"
            and resolve_flat_max_seq_len(checkpoint_obj) != config.FLAT_MAX_SEQ_LEN):
        raise ValueError("Checkpoint has a different flat sequence budget")
    if representation == "flat_concat":
        block = checkpoint_obj.get("config", {}) if isinstance(checkpoint_obj, dict) else {}
        values = [checkpoint_obj.get("input_mode")] if isinstance(checkpoint_obj, dict) else []
        if isinstance(block, dict):
            values.append(block.get("input_mode"))
        values = [value for value in values if value is not None]
        if (not values or any(value not in ("raw_text", "raw_text+charges") for value in values)
                or len(set(values)) != 1 or values[0] != config.INPUT_MODE):
            raise ValueError("Checkpoint has a different or conflicting flat input mode")


def load_model_checkpoint(checkpoint_path: str, explicit_input_mode: Optional[str]):
    import torch
    from transformers import AutoTokenizer

    from config import LSEConfig
    from lse_model import LSEMatchModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    resolved_checkpoint_path = resolve_checkpoint_path(checkpoint_path)
    if not resolved_checkpoint_path.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {checkpoint_path}\n"
            f"Searched paths:\n{format_checkpoint_search_message(checkpoint_path)}"
        )
    if str(resolved_checkpoint_path) != checkpoint_path:
        print(f"  checkpoint path resolved: {checkpoint_path} -> {resolved_checkpoint_path}")
    checkpoint = torch.load(str(resolved_checkpoint_path), map_location=device, weights_only=False)

    config = LSEConfig()
    config.INPUT_MODE = resolve_model_input_mode(checkpoint, explicit_input_mode)
    config.NODE_INTERACTION = resolve_node_interaction(checkpoint)
    config.CASE_REPRESENTATION = resolve_case_representation(checkpoint)
    config.FLAT_MAX_SEQ_LEN = resolve_flat_max_seq_len(checkpoint)
    validate_case_layout(checkpoint, config)

    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
    model = LSEMatchModel(config).to(device)

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]
    else:
        state_dict = checkpoint
    model.load_state_dict(state_dict)
    model.eval()

    return device, config, tokenizer, model


def score_pairs_with_model(
    cases_jsonl: str,
    pairs_jsonl: str,
    tokenizer,
    model,
    config,
    device: str,
    batch_size: int,
    encoded_cases: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
    import torch
    from torch.utils.data import DataLoader

    from data import LSEDataset, lse_collate_fn

    dataset = LSEDataset(
        cases_jsonl,
        pairs_jsonl,
        tokenizer,
        config,
        encoded_cases=encoded_cases,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
        collate_fn=lse_collate_fn,
    )

    scores_by_query: Dict[str, Dict[str, float]] = defaultdict(dict)
    with torch.no_grad():
        for batch in loader:
            batch_case_a = {k: v.to(device) for k, v in batch["case_a"].items()}
            batch_case_b = {k: v.to(device) for k, v in batch["case_b"].items()}
            outputs = model(batch_case_a, batch_case_b)
            probs = torch.sigmoid(outputs["match_logit"]).cpu().tolist()
            for qid, cid, score in zip(batch["case_id_a"], batch["case_id_b"], probs):
                scores_by_query[qid][cid] = float(score)
    return dict(scores_by_query), dataset.encoded_cases


def write_filtered_cases_jsonl(cases_jsonl: str, needed_case_ids: Set[str]) -> Tuple[str, int, int]:
    tmp = tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False)
    tmp_path = tmp.name
    kept = 0
    loaded = 0
    try:
        with open(cases_jsonl, "r", encoding="utf-8") as src:
            for line in src:
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                loaded += 1
                case_id = row.get("case_id")
                if case_id in needed_case_ids:
                    tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
                    kept += 1
    finally:
        tmp.close()
    return tmp_path, loaded, kept


def score_query_groups_with_model(
    cases_jsonl: str,
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    tokenizer,
    model,
    config,
    device: str,
    batch_size: int,
    encoded_cases: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Dict[str, Any]]]:
    needed_case_ids = set(query_groups.keys())
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", suffix=".jsonl", delete=False) as tmp:
        tmp_path = tmp.name
        for qid, items in query_groups.items():
            for cid, label, relevance in items:
                needed_case_ids.add(cid)
                pair_type = "positive" if int(label) == 1 else "easy_negative"
                row = {
                    "case_id_a": qid,
                    "case_id_b": cid,
                    "label": int(label),
                    "relevance": float(relevance),
                    "pair_type": pair_type,
                    "negative_type": pair_type,
                }
                tmp.write(json.dumps(row, ensure_ascii=False) + "\n")
    filtered_cases_path, cases_loaded, cases_kept = write_filtered_cases_jsonl(cases_jsonl, needed_case_ids)
    if cases_kept < len(needed_case_ids):
        missing = len(needed_case_ids) - cases_kept
        print(f"  [warning] model scoring missing {missing} referenced cases after filtering")
    print(f"  model scoring cases: {cases_kept}/{cases_loaded} kept for current query pool")
    try:
        return score_pairs_with_model(
            filtered_cases_path,
            tmp_path,
            tokenizer,
            model,
            config,
            device,
            batch_size,
            encoded_cases=encoded_cases,
        )
    finally:
        try:
            os.remove(tmp_path)
        except OSError:
            pass
        try:
            os.remove(filtered_cases_path)
        except OSError:
            pass


def minmax_normalize_scores(
    score_maps: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
) -> Dict[str, Dict[str, float]]:
    normalized: Dict[str, Dict[str, float]] = {}
    for qid, items in query_groups.items():
        query_scores = score_maps.get(qid, {})
        cids = [cid for cid, _, _ in items if cid in query_scores]
        if not cids:
            continue
        values = [float(query_scores[cid]) for cid in cids]
        lo = min(values)
        hi = max(values)
        if hi <= lo + 1e-12:
            normalized[qid] = {cid: 0.0 for cid in cids}
        else:
            scale = hi - lo
            normalized[qid] = {cid: (float(query_scores[cid]) - lo) / scale for cid in cids}
    return normalized


def fuse_score_maps(
    lexical_scores: Dict[str, Dict[str, float]],
    model_scores: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    alpha: float,
) -> Dict[str, Dict[str, float]]:
    fused: Dict[str, Dict[str, float]] = {}
    for qid, items in query_groups.items():
        lex_map = lexical_scores.get(qid, {})
        model_map = model_scores.get(qid, {})
        q_scores: Dict[str, float] = {}
        for cid, _, _ in items:
            lex = float(lex_map.get(cid, 0.0))
            mdl = float(model_map.get(cid, 0.0))
            q_scores[cid] = alpha * lex + (1.0 - alpha) * mdl
        fused[qid] = q_scores
    return fused


def fuse_three_score_maps(
    first_scores: Dict[str, Dict[str, float]],
    second_scores: Dict[str, Dict[str, float]],
    third_scores: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    first_weight: float,
    second_weight: float,
) -> Dict[str, Dict[str, float]]:
    third_weight = 1.0 - first_weight - second_weight
    fused: Dict[str, Dict[str, float]] = {}
    for qid, items in query_groups.items():
        first_map = first_scores.get(qid, {})
        second_map = second_scores.get(qid, {})
        third_map = third_scores.get(qid, {})
        q_scores: Dict[str, float] = {}
        for cid, _, _ in items:
            first = float(first_map.get(cid, 0.0))
            second = float(second_map.get(cid, 0.0))
            third = float(third_map.get(cid, 0.0))
            q_scores[cid] = first_weight * first + second_weight * second + third_weight * third
        fused[qid] = q_scores
    return fused


def compute_query_signal_reliability(values: Iterable[float]) -> float:
    """Estimate how decisively one signal separates candidates for one query."""
    finite_values = [float(value) for value in values if math.isfinite(float(value))]
    if len(finite_values) < 2:
        return 0.0
    if max(finite_values) - min(finite_values) <= 1e-12:
        return 0.0
    ordered = sorted(finite_values, reverse=True)
    top_margin = max(0.0, min(1.0, ordered[0] - ordered[1]))
    mean = sum(finite_values) / len(finite_values)
    variance = sum((value - mean) ** 2 for value in finite_values) / len(finite_values)
    spread = max(0.0, min(1.0, 2.0 * math.sqrt(variance)))
    return max(0.0, min(1.0, 0.5 * (top_margin + spread)))


def compute_adaptive_query_weights(
    prior_weights: Tuple[float, float, float],
    reliabilities: Tuple[float, float, float],
    temperature: float,
) -> Tuple[float, float, float]:
    """Combine fixed validation priors with query-specific signal reliability."""
    if temperature <= 0 or not math.isfinite(temperature):
        raise ValueError(f"temperature must be a finite positive number, got {temperature}")
    if len(prior_weights) != 3 or len(reliabilities) != 3:
        raise ValueError("prior_weights and reliabilities must each contain three values")
    if any(weight < 0 or not math.isfinite(weight) for weight in prior_weights):
        raise ValueError(f"prior_weights must be finite and nonnegative, got {prior_weights}")
    if any(value < 0 or not math.isfinite(value) for value in reliabilities):
        raise ValueError(f"reliabilities must be finite and nonnegative, got {reliabilities}")

    prior_total = sum(prior_weights)
    if prior_total <= 0:
        raise ValueError("prior_weights must have a positive sum")
    normalized_prior = tuple(weight / prior_total for weight in prior_weights)
    if all(value <= 1e-12 for value in reliabilities):
        return normalized_prior

    log_scores = [
        math.log(prior) + reliability / temperature if prior > 0 else float("-inf")
        for prior, reliability in zip(normalized_prior, reliabilities)
    ]
    max_log_score = max(log_scores)
    exp_scores = [
        math.exp(score - max_log_score) if math.isfinite(score) else 0.0
        for score in log_scores
    ]
    score_total = sum(exp_scores)
    if score_total <= 0 or not math.isfinite(score_total):
        return normalized_prior
    return tuple(score / score_total for score in exp_scores)


def adaptive_fuse_three_score_maps(
    first_scores: Dict[str, Dict[str, float]],
    second_scores: Dict[str, Dict[str, float]],
    third_scores: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
    prior_weights: Tuple[float, float, float],
    temperature: float,
) -> Tuple[Dict[str, Dict[str, float]], Dict[str, Tuple[float, float, float]]]:
    """Fuse three per-query-normalized signals with query-specific weights."""
    fused: Dict[str, Dict[str, float]] = {}
    query_weights: Dict[str, Tuple[float, float, float]] = {}
    for qid, items in query_groups.items():
        cids = [cid for cid, _, _ in items]
        first_map = first_scores.get(qid, {})
        second_map = second_scores.get(qid, {})
        third_map = third_scores.get(qid, {})
        first_values = [float(first_map.get(cid, 0.0)) for cid in cids]
        second_values = [float(second_map.get(cid, 0.0)) for cid in cids]
        third_values = [float(third_map.get(cid, 0.0)) for cid in cids]
        reliabilities = (
            compute_query_signal_reliability(first_values),
            compute_query_signal_reliability(second_values),
            compute_query_signal_reliability(third_values),
        )
        weights = compute_adaptive_query_weights(prior_weights, reliabilities, temperature)
        query_weights[qid] = weights
        fused[qid] = {
            cid: weights[0] * first_values[index]
            + weights[1] * second_values[index]
            + weights[2] * third_values[index]
            for index, cid in enumerate(cids)
        }
    return fused, query_weights


def filter_score_maps(
    score_maps: Dict[str, Dict[str, float]],
    query_groups: Dict[str, List[Tuple[str, int, float]]],
) -> Dict[str, Dict[str, float]]:
    filtered: Dict[str, Dict[str, float]] = {}
    for qid, items in query_groups.items():
        base_map = score_maps.get(qid, {})
        filtered[qid] = {cid: float(base_map.get(cid, 0.0)) for cid, _, _ in items}
    return filtered


def generate_alphas(step: float) -> List[float]:
    if step <= 0 or step > 1:
        raise ValueError(f"alpha_step must be in (0, 1], got {step}")
    alphas = []
    value = 0.0
    while value < 1.0 + 1e-9:
        alphas.append(round(min(value, 1.0), 6))
        value += step
    if alphas[-1] != 1.0:
        alphas.append(1.0)
    return alphas


def parse_gate_temperatures(value: str) -> List[float]:
    """Parse a comma-separated, positive temperature grid for reliability gating."""
    if not value or not value.strip():
        raise ValueError("gate_temperatures must contain at least one positive value")
    temperatures: List[float] = []
    seen = set()
    for raw_value in value.split(","):
        raw_value = raw_value.strip()
        if not raw_value:
            raise ValueError(f"invalid empty gate temperature in {value!r}")
        try:
            temperature = float(raw_value)
        except ValueError as exc:
            raise ValueError(f"invalid gate temperature {raw_value!r}") from exc
        if temperature <= 0 or not math.isfinite(temperature):
            raise ValueError(f"gate temperatures must be finite and positive, got {temperature}")
        if temperature not in seen:
            temperatures.append(temperature)
            seen.add(temperature)
    return temperatures


def sweep_fusion_alpha(
    lexical_val_scores: Dict[str, Dict[str, float]],
    model_val_scores: Dict[str, Dict[str, float]],
    val_query_groups: Dict[str, List[Tuple[str, int, float]]],
    val_valid_queries: List[str],
    lexical_test_scores: Dict[str, Dict[str, float]],
    model_test_scores: Dict[str, Dict[str, float]],
    test_query_groups: Dict[str, List[Tuple[str, int, float]]],
    test_valid_queries: List[str],
    metric_name: str,
    alpha_step: float,
) -> Dict[str, Any]:
    best_result: Optional[Dict[str, Any]] = None
    alpha_curve: List[Dict[str, Any]] = []
    val_lex_norm = minmax_normalize_scores(lexical_val_scores, val_query_groups)
    val_model_norm = minmax_normalize_scores(model_val_scores, val_query_groups)
    test_lex_norm = minmax_normalize_scores(lexical_test_scores, test_query_groups)
    test_model_norm = minmax_normalize_scores(model_test_scores, test_query_groups)

    for alpha in generate_alphas(alpha_step):
        val_fused = fuse_score_maps(val_lex_norm, val_model_norm, val_query_groups, alpha)
        val_metrics = evaluate_score_maps(val_fused, val_query_groups, val_valid_queries)
        metric_value = float(val_metrics.get(metric_name, float("-inf")))
        test_fused = fuse_score_maps(test_lex_norm, test_model_norm, test_query_groups, alpha)
        test_metrics = evaluate_score_maps(test_fused, test_query_groups, test_valid_queries)

        alpha_curve.append(
            {
                "alpha": alpha,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "score_normalization": "per-query minmax",
            }
        )

        if best_result is None or metric_value > best_result["best_val_metric_value"]:
            test_per_query_metrics = evaluate_score_maps_per_query(test_fused, test_query_groups, test_valid_queries)
            best_result = {
                "best_alpha": alpha,
                "best_val_metric": metric_name,
                "best_val_metric_value": metric_value,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "test_per_query_metrics": test_per_query_metrics,
                "score_normalization": "per-query minmax",
            }

    if best_result is not None:
        best_result["alpha_curve"] = alpha_curve
    return best_result or {}


def sweep_three_way_fusion(
    first_val_scores: Dict[str, Dict[str, float]],
    second_val_scores: Dict[str, Dict[str, float]],
    third_val_scores: Dict[str, Dict[str, float]],
    val_query_groups: Dict[str, List[Tuple[str, int, float]]],
    val_valid_queries: List[str],
    first_test_scores: Dict[str, Dict[str, float]],
    second_test_scores: Dict[str, Dict[str, float]],
    third_test_scores: Dict[str, Dict[str, float]],
    test_query_groups: Dict[str, List[Tuple[str, int, float]]],
    test_valid_queries: List[str],
    metric_name: str,
    alpha_step: float,
    weight_names: Tuple[str, str, str],
    store_val_per_query_metrics: bool = False,
) -> Dict[str, Any]:
    best_result: Optional[Dict[str, Any]] = None
    weight_curve: List[Dict[str, Any]] = []
    alphas = generate_alphas(alpha_step)

    val_first_norm = minmax_normalize_scores(first_val_scores, val_query_groups)
    val_second_norm = minmax_normalize_scores(second_val_scores, val_query_groups)
    val_third_norm = minmax_normalize_scores(third_val_scores, val_query_groups)
    test_first_norm = minmax_normalize_scores(first_test_scores, test_query_groups)
    test_second_norm = minmax_normalize_scores(second_test_scores, test_query_groups)
    test_third_norm = minmax_normalize_scores(third_test_scores, test_query_groups)

    for first_weight in alphas:
        for second_weight in alphas:
            if first_weight + second_weight > 1.0 + 1e-9:
                continue
            third_weight = round(1.0 - first_weight - second_weight, 6)
            val_fused = fuse_three_score_maps(
                val_first_norm,
                val_second_norm,
                val_third_norm,
                val_query_groups,
                first_weight,
                second_weight,
            )
            val_metrics = evaluate_score_maps(val_fused, val_query_groups, val_valid_queries)
            metric_value = float(val_metrics.get(metric_name, float("-inf")))
            test_fused = fuse_three_score_maps(
                test_first_norm,
                test_second_norm,
                test_third_norm,
                test_query_groups,
                first_weight,
                second_weight,
            )
            test_metrics = evaluate_score_maps(test_fused, test_query_groups, test_valid_queries)
            weights = {
                weight_names[0]: first_weight,
                weight_names[1]: second_weight,
                weight_names[2]: third_weight,
            }
            curve_entry: Dict[str, Any] = {
                "weights": weights,
                "val_metrics": val_metrics,
                "test_metrics": test_metrics,
                "score_normalization": "per-query minmax",
            }
            if store_val_per_query_metrics:
                val_per_query = evaluate_score_maps_per_query(
                    val_fused, val_query_groups, val_valid_queries
                )
                curve_entry["val_per_query_metric"] = {
                    qid: float(query_metrics[metric_name])
                    for qid, query_metrics in val_per_query.items()
                    if metric_name in query_metrics
                }
            weight_curve.append(curve_entry)

            if best_result is None or metric_value > best_result["best_val_metric_value"]:
                test_per_query_metrics = evaluate_score_maps_per_query(
                    test_fused, test_query_groups, test_valid_queries
                )
                best_result = {
                    "best_weights": weights,
                    "best_val_metric": metric_name,
                    "best_val_metric_value": metric_value,
                    "val_metrics": val_metrics,
                    "test_metrics": test_metrics,
                    "test_per_query_metrics": test_per_query_metrics,
                    "score_normalization": "per-query minmax",
                }

    if best_result is not None:
        best_result["weight_curve"] = weight_curve
    return best_result or {}


def _named_query_weights(
    query_weights: Dict[str, Tuple[float, float, float]],
    weight_names: Tuple[str, str, str],
) -> Dict[str, Dict[str, float]]:
    return {
        qid: {
            weight_names[0]: weights[0],
            weight_names[1]: weights[1],
            weight_names[2]: weights[2],
        }
        for qid, weights in query_weights.items()
    }


def sweep_reliability_fusion(
    first_val_scores: Dict[str, Dict[str, float]],
    second_val_scores: Dict[str, Dict[str, float]],
    third_val_scores: Dict[str, Dict[str, float]],
    val_query_groups: Dict[str, List[Tuple[str, int, float]]],
    val_valid_queries: List[str],
    first_test_scores: Dict[str, Dict[str, float]],
    second_test_scores: Dict[str, Dict[str, float]],
    third_test_scores: Dict[str, Dict[str, float]],
    test_query_groups: Dict[str, List[Tuple[str, int, float]]],
    test_valid_queries: List[str],
    metric_name: str,
    prior_weights: Tuple[float, float, float],
    weight_names: Tuple[str, str, str],
    temperatures: List[float],
) -> Dict[str, Any]:
    """Tune a reliability-gate temperature on validation and apply it once to test."""
    if not temperatures:
        raise ValueError("temperatures must contain at least one positive value")
    val_first_norm = minmax_normalize_scores(first_val_scores, val_query_groups)
    val_second_norm = minmax_normalize_scores(second_val_scores, val_query_groups)
    val_third_norm = minmax_normalize_scores(third_val_scores, val_query_groups)
    test_first_norm = minmax_normalize_scores(first_test_scores, test_query_groups)
    test_second_norm = minmax_normalize_scores(second_test_scores, test_query_groups)
    test_third_norm = minmax_normalize_scores(third_test_scores, test_query_groups)

    best_result: Optional[Dict[str, Any]] = None
    temperature_curve: List[Dict[str, Any]] = []
    for temperature in temperatures:
        val_fused, val_query_weights = adaptive_fuse_three_score_maps(
            val_first_norm,
            val_second_norm,
            val_third_norm,
            val_query_groups,
            prior_weights,
            temperature,
        )
        val_metrics = evaluate_score_maps(val_fused, val_query_groups, val_valid_queries)
        metric_value = float(val_metrics.get(metric_name, float("-inf")))
        temperature_curve.append(
            {
                "temperature": temperature,
                "val_metrics": val_metrics,
                "score_normalization": "per-query minmax",
            }
        )
        if best_result is None or metric_value > best_result["best_val_metric_value"]:
            best_result = {
                "best_temperature": temperature,
                "best_val_metric": metric_name,
                "best_val_metric_value": metric_value,
                "val_metrics": val_metrics,
                "val_query_weights": _named_query_weights(val_query_weights, weight_names),
            }

    assert best_result is not None
    test_fused, test_query_weights = adaptive_fuse_three_score_maps(
        test_first_norm,
        test_second_norm,
        test_third_norm,
        test_query_groups,
        prior_weights,
        best_result["best_temperature"],
    )
    best_result.update(
        {
            "prior_weights": {
                weight_names[0]: prior_weights[0],
                weight_names[1]: prior_weights[1],
                weight_names[2]: prior_weights[2],
            },
            "test_metrics": evaluate_score_maps(test_fused, test_query_groups, test_valid_queries),
            "test_per_query_metrics": evaluate_score_maps_per_query(
                test_fused, test_query_groups, test_valid_queries
            ),
            "test_query_weights": _named_query_weights(test_query_weights, weight_names),
            "temperature_curve": temperature_curve,
            "score_normalization": "per-query minmax",
            "reliability_definition": "mean(top1-top2 margin, 2*population_std) on normalized scores",
        }
    )
    return best_result


def validate_reliability_fusion_args(args: Any) -> None:
    """Validate the inputs required by the standard reliability-fusion route."""
    if not getattr(args, "reliability_fusion", False):
        return
    requirements = [
        (getattr(args, "three_way_fusion", False), "--reliability_fusion requires --three_way_fusion"),
        (getattr(args, "charge_rule_eval", False), "--reliability_fusion requires --charge_rule_eval"),
        (bool(getattr(args, "checkpoint", None)), "--reliability_fusion requires --checkpoint"),
        (bool(getattr(args, "val_pairs", None)), "--reliability_fusion requires --val_pairs"),
        (getattr(args, "kfolds", 0) <= 1, "--reliability_fusion currently supports standard evaluation only; set --kfolds 0"),
    ]
    for condition, message in requirements:
        if not condition:
            raise ValueError(message)


def run_standard_eval(
    args,
    case_texts: Dict[str, str],
    case_tokens: Dict[str, List[str]],
    case_charges: Dict[str, Set[str]],
) -> Dict[str, Any]:
    print(f"\n[3/5] Loading pair splits")
    test_query_groups = load_query_groups(args.test_pairs)
    test_valid_queries = get_valid_queries(test_query_groups)
    print_split_stats("test", test_query_groups, test_valid_queries)

    val_query_groups = None
    val_valid_queries = None
    if args.val_pairs:
        val_query_groups = load_query_groups(args.val_pairs)
        val_valid_queries = get_valid_queries(val_query_groups)
        print_split_stats("val", val_query_groups, val_valid_queries)

    print(f"\n[4/5] Evaluating lexical baselines")
    test_bm25_scores = build_bm25_scores(test_query_groups, test_valid_queries, case_tokens)
    test_bm25_metrics = evaluate_score_maps(test_bm25_scores, test_query_groups, test_valid_queries)
    test_bm25_per_query = evaluate_score_maps_per_query(test_bm25_scores, test_query_groups, test_valid_queries)
    print_style_metrics("BM25(test)", test_bm25_metrics)

    test_tfidf_scores = build_tfidf_scores(test_query_groups, test_valid_queries, case_texts)
    test_tfidf_metrics = evaluate_score_maps(test_tfidf_scores, test_query_groups, test_valid_queries)
    test_tfidf_per_query = evaluate_score_maps_per_query(test_tfidf_scores, test_query_groups, test_valid_queries)
    print_style_metrics("TF-IDF(test)", test_tfidf_metrics)

    results: Dict[str, Any] = {
        "mode": "standard",
        "bm25": {
            "test_metrics": test_bm25_metrics,
            "test_per_query_metrics": test_bm25_per_query,
        },
        "tfidf": {
            "test_metrics": test_tfidf_metrics,
            "test_per_query_metrics": test_tfidf_per_query,
        },
    }

    test_dense_scores = None
    val_dense_scores = None
    dense_tokenizer = None
    dense_model = None
    dense_device = None
    if args.dense_model:
        try:
            print(f"\n[4/5] Evaluating dense baseline: {args.dense_model}")
            dense_tokenizer, dense_model, dense_device = load_dense_encoder(args.dense_model, args.dense_device)
            print(f"  dense device: {dense_device}")
            test_dense_scores = build_dense_scores(
                test_query_groups,
                test_valid_queries,
                case_texts,
                dense_tokenizer,
                dense_model,
                dense_device,
                args.dense_batch_size,
                args.dense_max_length,
            )
            test_dense_metrics = evaluate_score_maps(test_dense_scores, test_query_groups, test_valid_queries)
            test_dense_per_query = evaluate_score_maps_per_query(
                test_dense_scores, test_query_groups, test_valid_queries
            )
            print_style_metrics("Dense(test)", test_dense_metrics)
            results["dense"] = {
                "model_name": args.dense_model,
                "test_metrics": test_dense_metrics,
                "test_per_query_metrics": test_dense_per_query,
            }
        except Exception as exc:
            if args.strict_dense_model:
                raise
            print(f"  [warning] dense baseline failed, skipped Dense results: {exc}")
            results["dense_error"] = {
                "model_name": args.dense_model,
                "error": repr(exc),
            }

    val_bm25_scores = val_tfidf_scores = None
    if val_query_groups is not None and val_valid_queries is not None:
        val_bm25_scores = build_bm25_scores(val_query_groups, val_valid_queries, case_tokens)
        val_bm25_metrics = evaluate_score_maps(val_bm25_scores, val_query_groups, val_valid_queries)
        val_tfidf_scores = build_tfidf_scores(val_query_groups, val_valid_queries, case_texts)
        val_tfidf_metrics = evaluate_score_maps(val_tfidf_scores, val_query_groups, val_valid_queries)
        results["bm25"]["val_metrics"] = val_bm25_metrics
        results["tfidf"]["val_metrics"] = val_tfidf_metrics
        if test_dense_scores is not None and dense_tokenizer is not None and dense_model is not None:
            try:
                val_dense_scores = build_dense_scores(
                    val_query_groups,
                    val_valid_queries,
                    case_texts,
                    dense_tokenizer,
                    dense_model,
                    dense_device,
                    args.dense_batch_size,
                    args.dense_max_length,
                )
                val_dense_metrics = evaluate_score_maps(val_dense_scores, val_query_groups, val_valid_queries)
                print_style_metrics("Dense(val)", val_dense_metrics)
                results["dense"]["val_metrics"] = val_dense_metrics
            except Exception as exc:
                if args.strict_dense_model:
                    raise
                print(f"  [warning] dense val scoring failed, skipped Dense val/fusion: {exc}")
                results["dense_error"] = {
                    "model_name": args.dense_model,
                    "error": repr(exc),
                }
                val_dense_scores = None

    test_charge_jaccard_scores = None
    val_charge_jaccard_scores = None
    if args.charge_rule_eval:
        print(f"\n[4/5] Evaluating charge-rule baselines")
        for mode in ["exact", "overlap", "jaccard"]:
            test_charge_scores = build_charge_scores(test_query_groups, test_valid_queries, case_charges, mode)
            test_charge_metrics = evaluate_score_maps(test_charge_scores, test_query_groups, test_valid_queries)
            test_charge_per_query = evaluate_score_maps_per_query(
                test_charge_scores, test_query_groups, test_valid_queries
            )
            result_key = f"charge_{mode}"
            results[result_key] = {
                "test_metrics": test_charge_metrics,
                "test_per_query_metrics": test_charge_per_query,
            }
            print_style_metrics(f"Charge-{mode.title()}(test)", test_charge_metrics)
            if mode == "jaccard":
                test_charge_jaccard_scores = test_charge_scores

            if val_query_groups is not None and val_valid_queries is not None:
                val_charge_scores = build_charge_scores(val_query_groups, val_valid_queries, case_charges, mode)
                val_charge_metrics = evaluate_score_maps(val_charge_scores, val_query_groups, val_valid_queries)
                results[result_key]["val_metrics"] = val_charge_metrics
                if mode == "jaccard":
                    val_charge_jaccard_scores = val_charge_scores

        if (
            val_query_groups is not None
            and val_valid_queries is not None
            and test_charge_jaccard_scores is not None
            and val_charge_jaccard_scores is not None
        ):
            charge_fusion_inputs = [
                ("bm25", "BM25", val_bm25_scores, test_bm25_scores),
                ("tfidf", "TF-IDF", val_tfidf_scores, test_tfidf_scores),
            ]
            if val_dense_scores is not None and test_dense_scores is not None:
                charge_fusion_inputs.append(("dense", "Dense", val_dense_scores, test_dense_scores))

            for score_key, display_name, val_scores, test_scores in charge_fusion_inputs:
                if val_scores is None or test_scores is None:
                    continue
                fusion = sweep_fusion_alpha(
                    val_scores,
                    val_charge_jaccard_scores,
                    val_query_groups,
                    val_valid_queries,
                    test_scores,
                    test_charge_jaccard_scores,
                    test_query_groups,
                    test_valid_queries,
                    args.fusion_metric,
                    args.alpha_step,
                )
                results[f"fusion_{score_key}_charge_jaccard"] = fusion
                print(
                    f"\n  {display_name}+Charge-Jaccard best alpha={fusion.get('best_alpha')} "
                    f"({args.fusion_metric}={fusion.get('best_val_metric_value', -1):.4f} on val)"
                )
                print_style_metrics(f"{display_name}+Charge-Jaccard(test)", fusion.get("test_metrics", {}))
        elif val_query_groups is None:
            print("  [warning] val_pairs not provided, skipped lexical + Charge-Jaccard alpha tuning")

    if args.checkpoint:
        resolved_checkpoint = resolve_checkpoint_path(
            args.checkpoint,
            repair_missing_best=not args.no_repair_missing_best_checkpoint,
        )
        if not resolved_checkpoint.exists():
            message = (
                f"Checkpoint not found: {args.checkpoint}\n"
                f"Searched paths:\n{format_checkpoint_search_message(args.checkpoint)}"
            )
            if args.strict_missing_checkpoint:
                raise FileNotFoundError(message)
            print(f"\n[5/5] [warning] {message}")
            print("  skipped LSE model scoring / fusion; lexical and charge-rule results will still be saved")
            results["model_error"] = {
                "checkpoint": args.checkpoint,
                "error": message,
            }
            args.checkpoint = None
        else:
            args.checkpoint = str(resolved_checkpoint)

    if args.checkpoint:
        print(f"\n[5/5] Scoring LSE model: {args.checkpoint}")
        device, model_config, tokenizer, model = load_model_checkpoint(args.checkpoint, args.input_mode)
        print(f"  device: {device}")
        print(f"  model input_mode: {model_config.INPUT_MODE}")

        encoded_cases = None
        model_test_scores, encoded_cases = score_query_groups_with_model(
            args.cases_jsonl,
            test_query_groups,
            tokenizer,
            model,
            model_config,
            device,
            args.batch_size,
            encoded_cases=encoded_cases,
        )
        model_test_metrics = evaluate_score_maps(model_test_scores, test_query_groups, test_valid_queries)
        model_test_per_query = evaluate_score_maps_per_query(model_test_scores, test_query_groups, test_valid_queries)
        print_style_metrics("LSE(test)", model_test_metrics)

        results["model"] = {
            "checkpoint": args.checkpoint,
            "input_mode": model_config.INPUT_MODE,
            "test_metrics": model_test_metrics,
            "test_per_query_metrics": model_test_per_query,
        }

        if args.val_pairs and val_query_groups is not None and val_valid_queries is not None:
            model_val_scores, encoded_cases = score_query_groups_with_model(
                args.cases_jsonl,
                val_query_groups,
                tokenizer,
                model,
                model_config,
                device,
                args.batch_size,
                encoded_cases=encoded_cases,
            )
            model_val_metrics = evaluate_score_maps(model_val_scores, val_query_groups, val_valid_queries)
            print_style_metrics("LSE(val)", model_val_metrics)
            results["model"]["val_metrics"] = model_val_metrics

            if val_bm25_scores is not None:
                bm25_fusion = sweep_fusion_alpha(
                    val_bm25_scores,
                    model_val_scores,
                    val_query_groups,
                    val_valid_queries,
                    test_bm25_scores,
                    model_test_scores,
                    test_query_groups,
                    test_valid_queries,
                    args.fusion_metric,
                    args.alpha_step,
                )
                results["fusion_bm25_model"] = bm25_fusion
                print(
                    f"\n  BM25+LSE best alpha={bm25_fusion.get('best_alpha')} "
                    f"({args.fusion_metric}={bm25_fusion.get('best_val_metric_value', -1):.4f} on val)"
                )
                print_style_metrics("BM25+LSE(test)", bm25_fusion.get("test_metrics", {}))

            if val_tfidf_scores is not None:
                tfidf_fusion = sweep_fusion_alpha(
                    val_tfidf_scores,
                    model_val_scores,
                    val_query_groups,
                    val_valid_queries,
                    test_tfidf_scores,
                    model_test_scores,
                    test_query_groups,
                    test_valid_queries,
                    args.fusion_metric,
                    args.alpha_step,
                )
                results["fusion_tfidf_model"] = tfidf_fusion
                print(
                    f"\n  TF-IDF+LSE best alpha={tfidf_fusion.get('best_alpha')} "
                    f"({args.fusion_metric}={tfidf_fusion.get('best_val_metric_value', -1):.4f} on val)"
                )
                print_style_metrics("TF-IDF+LSE(test)", tfidf_fusion.get("test_metrics", {}))

            if val_dense_scores is not None and test_dense_scores is not None:
                dense_fusion = sweep_fusion_alpha(
                    val_dense_scores,
                    model_val_scores,
                    val_query_groups,
                    val_valid_queries,
                    test_dense_scores,
                    model_test_scores,
                    test_query_groups,
                    test_valid_queries,
                    args.fusion_metric,
                    args.alpha_step,
                )
                results["fusion_dense_model"] = dense_fusion
                print(
                    f"\n  Dense+LSE best alpha={dense_fusion.get('best_alpha')} "
                    f"({args.fusion_metric}={dense_fusion.get('best_val_metric_value', -1):.4f} on val)"
                )
                print_style_metrics("Dense+LSE(test)", dense_fusion.get("test_metrics", {}))

            if args.three_way_fusion:
                if val_charge_jaccard_scores is None or test_charge_jaccard_scores is None:
                    print("  [warning] charge_rule_eval not enabled, skipped lexical + Charge-Jaccard + LSE fusion")
                else:
                    three_way_inputs = [
                        ("bm25", "BM25", val_bm25_scores, test_bm25_scores),
                        ("tfidf", "TF-IDF", val_tfidf_scores, test_tfidf_scores),
                    ]
                    if val_dense_scores is not None and test_dense_scores is not None:
                        three_way_inputs.append(("dense", "Dense", val_dense_scores, test_dense_scores))

                    for score_key, display_name, val_scores, test_scores in three_way_inputs:
                        if val_scores is None or test_scores is None:
                            continue
                        three_way_fusion = sweep_three_way_fusion(
                            val_scores,
                            val_charge_jaccard_scores,
                            model_val_scores,
                            val_query_groups,
                            val_valid_queries,
                            test_scores,
                            test_charge_jaccard_scores,
                            model_test_scores,
                            test_query_groups,
                            test_valid_queries,
                            args.fusion_metric,
                            args.alpha_step,
                            (score_key, "charge_jaccard", "lse"),
                            store_val_per_query_metrics=args.store_fusion_val_per_query,
                        )
                        results[f"fusion_{score_key}_charge_jaccard_model"] = three_way_fusion
                        print(
                            f"\n  {display_name}+Charge-Jaccard+LSE weights="
                            f"{three_way_fusion.get('best_weights')} "
                            f"({args.fusion_metric}={three_way_fusion.get('best_val_metric_value', -1):.4f} on val)"
                        )
                        print_style_metrics(
                            f"{display_name}+Charge-Jaccard+LSE(test)",
                            three_way_fusion.get("test_metrics", {}),
                        )

                        if getattr(args, "reliability_fusion", False):
                            fixed_weights = three_way_fusion.get("best_weights", {})
                            prior_weights = (
                                float(fixed_weights.get(score_key, 0.0)),
                                float(fixed_weights.get("charge_jaccard", 0.0)),
                                float(fixed_weights.get("lse", 0.0)),
                            )
                            reliability_fusion = sweep_reliability_fusion(
                                val_scores,
                                val_charge_jaccard_scores,
                                model_val_scores,
                                val_query_groups,
                                val_valid_queries,
                                test_scores,
                                test_charge_jaccard_scores,
                                model_test_scores,
                                test_query_groups,
                                test_valid_queries,
                                args.fusion_metric,
                                prior_weights,
                                (score_key, "charge_jaccard", "lse"),
                                args.gate_temperatures,
                            )
                            results[
                                f"reliability_fusion_{score_key}_charge_jaccard_model"
                            ] = reliability_fusion
                            print(
                                f"\n  {display_name}+Charge-Jaccard+LSE reliability gate "
                                f"temperature={reliability_fusion.get('best_temperature')} "
                                f"({args.fusion_metric}="
                                f"{reliability_fusion.get('best_val_metric_value', -1):.4f} on val)"
                            )
                            print_style_metrics(
                                f"{display_name}+Charge-Jaccard+LSE-Gated(test)",
                                reliability_fusion.get("test_metrics", {}),
                            )
        else:
            print("  [warning] val_pairs not provided, skipped alpha tuning / fusion")

        if args.case_analysis_output and args.val_pairs and val_query_groups is not None:
            analysis_case_map = load_case_map(args.cases_jsonl)
            baseline_scores_by_name = {
                "tfidf": test_tfidf_scores,
                "bm25": test_bm25_scores,
            }
            baseline_per_query_by_name = {
                "tfidf": test_tfidf_per_query,
                "bm25": test_bm25_per_query,
            }
            fusion_blocks_by_name = {
                "tfidf": results.get("fusion_tfidf_model", {}),
                "bm25": results.get("fusion_bm25_model", {}),
            }
            if test_dense_scores is not None and "dense" in results:
                baseline_scores_by_name["dense"] = test_dense_scores
                baseline_per_query_by_name["dense"] = results["dense"].get("test_per_query_metrics", {})
                fusion_blocks_by_name["dense"] = results.get("fusion_dense_model", {})

            case_analysis_entries = build_selected_case_analysis_entries(
                args,
                0,
                test_query_groups,
                test_valid_queries,
                analysis_case_map,
                model_test_scores,
                baseline_scores_by_name,
                baseline_per_query_by_name,
                fusion_blocks_by_name,
            )
            results["case_analysis"] = {
                "baseline": args.case_analysis_baseline,
                "metric": args.case_analysis_metric,
                "direction": args.case_analysis_direction,
                "selected_query_count": len(case_analysis_entries),
            }
            reverse_sort = args.case_analysis_direction != "regressed"
            case_analysis_entries.sort(key=lambda x: float(x.get("delta", 0.0)), reverse=reverse_sort)
            baseline_display, target_display = case_analysis_display_names(args.case_analysis_baseline)
            case_analysis_payload = {
                "baseline": baseline_display,
                "target": target_display,
                "input_mode": args.input_mode,
                "metric": args.case_analysis_metric,
                "direction": args.case_analysis_direction,
                "topk": args.case_analysis_topk,
                "entries": case_analysis_entries[: args.case_analysis_queries],
            }
            with open(args.case_analysis_output, "w", encoding="utf-8") as f:
                json.dump(case_analysis_payload, f, ensure_ascii=False, indent=2)
            print(f"Case analysis saved to: {args.case_analysis_output}")
    else:
        print("\n[5/5] No checkpoint provided, skipped model scoring / fusion")

    return results


def run_kfold_eval(
    args,
    case_texts: Dict[str, str],
    case_tokens: Dict[str, List[str]],
    case_charges: Dict[str, Set[str]],
) -> Dict[str, Any]:
    if args.checkpoint:
        raise ValueError(
            "A single trained checkpoint cannot establish isolated cross-validation. "
            "Use run_lecard_nested_cv.py for independent fold training and calibration."
        )
    pair_paths = [path for path in [args.train_pairs, args.val_pairs, args.test_pairs] if path]
    pool_group_maps = [load_query_groups(path) for path in pair_paths]
    pooled_query_groups = merge_query_groups(pool_group_maps)
    pooled_valid_queries = get_valid_queries(pooled_query_groups)

    print(f"\n[3/5] Building query pool for k-fold")
    print_split_stats("kfold_pool", pooled_query_groups, pooled_valid_queries)
    folds = make_query_folds(pooled_valid_queries, args.kfolds, args.kfold_seed)
    print(f"  kfolds: {args.kfolds}")
    print(f"  kfold_seed: {args.kfold_seed}")

    dense_scores_all = None
    dense_meta = None
    if args.dense_model:
        try:
            print(f"\n[4/5] Scoring pooled dense baseline once: {args.dense_model}")
            dense_tokenizer, dense_model, dense_device = load_dense_encoder(args.dense_model, args.dense_device)
            print(f"  dense device: {dense_device}")
            dense_scores_all = build_dense_scores(
                pooled_query_groups,
                pooled_valid_queries,
                case_texts,
                dense_tokenizer,
                dense_model,
                dense_device,
                args.dense_batch_size,
                args.dense_max_length,
            )
            dense_meta = {
                "model_name": args.dense_model,
                "max_length": args.dense_max_length,
            }
        except Exception as exc:
            if args.strict_dense_model:
                raise
            print(f"  [warning] pooled dense baseline failed, skipped Dense results: {exc}")

    model_scores_all = None
    model_meta = None
    if args.checkpoint:
        resolved_checkpoint = resolve_checkpoint_path(
            args.checkpoint,
            repair_missing_best=not args.no_repair_missing_best_checkpoint,
        )
        if not resolved_checkpoint.exists():
            message = (
                f"Checkpoint not found: {args.checkpoint}\n"
                f"Searched paths:\n{format_checkpoint_search_message(args.checkpoint)}"
            )
            if args.strict_missing_checkpoint:
                raise FileNotFoundError(message)
            print(f"\n[4/5] [warning] {message}")
            print("  skipped pooled LSE model scoring / fusion; lexical and charge-rule results will still be saved")
            args.checkpoint = None
        else:
            args.checkpoint = str(resolved_checkpoint)

    if args.checkpoint:
        print(f"\n[4/5] Scoring pooled LSE model once: {args.checkpoint}")
        device, model_config, tokenizer, model = load_model_checkpoint(args.checkpoint, args.input_mode)
        print(f"  device: {device}")
        print(f"  model input_mode: {model_config.INPUT_MODE}")
        model_scores_all, _ = score_query_groups_with_model(
            args.cases_jsonl,
            pooled_query_groups,
            tokenizer,
            model,
            model_config,
            device,
            args.batch_size,
        )
        model_meta = {
            "checkpoint": args.checkpoint,
            "input_mode": model_config.INPUT_MODE,
        }
    else:
        print(f"\n[4/5] No checkpoint provided, k-fold will evaluate lexical baselines only")

    print(f"\n[5/5] Running query-level k-fold evaluation")
    fold_results = []
    case_analysis_entries: List[Dict[str, Any]] = []
    analysis_case_map = load_case_map(args.cases_jsonl) if args.case_analysis_output else {}

    for fold_idx, test_qids in enumerate(folds, 1):
        tune_qids = [qid for qid in pooled_valid_queries if qid not in set(test_qids)]
        test_query_groups = subset_query_groups(pooled_query_groups, test_qids)
        tune_query_groups = subset_query_groups(pooled_query_groups, tune_qids)
        test_valid_queries = get_valid_queries(test_query_groups)
        tune_valid_queries = get_valid_queries(tune_query_groups)

        print(f"\n[fold {fold_idx}/{args.kfolds}]")
        print(f"  tune_query_count: {len(tune_valid_queries)}")
        print(f"  test_query_count: {len(test_valid_queries)}")

        fold_bm25_tune_scores = build_bm25_scores(tune_query_groups, tune_valid_queries, case_tokens)
        fold_bm25_test_scores = build_bm25_scores(test_query_groups, test_valid_queries, case_tokens)
        fold_bm25_test_metrics = evaluate_score_maps(fold_bm25_test_scores, test_query_groups, test_valid_queries)
        fold_bm25_per_query = evaluate_score_maps_per_query(
            fold_bm25_test_scores, test_query_groups, test_valid_queries
        )

        fold_tfidf_tune_scores = build_tfidf_scores(tune_query_groups, tune_valid_queries, case_texts)
        fold_tfidf_test_scores = build_tfidf_scores(test_query_groups, test_valid_queries, case_texts)
        fold_tfidf_test_metrics = evaluate_score_maps(fold_tfidf_test_scores, test_query_groups, test_valid_queries)
        fold_tfidf_per_query = evaluate_score_maps_per_query(
            fold_tfidf_test_scores, test_query_groups, test_valid_queries
        )

        fold_result: Dict[str, Any] = {
            "fold_index": fold_idx,
            "test_query_ids": list(test_qids),
            "bm25": {
                "test_metrics": fold_bm25_test_metrics,
                "test_per_query_metrics": fold_bm25_per_query,
            },
            "tfidf": {
                "test_metrics": fold_tfidf_test_metrics,
                "test_per_query_metrics": fold_tfidf_per_query,
            },
        }

        print_style_metrics(f"BM25(fold{fold_idx})", fold_bm25_test_metrics)
        print_style_metrics(f"TF-IDF(fold{fold_idx})", fold_tfidf_test_metrics)

        fold_dense_tune_scores = None
        fold_dense_test_scores = None
        fold_charge_jaccard_tune_scores = None
        fold_charge_jaccard_test_scores = None

        if dense_scores_all is not None:
            fold_dense_tune_scores = filter_score_maps(dense_scores_all, tune_query_groups)
            fold_dense_test_scores = filter_score_maps(dense_scores_all, test_query_groups)
            fold_dense_test_metrics = evaluate_score_maps(fold_dense_test_scores, test_query_groups, test_valid_queries)
            fold_dense_per_query = evaluate_score_maps_per_query(
                fold_dense_test_scores, test_query_groups, test_valid_queries
            )
            fold_result["dense"] = {
                "test_metrics": fold_dense_test_metrics,
                "test_per_query_metrics": fold_dense_per_query,
            }
            print_style_metrics(f"Dense(fold{fold_idx})", fold_dense_test_metrics)

        if args.charge_rule_eval:
            for mode in ["exact", "overlap", "jaccard"]:
                fold_charge_test_scores = build_charge_scores(
                    test_query_groups, test_valid_queries, case_charges, mode
                )
                fold_charge_test_metrics = evaluate_score_maps(
                    fold_charge_test_scores, test_query_groups, test_valid_queries
                )
                fold_charge_per_query = evaluate_score_maps_per_query(
                    fold_charge_test_scores, test_query_groups, test_valid_queries
                )
                fold_result[f"charge_{mode}"] = {
                    "test_metrics": fold_charge_test_metrics,
                    "test_per_query_metrics": fold_charge_per_query,
                }
                print_style_metrics(f"Charge-{mode.title()}(fold{fold_idx})", fold_charge_test_metrics)
                if mode == "jaccard":
                    fold_charge_jaccard_test_scores = fold_charge_test_scores
                    fold_charge_jaccard_tune_scores = build_charge_scores(
                        tune_query_groups, tune_valid_queries, case_charges, mode
                    )

            if fold_charge_jaccard_tune_scores is not None and fold_charge_jaccard_test_scores is not None:
                charge_fusion_inputs = [
                    ("bm25", "BM25", fold_bm25_tune_scores, fold_bm25_test_scores),
                    ("tfidf", "TF-IDF", fold_tfidf_tune_scores, fold_tfidf_test_scores),
                ]
                if fold_dense_tune_scores is not None and fold_dense_test_scores is not None:
                    charge_fusion_inputs.append(
                        ("dense", "Dense", fold_dense_tune_scores, fold_dense_test_scores)
                    )

                for score_key, display_name, tune_scores, test_scores in charge_fusion_inputs:
                    charge_fusion = sweep_fusion_alpha(
                        tune_scores,
                        fold_charge_jaccard_tune_scores,
                        tune_query_groups,
                        tune_valid_queries,
                        test_scores,
                        fold_charge_jaccard_test_scores,
                        test_query_groups,
                        test_valid_queries,
                        args.fusion_metric,
                        args.alpha_step,
                    )
                    fold_result[f"fusion_{score_key}_charge_jaccard"] = charge_fusion
                    print(
                        f"  {display_name}+Charge-Jaccard alpha={charge_fusion.get('best_alpha')} "
                        f"val_{args.fusion_metric}={charge_fusion.get('best_val_metric_value', -1):.4f}"
                    )
                    print_style_metrics(
                        f"{display_name}+Charge-Jaccard(fold{fold_idx})",
                        charge_fusion.get("test_metrics", {}),
                    )

        if model_scores_all is not None:
            fold_model_tune_scores = filter_score_maps(model_scores_all, tune_query_groups)
            fold_model_test_scores = filter_score_maps(model_scores_all, test_query_groups)
            fold_model_test_metrics = evaluate_score_maps(fold_model_test_scores, test_query_groups, test_valid_queries)
            fold_model_per_query = evaluate_score_maps_per_query(
                fold_model_test_scores, test_query_groups, test_valid_queries
            )
            fold_result["model"] = {
                "test_metrics": fold_model_test_metrics,
                "test_per_query_metrics": fold_model_per_query,
            }
            print_style_metrics(f"LSE(fold{fold_idx})", fold_model_test_metrics)

            fold_bm25_fusion = sweep_fusion_alpha(
                fold_bm25_tune_scores,
                fold_model_tune_scores,
                tune_query_groups,
                tune_valid_queries,
                fold_bm25_test_scores,
                fold_model_test_scores,
                test_query_groups,
                test_valid_queries,
                args.fusion_metric,
                args.alpha_step,
            )
            fold_tfidf_fusion = sweep_fusion_alpha(
                fold_tfidf_tune_scores,
                fold_model_tune_scores,
                tune_query_groups,
                tune_valid_queries,
                fold_tfidf_test_scores,
                fold_model_test_scores,
                test_query_groups,
                test_valid_queries,
                args.fusion_metric,
                args.alpha_step,
            )
            fold_result["fusion_bm25_model"] = fold_bm25_fusion
            fold_result["fusion_tfidf_model"] = fold_tfidf_fusion

            if dense_scores_all is not None:
                fold_dense_fusion = sweep_fusion_alpha(
                    fold_dense_tune_scores,
                    fold_model_tune_scores,
                    tune_query_groups,
                    tune_valid_queries,
                    fold_dense_test_scores,
                    fold_model_test_scores,
                    test_query_groups,
                    test_valid_queries,
                    args.fusion_metric,
                    args.alpha_step,
                )
                fold_result["fusion_dense_model"] = fold_dense_fusion
                dense_alpha = float(fold_dense_fusion.get("best_alpha", 0.5))
                dense_test_fused = fuse_score_maps(
                    minmax_normalize_scores(fold_dense_test_scores, test_query_groups),
                    minmax_normalize_scores(fold_model_test_scores, test_query_groups),
                    test_query_groups,
                    dense_alpha,
                )
                fold_dense_fusion["test_per_query_metrics"] = evaluate_score_maps_per_query(
                    dense_test_fused, test_query_groups, test_valid_queries
                )

            bm25_alpha = float(fold_bm25_fusion.get("best_alpha", 0.5))
            bm25_test_fused = fuse_score_maps(
                minmax_normalize_scores(fold_bm25_test_scores, test_query_groups),
                minmax_normalize_scores(fold_model_test_scores, test_query_groups),
                test_query_groups,
                bm25_alpha,
            )
            fold_bm25_fusion["test_per_query_metrics"] = evaluate_score_maps_per_query(
                bm25_test_fused, test_query_groups, test_valid_queries
            )

            tfidf_alpha = float(fold_tfidf_fusion.get("best_alpha", 0.5))
            tfidf_test_fused = fuse_score_maps(
                minmax_normalize_scores(fold_tfidf_test_scores, test_query_groups),
                minmax_normalize_scores(fold_model_test_scores, test_query_groups),
                test_query_groups,
                tfidf_alpha,
            )
            fold_tfidf_fusion["test_per_query_metrics"] = evaluate_score_maps_per_query(
                tfidf_test_fused, test_query_groups, test_valid_queries
            )

            if args.three_way_fusion:
                if fold_charge_jaccard_tune_scores is None or fold_charge_jaccard_test_scores is None:
                    print("  [warning] charge_rule_eval not enabled, skipped lexical + Charge-Jaccard + LSE fusion")
                else:
                    three_way_inputs = [
                        ("bm25", "BM25", fold_bm25_tune_scores, fold_bm25_test_scores),
                        ("tfidf", "TF-IDF", fold_tfidf_tune_scores, fold_tfidf_test_scores),
                    ]
                    if fold_dense_tune_scores is not None and fold_dense_test_scores is not None:
                        three_way_inputs.append(
                            ("dense", "Dense", fold_dense_tune_scores, fold_dense_test_scores)
                        )

                    for score_key, display_name, tune_scores, test_scores in three_way_inputs:
                        three_way_fusion = sweep_three_way_fusion(
                            tune_scores,
                            fold_charge_jaccard_tune_scores,
                            fold_model_tune_scores,
                            tune_query_groups,
                            tune_valid_queries,
                            test_scores,
                            fold_charge_jaccard_test_scores,
                            fold_model_test_scores,
                            test_query_groups,
                            test_valid_queries,
                            args.fusion_metric,
                            args.alpha_step,
                            (score_key, "charge_jaccard", "lse"),
                            store_val_per_query_metrics=args.store_fusion_val_per_query,
                        )
                        fold_result[f"fusion_{score_key}_charge_jaccard_model"] = three_way_fusion
                        print(
                            f"  {display_name}+Charge-Jaccard+LSE weights="
                            f"{three_way_fusion.get('best_weights')} "
                            f"val_{args.fusion_metric}={three_way_fusion.get('best_val_metric_value', -1):.4f}"
                        )
                        print_style_metrics(
                            f"{display_name}+Charge-Jaccard+LSE(fold{fold_idx})",
                            three_way_fusion.get("test_metrics", {}),
                        )

            if args.case_analysis_output:
                baseline_scores_by_name = {
                    "tfidf": fold_tfidf_test_scores,
                    "bm25": fold_bm25_test_scores,
                }
                baseline_per_query_by_name = {
                    "tfidf": fold_tfidf_per_query,
                    "bm25": fold_bm25_per_query,
                }
                fusion_blocks_by_name = {
                    "tfidf": fold_tfidf_fusion,
                    "bm25": fold_bm25_fusion,
                }
                if dense_scores_all is not None:
                    baseline_scores_by_name["dense"] = fold_dense_test_scores
                    baseline_per_query_by_name["dense"] = fold_dense_per_query
                    fusion_blocks_by_name["dense"] = fold_dense_fusion

                case_analysis_entries.extend(
                    build_selected_case_analysis_entries(
                        args,
                        fold_idx,
                        test_query_groups,
                        test_valid_queries,
                        analysis_case_map,
                        fold_model_test_scores,
                        baseline_scores_by_name,
                        baseline_per_query_by_name,
                        fusion_blocks_by_name,
                    )
                )
            print(
                f"  BM25+LSE alpha={fold_bm25_fusion.get('best_alpha')} "
                f"val_{args.fusion_metric}={fold_bm25_fusion.get('best_val_metric_value', -1):.4f}"
            )
            print(
                f"  TF-IDF+LSE alpha={fold_tfidf_fusion.get('best_alpha')} "
                f"val_{args.fusion_metric}={fold_tfidf_fusion.get('best_val_metric_value', -1):.4f}"
            )
            if dense_scores_all is not None:
                print(
                    f"  Dense+LSE alpha={fold_dense_fusion.get('best_alpha')} "
                    f"val_{args.fusion_metric}={fold_dense_fusion.get('best_val_metric_value', -1):.4f}"
                )
            print_style_metrics(f"BM25+LSE(fold{fold_idx})", fold_bm25_fusion.get("test_metrics", {}))
            print_style_metrics(f"TF-IDF+LSE(fold{fold_idx})", fold_tfidf_fusion.get("test_metrics", {}))
            if dense_scores_all is not None:
                print_style_metrics(f"Dense+LSE(fold{fold_idx})", fold_dense_fusion.get("test_metrics", {}))

        fold_results.append(fold_result)

    results: Dict[str, Any] = {
        "mode": "kfold",
        "kfolds": args.kfolds,
        "kfold_seed": args.kfold_seed,
        "folds": fold_results,
        "summary": {
            "bm25": summarize_metric_dicts([fold["bm25"]["test_metrics"] for fold in fold_results]),
            "tfidf": summarize_metric_dicts([fold["tfidf"]["test_metrics"] for fold in fold_results]),
        },
    }

    if args.charge_rule_eval:
        for mode in ["exact", "overlap", "jaccard"]:
            key = f"charge_{mode}"
            results["summary"][key] = summarize_metric_dicts(
                [fold[key]["test_metrics"] for fold in fold_results if key in fold]
            )
        for key in ["fusion_bm25_charge_jaccard", "fusion_tfidf_charge_jaccard", "fusion_dense_charge_jaccard"]:
            results["summary"][key] = summarize_metric_dicts(
                [fold[key]["test_metrics"] for fold in fold_results if key in fold]
            )

    if dense_meta is not None:
        results["dense"] = dense_meta
        results["summary"]["dense"] = summarize_metric_dicts(
            [fold["dense"]["test_metrics"] for fold in fold_results if "dense" in fold]
        )

    if model_meta is not None:
        results["model"] = model_meta
        results["summary"]["model"] = summarize_metric_dicts(
            [fold["model"]["test_metrics"] for fold in fold_results if "model" in fold]
        )
        results["summary"]["fusion_bm25_model"] = summarize_metric_dicts(
            [fold["fusion_bm25_model"]["test_metrics"] for fold in fold_results if "fusion_bm25_model" in fold]
        )
        results["summary"]["fusion_tfidf_model"] = summarize_metric_dicts(
            [fold["fusion_tfidf_model"]["test_metrics"] for fold in fold_results if "fusion_tfidf_model" in fold]
        )
        if dense_meta is not None:
            results["summary"]["fusion_dense_model"] = summarize_metric_dicts(
                [fold["fusion_dense_model"]["test_metrics"] for fold in fold_results if "fusion_dense_model" in fold]
            )
        if args.three_way_fusion:
            for key in [
                "fusion_bm25_charge_jaccard_model",
                "fusion_tfidf_charge_jaccard_model",
                "fusion_dense_charge_jaccard_model",
            ]:
                results["summary"][key] = summarize_metric_dicts(
                    [fold[key]["test_metrics"] for fold in fold_results if key in fold]
                )

    print_metric_summary("BM25", results["summary"].get("bm25", {}))
    print_metric_summary("TF-IDF", results["summary"].get("tfidf", {}))
    if dense_meta is not None:
        print_metric_summary("Dense", results["summary"].get("dense", {}))
    if args.charge_rule_eval:
        print_metric_summary("Charge-Exact", results["summary"].get("charge_exact", {}))
        print_metric_summary("Charge-Overlap", results["summary"].get("charge_overlap", {}))
        print_metric_summary("Charge-Jaccard", results["summary"].get("charge_jaccard", {}))
        print_metric_summary("BM25+Charge-Jaccard", results["summary"].get("fusion_bm25_charge_jaccard", {}))
        print_metric_summary("TF-IDF+Charge-Jaccard", results["summary"].get("fusion_tfidf_charge_jaccard", {}))
        if dense_meta is not None:
            print_metric_summary("Dense+Charge-Jaccard", results["summary"].get("fusion_dense_charge_jaccard", {}))
    if model_meta is not None:
        print_metric_summary("LSE", results["summary"].get("model", {}))
        print_metric_summary("BM25+LSE", results["summary"].get("fusion_bm25_model", {}))
        print_metric_summary("TF-IDF+LSE", results["summary"].get("fusion_tfidf_model", {}))
        if dense_meta is not None:
            print_metric_summary("Dense+LSE", results["summary"].get("fusion_dense_model", {}))
        if args.three_way_fusion:
            print_metric_summary(
                "BM25+Charge-Jaccard+LSE",
                results["summary"].get("fusion_bm25_charge_jaccard_model", {}),
            )
            print_metric_summary(
                "TF-IDF+Charge-Jaccard+LSE",
                results["summary"].get("fusion_tfidf_charge_jaccard_model", {}),
            )
            if dense_meta is not None:
                print_metric_summary(
                    "Dense+Charge-Jaccard+LSE",
                    results["summary"].get("fusion_dense_charge_jaccard_model", {}),
                )

    if args.case_analysis_output:
        reverse_sort = args.case_analysis_direction != "regressed"
        case_analysis_entries.sort(key=lambda x: float(x.get("delta", 0.0)), reverse=reverse_sort)
        baseline_display, target_display = case_analysis_display_names(args.case_analysis_baseline)
        case_analysis_payload = {
            "baseline": baseline_display,
            "target": target_display,
            "input_mode": args.input_mode,
            "metric": args.case_analysis_metric,
            "direction": args.case_analysis_direction,
            "topk": args.case_analysis_topk,
            "entries": case_analysis_entries[: args.case_analysis_queries],
        }
        with open(args.case_analysis_output, "w", encoding="utf-8") as f:
            json.dump(case_analysis_payload, f, ensure_ascii=False, indent=2)
        print(f"Case analysis saved to: {args.case_analysis_output}")

    return results


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate BM25/TF-IDF and optional lexical+LSE fusion")
    parser.add_argument("--cases_jsonl", default=CASES_PATH, help="cases.jsonl path")
    parser.add_argument("--train_pairs", default=None, help="train_pairs.jsonl path, used by k-fold mode")
    parser.add_argument("--test_pairs", default=TEST_PAIRS_PATH, help="test_pairs.jsonl path")
    parser.add_argument("--val_pairs", default=None, help="val_pairs.jsonl path for alpha tuning")
    parser.add_argument("--output", default=OUTPUT_PATH, help="output json path")
    parser.add_argument("--checkpoint", default=None, help="optional LSE checkpoint for model scoring / fusion")
    parser.add_argument("--input_mode", default=None, choices=VALID_INPUT_MODES, help="override checkpoint input_mode")
    parser.add_argument("--batch_size", type=int, default=16, help="batch size for model scoring")
    parser.add_argument("--dense_model", default=None, help="optional HuggingFace encoder model for dense retrieval baseline")
    parser.add_argument("--dense_batch_size", type=int, default=32, help="batch size for dense encoder scoring")
    parser.add_argument("--dense_max_length", type=int, default=512, help="max sequence length for dense encoder")
    parser.add_argument("--dense_device", default="auto", help="dense encoder device: auto, cuda, or cpu")
    parser.add_argument("--strict_dense_model", action="store_true", help="raise error if dense model loading/scoring fails")
    parser.add_argument("--strict_missing_checkpoint", action="store_true", help="raise error if checkpoint path does not exist")
    parser.add_argument(
        "--no_repair_missing_best_checkpoint",
        action="store_true",
        help="do not generate best.pt from latest.pt/final.pt when best.pt is missing",
    )
    parser.add_argument("--fusion_metric", default="ndcg@10", help="metric used to pick best alpha on val")
    parser.add_argument("--alpha_step", type=float, default=0.1, help="alpha step for lexical/model fusion")
    parser.add_argument("--charge_rule_eval", action="store_true", help="evaluate charge exact/overlap/jaccard baselines and lexical+charge fusion")
    parser.add_argument("--three_way_fusion", action="store_true", help="tune lexical + Charge-Jaccard + LSE fusion on val")
    parser.add_argument(
        "--store_fusion_val_per_query",
        action="store_true",
        help="store per-query validation metrics for each three-way weight candidate",
    )
    parser.add_argument(
        "--reliability_fusion",
        action="store_true",
        help="tune query-level reliability-gated three-way fusion on validation",
    )
    parser.add_argument(
        "--gate_temperatures",
        type=parse_gate_temperatures,
        default=parse_gate_temperatures("0.25,0.5,1,2,4"),
        help="comma-separated positive temperatures for validation tuning",
    )
    parser.add_argument("--kfolds", type=int, default=0, help="query-level k-fold count; 0 disables k-fold mode")
    parser.add_argument("--kfold_seed", type=int, default=42, help="random seed for query-level k-fold split")
    parser.add_argument("--case_analysis_output", default=None, help="optional json output path for baseline vs baseline+LSE case analysis")
    parser.add_argument("--case_analysis_baseline", default="tfidf", choices=["tfidf", "bm25", "dense"], help="baseline used in case analysis")
    parser.add_argument("--case_analysis_metric", default="ndcg@10", help="query metric used to select improved examples")
    parser.add_argument("--case_analysis_direction", default="improved", choices=["improved", "regressed"], help="select queries with the largest improvement or regression")
    parser.add_argument("--case_analysis_queries", type=int, default=5, help="number of improved queries to export")
    parser.add_argument("--case_analysis_topk", type=int, default=10, help="top-k ranked candidates to export for each selected query")
    return parser


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    try:
        validate_reliability_fusion_args(args)
    except ValueError as exc:
        parser.error(str(exc))

    print("=" * 60)
    print("Baseline / Fusion Evaluation")
    print("=" * 60)

    print(f"\n[1/5] Loading cases: {args.cases_jsonl}")
    case_map = load_case_map(args.cases_jsonl)
    print(f"  cases loaded: {len(case_map)}")

    print(f"\n[2/5] Building case texts and tokens")
    case_texts = {case_id: build_case_text(case) for case_id, case in case_map.items()}
    case_tokens = {case_id: tokenize(text) for case_id, text in case_texts.items()}
    print(f"  tokenized cases: {len(case_tokens)}")
    case_charges = build_case_charges(case_map)
    nonempty_charge_count = sum(1 for charges in case_charges.values() if charges)
    print(f"  cases with charges: {nonempty_charge_count}/{len(case_charges)}")

    if args.kfolds > 1:
        results = run_kfold_eval(args, case_texts, case_tokens, case_charges)
    else:
        results = run_standard_eval(args, case_texts, case_tokens, case_charges)

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    print(f"\nResults saved to: {args.output}")


if __name__ == "__main__":
    main()
