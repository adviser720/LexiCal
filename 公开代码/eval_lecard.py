"""
Official LeCaRD-style evaluation entry.

This script evaluates retrieval on an official LeCaRD query/candidate/qrels
protocol instead of the self-built LSE pair split.

Required inputs:
  --queries       query file, json/jsonl
  --candidates    query -> candidate ids file, json/jsonl
  --qrels         query -> candidate relevance file, json/jsonl
  --cases_jsonl   candidate case corpus, preferably LSE-preprocessed jsonl

Optional:
  --checkpoint    LSE checkpoint. If provided, method=model/all can score with LSEMatchModel.

Metrics:
  P@5, P@10, MAP, MRR, Recall@1/3/5/10, NDCG@10/20/30, MR, Triplet_ACC.
"""

import argparse
import json
import math
import os
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch
from transformers import AutoTokenizer

from config import LSEConfig
from data import encode_case
from lse_model import LSEMatchModel
from eval_fusion import resolve_node_interaction, resolve_case_representation, resolve_flat_max_seq_len


try:
    import jieba

    def tokenize(text: str) -> List[str]:
        return list(jieba.cut(text))

    TOKENIZER_NAME = "jieba"
except ImportError:
    def tokenize(text: str) -> List[str]:
        chars = re.findall(r"[\u4e00-\u9fff]", text)
        tokens = []
        for i, ch in enumerate(chars):
            tokens.append(ch)
            if i + 1 < len(chars):
                tokens.append(ch + chars[i + 1])
        return tokens

    TOKENIZER_NAME = "char-2gram"


ID_KEYS = ("case_id", "id", "doc_id", "cid", "candidate_id", "query_id", "qid", "ridx")
TEXT_KEYS = (
    "raw_text", "text", "fact", "facts", "content", "query", "q", "case_text",
    "ajjbqk", "cpfxgc", "pjjg", "qw", "ajName", "title", "summary", "reason",
    "judgement", "judgment",
)
META_KEYS = ("__source_path", "__source_stem", "__parent_stem", "__grandparent_stem", "__fallback_id")


def load_json_text_flexible(text: str, path: Path) -> Any:
    try:
        return json.loads(text)
    except json.JSONDecodeError as first_exc:
        rows = []
        for line_no, line in enumerate(text.splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise json.JSONDecodeError(
                    f"Failed to parse {path} as JSON or JSONL at line {line_no}: {exc.msg}",
                    exc.doc,
                    exc.pos,
                ) from exc
        if rows:
            return rows
        raise first_exc


def load_json_file_flexible(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as f:
        return load_json_text_flexible(f.read(), path)


def load_json_or_jsonl(path: str) -> Any:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"File not found: {p}")
    if p.is_dir():
        rows = []
        files = sorted(x for x in p.rglob("*") if x.suffix.lower() in {".json", ".jsonl"})
        for file_path in files:
            data = load_json_file_flexible(file_path)
            if isinstance(data, list):
                rows.extend(attach_source_meta(x, file_path) for x in data)
            else:
                rows.append(attach_source_meta(data, file_path))
        return rows
    if p.suffix.lower() == ".jsonl":
        rows = []
        with p.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    rows.append(json.loads(line))
        return rows
    return load_json_file_flexible(p)


def attach_source_meta(obj: Any, path: Path) -> Dict[str, Any]:
    if isinstance(obj, dict):
        row = dict(obj)
    else:
        row = {"value": obj}
    row["__source_path"] = str(path)
    row["__source_stem"] = path.stem
    row["__parent_stem"] = path.parent.name
    row["__grandparent_stem"] = path.parent.parent.name if path.parent.parent else ""
    return row


def strip_meta(obj: Dict[str, Any]) -> Dict[str, Any]:
    return {k: v for k, v in obj.items() if k not in META_KEYS}


def as_id(x: Any) -> str:
    return str(x).strip()


def find_id(obj: Dict[str, Any], fallback: Any = None) -> str:
    for key in ID_KEYS:
        if key in obj and obj[key] not in (None, ""):
            return as_id(obj[key])
    return as_id(fallback) if fallback is not None else ""


def find_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return str(obj or "")
    parts = []
    for key in TEXT_KEYS:
        val = obj.get(key)
        if isinstance(val, str) and val.strip():
            parts.append(val)
        elif isinstance(val, list):
            parts.extend(str(x) for x in val if str(x).strip())
    return " ".join(parts)


def is_scalar_value(value: Any) -> bool:
    return isinstance(value, (str, int, float)) and not isinstance(value, bool)


def is_text_value(value: Any) -> bool:
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, list):
        return any(isinstance(x, str) and x.strip() for x in value)
    return False


def looks_like_columnar_cases(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    list_values = [value for value in obj.values() if isinstance(value, list)]
    if not list_values:
        return False
    lengths = {len(value) for value in list_values}
    if len(lengths) != 1 or next(iter(lengths)) == 0:
        return False
    has_id_column = any(key in ID_KEYS and isinstance(obj.get(key), list) for key in obj)
    has_text_column = any(key in TEXT_KEYS and isinstance(obj.get(key), list) for key in obj)
    return has_id_column or has_text_column


def iter_columnar_cases(obj: Dict[str, Any]) -> Iterable[Dict[str, Any]]:
    list_keys = [key for key, value in obj.items() if isinstance(value, list)]
    size = len(obj[list_keys[0]])
    for idx in range(size):
        row = {}
        for key, value in obj.items():
            if isinstance(value, list) and idx < len(value):
                row[key] = value[idx]
            elif not isinstance(value, list):
                row[key] = value
        yield row


def looks_like_case_record(obj: Any) -> bool:
    if not isinstance(obj, dict):
        return False
    if looks_like_columnar_cases(obj):
        return False
    if any(key in obj and is_scalar_value(obj[key]) and as_id(obj[key]) for key in ID_KEYS):
        return True
    if any(is_text_value(obj.get(key)) for key in TEXT_KEYS):
        return True
    if is_scalar_value(obj.get("path")) and as_id(obj.get("path")):
        return True
    return False


def iter_nested_case_records(data: Any, fallback_prefix: str = "") -> Iterable[Tuple[str, Any]]:
    if isinstance(data, dict):
        if looks_like_columnar_cases(data):
            for idx, row in enumerate(iter_columnar_cases(data)):
                yield find_id(row, fallback=f"{fallback_prefix}_{idx}" if fallback_prefix else idx), row
            return
        if looks_like_case_record(data):
            yield find_id(data, fallback=fallback_prefix), data
            return
        for key, value in data.items():
            child_prefix = as_id(key) if key not in META_KEYS else fallback_prefix
            if key in META_KEYS:
                continue
            emitted = False
            for cid, record in iter_nested_case_records(value, child_prefix):
                yield cid, record
                emitted = True
            if not emitted and isinstance(value, str) and value.strip():
                yield child_prefix, {"raw_text": value}
        return

    if isinstance(data, list):
        for idx, value in enumerate(data):
            child_prefix = f"{fallback_prefix}_{idx}" if fallback_prefix else as_id(idx)
            for cid, record in iter_nested_case_records(value, child_prefix):
                yield cid, record
        return

    if isinstance(data, str) and data.strip():
        yield fallback_prefix, {"raw_text": data}


def iter_case_records(data: Any) -> Iterable[Tuple[str, Any]]:
    if isinstance(data, dict):
        yield from iter_nested_case_records(data)
        return

    if isinstance(data, list):
        for idx, value in enumerate(data):
            if not isinstance(value, dict):
                yield as_id(idx), value
                continue
            payload = strip_meta(value)
            fallback = value.get("__source_stem", idx)
            source_meta = {key: value[key] for key in META_KEYS if key in value}
            for cid, record in iter_nested_case_records(payload, as_id(fallback)):
                if isinstance(record, dict):
                    record = dict(record)
                    for key, meta_value in source_meta.items():
                        record.setdefault(key, meta_value)
                    record.setdefault("__fallback_id", cid or fallback)
                yield cid, record


def normalize_case(case_id: str, obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        case = dict(obj)
    else:
        case = {"raw_text": str(obj or "")}
    case["case_id"] = as_id(case.get("case_id") or case_id)
    if not case.get("raw_text"):
        case["raw_text"] = find_text(case)
    case.setdefault("charges", [])
    case.setdefault("events", [])
    case.setdefault("constitutive_elements", [])
    case.setdefault("skeletons", [])
    case.setdefault("laws", [])
    case.setdefault("edges", [])
    case.setdefault("charge_edges", [])
    case.setdefault("legal_signature", {})
    case.setdefault("hierarchy_supervision", {})
    return case


def load_cases(path: str) -> Dict[str, Dict[str, Any]]:
    p = Path(path)
    if p.is_dir() and (p / "document_path.json").exists():
        cases = load_lecard_corpus_index(p)
        if cases:
            return cases

    data = load_json_or_jsonl(path)
    cases = {}
    for fallback, value in iter_case_records(data):
        cid = find_id(value, fallback=fallback) if isinstance(value, dict) else as_id(fallback)
        if cid:
            cases[cid] = normalize_case(cid, value)
    return cases


def flatten_paths(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from flatten_paths(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_paths(item)


def load_lecard_corpus_index(corpus_dir: Path) -> Dict[str, Dict[str, Any]]:
    path_file = corpus_dir / "document_path.json"
    if not path_file.exists():
        return {}
    data = load_json_file_flexible(path_file)
    paths = list(flatten_paths(data))
    cases = {}
    for idx, doc_path in enumerate(paths):
        cid = as_id(idx)
        cases[cid] = normalize_case(cid, {
            "case_id": cid,
            "path": doc_path,
            "raw_text": "",
            "__source_path": str(path_file),
            "__source_stem": path_file.stem,
            "__fallback_id": cid,
        })
    return cases


def load_queries(path: str) -> Dict[str, Dict[str, Any]]:
    data = load_json_or_jsonl(path)
    queries = {}
    if isinstance(data, dict):
        for key, value in data.items():
            qid = find_id(value, fallback=key) if isinstance(value, dict) else as_id(key)
            if qid:
                queries[qid] = normalize_case(qid, value)
    elif isinstance(data, list):
        for idx, value in enumerate(data):
            fallback = value.get("__source_stem", idx) if isinstance(value, dict) else idx
            qid = find_id(value, fallback=fallback) if isinstance(value, dict) else as_id(idx)
            if qid:
                queries[qid] = normalize_case(qid, strip_meta(value) if isinstance(value, dict) else value)
    else:
        raise ValueError(f"Unsupported queries format: {type(data)}")
    return queries


def parse_candidate_value(value: Any) -> List[str]:
    if isinstance(value, dict):
        for key in ("candidates", "candidate_ids", "docs", "doc_ids", "case_ids"):
            if key in value:
                return parse_candidate_value(value[key])
        return [as_id(k) for k in value.keys()]
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict):
                cid = find_id(item)
                if cid:
                    out.append(cid)
            else:
                out.append(as_id(item))
        return out
    return [as_id(value)] if value is not None else []


def load_candidates(path: str) -> Dict[str, List[str]]:
    data = load_json_or_jsonl(path)
    candidates = defaultdict(list)
    if isinstance(data, dict):
        for qid, value in data.items():
            candidates[as_id(qid)].extend(parse_candidate_value(value))
    elif isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            payload = strip_meta(row)
            if "__source_path" in row:
                explicit_qid = as_id(row.get("query_id") or row.get("qid") or "")
            else:
                explicit_qid = as_id(row.get("query_id") or row.get("qid") or row.get("ridx") or "")
            if explicit_qid:
                qid = explicit_qid
            elif "__source_path" in row:
                qid = as_id(row.get("__parent_stem") or row.get("__source_stem") or "")
            else:
                qid = find_id(row)

            if (
                "__source_path" in row
                and not explicit_qid
                and not looks_like_case_record(payload)
                and not any(k in payload for k in ("candidates", "candidate_ids", "docs", "doc_ids", "case_ids"))
            ):
                for inner_qid, value in payload.items():
                    candidates[as_id(inner_qid)].extend(parse_candidate_value(value))
                continue

            if "__source_path" in row and not any(k in payload for k in ("candidates", "candidate_ids", "docs", "doc_ids", "case_ids")):
                cid = find_id(payload, fallback=row.get("__source_stem"))
                cands = [cid] if cid else []
            else:
                cands = parse_candidate_value(payload)
            if qid:
                candidates[qid].extend(cands)
    else:
        raise ValueError(f"Unsupported candidates format: {type(data)}")
    return {qid: dedupe(ids) for qid, ids in candidates.items()}


def parse_qrels_value(value: Any) -> Dict[str, float]:
    rels = {}
    if isinstance(value, dict):
        for key, val in value.items():
            if isinstance(val, dict):
                cid = find_id(val, fallback=key)
                rel = val.get("relevance", val.get("score", val.get("label", val.get("rel", 1))))
            else:
                cid = as_id(key)
                rel = val
            try:
                rels[cid] = float(rel)
            except (TypeError, ValueError):
                rels[cid] = 1.0
    elif isinstance(value, list):
        for item in value:
            if isinstance(item, dict):
                cid = find_id(item)
                rel = item.get("relevance", item.get("score", item.get("label", item.get("rel", 1))))
            else:
                cid = as_id(item)
                rel = 1
            if cid:
                try:
                    rels[cid] = float(rel)
                except (TypeError, ValueError):
                    rels[cid] = 1.0
    return rels


def parse_qrels_payload(row: Dict[str, Any]) -> Dict[str, float]:
    payload = strip_meta(row)
    if set(payload.keys()) == {"value"}:
        return parse_qrels_value(payload["value"])
    return parse_qrels_value(payload)


def load_qrels(path: str) -> Dict[str, Dict[str, float]]:
    data = load_json_or_jsonl(path)
    qrels = defaultdict(dict)
    if isinstance(data, dict):
        for qid, value in data.items():
            qrels[as_id(qid)].update(parse_qrels_value(value))
    elif isinstance(data, list):
        for row in data:
            if not isinstance(row, dict):
                continue
            payload = strip_meta(row)
            qid = as_id(row.get("query_id") or row.get("qid") or row.get("query") or "")
            cid = as_id(row.get("case_id") or row.get("doc_id") or row.get("candidate_id") or row.get("cid") or row.get("ridx") or "")
            if qid and cid:
                rel = row.get("relevance", row.get("score", row.get("label", row.get("rel", 1))))
                try:
                    qrels[qid][cid] = float(rel)
                except (TypeError, ValueError):
                    qrels[qid][cid] = 1.0
            elif "__source_path" in row:
                if not qid and isinstance(payload, dict) and not looks_like_case_record(payload):
                    for inner_qid, value in payload.items():
                        qrels[as_id(inner_qid)].update(parse_qrels_value(value))
                else:
                    qid = as_id(qid or row.get("__source_stem") or row.get("__parent_stem") or "")
                    if qid:
                        qrels[qid].update(parse_qrels_value(payload))
    else:
        raise ValueError(f"Unsupported qrels format: {type(data)}")
    return dict(qrels)


def dedupe(items: Iterable[str]) -> List[str]:
    seen = set()
    out = []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out


def add_alias(aliases: Dict[str, str], alias: Any, canonical_id: str):
    value = as_id(alias)
    if value and value not in aliases:
        aliases[value] = canonical_id


def id_variants(value: Any) -> List[str]:
    raw = as_id(value)
    if not raw:
        return []
    normalized = raw.replace("\\", "/")
    variants = [raw, normalized]
    p = Path(normalized)
    variants.extend([p.name, p.stem])
    if p.parent and str(p.parent) not in ("", "."):
        variants.append(p.parent.name)
        variants.append(f"{p.parent.name}/{p.name}")
        variants.append(f"{p.parent.name}/{p.stem}")
    if normalized.endswith(".json"):
        variants.append(normalized[:-5])
    if normalized.endswith(".jsonl"):
        variants.append(normalized[:-6])
    return dedupe(variants)


def add_alias_variants(aliases: Dict[str, str], value: Any, canonical_id: str):
    for variant in id_variants(value):
        add_alias(aliases, variant, canonical_id)


def lookup_alias(aliases: Dict[str, str], value: Any) -> str:
    raw = as_id(value)
    for variant in id_variants(raw):
        if variant in aliases:
            return aliases[variant]
    return raw


def build_alias_map(records: Dict[str, Dict[str, Any]]) -> Dict[str, str]:
    aliases = {}
    for canonical_id, record in records.items():
        add_alias_variants(aliases, canonical_id, canonical_id)
        for key in ID_KEYS:
            if key in record:
                add_alias_variants(aliases, record.get(key), canonical_id)
        for key in META_KEYS:
            if key in record:
                add_alias_variants(aliases, record.get(key), canonical_id)
        for key, value in record.items():
            key_lower = str(key).lower()
            if any(marker in key_lower for marker in ("id", "path", "file", "ridx")) and is_scalar_value(value):
                add_alias_variants(aliases, value, canonical_id)
        path_value = record.get("path")
        if isinstance(path_value, str) and path_value.strip():
            add_alias_variants(aliases, path_value, canonical_id)
            p = Path(path_value)
            add_alias_variants(aliases, p.stem, canonical_id)
            add_alias_variants(aliases, p.name, canonical_id)
            if p.parent and str(p.parent) not in ("", "."):
                add_alias_variants(aliases, p.parent.name, canonical_id)
    return aliases


def canonicalize_candidate_groups(
    groups: Dict[str, List[str]],
    query_aliases: Dict[str, str],
    case_aliases: Dict[str, str],
) -> Dict[str, List[str]]:
    out = defaultdict(list)
    for qid, cids in groups.items():
        canonical_qid = lookup_alias(query_aliases, qid)
        out[canonical_qid].extend(lookup_alias(case_aliases, cid) for cid in cids)
    return {qid: dedupe(cids) for qid, cids in out.items()}


def canonicalize_qrels(
    qrels: Dict[str, Dict[str, float]],
    query_aliases: Dict[str, str],
    case_aliases: Dict[str, str],
) -> Dict[str, Dict[str, float]]:
    out = defaultdict(dict)
    for qid, rel_map in qrels.items():
        canonical_qid = lookup_alias(query_aliases, qid)
        for cid, rel in rel_map.items():
            canonical_cid = lookup_alias(case_aliases, cid)
            out[canonical_qid][canonical_cid] = max(float(rel), out[canonical_qid].get(canonical_cid, 0.0))
    return dict(out)


def merge_case_maps(base: Dict[str, Dict[str, Any]], extra: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    merged = dict(base)
    for cid, case in extra.items():
        if cid not in merged:
            merged[cid] = case
            continue
        old_text = build_text(merged[cid]).strip()
        new_text = build_text(case).strip()
        if new_text and (not old_text or old_text == str(merged[cid].get("path") or "").strip()):
            merged[cid] = case
    return merged


def build_text(case: Dict[str, Any]) -> str:
    parts = [str(case.get("raw_text") or "")]
    charges = case.get("charges") or []
    if isinstance(charges, list):
        parts.append(" ".join(str(x) for x in charges))
    for elem in case.get("constitutive_elements") or []:
        if isinstance(elem, dict):
            parts.append(str(elem.get("element_name") or elem.get("name") or ""))
            parts.append(str(elem.get("evidence") or ""))
    return " ".join(p for p in parts if p)


def compute_metrics(scores: List[float], rels: List[float]) -> Dict[str, float]:
    order = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    sorted_scores = [scores[i] for i in order]
    sorted_rels = [rels[i] for i in order]
    binary = [1 if r > 0 else 0 for r in sorted_rels]
    total_pos = sum(binary)
    metrics = {}

    for k in (5, 10):
        metrics[f"p@{k}"] = sum(binary[:min(k, len(binary))]) / k

    for k in (1, 3, 5, 10):
        metrics[f"recall@{k}"] = sum(binary[:min(k, len(binary))]) / max(total_pos, 1)

    precisions = []
    seen_pos = 0
    for rank, is_pos in enumerate(binary, 1):
        if is_pos:
            seen_pos += 1
            precisions.append(seen_pos / rank)
    metrics["map"] = sum(precisions) / max(total_pos, 1)

    mrr = 0.0
    mr = float(len(binary) + 1)
    for rank, is_pos in enumerate(binary, 1):
        if is_pos:
            mrr = 1.0 / rank
            mr = float(rank)
            break
    metrics["mrr"] = mrr
    metrics["mr"] = mr

    for k in (10, 20, 30):
        top_rels = sorted_rels[:min(k, len(sorted_rels))]
        dcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(top_rels))
        ideal = sorted(rels, reverse=True)[:min(k, len(rels))]
        idcg = sum((2 ** rel - 1) / math.log2(i + 2) for i, rel in enumerate(ideal))
        metrics[f"ndcg@{k}"] = dcg / max(idcg, 1e-10)

    pos_scores = [s for s, r in zip(sorted_scores, sorted_rels) if r > 0]
    neg_scores = [s for s, r in zip(sorted_scores, sorted_rels) if r <= 0]
    if pos_scores and neg_scores:
        correct = sum(1 for ps in pos_scores for ns in neg_scores if ps > ns)
        total = len(pos_scores) * len(neg_scores)
        metrics["triplet_acc"] = correct / max(total, 1)
    else:
        metrics["triplet_acc"] = -1.0
    return metrics


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.avgdl = 0.0
        self.doc_freqs = []
        self.doc_len = []
        self.idf = {}

    def fit(self, corpus: List[List[str]]):
        self.doc_freqs = [Counter(doc) for doc in corpus]
        self.doc_len = [len(doc) for doc in corpus]
        self.avgdl = sum(self.doc_len) / max(len(self.doc_len), 1)
        df = Counter()
        for doc in corpus:
            for term in set(doc):
                df[term] += 1
        n = len(corpus)
        self.idf = {term: math.log(1 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def score_one(self, query: List[str], doc_idx: int) -> float:
        score = 0.0
        freqs = self.doc_freqs[doc_idx]
        doc_len = self.doc_len[doc_idx]
        for term in set(query):
            tf = freqs.get(term, 0)
            if tf == 0:
                continue
            idf = self.idf.get(term, 0.0)
            denom = tf + self.k1 * (1 - self.b + self.b * doc_len / max(self.avgdl, 1e-9))
            score += idf * tf * (self.k1 + 1) / denom
        return score


def stack_encoded(encoded_items: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
    out = {}
    for key in encoded_items[0].keys():
        out[key] = torch.stack([item[key] for item in encoded_items])
    return out


def move_to_device(obj: Any, device: str) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    return obj


@torch.no_grad()
def score_with_model(
    model: LSEMatchModel,
    tokenizer,
    config,
    query_cases: Dict[str, Dict[str, Any]],
    case_map: Dict[str, Dict[str, Any]],
    candidate_groups: Dict[str, List[str]],
    device: str,
    batch_size: int,
) -> Dict[str, Dict[str, float]]:
    model.eval()
    encoded_cache: Dict[str, Dict[str, torch.Tensor]] = {}

    def get_encoded(case_id: str, case: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        if case_id not in encoded_cache:
            encoded_cache[case_id] = encode_case(case, tokenizer, config)
        return encoded_cache[case_id]

    scores_by_query = {}
    for qid, cids in candidate_groups.items():
        if qid not in query_cases:
            continue
        q_case = query_cases[qid]
        q_encoded = get_encoded(f"query:{qid}", q_case)
        query_scores = {}
        valid_cids = [cid for cid in cids if cid in case_map]
        for start in range(0, len(valid_cids), batch_size):
            batch_cids = valid_cids[start:start + batch_size]
            case_a = stack_encoded([q_encoded for _ in batch_cids])
            case_b = stack_encoded([get_encoded(cid, case_map[cid]) for cid in batch_cids])
            case_a = move_to_device(case_a, device)
            case_b = move_to_device(case_b, device)
            logits = model(case_a, case_b)["match_logit"]
            probs = torch.sigmoid(logits).detach().cpu().tolist()
            for cid, score in zip(batch_cids, probs):
                query_scores[cid] = float(score)
        scores_by_query[qid] = query_scores
    return scores_by_query


def evaluate_scores(
    scores_by_query: Dict[str, Dict[str, float]],
    candidate_groups: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, float]],
) -> Dict[str, float]:
    sums = defaultdict(float)
    query_count = 0
    total_candidates = 0
    skipped_no_positive = 0

    for qid, cids in candidate_groups.items():
        rel_map = qrels.get(qid, {})
        rels = [float(rel_map.get(cid, 0.0)) for cid in cids]
        if not any(r > 0 for r in rels):
            skipped_no_positive += 1
            continue
        score_map = scores_by_query.get(qid, {})
        scores = [float(score_map.get(cid, -1e9)) for cid in cids]
        metrics = compute_metrics(scores, rels)
        for key, value in metrics.items():
            sums[key] += value
        query_count += 1
        total_candidates += len(cids)

    avg = {key: value / max(query_count, 1) for key, value in sums.items()}
    avg["valid_query_count"] = query_count
    avg["skipped_no_positive_query_count"] = skipped_no_positive
    avg["avg_candidates_per_query"] = total_candidates / max(query_count, 1)
    return avg


def print_metrics(name: str, metrics: Dict[str, float]):
    print(f"\n--- {name} ---")
    keys = ["p@5", "p@10", "map", "mrr", "ndcg@10", "ndcg@20", "ndcg@30", "mr", "triplet_acc"]
    print("  " + "  ".join(f"{k}={metrics.get(k, -1):.4f}" for k in keys))
    print(f"  valid_query_count={int(metrics.get('valid_query_count', 0))}  "
          f"avg_candidates_per_query={metrics.get('avg_candidates_per_query', 0):.2f}")


def main():
    parser = argparse.ArgumentParser(description="Official LeCaRD-style evaluator")
    parser.add_argument("--queries", required=True, help="Official LeCaRD queries json/jsonl")
    parser.add_argument("--candidates", required=True, help="Official LeCaRD candidates json/jsonl")
    parser.add_argument("--qrels", required=True, help="Official LeCaRD qrels/relevance json/jsonl")
    parser.add_argument("--cases_jsonl", required=True, help="Candidate case corpus json/jsonl")
    parser.add_argument("--checkpoint", default=None, help="LSE checkpoint best.pt/latest.pt")
    parser.add_argument("--method", choices=["bm25", "tfidf", "model", "all"], default="all")
    parser.add_argument("--output", default="results/lecard_eval_results.json")
    parser.add_argument("--input_mode", default="raw_text", choices=[
        "raw_text", "raw_text+charges", "raw_text+elements", "raw_text+elements+skeletons", "full_graph"
    ])
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    print("=" * 60)
    print("Official LeCaRD-style Evaluation")
    print("=" * 60)
    print(f"tokenizer: {TOKENIZER_NAME}")

    case_map = load_cases(args.cases_jsonl)
    query_cases = load_queries(args.queries)
    candidate_groups = load_candidates(args.candidates)
    qrels = load_qrels(args.qrels)
    candidate_case_count = 0
    candidate_text_count = 0
    candidate_path = Path(args.candidates)
    if candidate_path.is_dir():
        candidate_cases = load_cases(args.candidates)
        candidate_case_count = len(candidate_cases)
        candidate_text_count = sum(1 for case in candidate_cases.values() if build_text(case).strip())
        case_map = merge_case_maps(case_map, candidate_cases)

    query_aliases = build_alias_map(query_cases)
    case_aliases = build_alias_map(case_map)
    candidate_groups = canonicalize_candidate_groups(candidate_groups, query_aliases, case_aliases)
    qrels = canonicalize_qrels(qrels, query_aliases, case_aliases)

    # If official candidates only contain relevant docs, fall back to qrels keys.
    for qid, rels in qrels.items():
        if qid not in candidate_groups or not candidate_groups[qid]:
            candidate_groups[qid] = list(rels.keys())

    print(f"cases: {len(case_map)}")
    if candidate_case_count:
        print(f"candidate case docs loaded: {candidate_case_count}")
        print(f"candidate case docs with text: {candidate_text_count}")
    print(f"queries: {len(query_cases)}")
    print(f"candidate query groups: {len(candidate_groups)}")
    print(f"qrels query groups: {len(qrels)}")
    non_empty_case_text = sum(1 for case in case_map.values() if build_text(case).strip())
    non_empty_query_text = sum(1 for case in query_cases.values() if build_text(case).strip())
    candidate_ids = {cid for cids in candidate_groups.values() for cid in cids}
    qrel_ids = {cid for rels in qrels.values() for cid in rels}
    candidate_overlap = len(candidate_ids & set(case_map.keys()))
    qrel_overlap = len(qrel_ids & set(case_map.keys()))
    print(f"non-empty case texts: {non_empty_case_text}")
    print(f"non-empty query texts: {non_empty_query_text}")
    print(f"candidate ids in case corpus: {candidate_overlap}/{len(candidate_ids)}")
    print(f"qrel ids in case corpus: {qrel_overlap}/{len(qrel_ids)}")
    print(f"candidate queries with query text: {sum(1 for qid in candidate_groups if qid in query_cases)}/{len(candidate_groups)}")
    print(f"qrels queries with query text: {sum(1 for qid in qrels if qid in query_cases)}/{len(qrels)}")
    if len(case_map) < 100 or non_empty_case_text == 0:
        print("\n[Warning] corpus appears not fully loaded. "
              "If this is official LeCaRD, cases should be thousands and non-empty case texts should be positive.")
    if candidate_ids and not (candidate_ids & set(case_map.keys())):
        print("[Warning] candidate ids do not overlap with case corpus ids. "
              "BM25/TF-IDF/model scores will be invalid until corpus id parsing is fixed.")
        print(f"  sample candidate ids: {list(sorted(candidate_ids))[:5]}")
        print(f"  sample qrel ids: {list(sorted(qrel_ids))[:5]}")
        print(f"  sample case ids: {list(sorted(case_map.keys()))[:5]}")

    results = {}
    methods = ["bm25", "tfidf", "model"] if args.method == "all" else [args.method]

    if "bm25" in methods:
        if candidate_ids and candidate_overlap == 0:
            print("\n[BM25] skipped: no candidate ids overlap with case corpus ids")
            results["bm25"] = {"error": "no_candidate_case_id_overlap"}
        else:
            doc_ids = list(case_map.keys())
            doc_idx = {cid: i for i, cid in enumerate(doc_ids)}
            corpus = [tokenize(build_text(case_map[cid])) for cid in doc_ids]
            bm25 = BM25()
            bm25.fit(corpus)
            scores_by_query = {}
            for qid, cids in candidate_groups.items():
                if qid not in query_cases:
                    continue
                q_tokens = tokenize(build_text(query_cases[qid]))
                score_map = {}
                for cid in cids:
                    if cid in doc_idx:
                        score_map[cid] = bm25.score_one(q_tokens, doc_idx[cid])
                scores_by_query[qid] = score_map
            metrics = evaluate_scores(scores_by_query, candidate_groups, qrels)
            print_metrics("BM25", metrics)
            results["bm25"] = metrics

    if "tfidf" in methods:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.metrics.pairwise import cosine_similarity

        if candidate_ids and candidate_overlap == 0:
            print("\n[TF-IDF] skipped: no candidate ids overlap with case corpus ids")
            results["tfidf"] = {"error": "no_candidate_case_id_overlap"}
        else:
            doc_ids = list(case_map.keys())
            doc_idx = {cid: i for i, cid in enumerate(doc_ids)}
            doc_texts = [build_text(case_map[cid]) for cid in doc_ids]
            if not any(text.strip() for text in doc_texts):
                print("\n[TF-IDF] skipped: all case texts are empty after loading")
                results["tfidf"] = {"error": "empty_case_texts"}
            else:
                vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(2, 2), max_features=50000, sublinear_tf=True)
                try:
                    matrix = vectorizer.fit_transform(doc_texts)
                except ValueError as exc:
                    print(f"\n[TF-IDF] skipped: {exc}")
                    results["tfidf"] = {"error": str(exc)}
                    matrix = None
                if matrix is not None:
                    scores_by_query = {}
                    for qid, cids in candidate_groups.items():
                        if qid not in query_cases:
                            continue
                        valid = [cid for cid in cids if cid in doc_idx]
                        if not valid:
                            continue
                        q_vec = vectorizer.transform([build_text(query_cases[qid])])
                        indices = [doc_idx[cid] for cid in valid]
                        sims = cosine_similarity(q_vec, matrix[indices])[0].tolist()
                        scores_by_query[qid] = {cid: float(score) for cid, score in zip(valid, sims)}
                    metrics = evaluate_scores(scores_by_query, candidate_groups, qrels)
                    print_metrics("TF-IDF", metrics)
                    results["tfidf"] = metrics

    if "model" in methods:
        if candidate_ids and candidate_overlap == 0:
            print("\n[model] skipped: no candidate ids overlap with case corpus ids")
            results["model"] = {"error": "no_candidate_case_id_overlap"}
        elif not args.checkpoint:
            print("\n[model] skipped: --checkpoint is required")
            results["model"] = {"error": "missing_checkpoint"}
        else:
            config = LSEConfig()
            config.INPUT_MODE = args.input_mode
            tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
            device = "cuda" if torch.cuda.is_available() else "cpu"
            checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
            config.NODE_INTERACTION = resolve_node_interaction(checkpoint)
            config.CASE_REPRESENTATION = resolve_case_representation(checkpoint)
            config.FLAT_MAX_SEQ_LEN = resolve_flat_max_seq_len(checkpoint)
            model = LSEMatchModel(config).to(device)
            state = checkpoint.get("model_state_dict", checkpoint)
            model.load_state_dict(state)
            scores_by_query = score_with_model(
                model=model,
                tokenizer=tokenizer,
                config=config,
                query_cases=query_cases,
                case_map=case_map,
                candidate_groups=candidate_groups,
                device=device,
                batch_size=args.batch_size,
            )
            metrics = evaluate_scores(scores_by_query, candidate_groups, qrels)
            print_metrics("LSE", metrics)
            results["model"] = metrics

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        json.dump({
            "inputs": {
                "queries": args.queries,
                "candidates": args.candidates,
                "qrels": args.qrels,
                "cases_jsonl": args.cases_jsonl,
                "checkpoint": args.checkpoint,
                "input_mode": args.input_mode,
            },
            "results": results,
        }, f, ensure_ascii=False, indent=2)
    print(f"\nSaved: {output_path}")


if __name__ == "__main__":
    main()
