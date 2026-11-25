"""
Build LexiCal-compatible ranking splits from the original LeCaRDv2 release.

Expected output:
  cases.jsonl
  train_pairs.jsonl
  val_pairs.jsonl
  test_pairs.jsonl
  build_report.json

Example:
  python prepare_lecardv2.py \
    --lecardv2_dir data/LeCaRDv2 \
    --candidate_dir data/LeCaRDv2/candidate/candidate_55192 \
    --output_dir data/lecardv2_rank_splits
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    count = 0
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def load_qrels(path: Path) -> Dict[str, Dict[str, int]]:
    qrels: Dict[str, Dict[str, int]] = defaultdict(dict)
    if not path.exists():
        return qrels

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            qid, _, pid, rel = parts[:4]
            try:
                qrels[str(qid)][str(pid)] = int(float(rel))
            except ValueError:
                continue
    return qrels


def load_ranking_pool(path: Path) -> Dict[str, List[str]]:
    pool: Dict[str, List[str]] = {}
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            qid = str(row.get("qid"))
            doc_ids = [str(x) for x in row.get("rank_doc_id", [])]
            pool[qid] = doc_ids
    return pool


def load_charge_vocab(path: Path) -> List[str]:
    if not path.exists():
        return []
    charges = []
    for line in path.read_text(encoding="utf-8").splitlines():
        charge = line.strip()
        if charge:
            charges.append(charge)
    return sorted(set(charges), key=len, reverse=True)


def normalize_text(value: Any) -> str:
    return re.sub(r"\s+", "", str(value or ""))


def extract_charges_from_text(text: str, charge_vocab: List[str], max_charges: int = 5) -> List[str]:
    normalized = normalize_text(text)
    found = []
    for charge in charge_vocab:
        if charge and charge in normalized:
            found.append(charge)
            if len(found) >= max_charges:
                break
    return found


def join_text_fields(row: Dict[str, Any], fields: List[str]) -> str:
    parts = []
    for key in fields:
        value = row.get(key)
        if value:
            parts.append(str(value))
    return "\n".join(parts).strip()


def candidate_text(row: Dict[str, Any], fields: List[str]) -> str:
    text = join_text_fields(row, fields)
    if text:
        return text
    return join_text_fields(row, ["fact", "reason", "result", "qw"])


def query_text(row: Dict[str, Any]) -> str:
    return str(row.get("fact") or row.get("query") or "")


def load_candidate_file(path: Path) -> List[Dict[str, Any]]:
    text = path.read_text(encoding="utf-8", errors="ignore").strip()
    if not text:
        return []

    rows: List[Dict[str, Any]] = []
    try:
        obj = json.loads(text)
        if isinstance(obj, dict):
            rows.append(obj)
        elif isinstance(obj, list):
            rows.extend(x for x in obj if isinstance(x, dict))
        return rows
    except json.JSONDecodeError:
        pass

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def build_candidate_index(candidate_dir: Path, needed_pids: Set[str]) -> Dict[str, Dict[str, Any]]:
    candidates: Dict[str, Dict[str, Any]] = {}
    if not candidate_dir.exists():
        return candidates

    # LeCaRDv2 candidates are commonly stored as one JSON file per pid, e.g. 2347.json.
    # Try direct pid lookup first; fall back to recursive scanning for other layouts.
    for pid in sorted(needed_pids):
        direct_path = candidate_dir / f"{pid}.json"
        if not direct_path.exists():
            continue
        rows = load_candidate_file(direct_path)
        if not rows:
            continue
        row = rows[0]
        row_pid = str(row.get("pid", pid))
        if row_pid in needed_pids:
            candidates[row_pid] = row

    if len(candidates) >= len(needed_pids):
        return candidates

    files = [p for p in candidate_dir.rglob("*") if p.is_file() and p.suffix.lower() in {".json", ".jsonl"}]
    for path in files:
        for row in load_candidate_file(path):
            pid = row.get("pid")
            if pid is None:
                pid = path.stem
            pid = str(pid)
            if pid in needed_pids:
                candidates[pid] = row
        if len(candidates) >= len(needed_pids):
            break
    return candidates


def query_case(row: Dict[str, Any], charge_vocab: List[str]) -> Dict[str, Any]:
    qid = str(row["id"])
    full_text = str(row.get("query") or "")
    fact = query_text(row)
    charges = extract_charges_from_text(full_text + "\n" + fact, charge_vocab)
    return {
        "case_id": f"q_{qid}",
        "case_name": f"LeCaRDv2 query {qid}",
        "raw_text": fact or full_text,
        "charges": charges,
        "source": "lecardv2_query",
        "original_id": qid,
    }


def infer_case_name_from_qw(row: Dict[str, Any], pid: str) -> str:
    for key in ["title", "case_name", "name"]:
        value = row.get(key)
        if value:
            return str(value)

    qw = str(row.get("qw") or "").strip()
    if not qw:
        return f"LeCaRDv2 doc {pid}"

    match = re.search(r"(.{2,80}?刑事(?:判决书|裁定书))", qw)
    if match:
        return match.group(1)
    return qw[:80]


def normalize_charges(value: Any) -> List[str]:
    if isinstance(value, str):
        return [value] if value else []
    if isinstance(value, list):
        return [str(x) for x in value if x]
    return []


def normalize_laws(value: Any) -> List[Dict[str, str]]:
    if not isinstance(value, list):
        return []
    laws = []
    for article in value:
        if article is None or article == "":
            continue
        laws.append({"article": str(article)})
    return laws


def candidate_case(pid: str, row: Dict[str, Any], text_fields: List[str]) -> Dict[str, Any]:
    charges = row.get("charge") or row.get("charges") or []
    return {
        "case_id": f"d_{pid}",
        "case_name": infer_case_name_from_qw(row, pid),
        "raw_text": candidate_text(row, text_fields),
        "charges": normalize_charges(charges),
        "laws": normalize_laws(row.get("article")),
        "qw": str(row.get("qw") or ""),
        "fact": str(row.get("fact") or ""),
        "reason": str(row.get("reason") or ""),
        "result": str(row.get("result") or ""),
        "source": "lecardv2_candidate",
        "original_id": pid,
    }


def build_pairs(
    queries: List[Dict[str, Any]],
    pool: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, int]],
    candidate_map: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    pairs = []
    for query in queries:
        qid = str(query["id"])
        for pid in pool.get(qid, []):
            if pid not in candidate_map:
                continue
            rel = int(qrels.get(qid, {}).get(pid, 0))
            label = 1 if rel > 0 else 0
            pairs.append(
                {
                    "case_id_a": f"q_{qid}",
                    "case_id_b": f"d_{pid}",
                    "label": label,
                    "relevance": rel,
                    "pair_type": "positive" if label else "easy_negative",
                    "source": "lecardv2",
                }
            )
    return pairs


def split_train_val_queries(
    queries: List[Dict[str, Any]],
    val_ratio: float,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    shuffled = list(queries)
    rng = random.Random(seed)
    rng.shuffle(shuffled)
    val_size = max(1, int(round(len(shuffled) * val_ratio))) if shuffled else 0
    val_ids = {str(q["id"]) for q in shuffled[:val_size]}
    train = [q for q in queries if str(q["id"]) not in val_ids]
    val = [q for q in queries if str(q["id"]) in val_ids]
    return train, val


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert original LeCaRDv2 data to LSE ranking splits")
    parser.add_argument("--lecardv2_dir", required=True, help="directory containing query/, label/, others/")
    parser.add_argument("--candidate_dir", default=None, help="directory containing downloaded candidate json/jsonl files")
    parser.add_argument("--output_dir", required=True, help="output directory")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="ratio of train queries used as validation")
    parser.add_argument("--seed", type=int, default=42, help="query split seed")
    parser.add_argument(
        "--candidate_text_fields",
        default="fact",
        help="comma-separated candidate fields used as raw_text, e.g. fact or fact,reason,result",
    )
    args = parser.parse_args()

    root = Path(args.lecardv2_dir)
    candidate_dir = Path(args.candidate_dir) if args.candidate_dir else root / "candidate"
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    candidate_text_fields = [x.strip() for x in args.candidate_text_fields.split(",") if x.strip()]
    if not candidate_text_fields:
        candidate_text_fields = ["fact"]

    train_queries_all = load_jsonl(root / "query" / "train_query.json")
    test_queries = load_jsonl(root / "query" / "test_query.json")
    train_queries, val_queries = split_train_val_queries(train_queries_all, args.val_ratio, args.seed)

    pool = load_ranking_pool(root / "label" / "ranking_pool.json")
    qrels = load_qrels(root / "label" / "relevence.trec")
    test_qrels = load_qrels(root / "label" / "test_relevence.trec")
    for qid, docs in test_qrels.items():
        qrels[qid].update(docs)

    charge_vocab = load_charge_vocab(root / "others" / "criminal charges.txt")
    all_queries = train_queries + val_queries + test_queries
    needed_pids = {pid for q in all_queries for pid in pool.get(str(q["id"]), [])}
    candidate_map = build_candidate_index(candidate_dir, needed_pids)

    missing_pids = sorted(needed_pids - set(candidate_map))
    if missing_pids:
        print(f"[warning] missing candidate docs: {len(missing_pids)} / {len(needed_pids)}")
        print("          Did you download and extract the candidate cases into --candidate_dir?")
        print(f"          examples: {missing_pids[:10]}")

    cases: Dict[str, Dict[str, Any]] = {}
    for query in all_queries:
        case = query_case(query, charge_vocab)
        cases[case["case_id"]] = case
    for pid, row in candidate_map.items():
        case = candidate_case(pid, row, candidate_text_fields)
        cases[case["case_id"]] = case

    train_pairs = build_pairs(train_queries, pool, qrels, candidate_map)
    val_pairs = build_pairs(val_queries, pool, qrels, candidate_map)
    test_pairs = build_pairs(test_queries, pool, qrels, candidate_map)

    cases_count = write_jsonl(output_dir / "cases.jsonl", cases.values())
    train_count = write_jsonl(output_dir / "train_pairs.jsonl", train_pairs)
    val_count = write_jsonl(output_dir / "val_pairs.jsonl", val_pairs)
    test_count = write_jsonl(output_dir / "test_pairs.jsonl", test_pairs)

    report = {
        "lecardv2_dir": str(root),
        "candidate_dir": str(candidate_dir),
        "output_dir": str(output_dir),
        "candidate_text_fields": candidate_text_fields,
        "train_query_count": len(train_queries),
        "val_query_count": len(val_queries),
        "test_query_count": len(test_queries),
        "needed_candidate_count": len(needed_pids),
        "loaded_candidate_count": len(candidate_map),
        "missing_candidate_count": len(missing_pids),
        "cases_count": cases_count,
        "train_pairs_count": train_count,
        "val_pairs_count": val_count,
        "test_pairs_count": test_count,
        "query_charge_missing_count": sum(1 for q in all_queries if not cases[f"q_{q['id']}"].get("charges")),
    }
    (output_dir / "build_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
