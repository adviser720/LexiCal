"""
Build LeCaRD official-ranking training files for train_lse.py.

This script does NOT call the LLM and does NOT re-extract graph fields.
It reuses already processed cases from data.py, then reorganizes them by the
official LeCaRD query-candidate-label protocol.

Outputs:
  cases.jsonl
  train_pairs.jsonl
  val_pairs.jsonl
  test_pairs.jsonl
  split_report.json

Typical use:
  python prepare_lecard.py \
    --processed_cases data/processed/cases.jsonl \
    --queries data/LeCaRD/data/query \
    --candidates data/LeCaRD/data/candidates/candidates1 \
                 data/LeCaRD/data/candidates/candidates2 \
    --qrels data/LeCaRD/data/label \
    --corpus data/LeCaRD/data/corpus \
    --output_dir data/lecard_rank_splits
"""

import argparse
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple


TEXT_KEYS = (
    "raw_text", "text", "fact", "facts", "content", "query", "q", "case_text",
    "ajjbqk", "cpfxgc", "pjjg", "qw", "summary", "reason", "judgement", "judgment",
)
ID_KEYS = ("case_id", "id", "doc_id", "cid", "candidate_id", "query_id", "qid", "ridx")
OUTPUT_FILES = ("cases.jsonl", "train_pairs.jsonl", "val_pairs.jsonl", "test_pairs.jsonl", "split_report.json")


def as_id(value: Any) -> str:
    return str(value).strip()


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


def load_json_file(path: Path) -> Any:
    return load_json_text_flexible(path.read_text(encoding="utf-8"), path)


def iter_json_rows(path: Path) -> Iterable[Tuple[Any, Path]]:
    if path.is_dir():
        for file_path in sorted(p for p in path.rglob("*") if p.suffix.lower() in {".json", ".jsonl"}):
            data = load_json_file(file_path)
            if isinstance(data, list):
                for item in data:
                    yield item, file_path
            else:
                yield data, file_path
        return

    data = load_json_file(path)
    if isinstance(data, list):
        for item in data:
            yield item, path
    else:
        yield data, path


def find_text(obj: Any) -> str:
    if isinstance(obj, str):
        return obj
    if not isinstance(obj, dict):
        return str(obj or "")
    parts = []
    for key in TEXT_KEYS:
        value = obj.get(key)
        if isinstance(value, str) and value.strip():
            parts.append(value.strip())
        elif isinstance(value, list):
            parts.extend(str(x).strip() for x in value if str(x).strip())
    return "\n".join(parts)


def normalize_case(case_id: str, obj: Any) -> Dict[str, Any]:
    if isinstance(obj, dict):
        case = dict(obj)
    else:
        case = {"raw_text": str(obj or "")}

    case["case_id"] = as_id(case_id)
    if not case.get("raw_text"):
        case["raw_text"] = find_text(case)

    crime = case.get("crime")
    if not case.get("charges") and isinstance(crime, list):
        case["charges"] = crime
    case.setdefault("charges", [])
    case.setdefault("events", [])
    case.setdefault("factors", [])
    case.setdefault("constitutive_elements", [])
    case.setdefault("skeletons", [])
    case.setdefault("laws", [])
    case.setdefault("edges", [])
    case.setdefault("charge_edges", [])
    case.setdefault("case_graph", {})
    case.setdefault("legal_signature", {})
    case.setdefault("hierarchy_supervision", {})
    return case


def id_variants(value: Any) -> List[str]:
    raw = as_id(value)
    if not raw:
        return []
    normalized = raw.replace("\\", "/")
    variants = [raw, normalized]
    p = Path(normalized)
    variants.extend([p.name, p.stem])
    if p.parent and str(p.parent) not in ("", "."):
        variants.extend([
            p.parent.name,
            f"{p.parent.name}/{p.name}",
            f"{p.parent.name}/{p.stem}",
        ])
    if normalized.endswith(".json"):
        variants.append(normalized[:-5])
    if normalized.endswith(".jsonl"):
        variants.append(normalized[:-6])
    out = []
    seen = set()
    for item in variants:
        item = as_id(item)
        if item and item not in seen:
            out.append(item)
            seen.add(item)
    return out


def add_alias(alias_map: Dict[str, str], alias: Any, official_id: str):
    for item in id_variants(alias):
        alias_map.setdefault(item, official_id)


def flatten_paths(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from flatten_paths(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_paths(item)


def build_official_id_aliases(corpus_dir: Path) -> Dict[str, str]:
    """
    LeCaRD corpus/document_path.json defines numeric ids by path order.
    Label/candidate files use those numeric ids.
    """
    alias_map = {}
    path_file = corpus_dir / "document_path.json"
    if not path_file.exists():
        return alias_map

    data = load_json_file(path_file)
    paths = list(flatten_paths(data))
    for idx, doc_path in enumerate(paths):
        official_id = as_id(idx)
        add_alias(alias_map, official_id, official_id)
        add_alias(alias_map, doc_path, official_id)
    return alias_map


def lookup_official_id(alias_map: Dict[str, str], value: Any) -> str:
    raw = as_id(value)
    for item in id_variants(raw):
        if item in alias_map:
            return alias_map[item]
    return raw


def find_existing_id(
    obj: Dict[str, Any], fallback: Any = "", *, keys: Iterable[str] = ID_KEYS,
) -> str:
    # Numeric zero is a valid ID, not a missing value.
    for key in keys:
        value = obj.get(key)
        if value is not None and as_id(value):
            return as_id(value)
    return as_id(fallback)


def load_processed_cases(paths: List[str], official_aliases: Dict[str, str]) -> Dict[str, Dict[str, Any]]:
    """
    Load cases already processed by data.py.
    The output case_id is converted to LeCaRD official numeric id whenever possible.
    """
    cases = {}
    skipped = 0

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            print(f"[WARN] processed_cases path not found: {p}")
            continue
        for obj, file_path in iter_json_rows(p):
            if not isinstance(obj, dict):
                skipped += 1
                continue
            # Prepared query records have their own namespace and are loaded separately.
            if as_id(obj.get("case_id", "")).startswith("query_"):
                skipped += 1
                continue

            candidates = []
            for key in ID_KEYS:
                if key in obj:
                    candidates.append(obj.get(key))
            for key in ("path", "source_file", "file", "filename", "__source_path"):
                if key in obj:
                    candidates.append(obj.get(key))
            candidates.append(file_path.name)
            candidates.append(file_path.stem)
            candidates.append(str(file_path))

            official_id = ""
            for candidate in candidates:
                mapped = lookup_official_id(official_aliases, candidate)
                if mapped and mapped != as_id(candidate):
                    official_id = mapped
                    break
            if not official_id:
                existing = find_existing_id(obj, fallback=file_path.stem)
                official_id = lookup_official_id(official_aliases, existing)

            if official_id:
                case = normalize_case(official_id, obj)
                old = cases.get(official_id)
                if old is None or len(find_text(case)) > len(find_text(old)):
                    cases[official_id] = case

    print(f"processed cases loaded: {len(cases)}, skipped={skipped}")
    return cases


def load_queries(path: str) -> Dict[str, Dict[str, Any]]:
    queries = {}
    for obj, file_path in iter_json_rows(Path(path)):
        if not isinstance(obj, dict):
            continue
        qid = find_existing_id(obj, file_path.stem, keys=("ridx", "qid", "query_id"))
        if qid in queries:
            raise ValueError(f"Duplicate query ID {qid!r} in {file_path}")
        query_case_id = f"query_{qid}"
        queries[qid] = normalize_case(query_case_id, {
            "case_id": query_case_id,
            "raw_text": obj.get("q") or find_text(obj),
            "charges": obj.get("crime") or obj.get("charges") or [],
            "path": obj.get("path", ""),
            "ridx": qid,
        })
    return queries


def parse_candidate_value(value: Any, official_aliases: Dict[str, str]) -> List[str]:
    if isinstance(value, dict):
        for key in ("candidates", "candidate_ids", "docs", "doc_ids", "case_ids"):
            if key in value:
                return parse_candidate_value(value[key], official_aliases)
        return [lookup_official_id(official_aliases, key) for key in value.keys()]
    if isinstance(value, list):
        out = []
        for item in value:
            if isinstance(item, dict):
                cid = find_existing_id(item, keys=("ridx", "case_id", "doc_id", "id"))
                if cid:
                    out.append(lookup_official_id(official_aliases, cid))
            else:
                out.append(lookup_official_id(official_aliases, item))
        return out
    if value is None:
        return []
    return [lookup_official_id(official_aliases, value)]


def load_candidates(paths: List[str], official_aliases: Dict[str, str]) -> Tuple[Dict[str, List[str]], Dict[str, Dict[str, Any]]]:
    candidate_groups = defaultdict(list)
    candidate_cases = {}

    for raw_path in paths:
        p = Path(raw_path)
        if not p.exists():
            print(f"[WARN] candidates path not found: {p}")
            continue

        if p.is_file():
            data = load_json_file(p)
            if isinstance(data, dict):
                for qid, value in data.items():
                    candidate_groups[as_id(qid)].extend(parse_candidate_value(value, official_aliases))
            continue

        for obj, file_path in iter_json_rows(p):
            if not isinstance(obj, dict):
                continue
            # Official LeCaRD candidates/<set>/<query_id>/<candidate>.json
            qid = find_existing_id(obj, file_path.parent.name, keys=("query_id", "qid"))
            cid_raw = find_existing_id(
                obj, file_path.stem, keys=("ridx", "case_id", "doc_id", "id"),
            )
            cid = lookup_official_id(official_aliases, cid_raw)
            if qid and cid:
                candidate_groups[qid].append(cid)
                case = normalize_case(cid, obj)
                old = candidate_cases.get(cid)
                if old is None or len(find_text(case)) > len(find_text(old)):
                    candidate_cases[cid] = case

    clean_groups = {}
    for qid, ids in candidate_groups.items():
        seen = set()
        clean = []
        for cid in ids:
            if cid and cid not in seen:
                clean.append(cid)
                seen.add(cid)
        clean_groups[qid] = clean
    return clean_groups, candidate_cases


def load_qrels(path: str, official_aliases: Dict[str, str]) -> Dict[str, Dict[str, float]]:
    p = Path(path)
    if p.is_dir():
        preferred = p / "label_top30_dict.json"
        if preferred.exists():
            p = preferred
        else:
            json_files = sorted(p.glob("*.json"))
            if not json_files:
                raise FileNotFoundError(f"No qrels json found in {path}")
            p = json_files[0]

    data = load_json_file(p)
    qrels = defaultdict(dict)
    if isinstance(data, dict):
        for qid, value in data.items():
            if isinstance(value, dict):
                for cid, rel in value.items():
                    try:
                        qrels[as_id(qid)][lookup_official_id(official_aliases, cid)] = float(rel)
                    except (TypeError, ValueError):
                        qrels[as_id(qid)][lookup_official_id(official_aliases, cid)] = 1.0
            elif isinstance(value, list):
                for item in value:
                    if isinstance(item, dict):
                        cid = find_existing_id(item, keys=("case_id", "doc_id", "cid", "ridx"))
                        rel = item.get("relevance", item.get("score", item.get("label", 1)))
                    else:
                        cid = item
                        rel = 1
                    if cid is not None and as_id(cid):
                        qrels[as_id(qid)][lookup_official_id(official_aliases, cid)] = float(rel)
    else:
        raise ValueError(f"Unsupported qrels format: {type(data)}")
    return dict(qrels)


def split_query_ids(qids: List[str], train_ratio: float, val_ratio: float, seed: int) -> Tuple[List[str], List[str], List[str]]:
    rng = random.Random(seed)
    qids = list(qids)
    rng.shuffle(qids)
    n = len(qids)
    n_train = max(1, int(n * train_ratio))
    n_val = max(1, int(n * val_ratio))
    if n_train + n_val >= n:
        n_train = max(1, n - 2)
        n_val = 1
    train = qids[:n_train]
    val = qids[n_train:n_train + n_val]
    test = qids[n_train + n_val:]
    return train, val, test


def sort_id_key(value: Any) -> Tuple[int, Any]:
    text = as_id(value)
    if re.fullmatch(r"-?\d+", text):
        return 0, int(text)
    return 1, text


def make_pairs_for_qids(
    qids: List[str],
    candidate_groups: Dict[str, List[str]],
    qrels: Dict[str, Dict[str, float]],
    available_cases: Dict[str, Dict[str, Any]],
    positive_min_rel: float,
    max_neg_per_query: int,
    seed: int,
) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    pairs = []
    for qid in qids:
        rel_map = qrels.get(qid, {})
        candidate_ids = list(candidate_groups.get(qid, []))
        for cid in rel_map.keys():
            if cid not in candidate_ids:
                candidate_ids.append(cid)

        pos_items = []
        neg_items = []
        for cid in candidate_ids:
            if cid not in available_cases:
                continue
            rel = float(rel_map.get(cid, 0.0))
            item = (cid, rel)
            if rel >= positive_min_rel:
                pos_items.append(item)
            else:
                neg_items.append(item)

        if max_neg_per_query > 0 and len(neg_items) > max_neg_per_query:
            # keep qrels negatives first, then sample from unlabeled candidates
            labeled_neg = [x for x in neg_items if x[0] in rel_map]
            unlabeled_neg = [x for x in neg_items if x[0] not in rel_map]
            keep = list(labeled_neg)
            remaining = max(0, max_neg_per_query - len(keep))
            if len(unlabeled_neg) > remaining:
                keep.extend(rng.sample(unlabeled_neg, remaining))
            else:
                keep.extend(unlabeled_neg)
            neg_items = keep

        for cid, rel in pos_items:
            pairs.append({
                "case_id_a": f"query_{qid}",
                "case_id_b": cid,
                "label": 1.0,
                "relevance": rel,
                "pair_type": "positive",
                "negative_type": "",
                "source": "lecard_official",
            })
        for cid, rel in neg_items:
            pairs.append({
                "case_id_a": f"query_{qid}",
                "case_id_b": cid,
                "label": 0.0,
                "relevance": rel,
                "pair_type": "easy_negative",
                "negative_type": "lecard_negative",
                "source": "lecard_official",
            })
    return pairs


def write_jsonl(path: Path, rows: Iterable[Dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            count += 1
    return count


def summarize_pairs(name: str, pairs: List[Dict[str, Any]]) -> Dict[str, Any]:
    pos = sum(1 for p in pairs if float(p.get("label", 0.0)) >= 0.5)
    neg = len(pairs) - pos
    query_count = len({p["case_id_a"] for p in pairs})
    dist = Counter(p.get("pair_type", "") for p in pairs)
    print(f"\n{name}:")
    print(f"  pairs: {len(pairs)}")
    print(f"  queries: {query_count}")
    print(f"  positives: {pos}")
    print(f"  negatives: {neg}")
    if pos:
        print(f"  pos:neg = 1:{neg / pos:.2f}")
    print(f"  pair_type: {dict(dist)}")
    return {
        "pairs": len(pairs),
        "queries": query_count,
        "positives": pos,
        "negatives": neg,
        "pair_type": dict(dist),
    }


def main(argv: Optional[List[str]] = None):
    parser = argparse.ArgumentParser(description="Build LeCaRD official ranking pairs for train_lse.py")
    parser.add_argument("--processed_cases", nargs="+", required=True,
                        help="data.py processed cases jsonl/file/dir. Can pass multiple paths.")
    parser.add_argument("--queries", required=True, help="LeCaRD query dir or json/jsonl")
    parser.add_argument("--candidates", nargs="+", required=True,
                        help="LeCaRD candidates dir/file. Can pass candidates1 and candidates2 together.")
    parser.add_argument("--qrels", required=True, help="LeCaRD label dir or label_top30_dict.json")
    parser.add_argument("--corpus", required=True, help="LeCaRD corpus dir containing document_path.json")
    parser.add_argument("--output_dir", default="data/lecard_rank_splits")
    parser.add_argument("--train_ratio", type=float, default=0.8)
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--positive_min_rel", type=float, default=1.0,
                        help="Binary positive threshold. LeCaRD labels >0 are relevant by default.")
    parser.add_argument("--max_neg_per_query", type=int, default=0,
                        help="Training-only negative cap; default 0 preserves all candidates. "
                             "Do not pool capped training pairs into cross-validation test folds.")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    output_dir = Path(args.output_dir)
    if args.max_neg_per_query < 0:
        parser.error("--max_neg_per_query must be nonnegative.")
    existing = [output_dir / name for name in OUTPUT_FILES
                if (output_dir / name).exists() or (output_dir / name).is_symlink()]
    if existing:
        parser.error("Refusing to overwrite existing outputs; choose a new --output_dir: "
                     + ", ".join(str(path) for path in existing))
    if args.max_neg_per_query > 0:
        print("[WARN] Training negative sampling is enabled. These pairs must not be "
              "reused as a complete cross-validation candidate pool.")
    official_aliases = build_official_id_aliases(Path(args.corpus))
    print(f"official id aliases: {len(official_aliases)}")

    query_cases_by_qid = load_queries(args.queries)
    candidate_groups, candidate_raw_cases = load_candidates(args.candidates, official_aliases)
    qrels = load_qrels(args.qrels, official_aliases)
    processed_cases = load_processed_cases(args.processed_cases, official_aliases)

    # Prefer processed graph cases; use raw candidate JSON only as fallback.
    case_map = dict(candidate_raw_cases)
    case_map.update(processed_cases)
    for qid, query_case in query_cases_by_qid.items():
        case_map[f"query_{qid}"] = query_case

    valid_qids = []
    excluded_queries = {}
    candidate_count_by_query = {}
    missing_candidates = 0
    for qid in sorted(query_cases_by_qid.keys(), key=sort_id_key):
        rel_map = qrels.get(qid, {})
        cids = set(candidate_groups.get(qid, [])) | set(rel_map.keys())
        available = [cid for cid in cids if cid in case_map]
        candidate_count_by_query[qid] = len(cids)
        missing_candidates += len(cids) - len(available)
        has_pos = any(float(rel_map.get(cid, 0.0)) >= args.positive_min_rel and cid in case_map for cid in cids)
        has_neg = any(float(rel_map.get(cid, 0.0)) < args.positive_min_rel and cid in case_map for cid in cids)
        if has_pos and has_neg:
            valid_qids.append(qid)
        else:
            excluded_queries[qid] = {
                "has_positive": has_pos,
                "has_negative": has_neg,
                "available_candidates": len(available),
            }

    train_qids, val_qids, test_qids = split_query_ids(
        valid_qids,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        seed=args.seed,
    )

    train_pairs = make_pairs_for_qids(
        train_qids, candidate_groups, qrels, case_map,
        positive_min_rel=args.positive_min_rel,
        max_neg_per_query=args.max_neg_per_query,
        seed=args.seed,
    )
    val_pairs = make_pairs_for_qids(
        val_qids, candidate_groups, qrels, case_map,
        positive_min_rel=args.positive_min_rel,
        max_neg_per_query=0,
        seed=args.seed + 1,
    )
    test_pairs = make_pairs_for_qids(
        test_qids, candidate_groups, qrels, case_map,
        positive_min_rel=args.positive_min_rel,
        max_neg_per_query=0,
        seed=args.seed + 2,
    )

    used_case_ids = set()
    pair_count_by_query = Counter()
    for pair in train_pairs + val_pairs + test_pairs:
        used_case_ids.add(pair["case_id_a"])
        used_case_ids.add(pair["case_id_b"])
        pair_count_by_query[pair["case_id_a"].removeprefix("query_")] += 1
    cases_out = [case_map[cid] for cid in sorted(used_case_ids) if cid in case_map]

    cases_count = write_jsonl(output_dir / "cases.jsonl", cases_out)
    train_count = write_jsonl(output_dir / "train_pairs.jsonl", train_pairs)
    val_count = write_jsonl(output_dir / "val_pairs.jsonl", val_pairs)
    test_count = write_jsonl(output_dir / "test_pairs.jsonl", test_pairs)

    report = {
        "output_dir": str(output_dir),
        "processed_case_count": len(processed_cases),
        "candidate_raw_case_count": len(candidate_raw_cases),
        "query_count": len(query_cases_by_qid),
        "candidate_query_groups": len(candidate_groups),
        "qrels_query_groups": len(qrels),
        "valid_query_count": len(valid_qids),
        "missing_candidates": missing_candidates,
        "excluded_queries": excluded_queries,
        "preparation": {
            "seed": args.seed,
            "train_ratio": args.train_ratio,
            "val_ratio": args.val_ratio,
            "positive_min_rel": args.positive_min_rel,
            "max_neg_per_query": args.max_neg_per_query,
            "unjudged_relevance": 0.0,
            "candidate_policy": "candidate_files_union_qrels",
            "inputs": {
                "processed_cases": [str(Path(p).resolve()) for p in args.processed_cases],
                "queries": str(Path(args.queries).resolve()),
                "candidates": [str(Path(p).resolve()) for p in args.candidates],
                "qrels": str(Path(args.qrels).resolve()),
                "corpus": str(Path(args.corpus).resolve()),
            },
        },
        "candidate_pool": {
            "source_count_by_query": candidate_count_by_query,
            "output_count_by_query": dict(pair_count_by_query),
            "complete": not excluded_queries and all(
                pair_count_by_query[qid] == count
                for qid, count in candidate_count_by_query.items()
            ),
        },
        "splits": {
            "train_qids": train_qids,
            "val_qids": val_qids,
            "test_qids": test_qids,
        },
        "files": {
            "cases.jsonl": cases_count,
            "train_pairs.jsonl": train_count,
            "val_pairs.jsonl": val_count,
            "test_pairs.jsonl": test_count,
        },
        "stats": {
            "train": summarize_pairs("train", train_pairs),
            "val": summarize_pairs("val", val_pairs),
            "test": summarize_pairs("test", test_pairs),
        },
    }
    with (output_dir / "split_report.json").open("x", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print("\nDone.")
    print(f"  cases: {output_dir / 'cases.jsonl'} ({cases_count})")
    print(f"  train: {output_dir / 'train_pairs.jsonl'} ({train_count})")
    print(f"  val:   {output_dir / 'val_pairs.jsonl'} ({val_count})")
    print(f"  test:  {output_dir / 'test_pairs.jsonl'} ({test_count})")
    print(f"  report:{output_dir / 'split_report.json'}")
    print("\nPrepared fixed train/val/test inputs. Cross-validation still requires "
          "independent training and model selection within each fold.")


if __name__ == "__main__":
    main()
