"""
Dataset and encoding utilities for LexiCal/LSE experiments.

Input paths are supplied through the command line. The conventional layout
is data/splits/pairs/{cases,train_pairs,val_pairs,test_pairs}.jsonl.

核心功能：
1. 加载 cases 时检查重复 case_id，保留第一条，跳过后续重复并打印 warning。
2. 按 INPUT_MODE 校验字段：简化模式只要求正文，缺 charges/elements 时保留样本。
3. 对不满足当前模式最低字段要求的 case 进行跳过并统计。
4. 加载 pairs 时跳过 case_id 不在 case_map 中的样本。
5. pair_type 统一：pair_type 优先，negative_type 其次，label=1 默认为 positive。
6. 自动补齐 element_similarity。
7. 预编码每个 case_id 的 encode_case 结果，避免 __getitem__ 重复 tokenizer。
8. 对缺失字段使用空值补齐，不中断训练。
9. 支持 config.INPUT_MODE 消融实验模式：
   - raw_text                     : 仅 CASE 节点 + raw_text
   - raw_text+charges             : CASE 节点 + charge 节点
   - raw_text+elements            : CASE 节点 + charge 节点 + element 节点
   - raw_text+elements+skeletons  : CASE 节点 + charge 节点 + element 节点 + path 节点
   - full_graph                   : 完整图编码（含 event/law/edge 等）
10. 打印 dataset 统计信息。
"""

import json
import torch
from collections import defaultdict
from pathlib import Path
from torch.utils.data import Dataset
from typing import Any, Dict, List, Optional, Tuple

from schema import NODE_TYPES, RELATIONS


# 是否在初始化时预编码所有 case
CACHE_ENCODED_CASES = True


# ================= 工具函数 =================
def load_jsonl(path: str) -> List[Dict[str, Any]]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def tokenize_text(tokenizer, text: str, max_len: int) -> Tuple[torch.Tensor, torch.Tensor]:
    enc = tokenizer(
        text,
        max_length=max_len,
        padding="max_length",
        truncation=True,
        return_tensors="pt",
    )
    return enc["input_ids"].squeeze(0), enc["attention_mask"].squeeze(0)


def safe_get(case: Dict[str, Any], key: str, default: Any = "") -> Any:
    """安全获取字段，缺失时返回默认值。"""
    val = case.get(key)
    if val is None:
        return default
    return val


def safe_get_list(case: Dict[str, Any], key: str) -> list:
    """安全获取列表字段，缺失或非列表时返回空列表。"""
    val = case.get(key)
    if isinstance(val, list):
        return val
    return []


def safe_get_dict(case: Dict[str, Any], key: str) -> dict:
    """安全获取字典字段，缺失或非字典时返回空字典。"""
    val = case.get(key)
    if isinstance(val, dict):
        return val
    return {}


def normalize_text(x: Any) -> str:
    return str(x or "").strip().replace(" ", "").replace("\u3000", "")


def element_keys(case: Dict[str, Any]) -> set:
    """
    从 case["constitutive_elements"] 中提取要素集合。
    每个要素表示为 "element_type:element_subtype:element_name"。
    """
    keys = set()
    for e in safe_get_list(case, "constitutive_elements"):
        if not isinstance(e, dict):
            continue
        etype = normalize_text(e.get("element_type"))
        subtype = normalize_text(e.get("element_subtype"))
        name = normalize_text(e.get("element_name"))
        if name:
            if etype and subtype:
                keys.add(f"{etype}:{subtype}:{name}")
            elif etype:
                keys.add(f"{etype}:{name}")
            else:
                keys.add(name)
    return keys


def jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def compute_element_similarity(case_a: Dict[str, Any], case_b: Dict[str, Any]) -> float:
    """计算两个案件构成要件集合的 Jaccard 相似度。"""
    return jaccard(element_keys(case_a), element_keys(case_b))


def build_case_text_by_mode(case: Dict[str, Any], input_mode: str) -> str:
    """
    根据 input_mode 构建案件的文本表示。

    Args:
        case: 案件 dict
        input_mode: 输入模式（raw_text, raw_text+charges, raw_text+elements,
                    raw_text+elements+skeletons, full_graph）

    Returns:
        拼接后的文本字符串
    """
    parts = []

    # raw_text（所有模式都包含）
    raw_text = safe_get(case, "raw_text")
    if raw_text:
        parts.append(f"案情: {raw_text}")

    # charges（除 raw_text 外都包含）
    if input_mode in ("raw_text+charges", "raw_text+elements", "raw_text+elements+skeletons", "full_graph"):
        charges = safe_get_list(case, "charges")
        if charges:
            parts.append(f"罪名: {'、'.join(charges)}")

    # constitutive_elements
    if input_mode in ("raw_text+elements", "raw_text+elements+skeletons", "full_graph"):
        elements = safe_get_list(case, "constitutive_elements")
        if elements:
            elem_texts = []
            for e in elements:
                if not isinstance(e, dict):
                    continue
                etype = safe_get(e, "element_type")
                name = safe_get(e, "element_name")
                evidence = safe_get(e, "evidence")
                if name:
                    elem_str = f"{etype}: {name}" if etype else name
                    if evidence:
                        elem_str += f" ({evidence})"
                    elem_texts.append(elem_str)
            if elem_texts:
                parts.append(f"构成要件: {'; '.join(elem_texts)}")

    # skeletons / 推理路径
    if input_mode in ("raw_text+elements+skeletons", "full_graph"):
        skeletons = safe_get_list(case, "skeletons")
        if skeletons:
            path_texts = []
            for sk in skeletons:
                if not isinstance(sk, dict):
                    continue
                path = safe_get(sk, "path", [])
                if isinstance(path, list) and path:
                    path_texts.append(" -> ".join(path))
            if path_texts:
                parts.append(f"推理路径: {'; '.join(path_texts)}")

    # laws（仅 full_graph 模式包含）
    if input_mode == "full_graph":
        laws = safe_get_list(case, "laws")
        if laws:
            law_texts = []
            for law in laws:
                if not isinstance(law, dict):
                    continue
                article = safe_get(law, "article")
                if article:
                    law_texts.append(article)
            if law_texts:
                parts.append(f"法条: {'; '.join(law_texts)}")

    # legal_signature（仅 full_graph）
    if input_mode == "full_graph":
        legal_sig = safe_get_dict(case, "legal_signature")
        if legal_sig:
            core_elements = legal_sig.get("core_elements", [])
            if isinstance(core_elements, list) and core_elements:
                parts.append(f"核心要素: {'、'.join(core_elements)}")
            element_types = legal_sig.get("element_types", [])
            if isinstance(element_types, list) and element_types:
                parts.append(f"要素类型: {'、'.join(element_types)}")

    return "\n".join(parts)


# ================= 图编码 =================
def encode_case(case: Dict[str, Any], tokenizer, config) -> Dict[str, torch.Tensor]:
    """
    将单个案件编码为图结构张量或简化节点张量。

    根据 config.INPUT_MODE 选择编码方式：
    - raw_text                     : 仅 CASE 节点 + raw_text
    - raw_text+charges             : CASE 节点 + charge 节点
    - raw_text+elements            : CASE 节点 + charge 节点 + element 节点
    - raw_text+elements+skeletons  : CASE 节点 + charge 节点 + element 节点 + path 节点
    - full_graph                   : 完整图编码（含 event/law/edge 等）

    对字段缺失具备鲁棒性：
    - event_id 缺失则跳过 event
    - element_id 缺失则跳过 element
    - skeleton_id 缺失则跳过 skeleton
    - law_id 缺失则跳过 law
    - edge 引用不存在节点时跳过
    """
    input_mode = getattr(config, "INPUT_MODE", "full_graph")
    if getattr(config, "CASE_REPRESENTATION", "nodes") == "flat_concat":
        return _encode_flat_concat(case, tokenizer, config)

    if input_mode == "full_graph":
        return _encode_full_graph(case, tokenizer, config)
    else:
        return _encode_simplified(case, tokenizer, config, input_mode)


def flat_concat_token_ids(case, tokenizer, config):
    if config.INPUT_MODE not in ("raw_text", "raw_text+charges"):
        raise ValueError("flat_concat requires input_mode=raw_text or raw_text+charges")
    cls_id, sep_id = tokenizer.cls_token_id, tokenizer.sep_token_id
    if cls_id is None or sep_id is None or tokenizer.pad_token_id is None:
        raise ValueError("flat_concat requires a CLS/SEP/PAD tokenizer")
    charges = [value for value in safe_get_list(case, "charges") if value]
    texts = [build_case_text_by_mode(case, config.INPUT_MODE)]
    if config.INPUT_MODE == "raw_text+charges":
        texts.extend(charges[:config.MAX_NODES - 1])
    flattened = [cls_id]
    for text in texts:
        ids, mask = tokenize_text(tokenizer, text, config.MAX_SEQ_LEN)
        visible = ids[mask.bool()].tolist()
        if len(visible) < 2 or visible[0] != cls_id or visible[-1] != sep_id:
            raise ValueError("Unexpected tokenizer boundaries in flat_concat")
        if config.INPUT_MODE == "raw_text":
            reference_ids, reference_mask = tokenize_text(
                tokenizer, build_case_text_by_mode(case, "raw_text+charges"), config.MAX_SEQ_LEN)
            reference = reference_ids[reference_mask.bool()].tolist()
            # Removing appended labels must not expose additional fact tokens.
            if (len(reference) < 2 or reference[0] != cls_id or reference[-1] != sep_id
                    or visible[1:-1] != reference[1:-1][:len(visible) - 2]):
                raise ValueError(
                    f"Fact token prefix mismatch for {case.get('case_id')}; "
                    "refusing an unmatched fact-input ablation"
                )
        # Remove only each segment's redundant CLS; preserve content and SEP boundaries.
        flattened.extend(visible[1:])
    maximum = getattr(config, "FLAT_MAX_SEQ_LEN", 256)
    if len(flattened) > maximum:
        raise ValueError(
            f"Flat input overflow for {case.get('case_id')}: "
            f"{len(flattened)} tokens > {maximum}; no content was silently truncated"
        )
    return flattened, len(texts)


def _encode_flat_concat(case, tokenizer, config):
    ids, _ = flat_concat_token_ids(case, tokenizer, config)
    maximum = getattr(config, "FLAT_MAX_SEQ_LEN", 256)
    input_ids = torch.full((1, maximum), tokenizer.pad_token_id, dtype=torch.long)
    attention = torch.zeros(1, maximum, dtype=torch.long)
    input_ids[0, :len(ids)] = torch.tensor(ids, dtype=torch.long)
    attention[0, :len(ids)] = 1
    return {
        "node_input_ids": input_ids,
        "node_attention_mask": attention,
        "node_type_ids": torch.tensor([NODE_TYPES["case"]], dtype=torch.long),
        "node_mask": torch.ones(1, dtype=torch.bool),
        "element_mask": torch.zeros(1, dtype=torch.bool),
        "edge_index": torch.zeros(2, 1, dtype=torch.long),
        "edge_type": torch.zeros(1, dtype=torch.long),
        "edge_mask": torch.zeros(1, dtype=torch.bool),
        "path_input_ids": torch.zeros(1, 1, 1, dtype=torch.long),
        "path_attention_mask": torch.zeros(1, 1, 1, dtype=torch.long),
        "path_step_mask": torch.zeros(1, 1, dtype=torch.bool),
    }


def _encode_full_graph(case: Dict[str, Any], tokenizer, config) -> Dict[str, torch.Tensor]:
    """完整图编码（原有逻辑）。"""
    nodes = []
    id_to_idx = {}

    def add_node(node_type: str, node_id: str, text: str):
        if not node_id:
            return
        if len(nodes) >= config.MAX_NODES:
            return
        id_to_idx[node_id] = len(nodes)
        nodes.append((node_type, node_id, text))

    # events
    for e in safe_get_list(case, "events"):
        if not isinstance(e, dict):
            continue
        event_id = safe_get(e, "event_id")
        if not event_id:
            continue
        add_node("event", event_id, safe_get(e, "description"))

    # constitutive_elements
    for ce in safe_get_list(case, "constitutive_elements"):
        if not isinstance(ce, dict):
            continue
        element_id = safe_get(ce, "element_id")
        if not element_id:
            continue
        text = safe_get(ce, "element_name") + "。" + safe_get(ce, "evidence")
        add_node("element", element_id, text)

    # skeletons
    for sk in safe_get_list(case, "skeletons"):
        if not isinstance(sk, dict):
            continue
        skeleton_id = safe_get(sk, "skeleton_id")
        if not skeleton_id:
            continue
        path = safe_get(sk, "path", [])
        if isinstance(path, list):
            path_text = " -> ".join(path)
        else:
            path_text = str(path)
        add_node("path", skeleton_id, path_text)

    # laws
    for law in safe_get_list(case, "laws"):
        if not isinstance(law, dict):
            continue
        law_id = safe_get(law, "law_id")
        if not law_id:
            continue
        add_node("law", law_id, safe_get(law, "article"))

    # charges
    for charge in safe_get_list(case, "charges"):
        if charge:
            add_node("charge", charge, charge)

    # ---- 节点张量 ----
    node_input_ids = torch.zeros(config.MAX_NODES, config.MAX_SEQ_LEN, dtype=torch.long)
    node_attention_mask = torch.zeros(config.MAX_NODES, config.MAX_SEQ_LEN, dtype=torch.long)
    node_type_ids = torch.zeros(config.MAX_NODES, dtype=torch.long)
    node_mask = torch.zeros(config.MAX_NODES, dtype=torch.bool)
    element_mask = torch.zeros(config.MAX_NODES, dtype=torch.bool)

    for i, (ntype, _, text) in enumerate(nodes):
        ids, mask = tokenize_text(tokenizer, text, config.MAX_SEQ_LEN)
        node_input_ids[i] = ids
        node_attention_mask[i] = mask
        node_type_ids[i] = NODE_TYPES.get(ntype, 0)
        node_mask[i] = True
        if ntype == "element":
            element_mask[i] = True

    # ---- 边张量 ----
    edge_index = torch.zeros(2, config.MAX_EDGES, dtype=torch.long)
    edge_type = torch.zeros(config.MAX_EDGES, dtype=torch.long)
    edge_mask = torch.zeros(config.MAX_EDGES, dtype=torch.bool)

    all_edges = safe_get_list(case, "edges") + safe_get_list(case, "charge_edges")
    if all_edges:
        epos = 0
        for e in all_edges:
            if epos >= config.MAX_EDGES:
                break
            if not isinstance(e, dict):
                continue
            src = safe_get(e, "from") or e.get("source")
            dst = safe_get(e, "to") or e.get("target")
            rel = safe_get(e, "relation", "related")
            if src in id_to_idx and dst in id_to_idx:
                edge_index[0, epos] = id_to_idx[src]
                edge_index[1, epos] = id_to_idx[dst]
                edge_type[epos] = RELATIONS.get(rel, RELATIONS.get("related", 7))
                edge_mask[epos] = True
                epos += 1

    # ---- 路径张量 ----
    path_input_ids = torch.zeros(config.MAX_PATHS, config.MAX_PATH_LEN, config.MAX_SEQ_LEN, dtype=torch.long)
    path_attention_mask = torch.zeros(config.MAX_PATHS, config.MAX_PATH_LEN, config.MAX_SEQ_LEN, dtype=torch.long)
    path_step_mask = torch.zeros(config.MAX_PATHS, config.MAX_PATH_LEN, dtype=torch.bool)

    skeletons = safe_get_list(case, "skeletons")
    if skeletons:
        for i, sk in enumerate(skeletons[: config.MAX_PATHS]):
            if not isinstance(sk, dict):
                continue
            path = safe_get(sk, "path", [])
            if isinstance(path, list):
                for j, step in enumerate(path[: config.MAX_PATH_LEN]):
                    ids, mask = tokenize_text(tokenizer, step, config.MAX_SEQ_LEN)
                    path_input_ids[i, j] = ids
                    path_attention_mask[i, j] = mask
                    path_step_mask[i, j] = True

    return {
        "node_input_ids": node_input_ids,
        "node_attention_mask": node_attention_mask,
        "node_type_ids": node_type_ids,
        "node_mask": node_mask,
        "element_mask": element_mask,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "edge_mask": edge_mask,
        "path_input_ids": path_input_ids,
        "path_attention_mask": path_attention_mask,
        "path_step_mask": path_step_mask,
    }


def _encode_simplified(case: Dict[str, Any], tokenizer, config, input_mode: str) -> Dict[str, torch.Tensor]:
    """
    简化编码：根据 input_mode 构造简化节点图。

    节点规则：
    - 所有模式：CASE 节点（收容 build_case_text_by_mode 的拼接文本）
    - raw_text+charges 及以上：每个 charge 一个节点
    - raw_text+elements 及以上：每个 element 一个节点
    - raw_text+elements+skeletons：每个 skeleton/path 一个节点
    - 无边（简化模式不使用图边）
    - 路径张量为空（简化模式不使用路径编码器）
    """
    nodes = []
    id_to_idx = {}

    def add_node(node_type: str, node_id: str, text: str):
        if not node_id:
            return
        if len(nodes) >= config.MAX_NODES:
            return
        id_to_idx[node_id] = len(nodes)
        nodes.append((node_type, node_id, text))

    # CASE 节点（所有简化模式均包含）
    case_text = build_case_text_by_mode(case, input_mode)
    add_node("case", "case_0", case_text)

    # charge 节点
    if input_mode in ("raw_text+charges", "raw_text+elements", "raw_text+elements+skeletons"):
        for charge in safe_get_list(case, "charges"):
            if charge:
                add_node("charge", f"charge_{charge}", charge)

    # element 节点
    if input_mode in ("raw_text+elements", "raw_text+elements+skeletons"):
        for ce in safe_get_list(case, "constitutive_elements"):
            if not isinstance(ce, dict):
                continue
            element_id = safe_get(ce, "element_id")
            if not element_id:
                continue
            text = safe_get(ce, "element_name") + "。" + safe_get(ce, "evidence")
            add_node("element", element_id, text)

    # path 节点（skeletons）
    if input_mode == "raw_text+elements+skeletons":
        for sk in safe_get_list(case, "skeletons"):
            if not isinstance(sk, dict):
                continue
            skeleton_id = safe_get(sk, "skeleton_id")
            if not skeleton_id:
                continue
            path = safe_get(sk, "path", [])
            if isinstance(path, list):
                path_text = " -> ".join(path)
            else:
                path_text = str(path)
            add_node("path", skeleton_id, path_text)

    # ---- 节点张量 ----
    node_input_ids = torch.zeros(config.MAX_NODES, config.MAX_SEQ_LEN, dtype=torch.long)
    node_attention_mask = torch.zeros(config.MAX_NODES, config.MAX_SEQ_LEN, dtype=torch.long)
    node_type_ids = torch.zeros(config.MAX_NODES, dtype=torch.long)
    node_mask = torch.zeros(config.MAX_NODES, dtype=torch.bool)
    element_mask = torch.zeros(config.MAX_NODES, dtype=torch.bool)

    for i, (ntype, _, text) in enumerate(nodes):
        ids, mask = tokenize_text(tokenizer, text, config.MAX_SEQ_LEN)
        node_input_ids[i] = ids
        node_attention_mask[i] = mask
        node_type_ids[i] = NODE_TYPES.get(ntype, 0)
        node_mask[i] = True
        if ntype == "element":
            element_mask[i] = True

    # ---- 边张量（简化模式无边） ----
    edge_index = torch.zeros(2, config.MAX_EDGES, dtype=torch.long)
    edge_type = torch.zeros(config.MAX_EDGES, dtype=torch.long)
    edge_mask = torch.zeros(config.MAX_EDGES, dtype=torch.bool)

    # ---- 路径张量（简化模式不使用路径编码器，全零） ----
    path_input_ids = torch.zeros(config.MAX_PATHS, config.MAX_PATH_LEN, config.MAX_SEQ_LEN, dtype=torch.long)
    path_attention_mask = torch.zeros(config.MAX_PATHS, config.MAX_PATH_LEN, config.MAX_SEQ_LEN, dtype=torch.long)
    path_step_mask = torch.zeros(config.MAX_PATHS, config.MAX_PATH_LEN, dtype=torch.bool)

    return {
        "node_input_ids": node_input_ids,
        "node_attention_mask": node_attention_mask,
        "node_type_ids": node_type_ids,
        "node_mask": node_mask,
        "element_mask": element_mask,
        "edge_index": edge_index,
        "edge_type": edge_type,
        "edge_mask": edge_mask,
        "path_input_ids": path_input_ids,
        "path_attention_mask": path_attention_mask,
        "path_step_mask": path_step_mask,
    }


# ================= 数据集 =================
class LSEDataset(Dataset):
    """
    LSE 训练数据集。

    输入：
      cases_jsonl: cases.jsonl 路径
      pairs_jsonl: train/val/test_pairs.jsonl 路径

    功能：
      1. 加载 cases 时检查重复 case_id，保留第一条，跳过后续重复并打印 warning。
      2. 按 INPUT_MODE 校验字段：简化模式只要求正文，缺 charges/elements 时保留样本。
      3. 对不满足当前模式最低字段要求的 case 进行跳过并统计。
      4. 加载 pairs 时跳过 case_id 不在 case_map 中的样本。
      5. pair_type 统一：pair_type 优先，negative_type 其次，label=1 默认为 positive。
      6. 自动补齐 element_similarity。
      7. 预编码每个 case_id 的 encode_case 结果，避免 __getitem__ 重复 tokenizer。
      8. 对缺失字段使用空值补齐，不中断训练。
      9. 打印 dataset 统计信息。
    """

    def __init__(self, cases_jsonl: str, pairs_jsonl: str, tokenizer, config,
                 negative_setting: Optional[str] = None,
                 encoded_cases: Optional[Dict[str, Dict[str, torch.Tensor]]] = None):
        """
        Args:
            cases_jsonl: cases.jsonl 路径
            pairs_jsonl: train/val/test_pairs.jsonl 路径
            tokenizer: HuggingFace tokenizer
            config: LSEConfig 实例
            negative_setting: 负样本过滤策略（None 表示从 config.NEGATIVE_SETTING 读取）
                              "full"            — 保留所有负样本
                              "no_counterfactual" — 去除 counterfactual_element
                              "counterfactual_only_neg" — 仅保留 counterfactual_element
                              "easy_only_neg"   — 仅保留 easy_negative
        """
        self.tokenizer = tokenizer
        self.config = config
        self.input_mode = getattr(config, "INPUT_MODE", "full_graph")
        self.cache_encoded_cases = getattr(config, "CACHE_ENCODED_CASES", CACHE_ENCODED_CASES)
        self.negative_setting = negative_setting if negative_setting is not None else getattr(config, "NEGATIVE_SETTING", "full")
        self._filtering_applied = False  # test 用数据集跳过过滤

        # 1. 加载 cases
        raw_cases = load_jsonl(cases_jsonl)
        self.case_map: Dict[str, Dict[str, Any]] = {}
        duplicate_case_ids: List[str] = []
        skipped_empty_charges = 0
        skipped_empty_elements = 0
        skipped_invalid_cases = 0

        for case in raw_cases:
            case_id = case.get("case_id")
            if not case_id:
                skipped_invalid_cases += 1
                continue

            # 检查重复 case_id
            if case_id in self.case_map:
                duplicate_case_ids.append(case_id)
                continue

            # 不同 input_mode 需要的最低字段不同。
            # 简化模式用于 LeCaRD 排序实验时，不能因缺 charges/elements 过滤 case，
            # 否则不同 input_mode 的 test pair 集合会不同，指标不可公平比较。
            raw_text = case.get("raw_text") or case.get("text") or case.get("q") or case.get("fact")
            if raw_text and not case.get("raw_text"):
                case["raw_text"] = raw_text

            simplified_modes = {
                "raw_text",
                "raw_text+charges",
                "raw_text+elements",
                "raw_text+elements+skeletons",
            }

            if self.input_mode in simplified_modes:
                if not raw_text:
                    skipped_invalid_cases += 1
                    continue

                if not case.get("charges"):
                    skipped_empty_charges += 1
                if self.input_mode in ("raw_text+elements", "raw_text+elements+skeletons") and not case.get("constitutive_elements"):
                    skipped_empty_elements += 1
            else:
                charges = case.get("charges")
                if not charges:
                    skipped_empty_charges += 1
                    continue

                elements = case.get("constitutive_elements")
                if not elements:
                    skipped_empty_elements += 1
                    continue

            # 对缺失字段使用空值补齐
            self._fill_missing_fields(case)
            self.case_map[case_id] = case

        if duplicate_case_ids:
            unique_dups = sorted(set(duplicate_case_ids))
            print(f"[LSEDataset] ⚠️  发现 {len(duplicate_case_ids)} 个重复 case_id (去重后 {len(unique_dups)} 个): {unique_dups[:20]}{'...' if len(unique_dups) > 20 else ''}")
            print(f"[LSEDataset]    保留第一条，跳过后续重复")

        # 2. 预编码 case
        self.encoded_cases: Dict[str, Dict[str, torch.Tensor]] = encoded_cases if encoded_cases is not None else {}
        if self.cache_encoded_cases:
            missing_case_ids = [case_id for case_id in self.case_map if case_id not in self.encoded_cases]
            print(f"[LSEDataset] 预编码 {len(missing_case_ids)} 个 case (input_mode={self.input_mode})...")
            for case_id, case in self.case_map.items():
                if case_id not in self.encoded_cases:
                    self.encoded_cases[case_id] = encode_case(case, self.tokenizer, self.config)
            print(f"[LSEDataset] 预编码完成")

        # 3. 加载 pairs
        raw_pairs = load_jsonl(pairs_jsonl)
        self.pairs: List[Dict[str, Any]] = []
        dropped_unknown_case_id = 0
        for pair in raw_pairs:
            a = pair.get("case_id_a")
            b = pair.get("case_id_b")
            if not a or not b:
                dropped_unknown_case_id += 1
                continue
            if a not in self.case_map or b not in self.case_map:
                dropped_unknown_case_id += 1
                continue

            # label 转 float
            label = pair.get("label")
            if label is not None:
                pair["label"] = float(label)
            else:
                pair["label"] = 0.0

            # pair_type 统一：pair_type 优先，negative_type 其次，label 推断
            pair_type = pair.get("pair_type")
            if not pair_type:
                pair_type = pair.get("negative_type")
            if not pair_type:
                pair_type = "positive" if pair["label"] == 1.0 else "negative"
            pair["pair_type"] = pair_type

            self.pairs.append(pair)

        # 4. 负样本过滤（按 negative_setting 策略）
        self._apply_negative_filtering()

        # 5. 统计
        cases_loaded = len(raw_cases)
        cases_kept = len(self.case_map)
        pairs_loaded = len(raw_pairs)
        pairs_kept = len(self.pairs)
        pos = sum(1 for p in self.pairs if p.get("label") == 1.0)
        neg = sum(1 for p in self.pairs if p.get("label") == 0.0)
        pair_type_dist = defaultdict(int)
        for p in self.pairs:
            pair_type_dist[p.get("pair_type", "none")] += 1

        # 计算平均 element_similarity
        elem_sims = []
        for p in self.pairs:
            es = p.get("element_similarity")
            if es is not None:
                elem_sims.append(float(es))
        avg_elem_sim = sum(elem_sims) / max(len(elem_sims), 1) if elem_sims else 0.0

        # 计算平均样本权重
        sample_weights = []
        for p in self.pairs:
            sample_weights.append(self._compute_sample_weight(p))
        avg_sample_weight = sum(sample_weights) / max(len(sample_weights), 1) if sample_weights else 0.0

        print(f"\n[LSEDataset] 数据集统计 (input_mode={self.input_mode}):")
        print(f"  cases loaded: {cases_loaded}")
        print(f"  cases kept: {cases_kept}")
        print(f"  duplicate case_ids: {len(duplicate_case_ids)}")
        print(f"  skipped_empty_charges: {skipped_empty_charges}")
        print(f"  skipped_empty_elements: {skipped_empty_elements}")
        print(f"  skipped_invalid_cases: {skipped_invalid_cases}")
        print(f"  pairs loaded: {pairs_loaded}")
        print(f"  pairs kept: {pairs_kept}")
        print(f"  pairs dropped (unknown case_id): {dropped_unknown_case_id}")
        print(f"  positives: {pos}")
        print(f"  negatives: {neg}")
        if pos > 0:
            print(f"  pos:neg = 1:{neg / pos:.2f}")
        print(f"  pair_type 分布: {dict(pair_type_dist)}")
        if elem_sims:
            print(f"  avg element_similarity: {avg_elem_sim:.4f}")
        print(f"  avg sample_weight: {avg_sample_weight:.4f}")
        print()

    @staticmethod
    def _fill_missing_fields(case: Dict[str, Any]):
        """对缺失字段使用空值补齐，不中断训练。"""
        defaults = {
            "charges": [],
            "events": [],
            "constitutive_elements": [],
            "skeletons": [],
            "laws": [],
            "edges": [],
            "charge_edges": [],
            "legal_signature": {},
            "hierarchy_supervision": {},
        }
        for key, default in defaults.items():
            if key not in case or case[key] is None:
                case[key] = default

    def _compute_sample_weight(self, pair: Dict[str, Any]) -> float:
        """
        根据 pair 的 label 和 pair_type 计算样本权重。

        权重规则：
        - label=1: POSITIVE_WEIGHT_MULTIPLIER
        - label=0 且 pair_type=="counterfactual_element": COUNTERFACTUAL_NEG_WEIGHT
        - label=0 且 pair_type=="easy_negative": EASY_NEG_WEIGHT
        - 其他: 1.0

        权重用于 loss 中逐样本加权，降低误报。
        """
        label = pair.get("label", 0.0)
        pair_type = pair.get("pair_type", "none")

        if not self.config.USE_PAIR_TYPE_WEIGHT:
            return 1.0

        if label == 1.0:
            return getattr(self.config, "POSITIVE_WEIGHT_MULTIPLIER", 1.0)
        elif label == 0.0:
            if pair_type == "counterfactual_element":
                return getattr(self.config, "COUNTERFACTUAL_NEG_WEIGHT", 2.0)
            elif pair_type == "easy_negative":
                return getattr(self.config, "EASY_NEG_WEIGHT", 1.0)
        return 1.0

    def _apply_negative_filtering(self):
        """
        根据 self.negative_setting 过滤 self.pairs 中的负样本。

        过滤规则：
        - label=1（positive）永远保留。
        - label=0（negative）根据 negative_setting 和 pair_type 过滤。

        negative_setting 可选值：
          "full"                       : 保留所有负样本（不做过滤）
          "no_counterfactual"          : 仅保留 easy_negative（去除 counterfactual_element）
          "counterfactual_only_neg"    : 仅保留 counterfactual_element（去除 easy_negative）
          "easy_only_neg"              : 仅保留 easy_negative（同 no_counterfactual）
        """
        if self._filtering_applied:
            return

        setting = self.negative_setting
        if setting == "full":
            # 不做过滤
            return

        before = len(self.pairs)
        before_pos = sum(1 for p in self.pairs if p.get("label") == 1.0)
        before_neg = sum(1 for p in self.pairs if p.get("label") == 0.0)
        before_dist = defaultdict(int)
        for p in self.pairs:
            before_dist[p.get("pair_type", "none")] += 1

        # 定义哪些 pair_type 是过滤目标
        # counterfactual_element 和 easy_negative 是两个主要负样本类型
        if setting == "no_counterfactual":
            # 去除 counterfactual_element，保留 easy_negative
            filtered = [p for p in self.pairs
                        if p.get("label") == 1.0 or p.get("pair_type") != "counterfactual_element"]
        elif setting == "counterfactual_only_neg":
            # 去除 easy_negative，保留 counterfactual_element
            filtered = [p for p in self.pairs
                        if p.get("label") == 1.0 or p.get("pair_type") == "counterfactual_element"]
        elif setting == "easy_only_neg":
            # 仅保留 easy_negative（等价于 no_counterfactual）
            filtered = [p for p in self.pairs
                        if p.get("label") == 1.0 or p.get("pair_type") != "counterfactual_element"]
        else:
            print(f"[LSEDataset] ⚠️  未知的 negative_setting: {setting}，跳过过滤")
            return

        self.pairs = filtered
        self._filtering_applied = True

        after = len(self.pairs)
        after_pos = sum(1 for p in self.pairs if p.get("label") == 1.0)
        after_neg = sum(1 for p in self.pairs if p.get("label") == 0.0)
        removed = before - after
        after_dist = defaultdict(int)
        for p in self.pairs:
            after_dist[p.get("pair_type", "none")] += 1

        print(f"\n[LSEDataset] 负样本过滤: negative_setting={setting}")
        print(f"  过滤前: {before} pairs (pos={before_pos}, neg={before_neg})")
        print(f"  过滤前 pair_type: {dict(before_dist)}")
        print(f"  过滤后: {after} pairs (pos={after_pos}, neg={after_neg})")
        print(f"  已移除: {removed} pairs")
        print(f"  过滤后 pair_type: {dict(after_dist)}")
        if after_pos > 0 and after_neg > 0:
            print(f"  过滤后 pos:neg = 1:{after_neg / after_pos:.2f}")
        print()

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        pair = self.pairs[idx]
        case_id_a = pair["case_id_a"]
        case_id_b = pair["case_id_b"]

        # 从预编码缓存或实时编码获取 case 张量
        if self.cache_encoded_cases:
            case_a_encoded = self.encoded_cases[case_id_a]
            case_b_encoded = self.encoded_cases[case_id_b]
        else:
            case_a = self.case_map[case_id_a]
            case_b = self.case_map[case_id_b]
            case_a_encoded = encode_case(case_a, self.tokenizer, self.config)
            case_b_encoded = encode_case(case_b, self.tokenizer, self.config)

        # element_similarity：优先读取 pair 中的值，否则实时计算
        element_similarity = pair.get("element_similarity")
        if element_similarity is None:
            case_a = self.case_map[case_id_a]
            case_b = self.case_map[case_id_b]
            element_similarity = compute_element_similarity(case_a, case_b)

        pair_type = pair.get("pair_type", "none")
        negative_type = pair.get("negative_type", "")

        # 计算样本权重（用于 loss 中逐样本加权）
        sample_weight = self._compute_sample_weight(pair)

        return {
            "case_a": case_a_encoded,
            "case_b": case_b_encoded,
            "label": torch.tensor(pair["label"], dtype=torch.float),
            "relevance": torch.tensor(float(pair.get("relevance", pair["label"])), dtype=torch.float),
            "element_similarity": torch.tensor(float(element_similarity), dtype=torch.float),
            "sample_weight": torch.tensor(sample_weight, dtype=torch.float),
            "pair_type": pair_type,
            "negative_type": negative_type,
            "case_id_a": case_id_a,
            "case_id_b": case_id_b,
        }


# ================= Collate 函数 =================
def lse_collate_fn(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    批量处理函数。
    将多个样本的图结构张量堆叠为 batch 张量。
    """
    out = {
        "case_a": {},
        "case_b": {},
        "label": torch.stack([x["label"] for x in batch]),
        "relevance": torch.stack([x["relevance"] for x in batch]),
        "element_similarity": torch.stack([x["element_similarity"] for x in batch]),
        "sample_weight": torch.stack([x["sample_weight"] for x in batch]),
        "pair_type": [x["pair_type"] for x in batch],
        "negative_type": [x["negative_type"] for x in batch],
        "case_id_a": [x["case_id_a"] for x in batch],
        "case_id_b": [x["case_id_b"] for x in batch],
    }

    for side in ["case_a", "case_b"]:
        keys = batch[0][side].keys()
        for k in keys:
            out[side][k] = torch.stack([x[side][k] for x in batch])

    return out
