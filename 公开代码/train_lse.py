"""
Train the Label-Structure Encoder used by LexiCal.

默认路径从 config.py 的 LSEConfig 读取：
  CASES_JSONL = data/splits/pairs/cases.jsonl
  TRAIN_PAIRS = data/splits/pairs/train_pairs.jsonl
  VAL_PAIRS   = data/splits/pairs/val_pairs.jsonl
  TEST_PAIRS  = data/splits/pairs/test_pairs.jsonl

运行逻辑：
1. 启动时检查四个文件是否存在。
2. 打印 train/val/test 的样本统计（pair 数、pos/neg、pair_type 分布、valid_query_count、avg_candidates_per_query）。
3. 训练只使用 train_pairs。
4. 每个 epoch 后在 val_pairs 上评估。
5. 使用 config.PRIMARY_METRIC（默认 best_f1）进行 early stopping。
6. 最后加载最佳 checkpoint，在 test_pairs 上评估一次。
7. test 不参与训练、不参与 early stopping、不参与阈值选择。

阈值要求：
1. best_threshold 只能在 val 集上选择。
2. test 集评估时使用 val 上得到的 best_threshold。
3. 不允许在 test 集重新搜索 best_threshold。 0
4. test oracle_best_f1 仅作参考，明确标注。

训练要求：
1. 支持 checkpoint 保存。
2. 支持从 checkpoint 恢复训练。
3. 支持 early stopping。
4. 支持梯度裁剪。
5. 如果 CUDA 可用，支持 mixed precision。
6. 大数据下支持 gradient accumulation。
7. 每个 epoch 保存 latest checkpoint、best checkpoint、metrics.jsonl。

消融实验：
通过 --input_mode 指定输入模式，checkpoint 目录自动区分：
  --input_mode raw_text
  --input_mode raw_text+charges
  --input_mode raw_text+elements
  --input_mode raw_text+elements+skeletons
  --input_mode full_graph

负样本消融：
通过 --negative_setting 指定负样本类型，checkpoint 目录自动区分：
  --negative_setting full
  --negative_setting no_counterfactual
  --negative_setting counterfactual_only_neg
  --negative_setting easy_only_neg
"""

import argparse
import json
import math
import os
import random
import torch
from collections import defaultdict
from pathlib import Path
from torch.utils.data import DataLoader, Sampler
from transformers import AutoTokenizer
from tqdm import tqdm

from config import LSEConfig
from checkpoint_init import VALID_INIT_SCOPES, select_initial_state_dict
from data import LSEDataset, lse_collate_fn, safe_get, safe_get_list
from lse_model import LSEMatchModel
from losses import compute_lse_loss
from eval_fusion import candidate_id_sort_key, resolve_node_interaction, validate_case_layout

# 有效的输入模式常量
VALID_INPUT_MODES = [
    "raw_text",
    "raw_text+charges",
    "raw_text+elements",
    "raw_text+elements+skeletons",
    "full_graph",
]

# 有效的负样本设置常量
VALID_NEGATIVE_SETTINGS = [
    "full",
    "no_counterfactual",
    "counterfactual_only_neg",
    "easy_only_neg",
]


# ================= 工具函数 =================
def parse_bool_flag(value: str) -> bool:
    """Parse explicit true/false CLI switches for ablation runs."""
    normalized = str(value).strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError(f"expected true/false, got: {value}")


def move_to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: move_to_device(v, device) for k, v in obj.items()}
    if isinstance(obj, list):
        return obj
    return obj


def set_seed(seed: int):
    """固定随机种子，保证同一实验配置下结果尽量可复现。"""
    random.seed(seed)
    import numpy as np
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def checkpoint_rng_state():
    import numpy as np
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def restore_checkpoint_rng(state):
    import numpy as np
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def save_checkpoint_atomic(checkpoint, path):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    torch.save(checkpoint, str(temporary))
    os.replace(temporary, path)


def count_pairs(dataset):
    pos = sum(1 for p in dataset.pairs if p.get("label") == 1.0)
    neg = sum(1 for p in dataset.pairs if p.get("label") == 0.0)
    cf = sum(1 for p in dataset.pairs if p.get("pair_type") == "counterfactual_element")
    easy = sum(1 for p in dataset.pairs if p.get("pair_type") == "easy_negative")
    positive = sum(1 for p in dataset.pairs if p.get("pair_type") == "positive")
    return pos, neg, cf, easy, positive


def print_dataset_stats(name, dataset, cases_path, pairs_path, config):
    pos, neg, cf, easy, positive = count_pairs(dataset)
    print("=" * 60)
    print(f"  {name}")
    print(f"  cases: {cases_path}")
    print(f"  pairs: {pairs_path}")
    print(f"  case count: {len(dataset.case_map)}")
    print(f"  pair count: {len(dataset.pairs)}")
    print(f"  positives: {pos}")
    print(f"  negatives: {neg}")
    print(f"  pair_type=positive: {positive}")
    print(f"  pair_type=counterfactual_element: {cf}")
    print(f"  pair_type=easy_negative: {easy}")
    print(f"  pos:neg = 1:{neg / max(pos, 1):.2f}")

    # pair_type 分布
    pair_type_dist = defaultdict(int)
    for p in dataset.pairs:
        pair_type_dist[p.get("pair_type", "none")] += 1
    print(f"  pair_type 分布: {dict(pair_type_dist)}")

    if pos == 0:
        print(f"  [警告] {name} 正样本数为 0，训练/评估指标会失效。")
    elif neg > pos * 10:
        print(f"  [警告] {name} 正负比例异常：正={pos}, 负={neg}, 负样本超过正样本 10 倍。")

    # 统计 query 数和平均候选数
    query_groups = defaultdict(list)
    for p in dataset.pairs:
        query_groups[p.get("case_id_a", "")].append(p)
    valid_query_groups = {
        qid: items
        for qid, items in query_groups.items()
        if any(it.get("label") == 1.0 for it in items)
    }
    valid_queries = len(valid_query_groups)
    no_positive_queries = len(query_groups) - valid_queries
    total_candidates = sum(len(items) for _, items in valid_query_groups.items())
    avg_candidates = total_candidates / max(valid_queries, 1)
    print(f"  valid_query_count: {valid_queries}")
    print(f"  no_positive_query_count: {no_positive_queries}")
    print(f"  avg_candidates_per_query: {avg_candidates:.2f}")

    if len(dataset.pairs) < 1000:
        print(f"  [警告] {name} pair 数 ({len(dataset.pairs)}) < 1000，评估结果可能不稳定。")

    # 候选数不足 warning
    if avg_candidates < config.MIN_CANDIDATES_WARN:
        print(f"  [警告] {name} avg_candidates_per_query ({avg_candidates:.2f}) < {config.MIN_CANDIDATES_WARN},"
              f"当前 recall@5/10 可能虚高，不建议作为主要论文结论。")
    print("=" * 60)


class QueryBatchSampler(Sampler):
    """
    Query-level batch sampler.

    Pairwise ranking loss 必须在同一个 batch 内看到同一 query 的正样本和负样本。
    普通 shuffle 会把同一 case_id_a 的候选样本打散，导致 ranking loss 经常没有有效
    positive-negative 对。这个 sampler 按 case_id_a 组织 batch，并在每个 batch 中尽量
    放入至少一个 positive 和若干 negative。
    """

    def __init__(self, dataset, batch_size: int, shuffle: bool = True, drop_last: bool = False):
        self.dataset = dataset
        self.batch_size = max(int(batch_size), 2)
        self.shuffle = shuffle
        self.drop_last = drop_last

        self.query_to_pos = defaultdict(list)
        self.query_to_neg = defaultdict(list)
        self.query_to_all = defaultdict(list)

        for idx, pair in enumerate(dataset.pairs):
            query_id = pair.get("case_id_a", "")
            self.query_to_all[query_id].append(idx)
            if float(pair.get("label", 0.0)) >= 0.5:
                self.query_to_pos[query_id].append(idx)
            else:
                self.query_to_neg[query_id].append(idx)

        self.query_ids = [qid for qid, indices in self.query_to_all.items() if indices]
        self.ranking_query_count = sum(
            1 for qid in self.query_ids
            if self.query_to_pos[qid] and self.query_to_neg[qid]
        )

    def __iter__(self):
        query_ids = list(self.query_ids)
        if self.shuffle:
            random.shuffle(query_ids)

        for query_id in query_ids:
            pos_indices = list(self.query_to_pos[query_id])
            neg_indices = list(self.query_to_neg[query_id])

            if self.shuffle:
                random.shuffle(pos_indices)
                random.shuffle(neg_indices)

            if pos_indices and neg_indices:
                max_pos_per_batch = max(1, min(len(pos_indices), self.batch_size // 4))
                neg_slots = max(1, self.batch_size - max_pos_per_batch)

                for neg_start in range(0, len(neg_indices), neg_slots):
                    neg_chunk = neg_indices[neg_start:neg_start + neg_slots]
                    if self.shuffle and len(pos_indices) > max_pos_per_batch:
                        pos_chunk = random.sample(pos_indices, max_pos_per_batch)
                    else:
                        pos_chunk = pos_indices[:max_pos_per_batch]

                    batch = pos_chunk + neg_chunk
                    if self.shuffle:
                        random.shuffle(batch)
                    if len(batch) < self.batch_size and self.drop_last:
                        continue
                    yield batch
            else:
                indices = list(self.query_to_all[query_id])
                if self.shuffle:
                    random.shuffle(indices)
                for start in range(0, len(indices), self.batch_size):
                    batch = indices[start:start + self.batch_size]
                    if len(batch) < self.batch_size and self.drop_last:
                        continue
                    yield batch

    def __len__(self):
        total = 0
        for query_id in self.query_ids:
            pos_count = len(self.query_to_pos[query_id])
            neg_count = len(self.query_to_neg[query_id])

            if pos_count and neg_count:
                max_pos_per_batch = max(1, min(pos_count, self.batch_size // 4))
                neg_slots = max(1, self.batch_size - max_pos_per_batch)
                count = math.ceil(neg_count / neg_slots)
            else:
                count = math.ceil(len(self.query_to_all[query_id]) / self.batch_size)

            if self.drop_last:
                # __len__ 只用于进度条估计；drop_last 下保守估计即可。
                count = max(0, count - 1) if len(self.query_to_all[query_id]) < self.batch_size else count
            total += count
        return total


# ================= 训练 =================
def train_one_epoch(model, loader, optimizer, config, device, scaler=None, accumulation_steps=1):
    model.train()
    total_loss = 0.0
    total_ranking_pairs = 0
    ranking_active_batches = 0
    optimizer.zero_grad()

    for step, batch in enumerate(tqdm(loader, desc="train")):
        batch = move_to_device(batch, device)

        with torch.amp.autocast(device_type=device, enabled=scaler is not None):
            outputs = model(batch["case_a"], batch["case_b"])
            loss, logs = compute_lse_loss(outputs, batch, config)
            loss = loss / accumulation_steps

        if scaler is not None:
            scaler.scale(loss).backward()
        else:
            loss.backward()

        should_step = ((step + 1) % accumulation_steps == 0) or ((step + 1) == len(loader))
        if should_step:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP)
                optimizer.step()
            optimizer.zero_grad()

        total_loss += logs["loss"]
        ranking_pair_count = int(logs.get("ranking_pair_count", 0))
        total_ranking_pairs += ranking_pair_count
        if ranking_pair_count > 0:
            ranking_active_batches += 1

    loader_len = max(len(loader), 1)
    train_stats = {
        "loss": total_loss / loader_len,
        "ranking_pair_count": total_ranking_pairs,
        "ranking_active_batches": ranking_active_batches,
        "ranking_active_batch_ratio": ranking_active_batches / loader_len,
        "avg_ranking_pairs_per_batch": total_ranking_pairs / loader_len,
    }
    return train_stats


# ================= 评估 =================
@torch.no_grad()
def evaluate(model, loader, device, config, best_threshold_from_val=None, oracle_mode=False):
    """
    评估函数。

    Args:
        best_threshold_from_val: 从 val 集得到的最佳阈值。
                                   如果为 None（val 评估时或 oracle 模式），在数据上搜索最佳阈值。
                                   如果不为 None（test 评估时），使用传入的阈值，不重新搜索。
        oracle_mode: 如果为 True，标记为 oracle 结果（仅作参考）。
    """
    model.eval()

    scores = []
    labels = []
    relevances = []
    case_id_a = []
    case_id_b = []
    pair_types = []

    for batch in tqdm(loader, desc="eval"):
        batch = move_to_device(batch, device)
        outputs = model(batch["case_a"], batch["case_b"])
        prob = torch.sigmoid(outputs["match_logit"])

        scores.extend(prob.cpu().tolist())
        batch_labels = batch["label"].cpu().tolist()
        labels.extend(batch_labels)
        if "relevance" in batch:
            relevances.extend(batch["relevance"].cpu().tolist())
        else:
            relevances.extend(batch_labels)
        case_id_a.extend(batch["case_id_a"])
        case_id_b.extend(batch["case_id_b"])
        pair_types.extend(batch.get("pair_type", [None] * len(prob)))

    metrics = {}
    metrics["positive_count"] = sum(labels)
    metrics["negative_count"] = len(labels) - sum(labels)

    def classification_metrics_at(threshold):
        preds_at_thr = [1 if s >= threshold else 0 for s in scores]
        tp_at_thr = sum(1 for l, p in zip(labels, preds_at_thr) if l == 1 and p == 1)
        fp_at_thr = sum(1 for l, p in zip(labels, preds_at_thr) if l == 0 and p == 1)
        fn_at_thr = sum(1 for l, p in zip(labels, preds_at_thr) if l == 1 and p == 0)
        precision_at_thr = tp_at_thr / max(tp_at_thr + fp_at_thr, 1)
        recall_at_thr = tp_at_thr / max(tp_at_thr + fn_at_thr, 1)
        f1_at_thr = 2 * precision_at_thr * recall_at_thr / max(precision_at_thr + recall_at_thr, 1e-10)
        return preds_at_thr, precision_at_thr, recall_at_thr, f1_at_thr

    # ---- 阈值选择 ----
    if best_threshold_from_val is not None:
        # test 评估：使用 val 上得到的最佳阈值，不重新搜索。
        best_threshold = best_threshold_from_val
        _, _, _, best_f1 = classification_metrics_at(best_threshold)
        metrics["best_threshold"] = best_threshold
        metrics["best_f1"] = best_f1
    else:
        # val 评估（或 oracle）：在数据上搜索最佳阈值
        best_f1 = 0.0
        best_threshold = 0.5
        for thr in config.EVAL_THRESHOLDS:
            _, _, _, f1 = classification_metrics_at(thr)
            if f1 > best_f1:
                best_f1 = f1
                best_threshold = thr
        metrics["best_threshold"] = best_threshold
        metrics["best_f1"] = best_f1

    # 阈值上界检查（仅辅助参考，不影响主排序指标）
    max_thr = max(config.EVAL_THRESHOLDS)
    if best_threshold >= max_thr:
        print(f"  [注意] best_threshold ({best_threshold:.4f}) 达到搜索上界 {max_thr}。"
              f"模型分数集中在前端，precision/recall/best_f1 仅作辅助参考，"
              f"主排序指标 ndcg@10/map/triplet_acc 不受影响。")

    # ---- 使用 best_threshold 计算指标 ----
    preds, precision, recall, _ = classification_metrics_at(best_threshold)
    preds_05 = [1 if s >= 0.5 else 0 for s in scores]

    metrics["precision"] = precision
    metrics["recall"] = recall
    metrics["accuracy@0.5"] = sum(1 for l, p in zip(labels, preds_05) if l == p) / max(len(labels), 1)
    metrics["pred_positive_count"] = sum(preds)

    # ---- 分数分布统计 ----
    score_tensor = torch.tensor(scores)
    metrics["score_min"] = float(score_tensor.min().item())
    metrics["score_max"] = float(score_tensor.max().item())
    metrics["score_mean"] = float(score_tensor.mean().item())
    metrics["score_std"] = float(score_tensor.std().item())
    score_sorted = score_tensor.sort().values
    n = len(score_sorted)
    metrics["score_p95"] = float(score_sorted[int(n * 0.95)].item()) if n > 0 else 0.0
    metrics["score_p99"] = float(score_sorted[int(n * 0.99)].item()) if n > 0 else 0.0

    # ---- 分数均值（按标签分组） ----
    pos_scores = [s for s, l in zip(scores, labels) if l == 1]
    neg_scores = [s for s, l in zip(scores, labels) if l == 0]
    metrics["score_pos_mean"] = sum(pos_scores) / max(len(pos_scores), 1)
    metrics["score_neg_mean"] = sum(neg_scores) / max(len(neg_scores), 1)

    # ---- AUC ----
    try:
        from sklearn.metrics import roc_auc_score
        metrics["auc"] = roc_auc_score(labels, scores)
    except Exception:
        metrics["auc"] = 0.5

    # ---- 排序指标（以 case_id_a 作为 query 分组） ----
    query_groups = defaultdict(list)
    for s, l, r, a, b, pt in zip(scores, labels, relevances, case_id_a, case_id_b, pair_types):
        query_groups[a].append((s, l, r, b, pt))

    mrr_sum = 0.0
    query_count = 0
    recall_k = {k: 0.0 for k in config.RANKING_KS}
    ndcg_k = {k: 0.0 for k in config.RANKING_KS}
    p_at_k = {k: 0.0 for k in config.PRECISION_KS}  # P@K
    ap_sum_list = []             # for MAP
    first_positive_ranks = []    # for MR
    triplet_correct_sum = 0      # for Triplet ACC
    triplet_total_sum = 0        # for Triplet ACC
    total_candidates_per_query = 0
    cf_rank_error_count = 0
    cf_rank_total = 0

    for _, items in query_groups.items():
        if any(not math.isfinite(float(item[0])) for item in items):
            raise ValueError("Nonfinite ranking score during model selection")
        items.sort(key=lambda x: (-float(x[0]), candidate_id_sort_key(x[3])))
        query_labels = [l for _, l, _, _, _ in items]
        query_relevances = [max(float(r), 0.0) for _, _, r, _, _ in items]
        binary_rels = [1.0 if r > 0 else 0.0 for r in query_relevances]
        total_pos = sum(binary_rels)

        if total_pos == 0:
            continue

        query_count += 1
        total_candidates_per_query += len(items)

        # MRR
        for rank, (_, _, r, _, _) in enumerate(items, 1):
            if r > 0:
                mrr_sum += 1.0 / rank
                break

        # ---- P@K ----
        for k in config.PRECISION_KS:
            topk = items[:min(k, len(items))]
            topk_binary_rels = [1.0 if r > 0 else 0.0 for _, _, r, _, _ in topk]
            p_at_k[k] += sum(topk_binary_rels) / k  # 分母统一用 K

        # ---- MAP (Average Precision) ----
        precisions_at_pos = []
        pos_encountered = 0
        for rank, (_, _, r, _, _) in enumerate(items, 1):
            if r > 0:
                pos_encountered += 1
                precisions_at_pos.append(pos_encountered / rank)
        ap = sum(precisions_at_pos) / max(total_pos, 1)
        ap_sum_list.append(ap)

        # ---- MR (Mean Rank: 第一个正样本的 rank) ----
        for rank, (_, _, r, _, _) in enumerate(items, 1):
            if r > 0:
                first_positive_ranks.append(rank)
                break

        # ---- Triplet ACC ----
        # 对每个 query 内所有正样本-负样本对比较
        pos_scores_q = [x[0] for x in items if x[2] > 0]
        neg_scores_q = [x[0] for x in items if x[2] <= 0]
        if pos_scores_q and neg_scores_q:
            for ps in pos_scores_q:
                for ns in neg_scores_q:
                    triplet_total_sum += 1
                    if ps > ns:
                        triplet_correct_sum += 1

        # Counterfactual rank error:
        # 反事实负样本如果分数高于该 query 内最低正样本分数，说明它已经干扰排序边界。
        if pos_scores_q:
            min_pos_score_q = min(pos_scores_q)
            for s, _, r, _, pt in items:
                if r <= 0 and pt == "counterfactual_element":
                    cf_rank_total += 1
                    if s >= min_pos_score_q:
                        cf_rank_error_count += 1

        # Recall@K & NDCG@K
        for k in config.RANKING_KS:
            topk = items[:min(k, len(items))]
            topk_binary_rels = [1.0 if r > 0 else 0.0 for _, _, r, _, _ in topk]
            topk_graded_rels = [max(float(r), 0.0) for _, _, r, _, _ in topk]

            recall_k[k] += sum(topk_binary_rels) / max(total_pos, 1)

            dcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(topk_graded_rels))
            ideal = sorted(query_relevances, reverse=True)[:min(k, len(query_relevances))]
            idcg = sum((2 ** r - 1) / math.log2(i + 2) for i, r in enumerate(ideal))
            ndcg_k[k] += dcg / max(idcg, 1e-10)

    metrics["mrr"] = mrr_sum / max(query_count, 1)
    metrics["valid_query_count"] = query_count
    metrics["avg_candidates_per_query"] = total_candidates_per_query / max(query_count, 1)

    for k in config.RANKING_KS:
        metrics[f"recall@{k}"] = recall_k[k] / max(query_count, 1)
        metrics[f"ndcg@{k}"] = ndcg_k[k] / max(query_count, 1)

    # ---- P@K ----
    for k in config.PRECISION_KS:
        metrics[f"p@{k}"] = p_at_k[k] / max(query_count, 1)

    # ---- MAP ----
    metrics["map"] = sum(ap_sum_list) / max(len(ap_sum_list), 1)

    # ---- MR (Mean Rank) ----
    metrics["mr"] = sum(first_positive_ranks) / max(len(first_positive_ranks), 1) if first_positive_ranks else -1.0

    # ---- Triplet ACC ----
    metrics["triplet_acc"] = triplet_correct_sum / max(triplet_total_sum, 1) if triplet_total_sum > 0 else -1.0
    metrics["triplet_pair_count"] = triplet_total_sum
    metrics["cf_rank_error_rate"] = cf_rank_error_count / max(cf_rank_total, 1) if cf_rank_total else -1.0
    metrics["cf_rank_error_count"] = cf_rank_error_count
    metrics["cf_rank_total"] = cf_rank_total

    # 如果 recall@5 或 recall@10 为 1，打印每组平均候选数（提示可能虚高）
    if metrics.get("recall@5", 0) >= 0.999:
        print(f"  [注意] recall@5={metrics['recall@5']:.4f}，avg_candidates_per_query={metrics['avg_candidates_per_query']:.1f}（可能虚高）")
    if metrics.get("recall@10", 0) >= 0.999:
        print(f"  [注意] recall@10={metrics['recall@10']:.4f}，avg_candidates_per_query={metrics['avg_candidates_per_query']:.1f}（可能虚高）")

    # ---- 反事实错误率 ----
    cf_total = 0
    cf_errors = 0
    for s, l, pt in zip(scores, labels, pair_types):
        if pt == "counterfactual_element" and l == 0:
            cf_total += 1
            if s >= best_threshold:
                cf_errors += 1

    metrics["cf_error_rate"] = cf_errors / max(cf_total, 1) if cf_total else -1.0

    # ---- Warnings ----
    if metrics["avg_candidates_per_query"] < config.MIN_CANDIDATES_WARN and not oracle_mode:
        print(f"  [警告] 当前候选数偏少 (avg_candidates_per_query={metrics['avg_candidates_per_query']:.2f}),"
              f"P@10/NDCG@10/Recall@10 可能不稳定。")

    if metrics["valid_query_count"] < 100:
        print(f"  [警告] 有效 query 数偏少 (valid_query_count={metrics['valid_query_count']}),"
              f"ranking 指标稳定性不足。")

    # 返回指标和原始预测（用于后续 oracle 计算和错误分析，避免重复 forward）
    raw_predictions = {
        "scores": scores,
        "labels": labels,
        "relevances": relevances,
        "case_id_a": case_id_a,
        "case_id_b": case_id_b,
        "pair_types": pair_types,
    }
    return metrics, raw_predictions


def format_metric_list(metrics, keys):
    """格式化打印指标列表。"""
    parts = []
    for k in keys:
        if k in metrics:
            v = metrics[k]
            if isinstance(v, float):
                parts.append(f"{k}={v:.4f}")
            else:
                parts.append(f"{k}={v}")
    return "  ".join(parts)


def sanitize_mode_name(input_mode: str) -> str:
    """将 input_mode 转换为安全的目录名。"""
    return input_mode.replace("+", "_").replace(" ", "_")


def compute_pos_weight(pos: int, neg: int, config) -> float:
    """
    根据 POS_WEIGHT_MODE 计算正样本权重。

    Args:
        pos: 正样本数
        neg: 负样本数
        config: LSEConfig 对象

    Returns:
        pos_weight: float，写入 config.POS_WEIGHT

    支持的 MODE:
        ratio:  neg / pos                         召回高但易误报
        sqrt:   sqrt(neg / pos)                   平衡 precision/recall [默认]
        log:    log1p(neg / pos)                  更激进平滑，precision 更稳定
        fixed:  FIXED_POS_WEIGHT                  手动固定值
        none:   1.0 (不使用 pos_weight)            无权重
    """
    mode = getattr(config, "POS_WEIGHT_MODE", "sqrt")
    clip = getattr(config, "POS_WEIGHT_CLIP", 10.0)
    fixed = getattr(config, "FIXED_POS_WEIGHT", 3.0)

    raw_ratio = neg / pos if pos > 0 else 0.0

    if not config.USE_POS_WEIGHT or mode == "none":
        pw = 1.0
        effective_mode = "none"
    elif mode == "ratio":
        pw = min(raw_ratio, clip)
        effective_mode = "ratio"
    elif mode == "sqrt":
        pw = min(math.sqrt(raw_ratio), clip)
        effective_mode = "sqrt"
    elif mode == "log":
        pw = min(math.log1p(raw_ratio), clip)
        effective_mode = "log"
    elif mode == "fixed":
        pw = min(fixed, clip)
        effective_mode = "fixed"
    else:
        print(f"  未知 POS_WEIGHT_MODE={mode}，使用 ratio 模式")
        pw = min(raw_ratio, clip)
        effective_mode = f"fallback({mode}->ratio)"

    print(f"  pos={pos}, neg={neg}, raw_ratio={raw_ratio:.2f}, "
          f"POS_WEIGHT_MODE={effective_mode}, POS_WEIGHT={pw:.4f}")
    return pw


def compute_oracle_best_f1(scores, labels, config):
    """
    从原始预测分数中计算最佳 F1（oracle）。
    不需要重新 forward 模型，仅做阈值搜索。

    Returns:
        best_f1: float
        best_threshold: float
    """
    best_f1 = 0.0
    best_threshold = 0.5
    for thr in config.EVAL_THRESHOLDS:
        preds = [1 if s >= thr else 0 for s in scores]
        tp = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 1)
        fp = sum(1 for l, p in zip(labels, preds) if l == 0 and p == 1)
        fn = sum(1 for l, p in zip(labels, preds) if l == 1 and p == 0)
        precision = tp / max(tp + fp, 1)
        recall = tp / max(tp + fn, 1)
        f1 = 2 * precision * recall / max(precision + recall, 1e-10)
        if f1 > best_f1:
            best_f1 = f1
            best_threshold = thr
    return best_f1, best_threshold


def _truncate(text: str, max_chars: int = 300) -> str:
    """截断文本到指定长度。"""
    if not text:
        return ""
    return text[:max_chars] if len(text) > max_chars else text


def _format_element(elem) -> str:
    """格式化单个要素为字符串。"""
    if not isinstance(elem, dict):
        return str(elem)
    etype = elem.get("element_type", "")
    name = elem.get("element_name", "")
    evidence = elem.get("evidence", "")
    parts = []
    if etype:
        parts.append(etype)
    if name:
        parts.append(name)
    if evidence:
        parts.append(f"({evidence})")
    return ": ".join(parts) if parts else ""


def _build_error_record(pair, case_a, case_b, score, pred, threshold):
    """构建一条错误样本记录。"""
    charge_a = safe_get_list(case_a, "charges")
    charge_b = safe_get_list(case_b, "charges")
    elements_a = safe_get_list(case_a, "constitutive_elements")
    elements_b = safe_get_list(case_b, "constitutive_elements")

    # 共享和差异要素
    keys_a = {e.get("element_name", "") for e in elements_a if isinstance(e, dict)}
    keys_b = {e.get("element_name", "") for e in elements_b if isinstance(e, dict)}
    shared = sorted(keys_a & keys_b)
    diff_a = sorted(keys_a - keys_b)
    diff_b = sorted(keys_b - keys_a)

    return {
        "case_id_a": pair.get("case_id_a", ""),
        "case_id_b": pair.get("case_id_b", ""),
        "label": float(pair.get("label", 0.0)),
        "score": round(score, 6),
        "pred": int(pred),
        "threshold": round(threshold, 4),
        "pair_type": pair.get("pair_type", ""),
        "negative_type": pair.get("negative_type", ""),
        "charge_a": charge_a,
        "charge_b": charge_b,
        "element_similarity": pair.get("element_similarity", None),
        "shared_elements": shared,
        "different_elements_a": diff_a,
        "different_elements_b": diff_b,
        "raw_text_a": _truncate(safe_get(case_a, "raw_text"), 300),
        "raw_text_b": _truncate(safe_get(case_b, "raw_text"), 300),
        "elements_a": [_format_element(e) for e in elements_a],
        "elements_b": [_format_element(e) for e in elements_b],
        "skeletons_a": safe_get_list(case_a, "skeletons"),
        "skeletons_b": safe_get_list(case_b, "skeletons"),
    }


def export_error_cases(test_set, scores, labels, case_id_a_list, case_id_b_list,
                       pair_types_list, threshold, output_dir):
    """
    输出错误样本文件。

    Args:
        test_set: LSEDataset 实例（包含 case_map 和 pairs）
        scores: 模型预测分数列表
        labels: 真实标签列表
        case_id_a_list: case_id_a 列表
        case_id_b_list: case_id_b 列表
        pair_types_list: pair_type 列表
        threshold: 分类阈值
        output_dir: 输出目录（Path 对象）
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # 构建 pair_index: 用 (case_id_a, case_id_b) 查找原始 pair
    pair_index = {}
    for p in test_set.pairs:
        key = (p.get("case_id_a", ""), p.get("case_id_b", ""))
        pair_index[key] = p

    # 注意：这里需要从 test_set.case_map 获取 case 详情
    case_map = test_set.case_map

    false_positives = []   # label=0, score >= threshold
    false_negatives = []   # label=1, score < threshold
    cf_errors = []         # pair_type=counterfactual_element + false_positive
    top_rank_errors = []  # top-10 负样本排名高于正样本

    # 按 query 分组用于 top_rank_errors
    query_groups = defaultdict(list)

    for i in range(len(scores)):
        s = scores[i]
        l = labels[i]
        a = case_id_a_list[i]
        b = case_id_b_list[i]
        pt = pair_types_list[i] if i < len(pair_types_list) else None
        pred = 1 if s >= threshold else 0

        pair_key = (a, b)
        pair = pair_index.get(pair_key, {})
        case_a = case_map.get(a, {})
        case_b = case_map.get(b, {})

        record = _build_error_record(pair, case_a, case_b, s, pred, threshold)

        # false positive: label=0 但预测为正
        if l == 0.0 and pred == 1:
            false_positives.append(record)

        # false negative: label=1 但预测为负
        if l == 1.0 and pred == 0:
            false_negatives.append(record)

        # cf_error: counterfactual_element + false_positive
        if pt == "counterfactual_element" and l == 0.0 and pred == 1:
            cf_errors.append(record)

        # 按 query 分组用于 top_rank_errors
        query_groups[a].append((s, l, b, pt, record))

    # top_rank_errors: 每个 query 中排在前 10 的负样本中，
    # 得分高于该 query 正样本最低得分的样本
    for query_id, items in query_groups.items():
        items.sort(key=lambda x: (-float(x[0]), candidate_id_sort_key(x[2])))
        pos_scores = [it[0] for it in items if it[1] == 1.0]
        if not pos_scores:
            continue
        min_pos_score = min(pos_scores)  # 正样本的最低得分

        topk = items[:10]  # top 10
        for it in topk:
            s, l, b, pt, record = it
            if l == 0.0 and s >= min_pos_score:
                # 负样本得分 >= 最低正样本得分
                top_rank_errors.append(record)

    # 去重 top_rank_errors
    seen_keys = set()
    unique_top_rank_errors = []
    for rec in top_rank_errors:
        key = (rec["case_id_a"], rec["case_id_b"])
        if key not in seen_keys:
            seen_keys.add(key)
            unique_top_rank_errors.append(rec)

    # 写文件
    def write_jsonl(filename, records):
        path = output_dir / filename
        with open(path, "w", encoding="utf-8") as f:
            for rec in records:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"    ✅ {filename}: {len(records)} 条")
        return len(records)

    print(f"\n  [错误样本分析] 输出目录: {output_dir}")
    n_fp = write_jsonl("false_positive_cases.jsonl", false_positives)
    n_fn = write_jsonl("false_negative_cases.jsonl", false_negatives)
    n_cf = write_jsonl("cf_error_cases.jsonl", cf_errors)
    n_tr = write_jsonl("top_rank_errors.jsonl", unique_top_rank_errors)

    error_stats = {
        "false_positive_count": n_fp,
        "false_negative_count": n_fn,
        "cf_error_count": n_cf,
        "top_rank_error_count": n_tr,
    }
    return error_stats


# ================= 训练主循环 =================
def train_and_evaluate(config, device, checkpoint_dir, exp_name, accumulation_steps=1,
                       resume=None, init_checkpoint=None, init_scope="full", no_amp=False,
                       skip_test=False, run_provenance=None):
    """训练主函数。"""
    if resume is not None and init_checkpoint is not None:
        raise ValueError("--resume 与 --init_checkpoint 不能同时使用")
    if run_provenance is not None and init_checkpoint is not None:
        raise ValueError("Isolated fold training forbids initialization from a trained checkpoint")

    init_path = None
    if init_checkpoint is not None:
        init_path = Path(init_checkpoint)
        if not init_path.exists():
            raise FileNotFoundError(f"指定的初始化 checkpoint 文件不存在: {init_path}")

    cases_path = Path(config.CASES_JSONL)
    train_pairs_path = Path(config.TRAIN_PAIRS)
    val_pairs_path = Path(config.VAL_PAIRS)
    test_pairs_path = None if skip_test else Path(config.TEST_PAIRS)

    # 1. 检查文件
    required = [cases_path, train_pairs_path, val_pairs_path]
    for p in required:
        if not p.exists():
            raise FileNotFoundError(f"文件不存在: {p}")

    # 2. 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)

    # 3. 创建 dataset
    # 正式反事实消融只改变 train；val/test 默认 full，保证早停与最终评估口径一致。
    train_negative_setting = getattr(
        config, "TRAIN_NEGATIVE_SETTING", getattr(config, "NEGATIVE_SETTING", "full")
    )
    val_negative_setting = getattr(config, "VAL_NEGATIVE_SETTING", "full")
    test_negative_setting = getattr(config, "TEST_NEGATIVE_SETTING", "full")
    train_set = LSEDataset(str(cases_path), str(train_pairs_path), tokenizer, config,
                            negative_setting=train_negative_setting)
    shared_encoded_cases = train_set.encoded_cases if getattr(config, "CACHE_ENCODED_CASES", True) else None
    val_set = LSEDataset(str(cases_path), str(val_pairs_path), tokenizer, config,
                          negative_setting=val_negative_setting,
                          encoded_cases=shared_encoded_cases)
    if test_pairs_path is not None and test_pairs_path.exists():
        test_set = LSEDataset(str(cases_path), str(test_pairs_path), tokenizer, config,
                               negative_setting=test_negative_setting,
                               encoded_cases=shared_encoded_cases)
    else:
        test_set = None

    # 4. 打印统计
    print_dataset_stats("train", train_set, str(cases_path), str(train_pairs_path), config)
    print_dataset_stats("val", val_set, str(cases_path), str(val_pairs_path), config)
    if test_set is not None:
        print_dataset_stats("test", test_set, str(cases_path), str(test_pairs_path), config)

    # 5. 计算正样本权重
    train_pos, train_neg, _, _, _ = count_pairs(train_set)
    if train_pos == 0:
        raise ValueError("训练集正样本数为 0，无法训练。请检查数据。")

    if config.POS_WEIGHT is None:
        # 自动计算 pos_weight
        config.POS_WEIGHT = compute_pos_weight(train_pos, train_neg, config)
    else:
        print(f"  POS_WEIGHT 已手动设置: {config.POS_WEIGHT:.4f}")

    # 6. 创建 DataLoader
    pin_memory = config.PIN_MEMORY and torch.cuda.is_available()
    persistent_workers = config.PERSISTENT_WORKERS and config.NUM_WORKERS > 0

    if getattr(config, "USE_QUERY_BATCH_SAMPLER", True):
        train_batch_sampler = QueryBatchSampler(
            train_set,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            drop_last=config.DROP_LAST,
        )
        print("\n训练采样器: QueryBatchSampler")
        print(f"  batch_size: {config.BATCH_SIZE}")
        print(f"  query_count: {len(train_batch_sampler.query_ids)}")
        print(f"  ranking_query_count: {train_batch_sampler.ranking_query_count}")
        print(f"  estimated_train_batches: {len(train_batch_sampler)}")
        avg_samples_per_batch = len(train_set) / max(len(train_batch_sampler), 1)
        print(f"  estimated_avg_samples_per_batch: {avg_samples_per_batch:.2f}")
        train_loader = DataLoader(
            train_set,
            batch_sampler=train_batch_sampler,
            collate_fn=lse_collate_fn,
            num_workers=config.NUM_WORKERS,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )
    else:
        print("\n训练采样器: standard shuffle DataLoader")
        train_loader = DataLoader(
            train_set,
            batch_size=config.BATCH_SIZE,
            shuffle=True,
            collate_fn=lse_collate_fn,
            num_workers=config.NUM_WORKERS,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
            drop_last=config.DROP_LAST,
        )
    val_loader = DataLoader(
        val_set,
        batch_size=config.BATCH_SIZE,
        shuffle=False,
        collate_fn=lse_collate_fn,
        num_workers=config.NUM_WORKERS,
        pin_memory=pin_memory,
        persistent_workers=persistent_workers,
    )
    test_loader = None
    if test_set is not None:
        test_loader = DataLoader(
            test_set,
            batch_size=config.BATCH_SIZE,
            shuffle=False,
            collate_fn=lse_collate_fn,
            num_workers=config.NUM_WORKERS,
            pin_memory=pin_memory,
            persistent_workers=persistent_workers,
        )

    # 7. 创建模型。init_checkpoint 只加载模型权重，不继承优化器、轮次或早停状态。
    model = LSEMatchModel(config).to(device)
    node_interaction = getattr(config, "NODE_INTERACTION", "full")
    case_representation = getattr(config, "CASE_REPRESENTATION", "nodes")
    flat_max_seq_len = getattr(config, "FLAT_MAX_SEQ_LEN", 256)
    parameter_counts = model.parameter_counts()
    print(f"Node interaction: {node_interaction}; parameter counts: {parameter_counts}")
    print(f"Case representation: {case_representation}; flat sequence budget: {flat_max_seq_len}")
    if init_path is not None:
        print(f"从 checkpoint 初始化模型权重: {init_path}")
        initial_checkpoint = torch.load(str(init_path), map_location=device, weights_only=False)
        if resolve_node_interaction(initial_checkpoint) != node_interaction:
            raise ValueError("Initialization checkpoint has a different node interaction mode")
        validate_case_layout(initial_checkpoint, config)
        if isinstance(initial_checkpoint, dict) and "model_state_dict" in initial_checkpoint:
            initial_model_state = initial_checkpoint["model_state_dict"]
        else:
            initial_model_state = initial_checkpoint
        selected_state, excluded_keys = select_initial_state_dict(initial_model_state, init_scope)
        if init_scope == "full":
            model.load_state_dict(selected_state)
        else:
            load_result = model.load_state_dict(selected_state, strict=False)
            missing_keys = set(load_result.missing_keys)
            unexpected_keys = set(load_result.unexpected_keys)
            expected_missing = set(excluded_keys)
            if missing_keys != expected_missing or unexpected_keys:
                raise RuntimeError(
                    "选择性初始化参数不匹配: "
                    f"missing={sorted(missing_keys)}, expected_missing={sorted(expected_missing)}, "
                    f"unexpected={sorted(unexpected_keys)}"
                )
            print(f"  选择性初始化范围: {init_scope}，重新初始化 match_head 参数 {len(excluded_keys)} 个")
        print("  已加载模型权重；优化器、训练轮次、最佳指标和早停状态将重新初始化")

    optimizer = torch.optim.AdamW(model.parameters(), lr=config.LR, weight_decay=config.WEIGHT_DECAY)

    # 8. Mixed Precision
    use_amp = device == "cuda" and torch.cuda.is_available() and config.USE_AMP and not no_amp
    scaler = torch.amp.GradScaler(device) if use_amp else None

    # 9. Checkpoint 目录
    ckpt_dir = Path(checkpoint_dir) / exp_name
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = ckpt_dir / "metrics.jsonl"

    # 10. 恢复 checkpoint
    start_epoch = 0
    best_metric_name = config.PRIMARY_METRIC
    best_metric_value = -float("inf") if config.PRIMARY_METRIC_MODE == "max" else float("inf")
    best_epoch = -1
    early_stop_counter = 0
    best_val_metrics = None
    best_threshold = 0.5

    if resume is not None:
        # 用户指定了 checkpoint 文件
        resume_path = Path(resume)
        if not resume_path.exists():
            raise FileNotFoundError(f"指定的 checkpoint 文件不存在: {resume_path}")
        print(f"从指定 checkpoint 恢复: {resume_path}")
        checkpoint = torch.load(str(resume_path), map_location=device, weights_only=False)
        if run_provenance is not None and checkpoint.get("run_provenance") != run_provenance:
            raise ValueError("Resume checkpoint does not belong to this fold and input manifest")
        if resolve_node_interaction(checkpoint) != node_interaction:
            raise ValueError("Resume checkpoint has a different node interaction mode")
        validate_case_layout(checkpoint, config)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        start_epoch = checkpoint.get("epoch", -1) + 1
        best_metric_value = checkpoint.get("best_metric_value", best_metric_value)
        best_epoch = checkpoint.get("best_epoch", -1)
        early_stop_counter = checkpoint.get("early_stop_counter", 0)
        best_val_metrics = checkpoint.get("val_metrics", None)
        best_threshold = checkpoint.get("best_threshold", 0.5)
        if scaler is not None and "scaler_state_dict" in checkpoint:
            scaler.load_state_dict(checkpoint["scaler_state_dict"])
        if checkpoint.get("rng_state") is not None:
            restore_checkpoint_rng(checkpoint["rng_state"])
    else:
        # 检查是否存在 latest checkpoint
        latest_path = ckpt_dir / "latest.pt"
        if latest_path.exists():
            if run_provenance is not None:
                raise ValueError("Existing fold checkpoint requires explicit resume")
            print(f"发现已有 checkpoint: {latest_path}")
            print(f"如需恢复训练，请使用 --resume {latest_path}")

    # 11. 训练循环
    already_stopped = (
        resume is not None and config.EARLY_STOPPING_PATIENCE > 0
        and early_stop_counter >= config.EARLY_STOPPING_PATIENCE
    )
    for epoch in range(start_epoch, start_epoch if already_stopped else config.EPOCHS):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch}")
        print(f"{'=' * 60}")

        train_stats = train_one_epoch(model, train_loader, optimizer, config, device, scaler, accumulation_steps)
        train_loss = train_stats["loss"]
        print(
            f"  train_loss={train_loss:.4f}  "
            f"ranking_pairs={train_stats['ranking_pair_count']}  "
            f"ranking_active_batches={train_stats['ranking_active_batches']}  "
            f"active_batch_ratio={train_stats['ranking_active_batch_ratio']:.4f}  "
            f"avg_ranking_pairs_per_batch={train_stats['avg_ranking_pairs_per_batch']:.2f}"
        )

        val_metrics, _ = evaluate(model, val_loader, device, config, best_threshold_from_val=None)
        current_metric = val_metrics.get(best_metric_name, 0.0)
        if not math.isfinite(current_metric):
            raise ValueError(f"Nonfinite validation metric: {best_metric_name}")

        # 打印 val 指标
        keys = [
            "accuracy@0.5", "precision", "recall", "best_f1", "best_threshold",
            "auc", "mrr", "recall@1", "recall@3", "recall@5", "recall@10",
            "ndcg@1", "ndcg@3", "ndcg@5", "ndcg@10", "ndcg@20", "ndcg@30",
            "p@5", "p@10", "map", "mr", "triplet_acc",
            "cf_error_rate", "cf_rank_error_rate", "positive_count", "negative_count",
            "pred_positive_count", "score_pos_mean", "score_neg_mean",
            "valid_query_count", "avg_candidates_per_query",
        ]
        print("  val: " + format_metric_list(val_metrics, keys))

        # 判断是否改善
        improved = False
        if config.PRIMARY_METRIC_MODE == "max":
            if current_metric > best_metric_value + config.EARLY_STOPPING_MIN_DELTA:
                improved = True
        else:
            if current_metric < best_metric_value - config.EARLY_STOPPING_MIN_DELTA:
                improved = True

        if improved:
            best_metric_value = current_metric
            best_epoch = epoch
            early_stop_counter = 0
            best_val_metrics = val_metrics
            best_threshold = val_metrics.get("best_threshold", 0.5)
            # 保存 best checkpoint（完整训练状态）
            best_ckpt = {
                "epoch": epoch,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_metric": best_metric_name,
                "best_metric_value": best_metric_value,
                "best_epoch": best_epoch,
                "best_threshold": best_threshold,
                "early_stop_counter": early_stop_counter,
                "val_metrics": val_metrics,
                "input_mode": config.INPUT_MODE,
                "node_interaction": node_interaction,
                "case_representation": case_representation,
                "flat_max_seq_len": flat_max_seq_len,
                "parameter_counts": parameter_counts,
                "init_checkpoint": init_checkpoint,
                "init_scope": init_scope,
                "run_provenance": run_provenance,
                "rng_state": checkpoint_rng_state(),
                "config": {
                    "exp_name": exp_name,
                    "input_mode": config.INPUT_MODE,
                    "node_interaction": node_interaction,
                    "case_representation": case_representation,
                    "flat_max_seq_len": flat_max_seq_len,
                    "batch_size": config.BATCH_SIZE,
                    "lr": config.LR,
                    "pos_weight": config.POS_WEIGHT,
                    "accumulation_steps": accumulation_steps,
                },
            }
            if scaler is not None:
                best_ckpt["scaler_state_dict"] = scaler.state_dict()
            save_checkpoint_atomic(best_ckpt, ckpt_dir / "best.pt")
            print(f"  ✓ 最佳模型更新: epoch={epoch}, {best_metric_name}={current_metric:.4f}")
        else:
            early_stop_counter += 1
            print(f"  ✗ {best_metric_name} 未改善 ({early_stop_counter}/{config.EARLY_STOPPING_PATIENCE})")

        # 保存 latest checkpoint（完整训练状态）
        latest_ckpt = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "train_loss": train_loss,
            "val_metrics": val_metrics,
            "best_metric": best_metric_name,
            "best_metric_value": best_metric_value,
            "best_epoch": best_epoch,
            "best_threshold": best_threshold,
            "early_stop_counter": early_stop_counter,
            "input_mode": config.INPUT_MODE,
            "node_interaction": node_interaction,
            "case_representation": case_representation,
            "flat_max_seq_len": flat_max_seq_len,
            "parameter_counts": parameter_counts,
            "init_checkpoint": init_checkpoint,
            "init_scope": init_scope,
            "run_provenance": run_provenance,
            "rng_state": checkpoint_rng_state(),
            "config": {
                "exp_name": exp_name,
                "input_mode": config.INPUT_MODE,
                "node_interaction": node_interaction,
                "case_representation": case_representation,
                "flat_max_seq_len": flat_max_seq_len,
                "batch_size": config.BATCH_SIZE,
                "lr": config.LR,
                "pos_weight": config.POS_WEIGHT,
                "accumulation_steps": accumulation_steps,
            },
        }
        if scaler is not None:
            latest_ckpt["scaler_state_dict"] = scaler.state_dict()
        save_checkpoint_atomic(latest_ckpt, ckpt_dir / "latest.pt")

        # 保存 metrics.jsonl（每轮追加）
        metrics_line = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train": train_stats,
            "input_mode": config.INPUT_MODE,
            "node_interaction": node_interaction,
            "case_representation": case_representation,
            "flat_max_seq_len": flat_max_seq_len,
            "init_checkpoint": init_checkpoint,
            "init_scope": init_scope,
            "val": val_metrics,
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(metrics_line, ensure_ascii=False) + "\n")

        # 早停
        if config.EARLY_STOPPING_PATIENCE > 0 and early_stop_counter >= config.EARLY_STOPPING_PATIENCE:
            print(f"\n早停触发。最佳 epoch={best_epoch}, {best_metric_name}={best_metric_value:.4f}")
            break

    # 12. 保存 final checkpoint
    final_state = model.state_dict()
    if node_interaction != "full":
        final_state = {
            "model_state_dict": final_state,
            "input_mode": config.INPUT_MODE,
            "node_interaction": node_interaction,
            "case_representation": case_representation,
            "flat_max_seq_len": flat_max_seq_len,
            "parameter_counts": parameter_counts,
            "run_provenance": run_provenance,
        }
    save_checkpoint_atomic(final_state, ckpt_dir / "final.pt")
    print(f"\n训练完成。最佳 epoch={best_epoch}, {best_metric_name}={best_metric_value:.4f}")

    # 13. Test 评估
    if test_loader is not None:
        print(f"\n{'=' * 60}")
        print("Test 评估")
        print(f"{'=' * 60}")

        # 加载最佳 checkpoint
        best_path = ckpt_dir / "best.pt"
        if best_path.exists():
            print(f"加载最佳 checkpoint: {best_path}")
            best_checkpoint = torch.load(str(best_path), map_location=device, weights_only=False)
            if resolve_node_interaction(best_checkpoint) != node_interaction:
                raise ValueError("Test checkpoint has a different node interaction mode")
            validate_case_layout(best_checkpoint, config)
            model.load_state_dict(best_checkpoint["model_state_dict"])
            # 从 best checkpoint 中读取阈值
            val_best_threshold = best_checkpoint.get("best_threshold", 0.5)
            best_epoch = best_checkpoint.get("best_epoch", best_epoch)
        else:
            print("未找到 best.pt，使用当前模型")
            val_best_threshold = best_threshold

        print(f"使用 val 最佳阈值: {val_best_threshold:.4f}")

        # test 使用 val 阈值，不重新搜索（返回 metrics + raw_predictions）
        test_metrics, test_raw = evaluate(model, test_loader, device, config, best_threshold_from_val=val_best_threshold)

        # 使用同一份 raw_predictions 计算 oracle best_f1（无需再次 forward）
        test_oracle_best_f1, test_oracle_threshold = compute_oracle_best_f1(
            test_raw["scores"], test_raw["labels"], config,
        )

        keys = [
            "accuracy@0.5", "precision", "recall", "best_f1", "best_threshold",
            "auc", "mrr", "recall@1", "recall@3", "recall@5", "recall@10",
            "ndcg@1", "ndcg@3", "ndcg@5", "ndcg@10", "ndcg@20", "ndcg@30",
            "p@5", "p@10", "map", "mr", "triplet_acc",
            "cf_error_rate", "cf_rank_error_rate", "positive_count", "negative_count",
            "pred_positive_count", "score_pos_mean", "score_neg_mean",
            "valid_query_count", "avg_candidates_per_query",
        ]
        print("  test: " + format_metric_list(test_metrics, keys))
        print(f"  test oracle_best_f1={test_oracle_best_f1:.4f} (阈值={test_oracle_threshold:.4f}, 仅作参考，不可作为正式指标)")

        # ---- 风格化指标摘要 ----
        lecard_keys = ["p@5", "p@10", "map", "ndcg@10", "ndcg@20", "ndcg@30"]
        caseencoder_keys = ["ndcg@10", "ndcg@20", "ndcg@30"]
        emv_keys = ["triplet_acc", "mr"]

        lecard_metrics = {k: test_metrics.get(k, -1.0) for k in lecard_keys}
        caseencoder_metrics = {k: test_metrics.get(k, -1.0) for k in caseencoder_keys}
        emv_metrics = {k: test_metrics.get(k, -1.0) for k in emv_keys}

        print("\n  --- LeCaRD-style metrics ---")
        print("   " + format_metric_list(test_metrics, lecard_keys))
        print("  --- CaseEncoder-style metrics ---")
        print("   " + format_metric_list(test_metrics, caseencoder_keys))
        print("  --- EMV-style metrics ---")
        print("   " + format_metric_list(test_metrics, emv_keys))

        # ---- 错误样本分析（复用 test_raw，无需再次 forward） ----
        errors_dir = ckpt_dir / "errors"
        error_stats = export_error_cases(
            test_set=test_set,
            scores=test_raw["scores"],
            labels=test_raw["labels"],
            case_id_a_list=test_raw["case_id_a"],
            case_id_b_list=test_raw["case_id_b"],
            pair_types_list=test_raw["pair_types"],
            threshold=val_best_threshold,
            output_dir=errors_dir,
        )

        # 保存 test 报告
        test_report = {
            "node_interaction": node_interaction,
            "case_representation": case_representation,
            "flat_max_seq_len": flat_max_seq_len,
            "parameter_counts": parameter_counts,
            "best_epoch": best_epoch,
            "best_val_metric": best_metric_name,
            "best_val_metric_value": best_metric_value,
            "val_best_threshold": val_best_threshold,
            "input_mode": config.INPUT_MODE,
            "init_checkpoint": init_checkpoint,
            "init_scope": init_scope,
            "negative_setting": getattr(config, "NEGATIVE_SETTING", "full"),
            "train_negative_setting": getattr(config, "TRAIN_NEGATIVE_SETTING", getattr(config, "NEGATIVE_SETTING", "full")),
            "val_negative_setting": getattr(config, "VAL_NEGATIVE_SETTING", "full"),
            "test_negative_setting": getattr(config, "TEST_NEGATIVE_SETTING", "full"),
            "use_query_batch_sampler": getattr(config, "USE_QUERY_BATCH_SAMPLER", True),
            "lambda_ranking": getattr(config, "LAMBDA_RANKING", 0.0),
            "lambda_match": getattr(config, "LAMBDA_MATCH", 0.0),
            "lambda_case_cl": getattr(config, "LAMBDA_CASE_CL", 0.0),
            "lambda_element_cl": getattr(config, "LAMBDA_ELEMENT_CL", 0.0),
            "lambda_path_cl": getattr(config, "LAMBDA_PATH_CL", 0.0),
            "test_metrics": test_metrics,
            "test_oracle_best_f1": test_oracle_best_f1,
            "test_oracle_threshold": test_oracle_threshold,
            "lecard_metrics": lecard_metrics,
            "caseencoder_metrics": caseencoder_metrics,
            "emv_metrics": emv_metrics,
            "error_stats": error_stats,
        }
        with open(ckpt_dir / "test_report.json", "w", encoding="utf-8") as f:
            json.dump(test_report, f, ensure_ascii=False, indent=2)
        print(f"Test 报告已保存: {ckpt_dir / 'test_report.json'}")

        # 保存 metrics.jsonl 最终记录
        final_metrics_line = {
            "epoch": "final",
            "node_interaction": node_interaction,
            "case_representation": case_representation,
            "input_mode": config.INPUT_MODE,
            "init_checkpoint": init_checkpoint,
            "init_scope": init_scope,
            "negative_setting": getattr(config, "NEGATIVE_SETTING", "full"),
            "train_negative_setting": getattr(config, "TRAIN_NEGATIVE_SETTING", getattr(config, "NEGATIVE_SETTING", "full")),
            "val_negative_setting": getattr(config, "VAL_NEGATIVE_SETTING", "full"),
            "test_negative_setting": getattr(config, "TEST_NEGATIVE_SETTING", "full"),
            "use_query_batch_sampler": getattr(config, "USE_QUERY_BATCH_SAMPLER", True),
            "lambda_ranking": getattr(config, "LAMBDA_RANKING", 0.0),
            "lambda_match": getattr(config, "LAMBDA_MATCH", 0.0),
            "test_metrics": test_metrics,
            "test_oracle_best_f1": test_oracle_best_f1,
        }
        with open(metrics_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(final_metrics_line, ensure_ascii=False) + "\n")


# ================= 主函数 =================
def main():
    parser = argparse.ArgumentParser(description="LSE 训练脚本")
    parser.add_argument("--cases_jsonl", default=None, help="覆盖 cases.jsonl 路径")
    parser.add_argument("--train_pairs", default=None, help="覆盖 train_pairs.jsonl 路径")
    parser.add_argument("--val_pairs", default=None, help="覆盖 val_pairs.jsonl 路径")
    parser.add_argument("--test_pairs", default=None, help="覆盖 test_pairs.jsonl 路径")
    parser.add_argument("--exp_name", default=None, help="实验名称，用于 checkpoint 目录")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖训练轮数")
    parser.add_argument("--batch_size", type=int, default=None, help="覆盖 batch size")
    parser.add_argument("--lr", type=float, default=None, help="覆盖学习率")
    parser.add_argument("--resume", default=None, help="从指定 checkpoint 恢复训练")
    parser.add_argument("--init_checkpoint", default=None, help="仅加载模型权重并从 epoch 0 重新训练")
    parser.add_argument("--init_scope", choices=VALID_INIT_SCOPES, default="full", help="初始化范围：full 或排除 match_head 的 representation")
    parser.add_argument("--no_amp", action="store_true", help="禁用混合精度训练")
    parser.add_argument("--accumulation_steps", type=int, default=None, help="梯度累积步数；默认读取 config.py")
    parser.add_argument("--yes", action="store_true", help="跳过确认直接开始训练")
    parser.add_argument("--node_interaction", choices=("full", "none"), default=None,
                        help="none disables cross-node attention, retaining node-wise transforms")
    parser.add_argument("--case_representation", choices=("nodes", "flat_concat"), default=None)
    parser.add_argument("--flat_max_seq_len", type=int, default=None)
    parser.add_argument(
        "--input_mode", type=str, default=None,
        choices=VALID_INPUT_MODES,
        help=f"输入模式（消融实验）: {VALID_INPUT_MODES}。默认从 config.py 读取。"
    )
    parser.add_argument(
        "--negative_setting", type=str, default=None,
        choices=VALID_NEGATIVE_SETTINGS,
        help=f"兼容旧入口：仅覆盖训练集负样本设置。正式消融建议使用 --train_negative_setting。可选: {VALID_NEGATIVE_SETTINGS}"
    )
    parser.add_argument(
        "--train_negative_setting", type=str, default=None,
        choices=VALID_NEGATIVE_SETTINGS,
        help=f"训练集负样本设置（正式消融使用）: {VALID_NEGATIVE_SETTINGS}"
    )
    parser.add_argument(
        "--val_negative_setting", type=str, default=None,
        choices=VALID_NEGATIVE_SETTINGS,
        help=f"验证集负样本设置；正式消融建议保持 full。可选: {VALID_NEGATIVE_SETTINGS}"
    )
    parser.add_argument(
        "--test_negative_setting", type=str, default=None,
        choices=VALID_NEGATIVE_SETTINGS,
        help=f"测试集负样本设置；正式消融建议保持 full。可选: {VALID_NEGATIVE_SETTINGS}"
    )
    parser.add_argument(
        "--use_query_batch_sampler", type=parse_bool_flag, default=None,
        help="是否使用 QueryBatchSampler。排序目标消融建议比较 true 与 false。"
    )
    parser.add_argument("--lambda_ranking", type=float, default=None, help="覆盖 Query-level ranking loss 权重")
    parser.add_argument("--lambda_match", type=float, default=None, help="覆盖 BCE/Focal matching loss 权重")
    parser.add_argument("--lambda_case_cl", type=float, default=None, help="覆盖 case-level contrastive loss 权重")
    parser.add_argument("--lambda_element_cl", type=float, default=None, help="覆盖 element-level loss 权重")
    parser.add_argument("--lambda_path_cl", type=float, default=None, help="覆盖 path-level contrastive loss 权重")
    args = parser.parse_args()

    if args.resume is not None and args.init_checkpoint is not None:
        parser.error("--resume 与 --init_checkpoint 不能同时使用")
    if args.init_scope != "full" and args.init_checkpoint is None:
        parser.error("--init_scope representation 必须与 --init_checkpoint 一起使用")

    config = LSEConfig()

    # 命令行覆盖路径
    if args.cases_jsonl is not None:
        config.CASES_JSONL = args.cases_jsonl
    if args.train_pairs is not None:
        config.TRAIN_PAIRS = args.train_pairs
    if args.val_pairs is not None:
        config.VAL_PAIRS = args.val_pairs
    if args.test_pairs is not None:
        config.TEST_PAIRS = args.test_pairs

    # 命令行覆盖训练参数
    if args.exp_name is not None:
        config.EXP_NAME = args.exp_name
    if args.epochs is not None:
        config.EPOCHS = args.epochs
    if args.batch_size is not None:
        config.BATCH_SIZE = args.batch_size
    if args.lr is not None:
        config.LEARNING_RATE = args.lr

    # 命令行覆盖输入模式
    if args.input_mode is not None:
        config.INPUT_MODE = args.input_mode
    if args.node_interaction is not None:
        config.NODE_INTERACTION = args.node_interaction
    if args.case_representation is not None:
        config.CASE_REPRESENTATION = args.case_representation
    if args.flat_max_seq_len is not None:
        config.FLAT_MAX_SEQ_LEN = args.flat_max_seq_len
    if (config.NODE_INTERACTION == "none" and config.INPUT_MODE != "raw_text+charges"
            and not (config.CASE_REPRESENTATION == "flat_concat" and config.INPUT_MODE == "raw_text")):
        parser.error("--node_interaction none requires --input_mode raw_text+charges")
    if config.CASE_REPRESENTATION == "flat_concat":
        if config.INPUT_MODE not in ("raw_text", "raw_text+charges") or config.NODE_INTERACTION != "none":
            parser.error("flat_concat requires raw_text or raw_text+charges and node_interaction=none")
        if not config.MAX_SEQ_LEN <= config.FLAT_MAX_SEQ_LEN <= 512:
            parser.error("flat_max_seq_len must be between MAX_SEQ_LEN and 512")

    # 命令行覆盖负样本设置。--negative_setting 保留为兼容旧命令的训练集别名。
    if args.negative_setting is not None:
        config.NEGATIVE_SETTING = args.negative_setting
        config.TRAIN_NEGATIVE_SETTING = args.negative_setting
    if args.train_negative_setting is not None:
        config.TRAIN_NEGATIVE_SETTING = args.train_negative_setting
        config.NEGATIVE_SETTING = args.train_negative_setting
    if args.val_negative_setting is not None:
        config.VAL_NEGATIVE_SETTING = args.val_negative_setting
    if args.test_negative_setting is not None:
        config.TEST_NEGATIVE_SETTING = args.test_negative_setting
    if args.use_query_batch_sampler is not None:
        config.USE_QUERY_BATCH_SAMPLER = args.use_query_batch_sampler
    if args.lambda_ranking is not None:
        config.LAMBDA_RANKING = args.lambda_ranking
    if args.lambda_match is not None:
        config.LAMBDA_MATCH = args.lambda_match
    if args.lambda_case_cl is not None:
        config.LAMBDA_CASE_CL = args.lambda_case_cl
    if args.lambda_element_cl is not None:
        config.LAMBDA_ELEMENT_CL = args.lambda_element_cl
    if args.lambda_path_cl is not None:
        config.LAMBDA_PATH_CL = args.lambda_path_cl

    # 根据 input_mode 和 negative_setting 自动设置 exp_name
    input_mode_suffix = sanitize_mode_name(config.INPUT_MODE)
    train_neg_setting = getattr(config, "TRAIN_NEGATIVE_SETTING", config.NEGATIVE_SETTING)
    val_neg_setting = getattr(config, "VAL_NEGATIVE_SETTING", "full")
    test_neg_setting = getattr(config, "TEST_NEGATIVE_SETTING", "full")
    neg_setting_suffix = train_neg_setting if train_neg_setting != "full" else ""
    if args.exp_name is None:
        # 如果用户没有显式指定 exp_name，自动生成
        base_name = config.EXP_NAME  # 默认 "lse_model"
        suffix_parts = [input_mode_suffix]
        if config.NODE_INTERACTION != "full":
            suffix_parts.append("no_interaction")
        if config.CASE_REPRESENTATION != "nodes":
            suffix_parts.append(config.CASE_REPRESENTATION)
        if neg_setting_suffix:
            suffix_parts.append(neg_setting_suffix)
        if val_neg_setting != "full":
            suffix_parts.append(f"val_{val_neg_setting}")
        if test_neg_setting != "full":
            suffix_parts.append(f"test_{test_neg_setting}")
        if not getattr(config, "USE_QUERY_BATCH_SAMPLER", True):
            suffix_parts.append("randombatch")
        if float(getattr(config, "LAMBDA_RANKING", 0.0)) <= 0:
            suffix_parts.append("noranking")
        config.EXP_NAME = f"{base_name}_{'_'.join(suffix_parts)}"
    else:
        # 用户显式指定了 exp_name
        config.EXP_NAME = args.exp_name

    set_seed(config.SEED)

    exp_name = config.EXP_NAME
    checkpoint_dir = config.CHECKPOINT_ROOT
    split_paths = [config.CASES_JSONL, config.TRAIN_PAIRS, config.VAL_PAIRS, config.TEST_PAIRS]
    using_lecard_paths = all("lecard_rank_splits" in str(p) for p in split_paths)
    using_default_pair_paths = all("splits/pairs" in str(p) for p in split_paths)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"设备: {device}")
    print(f"随机种子: {config.SEED}")
    print(f"实验名称: {exp_name}")
    print(f"输入模式: {config.INPUT_MODE}")
    print(f"训练集负样本设置: {train_neg_setting}")
    print(f"验证集负样本设置: {val_neg_setting}")
    print(f"测试集负样本设置: {test_neg_setting}")
    print(f"QueryBatchSampler: {config.USE_QUERY_BATCH_SAMPLER}")
    print(
        "Loss weights: "
        f"ranking={config.LAMBDA_RANKING}, match={config.LAMBDA_MATCH}, "
        f"case_cl={config.LAMBDA_CASE_CL}, element_cl={config.LAMBDA_ELEMENT_CL}, "
        f"path_cl={config.LAMBDA_PATH_CL}"
    )
    print(f"Checkpoint 目录: {checkpoint_dir}/{exp_name}")
    if args.init_checkpoint is not None:
        print(f"模型权重初始化来源: {args.init_checkpoint}")
        print(f"模型权重初始化范围: {args.init_scope}")
    print(f"Batch size: {config.BATCH_SIZE}")
    accumulation_steps = (
        args.accumulation_steps
        if args.accumulation_steps is not None
        else config.GRADIENT_ACCUMULATION_STEPS
    )

    print(f"梯度累积步数: {accumulation_steps}")
    print(f"早停指标: {config.PRIMARY_METRIC} ({config.PRIMARY_METRIC_MODE})")
    print(f"早停耐心: {config.EARLY_STOPPING_PATIENCE}")

    using_lecardv2_paths = all("lecardv2_rank_splits" in str(p).lower() for p in split_paths)
    if "lecard" in exp_name.lower() and not (using_lecard_paths or using_lecardv2_paths):
        print("[警告] exp_name 包含 'lecard'，但当前输入路径不是 lecard_rank_splits 或 lecardv2_rank_splits。")
        if using_default_pair_paths:
            print("        当前实际使用的是 /splits/pairs 默认 split，而不是 LeCaRD official ranking split。")
        else:
            print("        当前 cases/train/val/test 路径来自混合来源，请先确认实验口径。")

    # 检查文件
    required_paths = [config.CASES_JSONL, config.TRAIN_PAIRS, config.VAL_PAIRS]
    for p in required_paths:
        if not os.path.exists(p):
            print(f"❌ 文件不存在: {p}")
            return

    print(f"\n输入文件:")
    print(f"  cases: {config.CASES_JSONL}")
    print(f"  train: {config.TRAIN_PAIRS}")
    print(f"  val:   {config.VAL_PAIRS}")
    if os.path.exists(config.TEST_PAIRS):
        print(f"  test:  {config.TEST_PAIRS}")
    else:
        print(f"  test:  未找到，将只训练和验证")

    if not args.yes:
        answer = input("\n确认开始训练？(y/N): ").strip().lower()
        if answer != "y":
            print("已取消训练。")
            return

    train_and_evaluate(
        config=config,
        device=device,
        checkpoint_dir=checkpoint_dir,
        exp_name=exp_name,
        accumulation_steps=accumulation_steps,
        resume=args.resume,
        init_checkpoint=args.init_checkpoint,
        init_scope=args.init_scope,
        no_amp=args.no_amp,
    )


if __name__ == "__main__":
    main()
