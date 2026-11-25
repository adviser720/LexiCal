"""
LSE 损失函数。

包含：
1. Query-level pairwise ranking loss（主损失，基于 sigmoid score）
2. BCE 匹配损失（辅助损失）
3. Case-level contrastive loss
4. Path-level contrastive loss
5. Element-level similarity loss

所有 loss 都通过 config 中的 lambda 权重控制是否启用。
缺失字段时自动 fallback，不报错。

消融实验支持：
- 简化模式（raw_text/raw_text+charges/raw_text+elements/raw_text+elements+skeletons）
  中 element 或 path 可能为空，相关 loss 自动跳过。
"""

import torch
import torch.nn.functional as F
from collections import defaultdict


def pair_contrastive_loss(z1, z2, label, margin):
    """
    对比损失：正样本希望 cosine 接近 1，负样本希望 cosine 小于 margin。

    Args:
        z1: [batch, dim] 第一组向量
        z2: [batch, dim] 第二组向量
        label: [batch] 标签，1=正样本，0=负样本
        margin: float 负样本 margin

    Returns:
        scalar tensor
    """
    cos_sim = F.cosine_similarity(z1, z2, dim=-1)

    pos_mask = (label == 1).float()
    neg_mask = (label == 0).float()

    pos_loss = (1 - cos_sim) * pos_mask
    neg_loss = torch.clamp(cos_sim - margin, min=0) * neg_mask

    total = pos_loss.sum() + neg_loss.sum()
    count = pos_mask.sum() + neg_mask.sum()
    return total / max(count, 1)


def pairwise_ranking_loss(
    scores,
    labels,
    query_ids,
    pair_types=None,
    margin=0.2,
    hard_neg_weight=1.0,
    easy_neg_weight=1.0,
):
    """
    Query-level pairwise ranking loss。

    以 case_id_a 作为 query 分组，对每个 query 内所有 positive-negative 对施加 margin ranking loss。

    Args:
        scores: [batch_size] tensor，模型输出分数。推荐直接使用 logit，避免 sigmoid 饱和削弱梯度。
        labels: [batch_size] tensor，0/1 标签
        query_ids: [batch_size] list 或 tensor，每个样本对应的 query id（即 case_id_a）
        pair_types: [batch_size] list，pair 类型。counterfactual_element 会获得更高负样本权重。
        margin: float，ranking margin

    Returns:
        ranking_loss: scalar tensor
        pair_count: int，有效的 positive-negative 对数量
    """
    device = scores.device

    # 将 query_ids 转为 list（便于用 defaultdict 分组）
    if isinstance(query_ids, torch.Tensor):
        query_ids = query_ids.tolist()

    query_groups = defaultdict(list)
    for i in range(len(query_ids)):
        query_groups[query_ids[i]].append(i)

    weighted_losses = []
    weights = []
    total_pairs = 0

    for _, indices in query_groups.items():
        idx = torch.tensor(indices, device=device, dtype=torch.long)
        group_scores = scores.index_select(0, idx)
        group_labels = labels.index_select(0, idx)

        pos_mask = group_labels > 0.5
        neg_mask = group_labels <= 0.5
        pos_scores = group_scores[pos_mask]
        neg_scores = group_scores[neg_mask]

        if pos_scores.numel() == 0 or neg_scores.numel() == 0:
            continue

        neg_weights = torch.ones_like(neg_scores)
        if pair_types is not None:
            group_pair_types = [pair_types[i] for i in indices]
            neg_pair_types = [pt for pt, is_neg in zip(group_pair_types, neg_mask.tolist()) if is_neg]
            neg_weights = torch.tensor(
                [
                    hard_neg_weight if pt == "counterfactual_element"
                    else easy_neg_weight if pt == "easy_negative"
                    else 1.0
                    for pt in neg_pair_types
                ],
                dtype=pair_losses_dtype(scores),
                device=device,
            )

        pair_losses = torch.clamp(
            margin - pos_scores.unsqueeze(1) + neg_scores.unsqueeze(0),
            min=0,
        )
        pair_weights = neg_weights.unsqueeze(0).expand_as(pair_losses)
        weighted_losses.append((pair_losses * pair_weights).reshape(-1))
        weights.append(pair_weights.reshape(-1))
        total_pairs += pair_losses.numel()

    if weighted_losses:
        loss_sum = torch.cat(weighted_losses).sum()
        weight_sum = torch.cat(weights).sum().clamp_min(1e-12)
        ranking_loss = loss_sum / weight_sum
    else:
        ranking_loss = torch.tensor(0.0, device=device)
    return ranking_loss, total_pairs


def pair_losses_dtype(scores):
    return scores.dtype if torch.is_floating_point(scores) else torch.float


def compute_lse_loss(outputs, batch, config):
    """
    计算 LSE 总损失。

    Args:
        outputs: dict，模型输出，包含 match_logit 和可选的 case_vec/path_vec/element_vec
        batch: dict，batch 数据，包含 label、case_id_a 和可选的 element_similarity
        config: LSEConfig 配置对象

    Returns:
        total_loss: scalar tensor
        logs: dict，包含各项 loss 的标量值
    """
    # ---- 1. 准备 label ----
    label = batch["label"].float()
    match_logit = outputs["match_logit"]

    # 确保 label 与 match_logit 在同一 device
    label = label.to(match_logit.device)

    # 如果 shape 不一致，自动 view_as 对齐
    if label.shape != match_logit.shape:
        label = label.view_as(match_logit)

    # ---- 2. Query-level pairwise ranking loss（主损失） ----
    # 使用 logit 做排序分数，避免 sigmoid 在高分区间饱和导致排序梯度变弱。
    score = match_logit.reshape(-1)
    label_1d = label.reshape(-1)

    query_ids = batch.get("case_id_a")
    ranking_loss = torch.tensor(0.0, device=match_logit.device)
    ranking_pair_count = 0
    if query_ids is not None and config.LAMBDA_RANKING > 0:
        ranking_loss, ranking_pair_count = pairwise_ranking_loss(
            score,
            label_1d,
            query_ids,
            pair_types=batch.get("pair_type"),
            margin=config.RANKING_MARGIN,
            hard_neg_weight=getattr(config, "RANKING_COUNTERFACTUAL_NEG_WEIGHT", 2.0),
            easy_neg_weight=getattr(config, "RANKING_EASY_NEG_WEIGHT", 1.0),
        )

    # ---- 3. 主匹配损失（逐样本 loss，辅助损失） ----
    pos_weight = None
    if getattr(config, "USE_POS_WEIGHT", False):
        pw = getattr(config, "POS_WEIGHT", None)
        if pw is not None and pw > 1:
            pos_weight = torch.tensor([pw], device=label.device)

    match_loss_type = getattr(config, "MATCH_LOSS_TYPE", "bce")
    if match_loss_type == "focal":
        gamma = getattr(config, "FOCAL_GAMMA", 2.0)
        alpha = getattr(config, "FOCAL_ALPHA", None)
        bce_per_sample = F.binary_cross_entropy_with_logits(match_logit, label, reduction="none")
        prob = torch.sigmoid(match_logit)
        p_t = label * prob + (1 - label) * (1 - prob)
        focusing_factor = (1 - p_t) ** gamma
        match_loss_per_sample = focusing_factor * bce_per_sample
        if alpha is not None:
            alpha_t = label * alpha + (1 - label) * (1 - alpha)
            match_loss_per_sample = alpha_t * match_loss_per_sample
        if pos_weight is not None:
            pw_per_sample = label * pos_weight + (1 - label) * 1.0
            match_loss_per_sample = pw_per_sample * match_loss_per_sample
    else:
        match_loss_per_sample = F.binary_cross_entropy_with_logits(
            match_logit,
            label,
            pos_weight=pos_weight,
            reduction="none",
        )

    # 应用样本权重
    sample_weight = batch.get("sample_weight")
    if sample_weight is not None:
        sw = sample_weight.float().to(match_loss_per_sample.device)
        if sw.shape != match_loss_per_sample.shape:
            sw = sw.view_as(match_loss_per_sample)
        match_loss_per_sample = match_loss_per_sample * sw
        avg_sample_weight = sw.mean().item()
    else:
        avg_sample_weight = 1.0

    match_loss = match_loss_per_sample.mean()

    # ---- 4. Case-level contrastive loss ----
    case_cl = torch.tensor(0.0, device=match_logit.device)
    if config.LAMBDA_CASE_CL > 0:
        a_case_vec = outputs.get("a", {}).get("case_vec")
        b_case_vec = outputs.get("b", {}).get("case_vec")
        if a_case_vec is not None and b_case_vec is not None:
            case_cl = pair_contrastive_loss(
                a_case_vec,
                b_case_vec,
                label,
                config.CASE_MARGIN,
            )

    # ---- 5. Path-level contrastive loss ----
    path_cl = torch.tensor(0.0, device=match_logit.device)
    if config.LAMBDA_PATH_CL > 0:
        a_has_path = outputs.get("a", {}).get("has_path", None)
        b_has_path = outputs.get("b", {}).get("has_path", None)
        if a_has_path is not None and b_has_path is not None:
            valid_mask = a_has_path & b_has_path
            if valid_mask.any():
                a_path_vec = outputs.get("a", {}).get("path_vec")
                b_path_vec = outputs.get("b", {}).get("path_vec")
                if a_path_vec is not None and b_path_vec is not None:
                    path_cl = pair_contrastive_loss(
                        a_path_vec[valid_mask],
                        b_path_vec[valid_mask],
                        label[valid_mask],
                        config.PATH_MARGIN,
                    )

    # ---- 6. Element-level similarity loss ----
    element_cl = torch.tensor(0.0, device=match_logit.device)
    if config.LAMBDA_ELEMENT_CL > 0:
        a_has_element = outputs.get("a", {}).get("has_element", None)
        b_has_element = outputs.get("b", {}).get("has_element", None)
        if a_has_element is not None and b_has_element is not None:
            valid_mask = a_has_element & b_has_element
            if valid_mask.any():
                a_element_vec = outputs.get("a", {}).get("element_vec")
                b_element_vec = outputs.get("b", {}).get("element_vec")
                if a_element_vec is not None and b_element_vec is not None:
                    elem_cos = F.cosine_similarity(
                        a_element_vec[valid_mask],
                        b_element_vec[valid_mask],
                        dim=-1,
                    )
                    elem_score = (elem_cos + 1.0) / 2.0

                    element_target = batch.get("element_similarity", label)
                    if isinstance(element_target, torch.Tensor):
                        element_target = element_target.float().to(elem_score.device)
                    else:
                        element_target = torch.tensor(element_target, dtype=torch.float, device=elem_score.device)
                    element_target = element_target[valid_mask]

                    if element_target.shape != elem_score.shape:
                        element_target = element_target.view_as(elem_score)

                    element_cl = F.mse_loss(elem_score, element_target)

    # ---- 7. 总损失 ----
    total = (
        config.LAMBDA_RANKING * ranking_loss
        + config.LAMBDA_MATCH * match_loss
        + config.LAMBDA_CASE_CL * case_cl
        + config.LAMBDA_ELEMENT_CL * element_cl
        + config.LAMBDA_PATH_CL * path_cl
    )

    # ---- 8. Logs ----
    logs = {
        "loss": total.item(),
        "ranking_loss": ranking_loss.item(),
        "ranking_pair_count": ranking_pair_count,
        "match_loss": match_loss.item(),
        "match_loss_type": match_loss_type,
        "case_cl": case_cl.item(),
        "element_cl": element_cl.item(),
        "path_cl": path_cl.item(),
        "pos_weight": pos_weight.item() if pos_weight is not None else 1.0,
        "avg_sample_weight": avg_sample_weight,
    }

    return total, logs
