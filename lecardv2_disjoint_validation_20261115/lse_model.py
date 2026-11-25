import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel


class FrozenTextEncoder(nn.Module):
    def __init__(self, model_name):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name)
        for p in self.encoder.parameters():
            p.requires_grad = False

    def forward(self, input_ids, attention_mask):
        shape = input_ids.shape
        flat_ids = input_ids.view(-1, shape[-1])
        flat_mask = attention_mask.view(-1, shape[-1])

        with torch.no_grad():
            out = self.encoder(flat_ids, attention_mask=flat_mask)

        cls = out.last_hidden_state[:, 0]
        return cls.view(*shape[:-1], -1)


class RelationGraphTransformerLayer(nn.Module):
    def __init__(self, dim, num_relations, heads=4, dropout=0.2, interaction="full"):
        super().__init__()
        if interaction not in ("full", "none"):
            raise ValueError(f"Unknown node interaction mode: {interaction}")
        self.interaction = interaction
        self.heads = heads
        self.head_dim = dim // heads

        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.o = nn.Linear(dim, dim)

        self.rel_bias = nn.Embedding(num_relations, heads)
        self.ffn = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )

        self.norm1 = nn.LayerNorm(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

        # Instantiate in the same order to preserve shared initialization across modes.
        if interaction == "none":
            for module in (self.q, self.k, self.rel_bias):
                module.requires_grad_(False)

    def _attention_message(self, x, node_mask, edge_index, edge_type, edge_mask):
        bsz, n, dim = x.shape

        q = self.q(x).view(bsz, n, self.heads, self.head_dim).transpose(1, 2)
        k = self.k(x).view(bsz, n, self.heads, self.head_dim).transpose(1, 2)
        v = self.v(x).view(bsz, n, self.heads, self.head_dim).transpose(1, 2)

        scores = torch.matmul(q, k.transpose(-1, -2)) / (self.head_dim ** 0.5)

        rel_scores = torch.zeros(
            bsz, self.heads, n, n,
            device=x.device,
            dtype=scores.dtype,
        )

        for b in range(bsz):
            valid_edges = edge_mask[b].nonzero(as_tuple=False).view(-1)
            for e in valid_edges:
                src = edge_index[b, 0, e]
                dst = edge_index[b, 1, e]
                rel = edge_type[b, e]
                rel_scores[b, :, src, dst] += self.rel_bias(rel)

        scores = scores + rel_scores

        key_mask = ~node_mask.unsqueeze(1).unsqueeze(2)
        scores = scores.masked_fill(key_mask, -1e4)

        attn = torch.softmax(scores, dim=-1)
        h = torch.matmul(attn, v)
        h = h.transpose(1, 2).contiguous().view(bsz, n, dim)
        return self.o(h)

    def forward(self, x, node_mask, edge_index, edge_type, edge_mask):
        if self.interaction == "none":
            # Self-only value transform: no other node or edge contributes to h_i.
            h = self.o(self.v(x))
        else:
            h = self._attention_message(x, node_mask, edge_index, edge_type, edge_mask)
        x = self.norm1(x + self.dropout(h))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        return x


class PathTransformer(nn.Module):
    def __init__(self, dim, heads=4, layers=2, dropout=0.2):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=dim,
            nhead=heads,
            dropout=dropout,
            batch_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=layers)
        self.score = nn.Linear(dim, 1)

    def forward(self, path_emb, path_mask):
        bsz, paths, steps, dim = path_emb.shape
        flat_emb = path_emb.view(bsz * paths, steps, dim)
        flat_mask = path_mask.view(bsz * paths, steps)

        path_valid_flat = flat_mask.any(dim=-1)
        pooled_flat = torch.zeros(bsz * paths, dim, device=path_emb.device, dtype=path_emb.dtype)

        if path_valid_flat.any():
            valid_emb = flat_emb[path_valid_flat]
            valid_mask = flat_mask[path_valid_flat]
            h = self.encoder(valid_emb, src_key_padding_mask=~valid_mask)
            score = self.score(h).squeeze(-1)
            score = score.masked_fill(~valid_mask, -1e4)
            weight = torch.softmax(score, dim=-1)
            pooled_valid = torch.sum(h * weight.unsqueeze(-1), dim=1)
            pooled_flat[path_valid_flat] = pooled_valid.to(dtype=pooled_flat.dtype)

        pooled = pooled_flat.view(bsz, paths, dim)

        # 全 padding 的 path 置零
        path_valid = path_mask.any(dim=-1)  # (bsz, paths)
        pooled = pooled.masked_fill(~path_valid.unsqueeze(-1), 0.0)

        # 如果所有 path 都无效，返回 0 向量
        any_path_valid = path_valid.any(dim=-1)  # (bsz,)
        denom = path_valid.sum(dim=1, keepdim=True).clamp_min(1)
        result = pooled.sum(dim=1) / denom

        # 完全没有有效 path 的样本返回 0 向量
        result = result * any_path_valid.unsqueeze(-1).float()

        return result


class LSEMatchModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.case_representation = getattr(config, "CASE_REPRESENTATION", "nodes")
        if self.case_representation not in ("nodes", "flat_concat"):
            raise ValueError("Unknown case representation")
        if self.case_representation == "flat_concat" and (
            config.INPUT_MODE not in ("raw_text", "raw_text+charges")
            or getattr(config, "NODE_INTERACTION", "full") != "none"
        ):
            raise ValueError("flat_concat requires raw_text or raw_text+charges and node_interaction=none")

        self.text_encoder = FrozenTextEncoder(config.MODEL_NAME)
        if self.case_representation == "flat_concat":
            encoder_config = getattr(self.text_encoder.encoder, "config", None)
            capacity = getattr(encoder_config, "max_position_embeddings", 512)
            if not config.MAX_SEQ_LEN <= config.FLAT_MAX_SEQ_LEN <= capacity:
                raise ValueError("Flat sequence budget is outside the encoder capacity")
        self.proj = nn.Linear(config.HIDDEN_SIZE, config.NODE_DIM)
        self.node_type_emb = nn.Embedding(config.NUM_NODE_TYPES, config.NODE_DIM)

        self.graph_encoder = RelationGraphTransformerLayer(
            dim=config.NODE_DIM,
            num_relations=config.NUM_RELATIONS,
            heads=4,
            dropout=config.DROPOUT,
            interaction=getattr(config, "NODE_INTERACTION", "full"),
        )

        self.path_encoder = PathTransformer(config.NODE_DIM, dropout=config.DROPOUT)

        self.case_proj = nn.Sequential(
            nn.Linear(config.NODE_DIM * 3, config.NODE_DIM),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
        )

        self.match_head = nn.Sequential(
            nn.Linear(config.NODE_DIM * 4, 256),
            nn.ReLU(),
            nn.Dropout(config.DROPOUT),
            nn.Linear(256, 1),
        )

    def parameter_counts(self):
        disabled = 0
        if self.graph_encoder.interaction == "none":
            disabled = sum(p.numel() for module in (
                self.graph_encoder.q, self.graph_encoder.k, self.graph_encoder.rel_bias
            ) for p in module.parameters())
        return {
            "total": sum(p.numel() for p in self.parameters()),
            "registered_trainable": sum(p.numel() for p in self.parameters() if p.requires_grad),
            "frozen_text_encoder": sum(p.numel() for p in self.text_encoder.parameters()),
            "disabled_attention": disabled,
        }

    def masked_mean(self, x, mask):
        """安全的 masked mean：mask 全 False 时返回 0 向量"""
        mask = mask.unsqueeze(-1).float()
        masked_sum = (x * mask).sum(dim=1)
        mask_count = mask.sum(dim=1).clamp_min(1.0)
        result = masked_sum / mask_count
        # 如果 mask 全 False，mask_count 为 1（clamp 后），但 masked_sum 为 0，结果正确为 0
        return result

    def encode_case(self, case):
        if self.case_representation == "flat_concat":
            if (case["node_input_ids"].shape[1] != 1 or not case["node_mask"].all()
                    or case["element_mask"].any() or case["path_step_mask"].any()
                    or case["edge_mask"].any()):
                raise ValueError("flat_concat expects one valid sequence and no graph/path metadata")
        node_emb = self.text_encoder(
            case["node_input_ids"],
            case["node_attention_mask"],
        )
        node_emb = self.proj(node_emb)
        node_emb = node_emb + self.node_type_emb(case["node_type_ids"])

        graph_h = self.graph_encoder(
            node_emb,
            case["node_mask"],
            case["edge_index"],
            case["edge_type"],
            case["edge_mask"],
        )

        graph_vec = self.masked_mean(graph_h, case["node_mask"])
        element_vec = self.masked_mean(graph_h, case["element_mask"])

        if self.case_representation == "flat_concat":
            # The flat input has no paths; avoid encoding artificial all-padding sequences.
            path_vec = torch.zeros_like(graph_vec)
        else:
            path_emb = self.text_encoder(
                case["path_input_ids"],
                case["path_attention_mask"],
            )
            path_emb = self.proj(path_emb)
            path_vec = self.path_encoder(path_emb, case["path_step_mask"])

        case_vec = self.case_proj(torch.cat([graph_vec, element_vec, path_vec], dim=-1))

        # 检测是否有有效 element 和 path（用于损失函数判断）
        has_element = case["element_mask"].any(dim=-1)  # (bsz,)
        has_path = case["path_step_mask"].any(dim=-1).any(dim=-1)  # (bsz,)

        return {
            "case_vec": case_vec,
            "element_vec": element_vec,
            "path_vec": path_vec,
            "graph_vec": graph_vec,
            "has_element": has_element,
            "has_path": has_path,
        }

    def forward(self, case_a, case_b):
        a = self.encode_case(case_a)
        b = self.encode_case(case_b)

        av = a["case_vec"]
        bv = b["case_vec"]

        pair_feat = torch.cat([av, bv, torch.abs(av - bv), av * bv], dim=-1)
        match_logit = self.match_head(pair_feat).squeeze(-1)

        return {
            "match_logit": match_logit,
            "a": a,
            "b": b,
        }
