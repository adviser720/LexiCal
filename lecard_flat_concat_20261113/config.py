"""
LSE 统一配置管理。

所有数据路径、训练参数、损失权重、评估参数和大数据优化配置集中在此。
train_lse.py、data.py、losses.py 都优先从此读取配置。
"""

import os
from pathlib import Path


class LSEConfig:
    # ================= 路径配置 =================
    PROJECT_ROOT = Path(__file__).resolve().parent
    DATA_ROOT = os.environ.get("LEXICAL_DATA_ROOT", str(PROJECT_ROOT / "data"))
    PAIRS_DIR = os.path.join(DATA_ROOT, "pairs")
    SPLIT_DIR = os.path.join(DATA_ROOT, "splits", "pairs")

    CASES_JSONL = os.path.join(SPLIT_DIR, "cases.jsonl")
    TRAIN_PAIRS = os.path.join(SPLIT_DIR, "train_pairs.jsonl")
    VAL_PAIRS = os.path.join(SPLIT_DIR, "val_pairs.jsonl")
    TEST_PAIRS = os.path.join(SPLIT_DIR, "test_pairs.jsonl")

    CHECKPOINT_ROOT = os.environ.get(
        "LEXICAL_CHECKPOINT_ROOT", str(PROJECT_ROOT / "checkpoints")
    )
    EXP_NAME = "lse"
    CHECKPOINT_DIR = os.path.join(CHECKPOINT_ROOT, EXP_NAME)

    # ================= 输入模式（消融实验） =================
    # 可选值：
    #   "raw_text"                     - 仅文本
    #   "raw_text+charges"             - 文本 + 罪名
    #   "raw_text+elements"            - 文本 + 罪名 + 构成要件
    #   "raw_text+elements+skeletons"  - 文本 + 罪名 + 构成要件 + 推理路径
    #   "full_graph"                   - 完整图编码（默认）
    INPUT_MODE = "raw_text+charges"

    # ================= 负样本设置（消融实验） =================
    # 可选值：
    #   "full"                     - 使用所有负样本类型（counterfactual_element + easy_negative）
    #   "no_counterfactual"        - 仅使用 easy_negative（去除反事实样本）
    #   "counterfactual_only_neg"  - 仅使用 counterfactual_element
    #   "easy_only_neg"            - 仅使用 easy_negative
    # 兼容旧入口：默认作为训练集负样本设置使用。
    NEGATIVE_SETTING = "full"
    # 正式消融建议只改变训练集负样本，验证集/测试集保持 full，保证早停和最终评估口径一致。
    TRAIN_NEGATIVE_SETTING = NEGATIVE_SETTING
    VAL_NEGATIVE_SETTING = "full"
    TEST_NEGATIVE_SETTING = "full"

    # ================= 预训练模型 =================
    # 预训练模型路径（影响所有指标：模型容量越大，指标上限越高）
    MODEL_NAME = os.environ.get(
        "LEXICAL_MODEL_NAME", "hfl/chinese-roberta-wwm-ext"
    )
    # 别名，与旧代码兼容
    MODEL_NAME_OR_PATH = MODEL_NAME

    # ================= 模型结构 =================
    # 文本编码维度（与预训练模型 hidden_size 一致，通常不需要修改）
    HIDDEN_SIZE = 768
    # 图节点嵌入维度（越大表达能力越强，但显存占用越高）
    NODE_DIM = 256
    # 节点类型数量（与 schema.NODE_TYPES 一致）
    NUM_NODE_TYPES = 6
    # 关系类型数量（与 schema.RELATIONS 一致）
    NUM_RELATIONS = 8
    # "none" retains node-wise transforms and pooling, but disables cross-node attention.
    NODE_INTERACTION = "full"
    CASE_REPRESENTATION = "nodes"
    # Flat concatenation retains the content surviving the original per-node truncation.
    FLAT_MAX_SEQ_LEN = 256

    # 最大节点数（太小会丢失信息，影响所有指标）
    MAX_NODES = 64
    # 最大边数（太小会丢失关系，影响所有指标）
    MAX_EDGES = 256
    # 最大路径数（影响 recall@K, ndcg@K 等排序指标）
    MAX_PATHS = 8
    # 路径最大长度（影响结构化推理能力）
    MAX_PATH_LEN = 6
    # 文本最大序列长度（太小会截断关键信息，影响所有指标）
    MAX_SEQ_LEN = 128

    # 罪名类别数量（与数据中的罪名数匹配）
    NUM_CHARGES = 200
    # 法条数量（与数据中的法条数匹配）
    NUM_LAWS = 200

    # ================= 训练配置 =================
    SEED = 42
    # 最大训练轮数（早停触发后可能提前停止，实际最佳模型由验证集早停决定，而非此值）
    EPOCHS = 3
    # 批大小（影响梯度稳定性，越大越稳定但受显存限制，间接影响所有指标）
    BATCH_SIZE = 64
    # 排序训练必须让同一 query 的正负候选进入同一个 batch；建议保持开启。
    USE_QUERY_BATCH_SAMPLER = True
    # 梯度累积步数（大数据下模拟更大 batch size）
    GRADIENT_ACCUMULATION_STEPS = 1
    # 学习率（影响所有指标：太大不收敛，太小收敛慢，建议 1e-5 ~ 5e-5）
    LEARNING_RATE = 2e-5
    # 权重衰减（AdamW 正则化）
    WEIGHT_DECAY = 0.01
    # 文本最大字符数（控制过长案件，避免显存爆炸）
    MAX_TEXT_CHARS = 4000
    # Dropout 比率（防过拟合，数据少时可增大到 0.3~0.5）
    DROPOUT = 0.1
    # 梯度裁剪阈值（防梯度爆炸）
    GRAD_CLIP_NORM = 1.0
    # 数据加载线程数
    NUM_WORKERS = 2
    # 是否使用混合精度训练（CUDA 可用时生效）
    USE_AMP = True

    # ----- 早停配置 -----
    # 早停耐心值：连续多少个 epoch 验证集指标未改善则停止训练（设为 0 禁用早停）
    EARLY_STOPPING_PATIENCE = 3
    # 早停最小改善阈值：指标变化绝对值小于此值视为未改善
    EARLY_STOPPING_MIN_DELTA = 1e-4
    # 早停监控的验证集指标名称（如 "mrr", "auc", "best_f1", "accuracy", "cf_error_rate" 等）
    BEST_METRIC = "ndcg@10"
    # 指标优化方向："max" 表示越大越好，"min" 表示越小越好（如 loss、cf_error_rate）
    BEST_METRIC_MODE = "max"

    # ================= 正样本权重（POS_WEIGHT）控制策略 =================
    # 用于解决正负样本比例不均导致的 precision 偏低、误报偏高问题。
    # 训练时自动将 POS_WEIGHT 作为 BCEWithLogitsLoss 的 pos_weight 参数。
    #
    # 策略说明：
    #   "ratio" - POS_WEIGHT = neg / pos
    #             召回高但容易误报（precision 偏低），适合追求 recall 的场景。
    #             ⚠️ 正负比例 1:7 时权重约 7.0，模型过度偏向正类，pred_positive_count 会偏高。
    #   "sqrt"  - POS_WEIGHT = sqrt(neg / pos)  [默认]
    #             相比 ratio 做了平滑，在正负比例较大时能更好地平衡 precision 和 recall。
    #             正负比例 1:7 时权重约 2.65，有效降低误报率。
    #   "log"   - POS_WEIGHT = log1p(neg / pos)
    #             更激进的平滑策略，正负比例大时权重增长更缓，precision 更稳定。
    #             正负比例 1:7 时权重约 2.08。
    #   "fixed" - 使用 FIXED_POS_WEIGHT 固定值
    #             手动指定固定权重（如 2.0/3.0/5.0），适合需要精确控制权重的场景。
    #   "none"  - 不使用 pos_weight（等价于权重 1.0）
    #             完全依赖模型自身学习正负样本，可能收敛更慢。
    USE_POS_WEIGHT = False
    POS_WEIGHT_MODE = "none"   # "ratio" / "sqrt" / "log" / "fixed" / "none"
    FIXED_POS_WEIGHT = 3.0     # fixed 模式下的固定权重值
    # 正样本权重：None 表示由 train_lse.py 根据 POS_WEIGHT_MODE 自动计算
    POS_WEIGHT = None
    # 正样本权重上限，防止权重过大导致训练不稳定（ratio/sqrt/log 模式均生效）
    POS_WEIGHT_CLIP = 10.0

    # ================= 主匹配损失类型 =================
    # "bce"   - 标准 BCEWithLogitsLoss [默认]
    #           pos_weight 生效，简单直接，适合大多数场景。
    # "focal" - Focal Loss (Lin et al., 2017)
    #           对 hard negative 给予更高关注，自动降低易分类样本的权重。
    #           有助于降低误报率（cf_error_rate），尤其在正负样本比例不均时。
    #           使用建议：
    #              gamma=2.0, alpha=None → 对 hard sample 适度关注
    #              gamma=2.0, alpha=0.25 → 正样本占比小时平衡 precision/recall
    #              gamma=3.0, alpha=None → 更激进地关注 hard sample
    MATCH_LOSS_TYPE = "bce"
    # Focal Loss gamma 参数：越大越关注 hard sample，建议 1.0~3.0
    FOCAL_GAMMA = 2.0
    # Focal Loss alpha 参数：正样本权重，None 表示不使用 alpha 平衡，建议 0.25~0.75
    # 注意：focal 的 alpha 与 POS_WEIGHT 是独立的，可同时使用
    FOCAL_ALPHA = None

    # ================= Pair-type 级别样本权重 =================
    # 用于在 loss 中对不同 pair_type 的样本施加不同权重。
    # 主要用于重点降低 counterfactual_element 的误报（false positive）。
    # 权重应用于 BCE / Focal Loss 的逐样本 loss，然后取 mean。
    USE_PAIR_TYPE_WEIGHT = True
    # counterfactual_element 负样本权重（>1 即更关注该类型错误）
    COUNTERFACTUAL_NEG_WEIGHT = 2.0
    # easy_negative 负样本权重
    EASY_NEG_WEIGHT = 1.0
    # 正样本权重乘数（通常保持 1.0，过大会降低 precision）
    POSITIVE_WEIGHT_MULTIPLIER = 1.0

    # ================= 评估配置 =================
    # 排序指标计算的 K 值列表（Recall@K, NDCG@K）
    # LeCaRD 常用 NDCG@10/20/30
    # CaseEncoder 常用 NDCG@10/20/30
    RANKING_KS = [1, 3, 5, 10, 20, 30]

    # Precision@K 的 K 值列表（P@5, P@10）
    # LeCaRD 常用 P@5、P@10
    PRECISION_KS = [5, 10]

    # 主要评估指标（用于早停和模型选择）
    # 当前 avg_candidates_per_query 太低，mrr 很容易到 1.0，所以暂时用 best_f1
    # 后续当每个 query 候选数提升到 10 以上后，可以把 PRIMARY_METRIC 改回 "mrr"
    # 注意：PRIMARY_METRIC 从 BEST_METRIC 读取，确保一致性
    # 法律案例匹配本质是排序任务，使用 ndcg@10 作为主指标。
    # precision/recall/best_f1/threshold 作为辅助分类指标，仅用于参考。
    PRIMARY_METRIC = "ndcg@10"
    PRIMARY_METRIC_MODE = "max"
    # 评估时搜索的最佳阈值范围
    # LeCaRD / CaseEncoder / EMV 常用 ACC 和 MR
    # 包含 0.01 到 0.99（步长 0.01）及 0.995、0.999 以支持高精度搜索
    EVAL_THRESHOLDS = [round(i * 0.01, 2) for i in range(1, 100)] + [round(i * 0.001, 3) for i in range(991, 1000)]

    # ================= 测试阈值配置 =================
    # test 阶段使用 val 上选择的 best_threshold，不允许在 test 上重新搜索阈值作为最终结果
    USE_VAL_THRESHOLD_FOR_TEST = True
    # 如果 avg_candidates_per_query 低于此值，在评估时打印 warning
    MIN_CANDIDATES_WARN = 10

    # ================= 损失函数权重 =================
    # 案件匹配 margin（影响 cf_error_rate：越大对难样本区分越严格）
    CASE_MARGIN = 0.3
    # 路径匹配 margin（影响 recall@K, ndcg@K）
    PATH_MARGIN = 0.3
    # Ranking loss margin：同一 query 下 positive 必须至少比 negative 高 margin
    RANKING_MARGIN = 0.2
    # 排序损失中的负样本权重。counterfactual_element 是论文里的关键难负样本，应在主排序目标中加权。
    RANKING_COUNTERFACTUAL_NEG_WEIGHT = 2.5
    RANKING_EASY_NEG_WEIGHT = 1.0

    # Query-level pairwise ranking loss 权重（主损失，基于 sigmoid score）
    LAMBDA_RANKING = 1.0
    # 二分类 BCE 匹配损失权重（辅助损失，降低权重）
    LAMBDA_MATCH = 0.1
    # 案件对比学习权重（影响 recall@K, ndcg@K 等排序指标）
    LAMBDA_CASE_CL = 0.1
    # 要素对比学习权重（直接影响 cf_error_rate，增大可提升反事实判别能力）
    LAMBDA_ELEMENT_CL = 0.15
    # 路径对比学习权重（影响结构化推理和排序指标）
    LAMBDA_PATH_CL = 0.1
    # 辅助损失权重（影响所有指标）
    LAMBDA_AUX = 0.2

    # ================= 大数据优化 =================
    # 是否在 Dataset 初始化时预编码所有 case（避免每个 epoch 重复 tokenizer）
    CACHE_ENCODED_CASES = True
    # DataLoader 是否使用 pin_memory（加速 CPU->GPU 传输）
    PIN_MEMORY = True
    # DataLoader 是否保持 worker 存活（减少 worker 创建销毁开销）
    PERSISTENT_WORKERS = True
    # 是否丢弃最后一个不完整的 batch
    DROP_LAST = False

    # ================= 兼容性别名 =================
    # 以下别名保持与旧代码兼容，避免修改其他文件
    @property
    def LR(self):
        return self.LEARNING_RATE

    @LR.setter
    def LR(self, value):
        self.LEARNING_RATE = value

    @property
    def GRAD_CLIP(self):
        return self.GRAD_CLIP_NORM

    @GRAD_CLIP.setter
    def GRAD_CLIP(self, value):
        self.GRAD_CLIP_NORM = value
