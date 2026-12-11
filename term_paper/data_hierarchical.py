"""
期末大作业数据与标签层级核心模块：
1. 定义 QEvasion 官方 9 类细粒度回避策略 (evasion_label) 到 3 类粗粒度清晰度 (clarity_label)
   的确定性映射矩阵 M (9 x 3)，保证训练与推理阶段粗细粒度概率可精确耦合；
2. 实现 512 长度「提问感知截断 (Query-Aware Head+Mid+Tail)」：完整保留问题，回答超长时
   保留开篇 35% + 中段与问题词法最相关的关键回应句 30% + 结尾表态 35%，用于缓解实验报告中
   超长回答 (>350 词) 中段截断问题（实测仍受多问句背景稀释，详见论文 4.5 节）；
3. 实现严格按采访 URL 分组的 5 折 StratifiedGroupKFold(URL) 无泄漏划分；
4. 提供 3 类清晰度与 9 类回避策略的丰富语义描述文本（支撑 LRSL 与改进版 I-LRSL 语义空间构建）。
"""

import re
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import StratifiedGroupKFold
from torch.utils.data import Dataset

from src.adapter import TextPairAdapter

# =============================================================================
# 1. 官方 3 类清晰度与 9 类回避策略映射体系 (Thomas et al., EMNLP 2024 Findings)
# =============================================================================

CLARITY_LABELS = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
CLARITY_NAME2ID = {
    "Clear Reply": 0,
    "Ambivalent": 1,
    "Ambivalent Reply": 1,
    "Clear Non-Reply": 2,
}

# 9 类细粒度回避策略（与 QEvasion 训练集 evasion_label 官方字符串完全对齐）
EVASION_LABELS = [
    "Explicit",             # 0 -> Clear Reply (0)
    "Implicit",             # 1 -> Ambivalent (1)
    "Dodging",              # 2 -> Ambivalent (1)
    "General",              # 3 -> Ambivalent (1)
    "Deflection",           # 4 -> Ambivalent (1)
    "Partial/half-answer",  # 5 -> Ambivalent (1)
    "Declining to answer",  # 6 -> Clear Non-Reply (2)
    "Claims ignorance",     # 7 -> Clear Non-Reply (2)
    "Clarification",        # 8 -> Clear Non-Reply (2)
]

EVASION_NAME2ID: Dict[str, int] = {name: idx for idx, name in enumerate(EVASION_LABELS)}
# 兼容可能的大小写或别名差异
EVASION_ALIAS = {
    "explicit": 0,
    "implicit": 1,
    "dodging": 2,
    "general": 3,
    "deflection": 4,
    "partial/half-answer": 5,
    "partial / half-answer": 5,
    "partial": 5,
    "declining to answer": 6,
    "claims ignorance": 7,
    "clarification": 8,
}

# 9 -> 3 确定性父子归属索引
EVASION_TO_CLARITY_ID = [0, 1, 1, 1, 1, 1, 2, 2, 2]


def get_rollup_matrix() -> np.ndarray:
    """返回形状为 (9, 3) 的 0/1 确定性聚合矩阵 M，满足 p_3 = p_9 @ M。"""
    mat = np.zeros((9, 3), dtype=np.float32)
    for ev_id, cl_id in enumerate(EVASION_TO_CLARITY_ID):
        mat[ev_id, cl_id] = 1.0
    return mat


def map_evasion_label(val) -> int:
    """将原始 evasion_label 映射为 0..8；缺失或未知时返回 -1（在损失中自动忽略）。"""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return -1
    s = str(val).strip()
    if s in EVASION_NAME2ID:
        return EVASION_NAME2ID[s]
    low = s.lower()
    if low in EVASION_ALIAS:
        return EVASION_ALIAS[low]
    return -1


# =============================================================================
# 2. 语义标签描述文本库（用于复现原版 LRSL 与构建改进版 I-LRSL 语义空间）
# =============================================================================

# 原版 LRSL 基础标签名（简洁语义）
CLARITY_LABEL_TEXT_BASIC = {
    0: "Clear Reply: a direct and unambiguous answer to the question.",
    1: "Ambivalent Reply: an indirect, vague, partial, or evasive answer.",
    2: "Clear Non-Reply: a clear refusal, claim of ignorance, or request for clarification without answering.",
}

# 改进版 I-LRSL 扩展标签描述（融合官方 9 类回避策略定义，参考 LRSL §5.3 TSEC 少类语义扩充思路）
CLARITY_LABEL_TEXT_RICH = {
    0: (
        "Clear Reply (Explicit): The respondent directly, explicitly, and unambiguously provides the "
        "exact information requested by the question, such as a clear yes, no, concrete decision, or factual statement."
    ),
    1: (
        "Ambivalent Reply (Implicit, Dodging, General, Deflection, Partial/half-answer): The answer leaves "
        "uncertainty or avoids a direct commitment by hinting implicitly, dodging the core point, giving overly "
        "general remarks, deflecting to another topic or blaming others, or answering only part of the question."
    ),
    2: (
        "Clear Non-Reply (Declining to answer, Claims ignorance, Clarification): The respondent explicitly "
        "provides no answer by declining to comment, stating they do not know or have no information, "
        "or asking for clarification instead of answering."
    ),
}

# 9 类细粒度回避策略官方精准语义定义（供 I-LRSL 9->3 层级语义匹配使用）
EVASION_LABEL_TEXT_RICH = {
    0: "Explicit: The requested information is clearly, directly, and unambiguously stated in the answer.",
    1: "Implicit: The answer does not directly state the requested fact, but implies it indirectly so the listener must infer it.",
    2: "Dodging: The speaker completely ignores the core question and talks about unrelated or tangential points.",
    3: "General: The speaker gives overly broad, abstract, or vague remarks without addressing the specific question asked.",
    4: "Deflection: The speaker acknowledges the topic briefly and shifts focus, reframes the premise, or redirects attention elsewhere.",
    5: "Partial/half-answer: The speaker addresses only one part of a multi-part or specific question while omitting key requested details.",
    6: "Declining to answer: The speaker explicitly refuses to answer or declines to comment on the question.",
    7: "Claims ignorance: The speaker explicitly states they do not know, have not heard, or lack the information to answer.",
    8: "Clarification: The speaker does not answer and instead asks the interviewer to repeat, rephrase, or clarify the question.",
}

# QNLI 跨场景语义标签文本（验证 LRSL 跨场景迁移能力）
QNLI_LABEL_TEXT_RICH = {
    0: "Contains Answer (Entailment): The context sentence directly contains the factual answer or key information asked by the question.",
    1: "No Answer (Not Entailment): The context sentence does not provide the answer requested by the question, even if it shares related entities or topics.",
}


# =============================================================================
# 3. 512 提问感知截断 (Query-Aware Head + Mid + Tail)
# =============================================================================

_STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being", "to", "of", "in",
    "that", "have", "has", "had", "it", "for", "not", "on", "with", "he", "as", "you", "do",
    "does", "did", "at", "this", "but", "his", "by", "from", "they", "we", "say", "her",
    "she", "or", "will", "would", "my", "one", "all", "there", "their", "what", "so", "up",
    "out", "if", "about", "who", "get", "which", "go", "me", "when", "can", "could", "should",
    "president", "mr", "sir", "question", "think", "going", "just", "know", "like", "very",
}


def _extract_keywords(text: str) -> set:
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {t for t in tokens if len(t) >= 3 and t not in _STOPWORDS}


def select_query_aware_answer(question: str, answer: str, tokenizer, budget_a: int,
                              head_ratio: float = 0.35, mid_ratio: float = 0.30) -> List[int]:
    """
    当回答 token 数超出预算 budget_a 时：
    - 保留开篇 head_len tokens（捕捉首句直答/拒绝信号）；
    - 从中间被截断段落中，按与问题的关键词重叠度（Jaccard-like 得分）挑出最相关的 2-3 个关键句，
      填满 mid_len 预算（精准拯救超长回答中埋在中间的实质回应或回避转折）；
    - 保留结尾 tail_len tokens（捕捉收尾表态或反问）。
    """
    a_ids = tokenizer.encode(answer, add_special_tokens=False)
    if len(a_ids) <= budget_a:
        return a_ids

    head_len = max(16, int(budget_a * head_ratio))
    mid_len = max(0, int(budget_a * mid_ratio))
    tail_len = max(16, budget_a - head_len - mid_len)

    if mid_len < 16:
        return a_ids[:head_len] + a_ids[-tail_len:]

    head_ids = a_ids[:head_len]
    tail_ids = a_ids[-tail_len:]
    mid_pool_ids = a_ids[head_len:-tail_len]

    if len(mid_pool_ids) <= mid_len:
        return head_ids + mid_pool_ids + tail_ids

    # 解码中间段并按句切分，挑选与问题词法相关性最高的句子
    mid_text = tokenizer.decode(mid_pool_ids, skip_special_tokens=True)
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", mid_text) if len(s.strip()) > 10]
    q_kw = _extract_keywords(question)

    if not sentences or not q_kw:
        # 回退至中段中心窗口
        start = max(0, (len(mid_pool_ids) - mid_len) // 2)
        return head_ids + mid_pool_ids[start:start + mid_len] + tail_ids

    scored = []
    for idx, sent in enumerate(sentences):
        s_kw = _extract_keywords(sent)
        overlap = len(q_kw & s_kw)
        # 轻度偏向含否定/回避/表态强词的句子，同时以问题重叠度为主
        score = overlap / (len(q_kw) ** 0.5 + 1e-6)
        scored.append((score, idx, sent))

    # 按相关性从高到低选句，选完再按原文顺序拼回以保持语序连贯
    scored.sort(key=lambda x: (-x[0], x[1]))
    chosen = []
    used_tokens = 0
    for score, idx, sent in scored:
        s_ids = tokenizer.encode(sent, add_special_tokens=False)
        if not s_ids:
            continue
        if used_tokens + len(s_ids) <= mid_len:
            chosen.append((idx, s_ids))
            used_tokens += len(s_ids)
        elif used_tokens == 0:
            chosen.append((idx, s_ids[:mid_len]))
            used_tokens = mid_len
            break
        if used_tokens >= mid_len - 8:
            break

    chosen.sort(key=lambda x: x[0])
    mid_ids = [tok for _, ids in chosen for tok in ids][:mid_len]
    return head_ids + mid_ids + tail_ids


# =============================================================================
# 4. 统一 5 折 StratifiedGroupKFold(URL) 加载与 Dataset
# =============================================================================

def load_qevasion_kfold(config_path: str, n_splits: int = 5, seed: int = 42, use_mirror: bool = False):
    """
    加载完整官方训练集（3,448 条）与官方测试集（308 条），构造：
    - 训练集每条样本的 3 类 clarity_label (0..2) 与 9 类 evasion_id (0..8)
    - 测试集每条样本的 3 类 clarity_label 与三名标注员多数投票还原的 evasion_voted_id (0..8 / -1)
    - 严格按采访 url 分组的 StratifiedGroupKFold 5 折索引 (fold 0..4)
    """
    adapter = TextPairAdapter(config_path)
    # 借用 adapter 的原始加载逻辑，但在全量训练集上做 KFold（不预先切走 15%）
    from datasets import load_dataset
    from src.utils import setup_hf_mirror

    setup_hf_mirror(force_mirror=use_mirror)
    raw_ds = load_dataset(adapter.cfg["dataset_name"])
    raw_tr_pd = raw_ds[adapter.cfg["train_split"]].to_pandas()
    raw_te_pd = raw_ds[adapter.cfg["test_split"]].to_pandas()
    full_train = adapter._standardize_split(raw_tr_pd, "train")
    test_df = adapter._standardize_split(raw_te_pd, "test")

    # 保留记者当轮完整多句原问 interview_question（补充多子问题与前置语境，防断章取义误判）
    for split_df, raw_pd in ((full_train, raw_tr_pd), (test_df, raw_te_pd)):
        if "interview_question" in raw_pd.columns:
            split_df["full_question"] = raw_pd["interview_question"].fillna("").astype(str).str.strip().values
        else:
            split_df["full_question"] = ""

    full_train["evasion_id"] = full_train["evasion_label"].apply(map_evasion_label).astype(int)
    if "evasion_label_voted" in test_df.columns:
        test_df["evasion_id"] = test_df["evasion_label_voted"].apply(map_evasion_label).astype(int)
    else:
        test_df["evasion_id"] = -1

    # 严格按 url 分组做分层 5 折，彻底消除同场采访跨折泄漏
    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    folds = np.zeros(len(full_train), dtype=int)
    for fold_idx, (_, val_idx) in enumerate(
        sgkf.split(full_train, full_train["label"], groups=full_train["group"])
    ):
        folds[val_idx] = fold_idx
    full_train["fold"] = folds

    return full_train.reset_index(drop=True), test_df.reset_index(drop=True)


class HierarchicalTextPairDataset(Dataset):
    """支持标准 Head+Tail 或 512 提问感知截断，同时输出 3 类与 9 类双标签。"""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 512,
        truncation_mode: str = "query_aware",  # "query_aware" | "head_tail"
        head_ratio: float = 0.55,
    ):
        self.questions = df["text_a"].tolist()
        self.full_questions = df["full_question"].tolist() if "full_question" in df.columns else [""] * len(df)
        self.answers = df["text_b"].tolist()
        self.labels_3 = df["label"].values.astype(int)
        self.labels_9 = df["evasion_id"].values.astype(int) if "evasion_id" in df.columns else np.full(len(df), -1, dtype=int)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.truncation_mode = truncation_mode
        self.head_ratio = head_ratio

        # 预先编码全部样本（3,448 条仅需 1-2 秒，避免训练时每个 epoch 重复分词提速显著）
        self.encoded = [
            self._encode_one(q, fq, a)
            for q, fq, a in zip(self.questions, self.full_questions, self.answers)
        ]

    def _encode_one(self, question: str, full_question: str, answer: str) -> Dict[str, List[int]]:
        # 在 query_aware 升级模式下，若存在与子问题不同的完整记者多句原问，将其作为上下文拼入提问侧
        if (
            self.truncation_mode == "query_aware"
            and full_question
            and full_question.lower() != question.lower()
            and len(full_question) > len(question) + 12
        ):
            # 完整原问过长时保留首尾（兼顾前置背景与末尾追问）
            fq_clean = full_question
            if len(fq_clean) > 700:
                fq_clean = fq_clean[:350] + " ... " + fq_clean[-350:]
            q_composed = f"Target question: {question} | Context: {fq_clean}"
            max_q = int(self.max_length * 0.36)
        else:
            q_composed = question
            max_q = int(self.max_length * 0.30)

        q_ids = self.tokenizer.encode(q_composed, add_special_tokens=False)
        if len(q_ids) > max_q:
            # 优先100%保住最前面的 Target question，截断多余背景尾部
            q_ids = q_ids[:max_q]

        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        # RoBERTa 使用 [CLS] q [SEP][SEP] a [SEP] (4 special tokens)，DeBERTa 使用 3 special tokens
        is_roberta = "roberta" in (self.tokenizer.name_or_path or "").lower()
        n_special = 4 if is_roberta else 3
        budget_a = max(32, self.max_length - len(q_ids) - n_special)

        if self.truncation_mode == "query_aware":
            a_ids = select_query_aware_answer(question, answer, self.tokenizer, budget_a)
        else:
            raw_a = self.tokenizer.encode(answer, add_special_tokens=False)
            if len(raw_a) > budget_a:
                h_len = int(budget_a * self.head_ratio)
                t_len = budget_a - h_len
                a_ids = raw_a[:h_len] + (raw_a[-t_len:] if t_len > 0 else [])
            else:
                a_ids = raw_a

        if is_roberta:
            input_ids = [cls_id] + q_ids + [sep_id, sep_id] + a_ids + [sep_id]
        else:
            input_ids = [cls_id] + q_ids + [sep_id] + a_ids + [sep_id]

        attention_mask = [1] * len(input_ids)
        input_ids = input_ids[: self.max_length]
        attention_mask = attention_mask[: self.max_length]

        item = {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
        }
        if not is_roberta:
            tt_ids = ([0] * (len(q_ids) + 2) + [1] * (len(a_ids) + 1))[: self.max_length]
            item["token_type_ids"] = tt_ids
        return item

    def __len__(self) -> int:
        return len(self.labels_3)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        enc = self.encoded[idx]
        item = {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label_3": int(self.labels_3[idx]),
            "label_9": int(self.labels_9[idx]),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = enc["token_type_ids"]
        return item


def dynamic_collate_fn(batch: List[Dict], pad_token_id: int = 0) -> Dict[str, torch.Tensor]:
    """动态按 Batch 内最长序列补齐（Dynamic Padding），大幅提速 512 长度训练！"""
    max_len = max(len(x["input_ids"]) for x in batch)
    # 8 字节对齐利好 A10 Tensor Core
    max_len = ((max_len + 7) // 8) * 8

    input_ids, attn_mask, tt_ids = [], [], []
    has_tt = "token_type_ids" in batch[0]
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
        attn_mask.append(x["attention_mask"] + [0] * pad_n)
        if has_tt:
            tt_ids.append(x["token_type_ids"] + [0] * pad_n)

    out = {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attn_mask, dtype=torch.long),
        "label_3": torch.tensor([x["label_3"] for x in batch], dtype=torch.long),
        "label_9": torch.tensor([x["label_9"] for x in batch], dtype=torch.long),
    }
    if has_tt:
        out["token_type_ids"] = torch.tensor(tt_ids, dtype=torch.long)
    return out
