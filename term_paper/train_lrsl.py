"""
LRSL (Huang et al., Findings of EMNLP 2024) 复现与面向问答回避检测的改进版 I-LRSL：
严格防数据泄漏设计：
- 采用与上游完全一致的 5 折 StratifiedGroupKFold(URL) 划分；
- 每一折 k 仅用其余 4 折的训练样本与 OOF 混淆负例构造三元组 (t, p, n_k)，以 Multiple Negatives
  Ranking Loss (MNRL, Eq. 4-6) 微调独立 Text Embedding 模型 (默认 BAAI/bge-base-en-v1.5)；
- 对第 k 折验证样本严格用第 k 折微调的嵌入模型计算文本-标签余弦相似度（彻底零泄漏！），
  对官方测试集取 5 折微调嵌入模型相似度的均值。

支持完整对比两套语义重排范式：
1. 原版 LRSL (Vanilla LRSL, EMNLP 2024):
   - 仅使用 3 类基础标签文本；
   - 仅使用 Top-k Logits 方差阈值 sigma^2_mis (Eq. 7) 自动检测困难样本；
   - 乘积重排 R_s = D_s * softmax(v_s) (Eq. 10)。
2. 改进版 I-LRSL (Hierarchical & Uncertainty-Aware LRSL):
   - 语义空间升级：利用 9 类官方回避策略定义 + 3 类丰富描述构建双层语义空间，通过层级聚合得到
     更精细的 3 类语义相似度得分 D_s^{hier}；
   - 检难准则升级（回应原文 Limitations）：融合「归一化预测熵 H(p) + (1 - Top1/Top2 概率间隔) +
     9->3 层级 JS 分歧度」作为综合不确定性得分 U(x)，既捕获低置信犹豫样本，也捕获高置信但粗细粒度矛盾样本；
   - 融合公式升级：温度缩放对数线性融合 log p_new = (1-alpha)*log(p) + alpha*log(softmax(D_s/tau))，
     检难分位数 q、权重 alpha 与温度 tau 全部仅在 5 折 OOF 上自动搜索，绝不偷看测试集。
"""

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_cosine_schedule_with_warmup

from term_paper.eval_helpers import compute_metrics_compat as compute_metrics
from src.utils import get_project_root, save_json, set_seed, setup_hf_mirror
from term_paper.data_hierarchical import (
    CLARITY_LABELS,
    CLARITY_LABEL_TEXT_BASIC,
    CLARITY_LABEL_TEXT_RICH,
    EVASION_LABEL_TEXT_RICH,
    EVASION_TO_CLARITY_ID,
    load_qevasion_kfold,
)


def format_qa_for_embed(question: str, answer: str, max_chars: int = 1600) -> str:
    """将问答对格式化为语义嵌入输入，超长回答保留首尾避免丢失核心表态。"""
    a = answer.strip()
    if len(a) > max_chars:
        half = max_chars // 2
        a = a[:half] + " ... " + a[-half:]
    return f"Question: {question.strip()}\nAnswer: {a}"


class TripletMNRLDataset(Dataset):
    """依据 LRSL §3.1 (Eq. 1-3) 构造 (文本 t, 真实语义标签 p, 混淆负标签列表 n_k)。"""

    def __init__(self, texts: List[str], pos_texts: List[str], neg_texts_list: List[List[str]]):
        self.texts = texts
        self.pos_texts = pos_texts
        self.neg_texts_list = neg_texts_list

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int):
        return self.texts[idx], self.pos_texts[idx], self.neg_texts_list[idx]


class BiEncoderTextEmbedding(nn.Module):
    """独立 Text Embedding 模块（BGE / RoBERTa 均适用，L2 归一化余弦相似度）。"""

    def __init__(self, model_name: str):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(model_name).float()
        self.is_bge = "bge" in model_name.lower()

    def encode_batch(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        if self.is_bge:
            emb = out.last_hidden_state[:, 0, :]
        else:
            mask = attention_mask.unsqueeze(-1).float()
            emb = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1e-6)
        return F.normalize(emb.float(), p=2, dim=-1)


@torch.no_grad()
def encode_texts(model: BiEncoderTextEmbedding, tokenizer, texts: List[str], device: torch.device,
                 max_length: int = 384, batch_size: int = 32, use_amp: bool = True, amp_dtype=torch.bfloat16) -> np.ndarray:
    model.eval()
    embs = []
    for i in range(0, len(texts), batch_size):
        chunk = texts[i: i + batch_size]
        enc = tokenizer(chunk, padding=True, truncation=True, max_length=max_length, return_tensors="pt")
        input_ids = enc["input_ids"].to(device, non_blocking=True)
        attention_mask = enc["attention_mask"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            e = model.encode_batch(input_ids, attention_mask)
        embs.append(e.cpu().numpy())
    return np.concatenate(embs, axis=0)


def mine_triplets_from_logits(
    texts: List[str],
    y_true: np.ndarray,
    logits: np.ndarray,
    label_text_map: Dict[int, str],
    top_k_neg: int = 2,
) -> Tuple[List[str], List[str], List[List[str]]]:
    """严格按 LRSL Eq. (2)-(3) 屏蔽真实类 logit，挖取 Top-k 最易混淆负标签构建三元组。"""
    n_classes = len(label_text_map)
    k = min(top_k_neg, n_classes - 1)
    t_list, p_list, n_list = [], [], []
    for text, yt, z in zip(texts, y_true, logits):
        if yt < 0 or yt >= n_classes:
            continue
        masked = z.copy().astype(np.float64)
        masked[yt] = -1e9
        neg_ids = np.argsort(-masked)[:k]
        t_list.append(text)
        p_list.append(label_text_map[int(yt)])
        n_list.append([label_text_map[int(nid)] for nid in neg_ids])
    return t_list, p_list, n_list


def finetune_text_embedding_mnrl(
    model_name: str,
    tokenizer,
    texts_tr: List[str],
    pos_tr: List[str],
    negs_tr: List[List[str]],
    device: torch.device,
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 2e-5,
    max_length: int = 384,
    temperature: float = 0.05,
    seed: int = 42,
) -> BiEncoderTextEmbedding:
    """按 LRSL Eq. (4)-(6) 使用 MNRL 损失微调独立 Text Embedding 模型。"""
    set_seed(seed)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    model = BiEncoderTextEmbedding(model_name).to(device)
    ds = TripletMNRLDataset(texts_tr, pos_tr, negs_tr)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, collate_fn=lambda b: b)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = len(loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    for _ in range(epochs):
        model.train()
        for batch in loader:
            q_texts = [x[0] for x in batch]
            p_texts = [x[1] for x in batch]
            # 展平每个样本的 k 个混淆负标签
            k = len(batch[0][2])
            n_texts = [nt for x in batch for nt in x[2]]

            enc_q = tokenizer(q_texts, padding=True, truncation=True, max_length=max_length, return_tensors="pt").to(device)
            enc_p = tokenizer(p_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
            enc_n = tokenizer(n_texts, padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                eq = model.encode_batch(enc_q["input_ids"], enc_q["attention_mask"])         # (B, D)
                ep = model.encode_batch(enc_p["input_ids"], enc_p["attention_mask"])         # (B, D)
                en = model.encode_batch(enc_n["input_ids"], enc_n["attention_mask"]).view(len(batch), k, -1)  # (B, k, D)

                # LRSL Eq. (4)-(6): L_Pos = exp(Sim(TE(t), TE(p))/tau), L_Neg = sum exp(Sim(TE(t), TE(n_i))/tau)
                sim_pos = (eq * ep).sum(dim=-1, keepdim=True) / temperature                  # (B, 1)
                sim_neg = torch.bmm(en, eq.unsqueeze(-1)).squeeze(-1) / temperature          # (B, k)
                logits_mnrl = torch.cat([sim_pos, sim_neg], dim=1)                           # (B, 1+k)
                targets = torch.zeros(len(batch), dtype=torch.long, device=device)
                loss = F.cross_entropy(logits_mnrl, targets)

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
            scheduler.step()

    return model


def compute_kfold_semantic_similarities(
    full_train,
    test_df,
    oof_logits_3: np.ndarray,
    oof_logits_9: np.ndarray,
    embed_model_name: str,
    device: torch.device,
    out_dir: Path,
    seed: int = 42,
    epochs: int = 3,
    batch_size: int = 16,
) -> Dict[str, np.ndarray]:
    """
    严格 5 折折内微调，产出零泄漏的 OOF 与 Test 语义相似度矩阵：
    - sim3_basic: 原版 LRSL (3 类简洁描述)
    - sim3_rich : 改进版 I-LRSL (3 类丰富描述)
    - sim9_rich : 改进版 I-LRSL (9 类回避策略语义描述，可层级聚合为 3 类语义分数)
    """
    cache_path = out_dir / "lrsl_semantic_sims.npz"
    if cache_path.exists():
        print(f"[断点续训] 读取已缓存 LRSL 语义相似度矩阵: {cache_path}")
        return dict(np.load(cache_path))

    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    tokenizer = AutoTokenizer.from_pretrained(embed_model_name)

    tr_texts = [format_qa_for_embed(q, a) for q, a in zip(full_train["text_a"], full_train["text_b"])]
    te_texts = [format_qa_for_embed(q, a) for q, a in zip(test_df["text_a"], test_df["text_b"])]
    folds = full_train["fold"].values
    y3 = full_train["label"].values
    y9 = full_train["evasion_id"].values
    n_splits = int(folds.max()) + 1

    # 1. 零微调基线相似度（供 LRSL Table 3 同款消融：w/o fine-tune）
    print("[LRSL] 计算未微调 Text Embedding 基线相似度（用于消融对照 w/o fine-tune）...")
    base_te = BiEncoderTextEmbedding(embed_model_name).to(device)
    lbl3_basic_list = [CLARITY_LABEL_TEXT_BASIC[i] for i in range(3)]
    lbl3_rich_list = [CLARITY_LABEL_TEXT_RICH[i] for i in range(3)]
    lbl9_rich_list = [EVASION_LABEL_TEXT_RICH[i] for i in range(9)]

    oof_e_raw = encode_texts(base_te, tokenizer, tr_texts, device, use_amp=use_amp, amp_dtype=amp_dtype)
    te_e_raw = encode_texts(base_te, tokenizer, te_texts, device, use_amp=use_amp, amp_dtype=amp_dtype)
    l3_raw_e = encode_texts(base_te, tokenizer, lbl3_basic_list, device, max_length=128, use_amp=use_amp, amp_dtype=amp_dtype)
    oof_sim3_nofinetune = oof_e_raw @ l3_raw_e.T
    test_sim3_nofinetune = te_e_raw @ l3_raw_e.T
    del base_te
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 2. 5 折严格折内 MNRL 微调 — 原版 LRSL (3 类基础描述)
    oof_sim3_basic = np.zeros((len(full_train), 3), dtype=np.float32)
    test_sim3_basic_list = []

    # 3. 5 折严格折内 MNRL 微调 — 改进版 I-LRSL (9 类回避策略 + 3 类丰富描述联合三元组)
    oof_sim3_rich = np.zeros((len(full_train), 3), dtype=np.float32)
    oof_sim9_rich = np.zeros((len(full_train), 9), dtype=np.float32)
    test_sim3_rich_list = []
    test_sim9_rich_list = []

    t0 = time.time()
    for f in range(n_splits):
        val_idx = np.where(folds == f)[0]
        tr_idx = np.where(folds != f)[0]
        tr_t = [tr_texts[i] for i in tr_idx]
        va_t = [tr_texts[i] for i in val_idx]

        # (A) 原版 LRSL 3 类三元组微调
        q3, p3, n3 = mine_triplets_from_logits(tr_t, y3[tr_idx], oof_logits_3[tr_idx], CLARITY_LABEL_TEXT_BASIC, top_k_neg=2)
        m_basic = finetune_text_embedding_mnrl(
            embed_model_name, tokenizer, q3, p3, n3, device,
            epochs=epochs, batch_size=batch_size, seed=seed + f,
        )
        e_va = encode_texts(m_basic, tokenizer, va_t, device, use_amp=use_amp, amp_dtype=amp_dtype)
        e_te = encode_texts(m_basic, tokenizer, te_texts, device, use_amp=use_amp, amp_dtype=amp_dtype)
        e_l3b = encode_texts(m_basic, tokenizer, lbl3_basic_list, device, max_length=128, use_amp=use_amp, amp_dtype=amp_dtype)
        oof_sim3_basic[val_idx] = e_va @ e_l3b.T
        test_sim3_basic_list.append(e_te @ e_l3b.T)
        del m_basic
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        # (B) 改进版 I-LRSL：联合 9 类细粒度混淆三元组（Top-2 混淆负类）+ 3 类丰富描述三元组
        q3r, p3r, n3r = mine_triplets_from_logits(tr_t, y3[tr_idx], oof_logits_3[tr_idx], CLARITY_LABEL_TEXT_RICH, top_k_neg=2)
        if oof_logits_9 is not None:
            q9r, p9r, n9r = mine_triplets_from_logits(tr_t, y9[tr_idx], oof_logits_9[tr_idx], EVASION_LABEL_TEXT_RICH, top_k_neg=2)
            q_all = q3r + q9r
            p_all = p3r + p9r
            n_all = n3r + n9r
        else:
            q_all, p_all, n_all = q3r, p3r, n3r

        m_rich = finetune_text_embedding_mnrl(
            embed_model_name, tokenizer, q_all, p_all, n_all, device,
            epochs=epochs, batch_size=batch_size, seed=seed + 100 + f,
        )
        e_va_r = encode_texts(m_rich, tokenizer, va_t, device, use_amp=use_amp, amp_dtype=amp_dtype)
        e_te_r = encode_texts(m_rich, tokenizer, te_texts, device, use_amp=use_amp, amp_dtype=amp_dtype)
        e_l3r = encode_texts(m_rich, tokenizer, lbl3_rich_list, device, max_length=128, use_amp=use_amp, amp_dtype=amp_dtype)
        e_l9r = encode_texts(m_rich, tokenizer, lbl9_rich_list, device, max_length=128, use_amp=use_amp, amp_dtype=amp_dtype)

        oof_sim3_rich[val_idx] = e_va_r @ e_l3r.T
        oof_sim9_rich[val_idx] = e_va_r @ e_l9r.T
        test_sim3_rich_list.append(e_te_r @ e_l3r.T)
        test_sim9_rich_list.append(e_te_r @ e_l9r.T)

        del m_rich
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        print(f"  [LRSL Fold {f}] 完成原版 + 改进版 MNRL 语义微调 | 累计耗时 {time.time()-t0:.1f}s")

    result = {
        "oof_sim3_nofinetune": oof_sim3_nofinetune.astype(np.float32),
        "test_sim3_nofinetune": test_sim3_nofinetune.astype(np.float32),
        "oof_sim3_basic": oof_sim3_basic.astype(np.float32),
        "test_sim3_basic": np.mean(test_sim3_basic_list, axis=0).astype(np.float32),
        "oof_sim3_rich": oof_sim3_rich.astype(np.float32),
        "test_sim3_rich": np.mean(test_sim3_rich_list, axis=0).astype(np.float32),
        "oof_sim9_rich": oof_sim9_rich.astype(np.float32),
        "test_sim9_rich": np.mean(test_sim9_rich_list, axis=0).astype(np.float32),
    }
    np.savez_compressed(cache_path, **result)
    print(f"[LRSL] 全部语义相似度矩阵已保存: {cache_path}")
    return result


def aggregate_sim9_to_3(sim9: np.ndarray, temp: float = 0.2) -> np.ndarray:
    """将 9 类细粒度语义相似度按父子归属聚合为 3 类语义得分（平滑 LogSumExp / Max 聚合）。"""
    out = np.zeros((sim9.shape[0], 3), dtype=np.float32)
    groups = {0: [0], 1: [1, 2, 3, 4, 5], 2: [6, 7, 8]}
    for cid, cols in groups.items():
        sub = sim9[:, cols]
        if len(cols) == 1:
            out[:, cid] = sub[:, 0]
        else:
            # 取每组中最匹配的子类（软 Max，避免单组子类多造成偏置）
            m = np.max(sub, axis=1, keepdims=True)
            lse = m.squeeze(-1) + temp * np.log(np.mean(np.exp((sub - m) / temp), axis=1))
            out[:, cid] = lse
    return out


def apply_vanilla_lrsl(
    oof_logits: np.ndarray,
    oof_probs: np.ndarray,
    oof_sim3: np.ndarray,
    y_oof: np.ndarray,
    test_logits: np.ndarray,
    test_probs: np.ndarray,
    test_sim3: np.ndarray,
) -> Dict:
    """
    严格按 EMNLP 2024 原文 Eq. (7) 与 Eq. (10) 执行原版 LRSL：
    - 误分样本集合 M 的 Top-3 Logits 平均方差 sigma^2_mis 作为自动阈值；
    - 仅对 Var(z) < sigma^2_mis 的困难样本计算 R_s = max(D_s, 0.01) * softmax(v_s)。
    """
    oof_preds_orig = np.argmax(oof_probs, axis=1)
    mis_mask = oof_preds_orig != y_oof
    oof_vars = np.var(oof_logits, axis=1)
    sigma2_mis = float(np.mean(oof_vars[mis_mask])) if mis_mask.any() else float(np.median(oof_vars))

    oof_hard_mask = oof_vars < sigma2_mis
    test_vars = np.var(test_logits, axis=1)
    test_hard_mask = test_vars < sigma2_mis

    # Eq. (10): R_s = D_s * softmax(v_s)（非负截断保证概率合法性）
    oof_rerank_probs = oof_probs.copy()
    ds_oof = np.clip(oof_sim3, 1e-4, None)
    r_oof = ds_oof * oof_probs
    r_oof = r_oof / np.sum(r_oof, axis=1, keepdims=True)
    oof_rerank_probs[oof_hard_mask] = r_oof[oof_hard_mask]

    test_rerank_probs = test_probs.copy()
    ds_te = np.clip(test_sim3, 1e-4, None)
    r_te = ds_te * test_probs
    r_te = r_te / np.sum(r_te, axis=1, keepdims=True)
    test_rerank_probs[test_hard_mask] = r_te[test_hard_mask]

    return {
        "sigma2_mis": sigma2_mis,
        "oof_hard_mask": oof_hard_mask,
        "test_hard_mask": test_hard_mask,
        "oof_probs": oof_rerank_probs,
        "test_probs": test_rerank_probs,
    }


def compute_uncertainty_score(probs_3: np.ndarray, probs_9_to_3: np.ndarray = None) -> np.ndarray:
    """
    改进版 I-LRSL 联合不确定性指标 U(x) ∈ [0, 1]：
    融合三项互补信号（弥补原文仅用 Top-k 方差漏掉高置信矛盾样本的局限）：
    1. 归一化预测熵 H(p) / log(3)
    2. 1 - (Top1 - Top2) 概率间隔
    3. 粗细粒度层级 JS 分歧度 D_JS(p_3 || p_{9->3})（如存在 9 类头）
    """
    p = np.clip(probs_3, 1e-7, 1.0)
    entropy = -np.sum(p * np.log(p), axis=1) / np.log(3.0)
    sorted_p = np.sort(p, axis=1)
    inv_margin = 1.0 - (sorted_p[:, -1] - sorted_p[:, -2])

    if probs_9_to_3 is not None:
        q = np.clip(probs_9_to_3, 1e-7, 1.0)
        m = 0.5 * (p + q)
        js = 0.5 * np.sum(p * np.log(p / m), axis=1) + 0.5 * np.sum(q * np.log(q / m), axis=1)
        js_norm = np.clip(js / np.log(2.0), 0.0, 1.0)
        return 0.45 * entropy + 0.35 * inv_margin + 0.20 * js_norm
    return 0.55 * entropy + 0.45 * inv_margin


def apply_improved_lrsl(
    oof_probs: np.ndarray,
    oof_p9_to_3: np.ndarray,
    oof_sim3_rich: np.ndarray,
    oof_sim9_rich: np.ndarray,
    y_oof: np.ndarray,
    test_probs: np.ndarray,
    test_p9_to_3: np.ndarray,
    test_sim3_rich: np.ndarray,
    test_sim9_rich: np.ndarray,
) -> Dict:
    """
    改进版 I-LRSL：
    1. 融合 3 类丰富描述相似度与 9->3 层级聚合相似度；
    2. 采用综合不确定性得分 U(x)（预测熵 + 概率间隔 + 9->3 层级 JS 分歧度）自动检测困难样本；
    3. 仅在 5 折 OOF 上网格搜索最优 (beta, tau, alpha, u_thresh)，应用至测试集（绝不偷看测试集）。
    """
    oof_u = compute_uncertainty_score(oof_probs, oof_p9_to_3)
    test_u = compute_uncertainty_score(test_probs, test_p9_to_3)

    oof_sim9_agg = aggregate_sim9_to_3(oof_sim9_rich)
    test_sim9_agg = aggregate_sim9_to_3(test_sim9_rich)

    # 在 OOF 上搜索最优超参
    best_cfg = {"beta": 0.5, "tau": 0.15, "alpha": 0.2, "q_ratio": 0.4, "u_thresh": 0.3}
    best_oof_f1 = compute_metrics(y_oof, np.argmax(oof_probs, axis=1), CLARITY_LABELS)["macro_f1"]
    best_oof_probs = oof_probs.copy()

    log_p_oof = np.log(np.clip(oof_probs, 1e-7, 1.0))

    for beta in (0.0, 0.4, 0.7, 1.0):
        sim_comb = (1.0 - beta) * oof_sim3_rich + beta * oof_sim9_agg
        for tau in (0.08, 0.12, 0.20, 0.35):
            # Softmax 语义概率视图
            s_shift = (sim_comb - np.max(sim_comb, axis=1, keepdims=True)) / tau
            p_sem = np.exp(s_shift) / np.sum(np.exp(s_shift), axis=1, keepdims=True)
            log_p_sem = np.log(np.clip(p_sem, 1e-7, 1.0))
            for alpha in (0.08, 0.15, 0.25, 0.35, 0.45):
                blended_log = (1.0 - alpha) * log_p_oof + alpha * log_p_sem
                b_shift = blended_log - np.max(blended_log, axis=1, keepdims=True)
                p_blend = np.exp(b_shift) / np.sum(np.exp(b_shift), axis=1, keepdims=True)
                for q_ratio in (0.20, 0.30, 0.40, 0.50, 0.65, 1.0):
                    thresh = float(np.quantile(oof_u, 1.0 - q_ratio)) if q_ratio < 1.0 else -1.0
                    hard_m = oof_u >= thresh
                    cand = oof_probs.copy()
                    cand[hard_m] = p_blend[hard_m]
                    f1 = compute_metrics(y_oof, np.argmax(cand, axis=1), CLARITY_LABELS)["macro_f1"]
                    if f1 > best_oof_f1 + 1e-6:
                        best_oof_f1 = f1
                        best_oof_probs = cand
                        best_cfg = {
                            "beta": float(beta),
                            "tau": float(tau),
                            "alpha": float(alpha),
                            "q_ratio": float(q_ratio),
                            "u_thresh": float(thresh),
                        }

    # 将 OOF 锁定参数零改动应用于测试集
    sim_te = (1.0 - best_cfg["beta"]) * test_sim3_rich + best_cfg["beta"] * test_sim9_agg
    s_shift_te = (sim_te - np.max(sim_te, axis=1, keepdims=True)) / best_cfg["tau"]
    p_sem_te = np.exp(s_shift_te) / np.sum(np.exp(s_shift_te), axis=1, keepdims=True)
    log_p_te = np.log(np.clip(test_probs, 1e-7, 1.0))
    blended_te_log = (1.0 - best_cfg["alpha"]) * log_p_te + best_cfg["alpha"] * np.log(np.clip(p_sem_te, 1e-7, 1.0))
    bt_shift = blended_te_log - np.max(blended_te_log, axis=1, keepdims=True)
    p_blend_te = np.exp(bt_shift) / np.sum(np.exp(bt_shift), axis=1, keepdims=True)

    test_hard_mask = test_u >= best_cfg["u_thresh"]
    oof_hard_mask = oof_u >= best_cfg["u_thresh"]
    test_rerank_probs = test_probs.copy()
    test_rerank_probs[test_hard_mask] = p_blend_te[test_hard_mask]

    return {
        "best_cfg_from_oof": best_cfg,
        "oof_uncertainty": oof_u,
        "test_uncertainty": test_u,
        "oof_hard_mask": oof_hard_mask,
        "test_hard_mask": test_hard_mask,
        "oof_probs": best_oof_probs,
        "test_probs": test_rerank_probs,
    }


def main():
    parser = argparse.ArgumentParser(description="5-Fold Leak-Free LRSL & Improved-LRSL Training")
    parser.add_argument("--source_exp", type=str, default="deberta_v3_base_hier512", help="用于挖掘三元组的基础实验名")
    parser.add_argument("--embed_model", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--config", type=str, default="configs/qevasion.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_mirror", action="store_true")
    parser.add_argument("--out_root", type=str, default="outputs_term_paper")
    args = parser.parse_args()

    setup_hf_mirror(force_mirror=args.use_mirror)
    root = get_project_root()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    full_train, test_df = load_qevasion_kfold(str(root / args.config), n_splits=5, seed=args.seed, use_mirror=args.use_mirror)
    src_bundle = np.load(root / args.out_root / "kfold" / args.source_exp / "summary_bundle.npz")
    oof_l3 = src_bundle["oof_logits_3"]
    oof_l9 = src_bundle["oof_logits_9"] if "oof_logits_9" in src_bundle else None

    lrsl_dir = root / args.out_root / "lrsl"
    lrsl_dir.mkdir(parents=True, exist_ok=True)
    compute_kfold_semantic_similarities(
        full_train, test_df, oof_l3, oof_l9,
        embed_model_name=args.embed_model,
        device=device,
        out_dir=lrsl_dir,
        seed=args.seed,
        epochs=args.epochs,
        batch_size=args.batch_size,
    )


if __name__ == "__main__":
    main()
