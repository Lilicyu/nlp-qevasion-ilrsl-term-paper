"""
预训练句对编码器微调与跨场景迁移核心脚本 (Cloud GPU 核心模块)：
支持三大模式：
  1. baseline  : 标准句对微调（仅保留回答开头 only_second 截断、无类别加权）
  2. improved  : 改进微调方案：
                 ① Head+Tail 首尾截断（完整保留问题 + 回答开头 55% + 回答结尾 45%，减少长回答尾部表态丢失）
                 ② 平滑反频率类别加权交叉熵（提升 Clear Non-Reply 少数类召回率，防止向多数类坍塌）
                 ③ 分层学习率 Warmup + 余弦退火 + 按验证集 Macro-F1 自动早停并保存最佳检查点
                 ④ 支持多随机种子运行（汇报 Mean ± Std，验证实验稳定性）
  3. zero_shot : 加载在 QEvasion 上训好的改进微调模型权重，直接对 QNLI 进行跨场景零样本语义投影评估，
                 用于严格量化“标签空间偏移”对直接迁移的影响。
此外内置 --train_ratio 参数，后续做期末大作业 QNLI 数据效率验证 (10%/30%/100%) 可直接复用。
"""

import argparse
import math
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    get_cosine_schedule_with_warmup,
)

from src.adapter import TextPairAdapter
from src.metrics import compute_metrics, evaluate_and_export
from src.utils import get_project_root, save_json, set_seed, setup_hf_mirror


class TextPairDataset(Dataset):
    """支持标准截断与 Head+Tail 首尾截断的文本对数据集。"""

    def __init__(
        self,
        df: pd.DataFrame,
        tokenizer,
        max_length: int = 384,
        head_tail: bool = True,
        head_ratio: float = 0.55,
    ):
        self.texts_a = df["text_a"].tolist()
        self.texts_b = df["text_b"].tolist()
        self.labels = df["label"].values.astype(int)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.head_tail = head_tail
        self.head_ratio = head_ratio

    def __len__(self) -> int:
        return len(self.labels)

    def _encode_head_tail(self, text_a: str, text_b: str) -> Dict[str, List[int]]:
        """
        核心改进：Head + Tail 首尾截断编码。
        策略：
        - 预留 3 个特殊 token ([CLS], [SEP], [SEP])；
        - 问题 (text_a) 优先完整保留（最多占用 max_length 的 35%，防止异常超长问题挤占回答）；
        - 回答 (text_b) 若超出剩余预算，保留前 55% token + 后 45% token，既保留开篇响应又保留结尾立场！
        """
        q_ids = self.tokenizer.encode(text_a, add_special_tokens=False)
        a_ids = self.tokenizer.encode(text_b, add_special_tokens=False)

        max_q = int(self.max_length * 0.35)
        if len(q_ids) > max_q:
            q_ids = q_ids[:max_q]

        # 通用句对拼接：[CLS] q_ids [SEP] a_ids [SEP]，兼容 transformers 4.x / 5.x
        cls_id = self.tokenizer.cls_token_id
        sep_id = self.tokenizer.sep_token_id
        pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        budget_a = max(16, self.max_length - len(q_ids) - 3)
        if len(a_ids) > budget_a:
            head_len = int(budget_a * self.head_ratio)
            tail_len = budget_a - head_len
            a_ids = a_ids[:head_len] + (a_ids[-tail_len:] if tail_len > 0 else [])

        input_ids = [cls_id] + q_ids + [sep_id] + a_ids + [sep_id]
        token_type_ids = [0] * (len(q_ids) + 2) + [1] * (len(a_ids) + 1)
        attention_mask = [1] * len(input_ids)

        pad_len = self.max_length - len(input_ids)
        if pad_len > 0:
            input_ids += [pad_id] * pad_len
            token_type_ids += [0] * pad_len
            attention_mask += [0] * pad_len

        return {
            "input_ids": input_ids[: self.max_length],
            "attention_mask": attention_mask[: self.max_length],
            "token_type_ids": token_type_ids[: self.max_length],
        }

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        text_a = self.texts_a[idx]
        text_b = self.texts_b[idx]

        if self.head_tail:
            enc = self._encode_head_tail(text_a, text_b)
        else:
            enc = self.tokenizer(
                text_a,
                text_b,
                truncation="only_second",
                max_length=self.max_length,
                padding="max_length",
                return_token_type_ids=True,
            )

        item = {
            "input_ids": torch.tensor(enc["input_ids"], dtype=torch.long),
            "attention_mask": torch.tensor(enc["attention_mask"], dtype=torch.long),
            "labels": torch.tensor(self.labels[idx], dtype=torch.long),
        }
        if "token_type_ids" in enc:
            item["token_type_ids"] = torch.tensor(enc["token_type_ids"], dtype=torch.long)
        return item


def compute_smoothed_class_weights(labels: np.ndarray, num_labels: int, power: float = 0.65) -> torch.Tensor:
    """
    计算平滑反频率类别权重：w_c = (N / (K * N_c)) ** power
    power=0.65 比 power=1.0 更稳健，能够有效拉升少数类召回率，同时避免过度牺牲 Precision。
    """
    counts = np.bincount(labels, minlength=num_labels).astype(float)
    counts = np.maximum(counts, 1.0)
    raw_weights = len(labels) / (num_labels * counts)
    smooth_weights = np.power(raw_weights, power)
    smooth_weights = smooth_weights / smooth_weights.mean()
    return torch.tensor(smooth_weights, dtype=torch.float)


@torch.no_grad()
def predict_loader(model, loader, device, use_amp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """在验证集或测试集上推理，返回预测类别与 Softmax 概率矩阵。"""
    model.eval()
    all_logits = []
    for batch in loader:
        inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
            outputs = model(**inputs)
        all_logits.append(outputs.logits.float().cpu().numpy())
    logits = np.concatenate(all_logits, axis=0)
    # 数值稳定 Softmax
    logits_shift = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(logits_shift) / np.sum(np.exp(logits_shift), axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    return preds, probs


def load_tokenizer_safe(model_name: str):
    """安全加载分词器，规避 DeBERTa-v3 在部分环境下 fast tokenizer 转换异常。"""
    try:
        if "deberta-v3" in model_name.lower():
            return AutoTokenizer.from_pretrained(model_name, use_fast=False)
        return AutoTokenizer.from_pretrained(model_name, use_fast=True)
    except Exception:
        return AutoTokenizer.from_pretrained(model_name, use_fast=False)


def train_single_seed(
    args,
    adapter: TextPairAdapter,
    seed: int,
    run_name: str,
    save_ckpt_dir: Optional[Path] = None,
) -> Dict:
    """运行单次随机种子的完整训练、早停选择与测试集评估。"""
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # DeBERTa-v3 在 FP16 下易出现梯度溢出或与 GradScaler 冲突，强制采用 FP32 保证数值稳定
    use_amp = device.type == "cuda" and (not args.no_amp) and ("deberta-v3" not in args.model_name.lower())

    tr_df, va_df, te_df, meta = adapter.load(seed=seed, train_ratio=args.train_ratio, use_mirror=args.mirror)
    tokenizer = load_tokenizer_safe(args.model_name)

    use_head_tail = args.mode == "improved"
    tr_ds = TextPairDataset(tr_df, tokenizer, max_length=args.max_length, head_tail=use_head_tail)
    va_ds = TextPairDataset(va_df, tokenizer, max_length=args.max_length, head_tail=use_head_tail)
    te_ds = TextPairDataset(te_df, tokenizer, max_length=args.max_length, head_tail=use_head_tail)

    tr_loader = DataLoader(tr_ds, batch_size=args.batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))
    va_loader = DataLoader(va_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))
    te_loader = DataLoader(te_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=2, pin_memory=(device.type == "cuda"))

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=adapter.num_labels,
        torch_dtype=torch.float32,
    ).float().to(device)

    # 损失函数：improved 模式启用平滑反频率类别加权
    if args.mode == "improved" and adapter.num_labels > 2:
        class_weights = compute_smoothed_class_weights(tr_df["label"].values, adapter.num_labels, power=args.weight_power).to(device)
        criterion = nn.CrossEntropyLoss(weight=class_weights, label_smoothing=args.label_smoothing)
        weight_info = [round(float(x), 3) for x in class_weights.cpu().numpy()]
    else:
        criterion = nn.CrossEntropyLoss()
        weight_info = None

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    total_steps = math.ceil(len(tr_loader) / args.grad_accum) * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=int(total_steps * args.warmup_ratio),
        num_training_steps=total_steps,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val_f1 = -1.0
    best_epoch = 0
    best_state = None
    no_improve = 0
    history = []

    print(
        f"\n>>> 开始训练 [{run_name}] | seed={seed} | device={device} | "
        f"model={args.model_name} | mode={args.mode} | max_len={args.max_length} | "
        f"train={len(tr_df)}, val={len(va_df)}, test={len(te_df)}"
    )
    t0 = time.time()

    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        optimizer.zero_grad()

        pbar = tqdm(tr_loader, desc=f"Epoch {epoch}/{args.epochs}", leave=False)
        for step, batch in enumerate(pbar, start=1):
            labels = batch["labels"].to(device)
            inputs = {k: v.to(device) for k, v in batch.items() if k != "labels"}

            with torch.amp.autocast("cuda", enabled=use_amp):
                outputs = model(**inputs)
                loss = criterion(outputs.logits, labels) / args.grad_accum

            scaler.scale(loss).backward()
            total_loss += loss.item() * args.grad_accum

            if step % args.grad_accum == 0 or step == len(tr_loader):
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

        avg_loss = round(total_loss / max(len(tr_loader), 1), 4)
        val_preds, _ = predict_loader(model, va_loader, device, use_amp=use_amp)
        val_metrics = compute_metrics(va_df["label"].values, val_preds, adapter.id2label)
        val_f1 = val_metrics["macro_f1"]
        val_acc = val_metrics["accuracy"]

        history.append({"epoch": epoch, "train_loss": avg_loss, "val_accuracy": val_acc, "val_macro_f1": val_f1})
        print(f"  Epoch {epoch:02d} | train_loss={avg_loss:.4f} | val_acc={val_acc:.4f} | val_macro_f1={val_f1:.4f}")

        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= args.patience:
                print(f"  早停触发 (patience={args.patience})，回滚至最佳第 {best_epoch} 轮 (val_macro_f1={best_val_f1:.4f})")
                break

    elapsed = round(time.time() - t0, 2)
    if best_state is not None:
        model.load_state_dict(best_state)

    if save_ckpt_dir is not None:
        save_ckpt_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_ckpt_dir)
        tokenizer.save_pretrained(save_ckpt_dir)
        print(f"  最佳模型检查点已保存至: {save_ckpt_dir}")

    # 在官方测试集上进行最终评估
    test_preds, test_probs = predict_loader(model, te_loader, device, use_amp=use_amp)
    out_dir = get_project_root() / "outputs"
    metrics = evaluate_and_export(
        model_name=run_name,
        df=te_df,
        y_pred=test_preds,
        probs=test_probs,
        id2label=adapter.id2label,
        out_dir=out_dir,
        extra_meta={
            "model_type": f"Transformer Fine-Tuning ({args.mode})",
            "backbone": args.model_name,
            "task_name": adapter.task_name,
            "mode": args.mode,
            "head_tail_truncation": use_head_tail,
            "max_length": args.max_length,
            "learning_rate": args.lr,
            "batch_size": args.batch_size * args.grad_accum,
            "planned_epochs": args.epochs,
            "best_epoch": best_epoch,
            "best_val_macro_f1": best_val_f1,
            "class_weights": weight_info,
            "label_smoothing": args.label_smoothing if args.mode == "improved" else 0.0,
            "train_ratio": args.train_ratio,
            "seed": seed,
            "elapsed_sec": elapsed,
            "history": history,
        },
        plot_title=f"Confusion Matrix: {run_name}",
    )
    print(
        f"==> [{run_name}] 测试集结果: Accuracy={metrics['accuracy']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f} | 耗时={elapsed}s"
    )
    return metrics


def run_zero_shot_transfer(args, adapter: TextPairAdapter) -> Dict:
    """
    直接迁移实验 (Zero-Shot Transfer)：
    加载在 QEvasion (3分类: 0=Clear Reply, 1=Ambivalent, 2=Clear Non-Reply) 上训好的模型，
    直接对 QNLI (2分类: 0=Contains Answer, 1=No Answer) 进行推理，通过概率投影决策：
      P(Contains Answer) 对应 Clear Reply 倾向，P(No Answer) 对应非清晰回答倾向。
    为确保分析严谨，输出“比较 P(Clear Reply) vs P(Clear Non-Reply)”的主映射结果。
    """
    set_seed(args.seeds[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp

    _, _, te_df, _ = adapter.load(seed=args.seeds[0], use_mirror=args.mirror)
    ckpt_dir = Path(args.source_checkpoint)
    tokenizer = load_tokenizer_safe(str(ckpt_dir))
    model = AutoModelForSequenceClassification.from_pretrained(ckpt_dir, torch_dtype=torch.float32).float().to(device)

    te_ds = TextPairDataset(te_df, tokenizer, max_length=args.max_length, head_tail=True)
    te_loader = DataLoader(te_ds, batch_size=args.eval_batch_size, shuffle=False, num_workers=2)

    print(f"\n>>> 开始零样本直接迁移推理: {ckpt_dir} -> {adapter.task_name} (n={len(te_df)})")
    t0 = time.time()
    _, probs_3cls = predict_loader(model, te_loader, device, use_amp=use_amp)
    elapsed = round(time.time() - t0, 2)

    # 将源域 3 分类概率投影到目标域 2 分类：
    # 投影方案 A（主方案）：比较 P(Clear Reply) 与 P(Clear Non-Reply)，归一化为二分类概率
    p_pos = probs_3cls[:, 0]
    p_neg = probs_3cls[:, 2]
    denom = np.maximum(p_pos + p_neg, 1e-8)
    probs_2cls = np.stack([p_pos / denom, p_neg / denom], axis=1)
    y_pred = np.argmax(probs_2cls, axis=1)

    # 同时计算备选投影方案 B（严格标准：仅 Clear Reply 判为 Contains Answer，其余判为 No Answer）作对照记录
    y_pred_strict = np.where(probs_3cls[:, 0] >= (probs_3cls[:, 1] + probs_3cls[:, 2]), 0, 1)
    strict_metrics = compute_metrics(te_df["label"].values, y_pred_strict, adapter.id2label)

    run_name = args.run_name or f"{adapter.task_name}_zero_shot_from_qevasion"
    out_dir = get_project_root() / "outputs"
    metrics = evaluate_and_export(
        model_name=run_name,
        df=te_df,
        y_pred=y_pred,
        probs=probs_2cls,
        id2label=adapter.id2label,
        out_dir=out_dir,
        extra_meta={
            "model_type": "Zero-Shot Direct Transfer (QEvasion -> QNLI)",
            "source_checkpoint": str(ckpt_dir),
            "projection_rule": "Compare P(Clear Reply) vs P(Clear Non-Reply)",
            "alt_strict_projection_accuracy": strict_metrics["accuracy"],
            "alt_strict_projection_macro_f1": strict_metrics["macro_f1"],
            "elapsed_sec": elapsed,
        },
        plot_title="QNLI 直接迁移 (源模型 QEvasion 零样本投影)",
    )
    print(
        f"==> [{run_name}] 直接迁移结果: Accuracy={metrics['accuracy']:.4f} | "
        f"Macro-F1={metrics['macro_f1']:.4f} | 严格投影 Macro-F1={strict_metrics['macro_f1']:.4f}"
    )
    return metrics


def main():
    parser = argparse.ArgumentParser(description="预训练句对编码器微调与跨场景迁移")
    parser.add_argument("--config", type=str, default="configs/qevasion.yaml")
    parser.add_argument("--model_name", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--mode", type=str, choices=["baseline", "improved", "zero_shot"], default="improved")
    parser.add_argument("--max_length", type=int, default=384)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=32)
    parser.add_argument("--grad_accum", type=int, default=2, help="梯度累积步数，等效 batch=batch_size*grad_accum")
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--weight_power", type=float, default=0.65)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--train_ratio", type=float, default=1.0, help="训练集抽样比例，用于跨场景数据效率验证")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42])
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--save_ckpt", type=str, default=None, help="最佳检查点保存路径（供零样本迁移复用）")
    parser.add_argument("--source_checkpoint", type=str, default=None, help="zero_shot 模式下源模型路径")
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--no_amp", action="store_true")
    args = parser.parse_args()

    setup_hf_mirror(force_mirror=args.mirror)
    root = get_project_root()
    adapter = TextPairAdapter(root / args.config)

    if args.mode == "zero_shot":
        if not args.source_checkpoint:
            raise ValueError("zero_shot 模式必须提供 --source_checkpoint")
        run_zero_shot_transfer(args, adapter)
        return

    base_name = args.run_name or f"{adapter.task_name}_deberta_{args.mode}"
    seed_results = []
    for idx, sd in enumerate(args.seeds):
        rname = base_name if len(args.seeds) == 1 else f"{base_name}_seed{sd}"
        ckpt_dir = Path(args.save_ckpt) if (args.save_ckpt and idx == 0) else None
        m = train_single_seed(args, adapter, seed=sd, run_name=rname, save_ckpt_dir=ckpt_dir)
        seed_results.append({"seed": sd, "accuracy": m["accuracy"], "macro_f1": m["macro_f1"], "macro_p": m["macro_precision"], "macro_r": m["macro_recall"]})

    # 若运行了多随机种子，额外输出均值 ± 标准差汇总（高分实验规范）
    if len(args.seeds) > 1:
        accs = [r["accuracy"] for r in seed_results]
        f1s = [r["macro_f1"] for r in seed_results]
        summary = {
            "base_name": base_name,
            "seeds": args.seeds,
            "per_seed": seed_results,
            "accuracy_mean": round(float(np.mean(accs)), 4),
            "accuracy_std": round(float(np.std(accs)), 4),
            "macro_f1_mean": round(float(np.mean(f1s)), 4),
            "macro_f1_std": round(float(np.std(f1s)), 4),
        }
        save_json(summary, root / "outputs" / "metrics" / f"{base_name}_multiseed_summary.json")
        print(
            f"\n>>> 多随机种子汇总 ({len(args.seeds)} seeds): "
            f"Accuracy = {summary['accuracy_mean']:.4f} ± {summary['accuracy_std']:.4f} | "
            f"Macro-F1 = {summary['macro_f1_mean']:.4f} ± {summary['macro_f1_std']:.4f}"
        )


if __name__ == "__main__":
    main()
