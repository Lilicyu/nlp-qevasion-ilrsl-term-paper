"""
通用 5 折 StratifiedGroupKFold(URL) 断点续训引擎：
- 自动检测 A10 等 Ampere+ 显卡并启用原生 BF16（彻底避免 DeBERTa-v3-large 在 FP16 下的溢出）；
  若为 T4 等显卡则自动回退 FP16 + GradScaler；
- 支持主干与分类头分离学习率、每 0.5 epoch 精细验证早停；
- 每跑完 1 折立刻保存 fold_{k}.npz（OOF/Test 的 3 类与 9 类 logits），中途断线重跑自动跳过已完成折；
- 5 折全部完成后自动在 OOF 上计算 9->3 层级耦合权重 gamma（绝不偷看测试集），输出完整指标 JSON 与预测 CSV。
"""

import argparse
import gc
import math
import time
from functools import partial
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import get_cosine_schedule_with_warmup

from src.run_transformer import compute_smoothed_class_weights, load_tokenizer_safe
from src.utils import get_project_root, save_json, set_seed, setup_hf_mirror
from term_paper.eval_helpers import compute_metrics_compat as compute_metrics
from term_paper.eval_helpers import export_eval_bundle as evaluate_and_export
from term_paper.data_hierarchical import (
    CLARITY_LABELS,
    EVASION_LABELS,
    HierarchicalTextPairDataset,
    dynamic_collate_fn,
    get_rollup_matrix,
    load_qevasion_kfold,
)
from term_paper.model_hierarchical import HierarchicalClarityModel


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exps = np.exp(shifted)
    return exps / np.sum(exps, axis=1, keepdims=True)


def _select_amp_dtype(device: torch.device, model_name: str = "") -> Tuple[bool, torch.dtype]:
    if device.type != "cuda":
        return False, torch.float32
    # 启用 Ampere+ (A10/L40) TF32 硬件加速：既具备 FP32 级动态范围零 NaN，又接近半精度速度
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    # DeBERTa-v3 在 transformers 5.x 的 bf16/fp16 autocast 下易发生相对位置注意力溢出 NaN，强制走 TF32/FP32
    if "deberta-v3" in model_name.lower():
        return False, torch.float32
    if torch.cuda.is_bf16_supported():
        return True, torch.bfloat16
    return True, torch.float16


@torch.no_grad()
def predict_model(model, loader, device: torch.device, use_amp: bool, amp_dtype: torch.dtype):
    model.eval()
    l3_list, l9_list = [], []
    for batch in loader:
        inputs = {
            "input_ids": batch["input_ids"].to(device, non_blocking=True),
            "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
        }
        if "token_type_ids" in batch:
            inputs["token_type_ids"] = batch["token_type_ids"].to(device, non_blocking=True)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            out = model(**inputs)
        l3_list.append(out["logits_3"].float().cpu().numpy())
        if "logits_9" in out:
            l9_list.append(out["logits_9"].float().cpu().numpy())
    logits_3 = np.concatenate(l3_list, axis=0)
    logits_9 = np.concatenate(l9_list, axis=0) if l9_list else None
    return logits_3, logits_9


def optimize_gamma_on_oof(
    oof_p3: np.ndarray,
    oof_p9: Optional[np.ndarray],
    y_true: np.ndarray,
) -> Tuple[float, np.ndarray, float]:
    """仅在 5 折 OOF 上网格搜索最优 9->3 层级概率融合系数 gamma ∈ [0, 1]。"""
    if oof_p9 is None:
        preds = np.argmax(oof_p3, axis=1)
        f1 = compute_metrics(y_true, preds, CLARITY_LABELS)["macro_f1"]
        return 0.0, oof_p3, f1

    rollup = get_rollup_matrix()
    p9_to_3 = oof_p9 @ rollup
    best_g, best_f1 = 0.0, -1.0
    for g in np.linspace(0.0, 1.0, 41):
        blend = (1.0 - g) * oof_p3 + g * p9_to_3
        f1 = compute_metrics(y_true, np.argmax(blend, axis=1), CLARITY_LABELS)["macro_f1"]
        if f1 > best_f1:
            best_f1 = f1
            best_g = float(g)
    best_prob = (1.0 - best_g) * oof_p3 + best_g * p9_to_3
    return best_g, best_prob, float(best_f1)


def train_single_fold(
    fold: int,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    tokenizer,
    args,
    device: torch.device,
) -> Dict:
    set_seed(args.seed + fold)
    use_amp, amp_dtype = _select_amp_dtype(device, args.model_name)
    use_scaler = use_amp and (amp_dtype == torch.float16)

    tr_ds = HierarchicalTextPairDataset(
        train_df, tokenizer, max_length=args.max_length, truncation_mode=args.truncation_mode
    )
    va_ds = HierarchicalTextPairDataset(
        val_df, tokenizer, max_length=args.max_length, truncation_mode=args.truncation_mode
    )
    te_ds = HierarchicalTextPairDataset(
        test_df, tokenizer, max_length=args.max_length, truncation_mode=args.truncation_mode
    )

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = partial(dynamic_collate_fn, pad_token_id=pad_id)

    tr_loader = DataLoader(
        tr_ds, batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2, pin_memory=(device.type == "cuda")
    )
    va_loader = DataLoader(
        va_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=(device.type == "cuda")
    )
    te_loader = DataLoader(
        te_ds, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collate, num_workers=2, pin_memory=(device.type == "cuda")
    )

    model = HierarchicalClarityModel(
        model_name=args.model_name,
        use_hierarchical=not args.no_hier,
        lambda_fine=args.lambda_fine,
        lambda_kl=args.lambda_kl,
        label_smoothing=args.label_smoothing,
        gradient_checkpointing=args.grad_ckpt,
    ).to(device)

    cw_3 = compute_smoothed_class_weights(train_df["label"].values, 3, power=args.class_weight_power).to(device)
    valid_ev = train_df["evasion_id"].values[train_df["evasion_id"].values >= 0]
    cw_9 = compute_smoothed_class_weights(valid_ev, 9, power=0.45).to(device) if len(valid_ev) > 0 else None

    # 分离编码器主干与新初始化分类头学习率
    no_decay = ["bias", "LayerNorm.weight", "LayerNorm.bias"]
    encoder_params = list(model.encoder.named_parameters())
    head_params = [(n, p) for n, p in model.named_parameters() if not n.startswith("encoder.")]
    optimizer_grouped_parameters = [
        {"params": [p for n, p in encoder_params if not any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": args.weight_decay},
        {"params": [p for n, p in encoder_params if any(nd in n for nd in no_decay)], "lr": args.lr, "weight_decay": 0.0},
        {"params": [p for n, p in head_params if not any(nd in n for nd in no_decay)], "lr": args.lr * 5.0, "weight_decay": args.weight_decay},
        {"params": [p for n, p in head_params if any(nd in n for nd in no_decay)], "lr": args.lr * 5.0, "weight_decay": 0.0},
    ]

    optimizer = torch.optim.AdamW(optimizer_grouped_parameters)
    steps_per_epoch = math.ceil(len(tr_loader) / args.grad_accum)
    total_steps = steps_per_epoch * args.epochs
    scheduler = get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=int(total_steps * 0.1), num_training_steps=total_steps
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    eval_every = max(1, len(tr_loader) // 2)  # 每 0.5 epoch 精细验证一次
    best_val_f1 = -1.0
    best_val_l3, best_val_l9 = None, None
    best_state_cpu = None
    rollup = get_rollup_matrix()

    t0 = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        for step, batch in enumerate(tr_loader, 1):
            inputs = {
                "input_ids": batch["input_ids"].to(device, non_blocking=True),
                "attention_mask": batch["attention_mask"].to(device, non_blocking=True),
                "label_3": batch["label_3"].to(device, non_blocking=True),
                "label_9": batch["label_9"].to(device, non_blocking=True),
                "class_weights_3": cw_3,
                "class_weights_9": cw_9,
            }
            if "token_type_ids" in batch:
                inputs["token_type_ids"] = batch["token_type_ids"].to(device, non_blocking=True)

            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(**inputs)
                loss = out["loss"] / args.grad_accum

            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()

            running_loss += float(loss.item()) * args.grad_accum

            if step % args.grad_accum == 0 or step == len(tr_loader):
                if use_scaler:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

            if step % eval_every == 0 or step == len(tr_loader):
                vl3, vl9 = predict_model(model, va_loader, device, use_amp, amp_dtype)
                vp3 = _softmax_np(vl3)
                if vl9 is not None:
                    vp_eval = 0.7 * vp3 + 0.3 * (_softmax_np(vl9) @ rollup)
                else:
                    vp_eval = vp3
                val_f1 = compute_metrics(val_df["label"].values, np.argmax(vp_eval, axis=1), CLARITY_LABELS)["macro_f1"]
                if val_f1 > best_val_f1:
                    best_val_f1 = val_f1
                    best_val_l3 = vl3
                    best_val_l9 = vl9
                    best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.train()

        print(
            f"  [Fold {fold}] Epoch {epoch}/{args.epochs} | loss={running_loss/len(tr_loader):.4f} "
            f"| best_val_macro_f1={best_val_f1:.4f} | elapsed={time.time()-t0:.1f}s"
        )

    # 加载本折最佳权重在测试集上推理（不接触测试标签）
    model.load_state_dict(best_state_cpu)
    test_l3, test_l9 = predict_model(model, te_loader, device, use_amp, amp_dtype)

    elapsed = time.time() - t0
    # 释放显存
    del model, optimizer, scheduler, best_state_cpu
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "fold": fold,
        "val_logits_3": best_val_l3,
        "val_logits_9": best_val_l9,
        "test_logits_3": test_l3,
        "test_logits_9": test_l9,
        "best_val_f1": float(best_val_f1),
        "elapsed_sec": float(elapsed),
    }


def main():
    parser = argparse.ArgumentParser(description="5-Fold Hierarchical Clarity Training Engine")
    parser.add_argument("--exp_name", type=str, required=True, help="实验标识名，如 deberta_v3_large_hier512")
    parser.add_argument("--model_name", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--config", type=str, default="configs/qevasion.yaml")
    parser.add_argument("--n_splits", type=int, default=5)
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--truncation_mode", type=str, default="query_aware", choices=["query_aware", "head_tail"])
    parser.add_argument("--no_hier", action="store_true", help="关闭 9->3 层级多任务（用于消融对照）")
    parser.add_argument("--lambda_fine", type=float, default=0.45)
    parser.add_argument("--lambda_kl", type=float, default=0.25)
    parser.add_argument("--label_smoothing", type=float, default=0.05)
    parser.add_argument("--class_weight_power", type=float, default=0.55)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument("--eval_batch_size", type=int, default=16)
    parser.add_argument("--grad_accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--grad_ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_mirror", action="store_true")
    parser.add_argument("--out_root", type=str, default="outputs_term_paper")
    args = parser.parse_args()

    setup_hf_mirror(force_mirror=args.use_mirror)
    root = get_project_root()
    out_dir = root / args.out_root / "kfold" / args.exp_name
    out_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp, amp_dtype = _select_amp_dtype(device, args.model_name)
    print(f"=== 启动 5 折实验: {args.exp_name} ===")
    print(f"Device={device} | AMP={use_amp} ({amp_dtype}) | Model={args.model_name} | max_len={args.max_length} | mode={args.truncation_mode} | hier={not args.no_hier}")

    full_train, test_df = load_qevasion_kfold(str(root / args.config), n_splits=args.n_splits, seed=args.seed, use_mirror=args.use_mirror)
    tokenizer = load_tokenizer_safe(args.model_name)

    n_train = len(full_train)
    n_test = len(test_df)
    oof_logits_3 = np.zeros((n_train, 3), dtype=np.float32)
    oof_logits_9 = np.zeros((n_train, 9), dtype=np.float32) if not args.no_hier else None
    test_logits_3_folds = []
    test_logits_9_folds = []
    fold_stats = []

    for fold in range(args.n_splits):
        fold_npz = out_dir / f"fold_{fold}.npz"
        val_mask = full_train["fold"].values == fold
        train_df = full_train.loc[~val_mask].reset_index(drop=True)
        val_df = full_train.loc[val_mask].reset_index(drop=True)

        if fold_npz.exists():
            print(f"[断点续训] 跳过已完成 Fold {fold}: {fold_npz.name}")
            cached = np.load(fold_npz)
            vl3 = cached["val_logits_3"]
            tl3 = cached["test_logits_3"]
            vl9 = cached["val_logits_9"] if "val_logits_9" in cached else None
            tl9 = cached["test_logits_9"] if "test_logits_9" in cached else None
            val_f1 = float(cached["best_val_f1"])
            elapsed = float(cached["elapsed_sec"])
        else:
            res = train_single_fold(fold, train_df, val_df, test_df, tokenizer, args, device)
            vl3, vl9 = res["val_logits_3"], res["val_logits_9"]
            tl3, tl9 = res["test_logits_3"], res["test_logits_9"]
            val_f1, elapsed = res["best_val_f1"], res["elapsed_sec"]
            save_dict = {
                "val_logits_3": vl3,
                "test_logits_3": tl3,
                "best_val_f1": np.array(val_f1, dtype=np.float32),
                "elapsed_sec": np.array(elapsed, dtype=np.float32),
            }
            if vl9 is not None and tl9 is not None:
                save_dict["val_logits_9"] = vl9
                save_dict["test_logits_9"] = tl9
            np.savez_compressed(fold_npz, **save_dict)

        oof_logits_3[val_mask] = vl3
        if oof_logits_9 is not None and vl9 is not None:
            oof_logits_9[val_mask] = vl9
        test_logits_3_folds.append(tl3)
        if tl9 is not None:
            test_logits_9_folds.append(tl9)
        fold_stats.append({"fold": fold, "val_macro_f1": round(val_f1, 4), "elapsed_sec": round(elapsed, 1)})

    # 汇总 5 折 OOF 与测试集均值概率
    oof_p3 = _softmax_np(oof_logits_3)
    oof_p9 = _softmax_np(oof_logits_9) if oof_logits_9 is not None else None

    test_logits_3_mean = np.mean(test_logits_3_folds, axis=0)
    test_p3 = np.mean([_softmax_np(x) for x in test_logits_3_folds], axis=0)
    if test_logits_9_folds:
        test_logits_9_mean = np.mean(test_logits_9_folds, axis=0)
        test_p9 = np.mean([_softmax_np(x) for x in test_logits_9_folds], axis=0)
    else:
        test_logits_9_mean = None
        test_p9 = None

    # 仅在 OOF 上寻优 9->3 层级融合权重 gamma
    best_gamma, oof_p_coupled, oof_f1_coupled = optimize_gamma_on_oof(oof_p3, oof_p9, full_train["label"].values)
    rollup = get_rollup_matrix()
    test_p_coupled = (1.0 - best_gamma) * test_p3 + best_gamma * (test_p9 @ rollup) if test_p9 is not None else test_p3

    oof_m_p3 = compute_metrics(full_train["label"].values, np.argmax(oof_p3, axis=1), CLARITY_LABELS)
    oof_m_coupled = compute_metrics(full_train["label"].values, np.argmax(oof_p_coupled, axis=1), CLARITY_LABELS)
    test_m_p3 = compute_metrics(test_df["label"].values, np.argmax(test_p3, axis=1), CLARITY_LABELS)
    test_m_coupled = compute_metrics(test_df["label"].values, np.argmax(test_p_coupled, axis=1), CLARITY_LABELS)

    # 细粒度 9 类评估（OOF 全量 + 测试集有效投票样本）
    fine_summary = {}
    if oof_p9 is not None:
        valid_tr = full_train["evasion_id"].values >= 0
        oof_m9 = compute_metrics(full_train["evasion_id"].values[valid_tr], np.argmax(oof_p9[valid_tr], axis=1), EVASION_LABELS)
        # 粗细粒度一致性：主头 argmax 与 9->3 聚合 argmax 一致率
        oof_agree = float(np.mean(np.argmax(oof_p3, axis=1) == np.argmax(oof_p9 @ rollup, axis=1)))
        test_agree = float(np.mean(np.argmax(test_p3, axis=1) == np.argmax(test_p9 @ rollup, axis=1)))
        fine_summary = {
            "oof_evasion9_macro_f1": oof_m9["macro_f1"],
            "oof_evasion9_accuracy": oof_m9["accuracy"],
            "oof_evasion9_per_class": oof_m9["per_class"],
            "oof_coarse_fine_agreement": round(oof_agree, 4),
            "test_coarse_fine_agreement": round(test_agree, 4),
        }
        valid_te = test_df["evasion_id"].values >= 0
        if valid_te.sum() > 0:
            test_m9 = compute_metrics(test_df["evasion_id"].values[valid_te], np.argmax(test_p9[valid_te], axis=1), EVASION_LABELS)
            fine_summary["test_voted_evasion9_macro_f1"] = test_m9["macro_f1"]
            fine_summary["test_voted_evasion9_accuracy"] = test_m9["accuracy"]
            fine_summary["test_voted_evasion9_per_class"] = test_m9["per_class"]

    # 保存完整汇总包，供集成与 LRSL 模块直接使用
    bundle_dict = {
        "oof_logits_3": oof_logits_3,
        "oof_p3": oof_p3,
        "oof_p_coupled": oof_p_coupled,
        "test_logits_3": test_logits_3_mean,
        "test_p3": test_p3,
        "test_p_coupled": test_p_coupled,
        "best_gamma": np.array(best_gamma, dtype=np.float32),
        "y_oof": full_train["label"].values,
        "y_test": test_df["label"].values,
        "folds": full_train["fold"].values,
    }
    if oof_logits_9 is not None and test_logits_9_mean is not None:
        bundle_dict["oof_logits_9"] = oof_logits_9
        bundle_dict["oof_p9"] = oof_p9
        bundle_dict["test_logits_9"] = test_logits_9_mean
        bundle_dict["test_p9"] = test_p9
    np.savez_compressed(out_dir / "summary_bundle.npz", **bundle_dict)

    # 导出标准预测 CSV 与汇总 JSON
    summary = {
        "exp_name": args.exp_name,
        "model_name": args.model_name,
        "config": vars(args),
        "fold_stats": fold_stats,
        "best_gamma_from_oof": round(best_gamma, 4),
        "oof_metrics_head3": oof_m_p3,
        "oof_metrics_coupled": oof_m_coupled,
        "test_metrics_head3": test_m_p3,
        "test_metrics_coupled": test_m_coupled,
        "fine_grained_analysis": fine_summary,
    }
    save_json(summary, out_dir / "metrics.json")

    evaluate_and_export(
        df_test=test_df,
        y_true=test_df["label"].values,
        y_pred=np.argmax(test_p_coupled, axis=1),
        probs=test_p_coupled,
        label_names=CLARITY_LABELS,
        pred_csv_path=out_dir / "test_predictions.csv",
        metric_json_path=out_dir / "test_eval_export.json",
        extra_meta={"exp_name": args.exp_name, "best_gamma_from_oof": best_gamma},
    )

    print(
        f"=== 完成 {args.exp_name} ===\n"
        f"  OOF  head3   Macro-F1 = {oof_m_p3['macro_f1']:.4f} | coupled (gamma={best_gamma:.2f}) = {oof_m_coupled['macro_f1']:.4f}\n"
        f"  TEST head3   Macro-F1 = {test_m_p3['macro_f1']:.4f} | coupled (gamma={best_gamma:.2f}) = {test_m_coupled['macro_f1']:.4f} | Acc = {test_m_coupled['accuracy']:.4f}"
    )


if __name__ == "__main__":
    main()
