"""
跨场景迁移数据效率验证 (QNLI 10% / 30% / 100% / 全量) + 跨场景 I-LRSL 语义重排对照：
严格保持与实验报告一致的 QNLI 适配器配置 (configs/qnli.yaml, 12,000 条分层迁移训练池，
官方 5,463 条验证集作统一测试集)，系统比较不同标注比例 (10%=1,020 / 30%=3,060 / 100%=10,200)
下的跨场景适配性能曲线，并测试在低资源 (10%) 下叠加 LRSL 语义标签重排的净增益。
"""

import argparse
import gc
import math
import time
from functools import partial
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from src.adapter import TextPairAdapter
from src.run_transformer import load_tokenizer_safe
from src.utils import get_project_root, save_json, set_seed, setup_hf_mirror
from term_paper.eval_helpers import compute_metrics_compat as compute_metrics
from term_paper.eval_helpers import export_eval_bundle as evaluate_and_export
from term_paper.data_hierarchical import QNLI_LABEL_TEXT_RICH
from term_paper.train_lrsl import BiEncoderTextEmbedding, encode_texts, finetune_text_embedding_mnrl, mine_triplets_from_logits


class SimpleQNLIDataset(torch.utils.data.Dataset):
    def __init__(self, df, tokenizer, max_length: int = 256):
        self.enc = tokenizer(
            df["text_a"].tolist(),
            df["text_b"].tolist(),
            truncation=True,
            max_length=max_length,
            padding=False,
        )
        self.labels = df["label"].values.astype(int)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.enc.items()}
        item["labels"] = int(self.labels[idx])
        return item


def qnli_collate(batch, pad_id: int = 0):
    max_len = max(len(x["input_ids"]) for x in batch)
    max_len = ((max_len + 7) // 8) * 8
    out = {}
    for key in batch[0].keys():
        if key == "labels":
            out["labels"] = torch.tensor([x["labels"] for x in batch], dtype=torch.long)
        else:
            pad_val = pad_id if key == "input_ids" else 0
            out[key] = torch.tensor([x[key] + [pad_val] * (max_len - len(x[key])) for x in batch], dtype=torch.long)
    return out


@torch.no_grad()
def predict_qnli(model, loader, device, use_amp: bool, amp_dtype):
    model.eval()
    logits_all = []
    for batch in loader:
        inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            out = model(**inputs)
        logits_all.append(out.logits.float().cpu().numpy())
    logits = np.concatenate(logits_all, axis=0)
    sh = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    return logits, probs


def run_one_ratio(ratio: float, args, root: Path, out_dir: Path, device: torch.device):
    tag = f"qnli_ratio_{int(round(ratio * 100)):03d}"
    metric_file = out_dir / f"{tag}_metrics.json"
    npz_file = out_dir / f"{tag}_preds.npz"
    if metric_file.exists() and npz_file.exists():
        print(f"[断点续训] 跳过已完成 {tag}")
        import json
        with open(metric_file, "r", encoding="utf-8") as f:
            return json.load(f), dict(np.load(npz_file))

    set_seed(args.seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    use_amp = device.type == "cuda" and ("deberta-v3" not in args.model_name.lower())
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    use_scaler = use_amp and (amp_dtype == torch.float16)

    adapter = TextPairAdapter(root / args.config)
    train_df, val_df, test_df, meta = adapter.load(seed=args.seed, train_ratio=ratio, use_mirror=args.use_mirror)
    label_names = [adapter.id2label[i] for i in range(adapter.num_labels)]

    tokenizer = load_tokenizer_safe(args.model_name)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    collate = partial(qnli_collate, pad_id=pad_id)

    tr_loader = DataLoader(SimpleQNLIDataset(train_df, tokenizer, args.max_length), batch_size=args.batch_size, shuffle=True, collate_fn=collate, num_workers=2)
    va_loader = DataLoader(SimpleQNLIDataset(val_df, tokenizer, args.max_length), batch_size=32, shuffle=False, collate_fn=collate, num_workers=2)
    te_loader = DataLoader(SimpleQNLIDataset(test_df, tokenizer, args.max_length), batch_size=32, shuffle=False, collate_fn=collate, num_workers=2)

    model = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).float().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    epochs = 3 if ratio <= 0.15 else 2
    total_steps = len(tr_loader) * epochs
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(total_steps * 0.1), total_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_f1 = -1.0
    best_state = None
    best_val_logits, best_val_probs = None, None
    t0 = time.time()

    for ep in range(1, epochs + 1):
        model.train()
        for batch in tr_loader:
            labels = batch["labels"].to(device, non_blocking=True)
            inputs = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
                out = model(**inputs)
                loss = F.cross_entropy(out.logits.float(), labels, label_smoothing=0.03)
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

        vl, vp = predict_qnli(model, va_loader, device, use_amp, amp_dtype)
        vf1 = compute_metrics(val_df["label"].values, np.argmax(vp, axis=1), label_names)["macro_f1"]
        if vf1 > best_val_f1:
            best_val_f1 = vf1
            best_val_logits, best_val_probs = vl, vp
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{tag}] Epoch {ep}/{epochs} | val_f1={vf1:.4f} | best={best_val_f1:.4f} | elapsed={time.time()-t0:.1f}s")

    model.load_state_dict(best_state)
    te_logits, te_probs = predict_qnli(model, te_loader, device, use_amp, amp_dtype)
    elapsed = time.time() - t0

    del model, optimizer, scheduler, best_state
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    te_metrics = evaluate_and_export(
        df_test=test_df,
        y_true=test_df["label"].values,
        y_pred=np.argmax(te_probs, axis=1),
        probs=te_probs,
        label_names=label_names,
        pred_csv_path=out_dir / f"{tag}_test_predictions.csv",
        metric_json_path=metric_file,
        extra_meta={
            "train_ratio": ratio,
            "train_size": len(train_df),
            "val_size": len(val_df),
            "test_size": len(test_df),
            "best_val_macro_f1": round(float(best_val_f1), 4),
            "elapsed_sec": round(float(elapsed), 1),
        },
    )

    # 在低资源 10% 上补充跨场景 LRSL 语义重排验证
    lrsl_bonus = None
    if abs(ratio - 0.10) < 1e-4:
        print("  [QNLI 10% + LRSL] 微调轻量语义嵌入并验证低资源跨场景语义重排...")
        emb_tok = AutoTokenizer.from_pretrained(args.embed_model)
        tr_t = [f"Question: {q}\nSentence: {s}" for q, s in zip(train_df["text_a"], train_df["text_b"])]
        va_t = [f"Question: {q}\nSentence: {s}" for q, s in zip(val_df["text_a"], val_df["text_b"])]
        te_t = [f"Question: {q}\nSentence: {s}" for q, s in zip(test_df["text_a"], test_df["text_b"])]
        # 二分类中另一类即唯一混淆负标签
        q_l, p_l, n_l = [], [], []
        for txt, yt in zip(tr_t, train_df["label"].values):
            q_l.append(txt)
            p_l.append(QNLI_LABEL_TEXT_RICH[int(yt)])
            n_l.append([QNLI_LABEL_TEXT_RICH[1 - int(yt)]])

        te_model = finetune_text_embedding_mnrl(
            args.embed_model, emb_tok, q_l, p_l, n_l, device,
            epochs=2, batch_size=16, max_length=256, seed=args.seed,
        )
        lbl_texts = [QNLI_LABEL_TEXT_RICH[0], QNLI_LABEL_TEXT_RICH[1]]
        e_va = encode_texts(te_model, emb_tok, va_t, device, max_length=256, use_amp=use_amp, amp_dtype=amp_dtype)
        e_te = encode_texts(te_model, emb_tok, te_t, device, max_length=256, use_amp=use_amp, amp_dtype=amp_dtype)
        e_lbl = encode_texts(te_model, emb_tok, lbl_texts, device, max_length=128, use_amp=use_amp, amp_dtype=amp_dtype)
        sim_va = e_va @ e_lbl.T
        sim_te = e_te @ e_lbl.T

        # 仅在验证集寻优不确定性分位与对数线性权重
        va_ent = -np.sum(np.clip(best_val_probs, 1e-7, 1.0) * np.log(np.clip(best_val_probs, 1e-7, 1.0)), axis=1) / np.log(2.0)
        te_ent = -np.sum(np.clip(te_probs, 1e-7, 1.0) * np.log(np.clip(te_probs, 1e-7, 1.0)), axis=1) / np.log(2.0)
        best_q, best_a, best_tau = 0.3, 0.15, 0.15
        best_vf1_r = best_val_f1
        for tau in (0.10, 0.15, 0.25):
            sv = (sim_va - sim_va.max(axis=1, keepdims=True)) / tau
            psv = np.exp(sv) / np.sum(np.exp(sv), axis=1, keepdims=True)
            for a in (0.10, 0.20, 0.30):
                bl = (1 - a) * np.log(np.clip(best_val_probs, 1e-7, 1.0)) + a * np.log(np.clip(psv, 1e-7, 1.0))
                bl = np.exp(bl - bl.max(axis=1, keepdims=True))
                bl = bl / bl.sum(axis=1, keepdims=True)
                for q in (0.20, 0.35, 0.50):
                    th = float(np.quantile(va_ent, 1.0 - q))
                    cand = best_val_probs.copy()
                    cand[va_ent >= th] = bl[va_ent >= th]
                    f1 = compute_metrics(val_df["label"].values, np.argmax(cand, axis=1), label_names)["macro_f1"]
                    if f1 > best_vf1_r + 1e-5:
                        best_vf1_r, best_q, best_a, best_tau = f1, q, a, tau

        th_te = float(np.quantile(va_ent, 1.0 - best_q))
        st = (sim_te - sim_te.max(axis=1, keepdims=True)) / best_tau
        pst = np.exp(st) / np.sum(np.exp(st), axis=1, keepdims=True)
        bl_te = (1 - best_a) * np.log(np.clip(te_probs, 1e-7, 1.0)) + best_a * np.log(np.clip(pst, 1e-7, 1.0))
        bl_te = np.exp(bl_te - bl_te.max(axis=1, keepdims=True))
        bl_te = bl_te / bl_te.sum(axis=1, keepdims=True)
        te_rerank = te_probs.copy()
        hm_te = te_ent >= th_te
        te_rerank[hm_te] = bl_te[hm_te]

        m_re = compute_metrics(test_df["label"].values, np.argmax(te_rerank, axis=1), label_names)
        m_hard_orig = compute_metrics(test_df["label"].values[hm_te], np.argmax(te_probs[hm_te], axis=1), label_names)
        m_hard_re = compute_metrics(test_df["label"].values[hm_te], np.argmax(te_rerank[hm_te], axis=1), label_names)
        lrsl_bonus = {
            "val_selected_cfg": {"q": best_q, "alpha": best_a, "tau": best_tau},
            "full_test_origin_f1": te_metrics["macro_f1"],
            "full_test_ilrsl_f1": m_re["macro_f1"],
            "full_test_ilrsl_acc": m_re["accuracy"],
            "hard_count": int(hm_te.sum()),
            "hard_origin_f1": m_hard_orig["macro_f1"],
            "hard_ilrsl_f1": m_hard_re["macro_f1"],
        }
        te_metrics["cross_scenario_ilrsl"] = lrsl_bonus
        save_json(te_metrics, metric_file)
        del te_model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    np.savez_compressed(npz_file, val_logits=best_val_logits, val_probs=best_val_probs, test_logits=te_logits, test_probs=te_probs)
    print(f"=== 完成 {tag}: train={len(train_df)} | Test Acc={te_metrics['accuracy']:.4f} | Macro-F1={te_metrics['macro_f1']:.4f} ===")
    return te_metrics, {"test_probs": te_probs}


def main():
    parser = argparse.ArgumentParser(description="QNLI Data Efficiency Curve (10% / 30% / 100%)")
    parser.add_argument("--config", type=str, default="configs/qnli.yaml")
    parser.add_argument("--model_name", type=str, default="microsoft/deberta-v3-base")
    parser.add_argument("--embed_model", type=str, default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.10, 0.30, 1.00])
    parser.add_argument("--max_length", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--use_mirror", action="store_true")
    parser.add_argument("--out_root", type=str, default="outputs_term_paper")
    args = parser.parse_args()

    setup_hf_mirror(force_mirror=args.use_mirror)
    root = get_project_root()
    out_dir = root / args.out_root / "qnli_efficiency"
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    curve = []
    for r in args.ratios:
        m, _ = run_one_ratio(r, args, root, out_dir, device)
        curve.append({
            "train_ratio": r,
            "train_size": m["meta"]["train_size"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "elapsed_sec": m["meta"]["elapsed_sec"],
            "cross_scenario_ilrsl": m.get("cross_scenario_ilrsl"),
        })

    # 额外补充官方全量 QNLI 训练池 (104,743 条，85% 训练 = 89,031 条) 上限点，兼顾数据效率曲线与全量 SOTA 对比
    full_tag_json = out_dir / "qnli_full_104k_metrics.json"
    if not full_tag_json.exists():
        print("\n=== 补充运行 QNLI 官方全量上限点 (104,743 pool) ===")
        adapter_full = TextPairAdapter(root / args.config)
        adapter_full.cfg["train_sample_size"] = None
        set_seed(args.seed)
        if device.type == "cuda":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        use_amp = device.type == "cuda" and ("deberta-v3" not in args.model_name.lower())
        amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
        tr_f, va_f, te_f, _ = adapter_full.load(seed=args.seed, train_ratio=1.0, use_mirror=args.use_mirror)
        label_names = [adapter_full.id2label[i] for i in range(adapter_full.num_labels)]
        tok = load_tokenizer_safe(args.model_name)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
        col = partial(qnli_collate, pad_id=pad_id)
        tr_ld = DataLoader(SimpleQNLIDataset(tr_f, tok, 192), batch_size=32, shuffle=True, collate_fn=col, num_workers=2)
        va_ld = DataLoader(SimpleQNLIDataset(va_f, tok, 192), batch_size=64, shuffle=False, collate_fn=col, num_workers=2)
        te_ld = DataLoader(SimpleQNLIDataset(te_f, tok, 192), batch_size=64, shuffle=False, collate_fn=col, num_workers=2)
        mdl = AutoModelForSequenceClassification.from_pretrained(args.model_name, num_labels=2).float().to(device)
        opt = torch.optim.AdamW(mdl.parameters(), lr=2e-5, weight_decay=0.01)
        tot = len(tr_ld) * 2
        sch = get_cosine_schedule_with_warmup(opt, int(tot * 0.08), tot)
        best_vf, best_st = -1.0, None
        tf0 = time.time()
        for ep in range(1, 3):
            mdl.train()
            for batch in tr_ld:
                lbs = batch["labels"].to(device, non_blocking=True)
                inps = {k: v.to(device, non_blocking=True) for k, v in batch.items() if k != "labels"}
                opt.zero_grad(set_to_none=True)
                out = mdl(**inps)
                loss = F.cross_entropy(out.logits.float(), lbs, label_smoothing=0.02)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.0)
                opt.step()
                sch.step()
            _, vpf = predict_qnli(mdl, va_ld, device, use_amp, amp_dtype)
            vf = compute_metrics(va_f["label"].values, np.argmax(vpf, axis=1), label_names)["macro_f1"]
            if vf > best_vf:
                best_vf = vf
                best_st = {k: v.detach().cpu().clone() for k, v in mdl.state_dict().items()}
            print(f"  [qnli_full_104k] Epoch {ep}/2 | val_f1={vf:.4f} | elapsed={time.time()-tf0:.1f}s")
        mdl.load_state_dict(best_st)
        _, tpf = predict_qnli(mdl, te_ld, device, use_amp, amp_dtype)
        mf = evaluate_and_export(
            df_test=te_f, y_true=te_f["label"].values, y_pred=np.argmax(tpf, axis=1), probs=tpf,
            label_names=label_names, pred_csv_path=out_dir / "qnli_full_104k_test_predictions.csv",
            metric_json_path=full_tag_json,
            extra_meta={"train_ratio": "full_104k", "train_size": len(tr_f), "elapsed_sec": round(time.time() - tf0, 1)},
        )
        del mdl, opt, sch, best_st
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    else:
        import json
        mf = json.load(open(full_tag_json, encoding="utf-8"))

    curve.append({
        "train_ratio": "full_104k",
        "train_size": mf["meta"]["train_size"],
        "accuracy": mf["accuracy"],
        "macro_f1": mf["macro_f1"],
        "elapsed_sec": mf["meta"]["elapsed_sec"],
        "cross_scenario_ilrsl": None,
    })

    save_json({"model_name": args.model_name, "curve": curve}, out_dir / "qnli_efficiency_summary.json")
    print("\n=== QNLI 数据效率曲线汇总 ===")
    for row in curve:
        r_str = f"{row['train_ratio']*100:5.1f}%" if isinstance(row["train_ratio"], float) else str(row["train_ratio"])
        print(f"  ratio={r_str:9s} (n={row['train_size']:5d}) -> Acc={row['accuracy']:.4f} | Macro-F1={row['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
