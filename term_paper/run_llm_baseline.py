"""
开源指令大语言模型 (Qwen2.5-3B-Instruct) 零样本 / 少样本提示词对照基线 + LRSL 语义纠偏验证：
- 在 A10 (24 GB) 上使用原生 BF16 直接加载，无需 bitsandbytes 量化依赖，308 条测试集仅需约 30 秒；
- 通过单步前向提取选项 token ("A", "B", "C") 的精确 logits 与 Softmax 概率分布，既保证 100% 确定性
  输出（无生成格式解析失败风险），又能无缝接入 LRSL 语义重排，直接复现 EMNLP 2024 LRSL 原文中
  “小参数语义嵌入纠偏大语言模型”的核心结论！
"""

import argparse
import gc
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from src.utils import get_project_root, save_json, setup_hf_mirror
from term_paper.eval_helpers import compute_metrics_compat as compute_metrics
from term_paper.eval_helpers import export_eval_bundle as evaluate_and_export
from term_paper.data_hierarchical import CLARITY_LABELS, load_qevasion_kfold

SYSTEM_PROMPT = (
    "You are an expert discourse analyst classifying response clarity in political press conferences.\n"
    "Given a journalist's Question and the politician's Answer, classify the response into exactly one option:\n"
    "A: Clear Reply — The answer directly, explicitly, and unambiguously provides the requested information.\n"
    "B: Ambivalent Reply — The answer is indirect, vague, partial, general, dodging, or deflecting.\n"
    "C: Clear Non-Reply — The speaker explicitly declines to answer, claims ignorance, or asks for clarification.\n"
    "Respond with ONLY a single letter: A, B, or C."
)

FEW_SHOT_EXAMPLES = [
    (
        "Did you speak with the Prime Minister about the trade tariff today?",
        "Yes, I spoke with him this morning for twenty minutes and we agreed to pause the tariff increase until June.",
        "A",
    ),
    (
        "Will you commit to cutting the federal deficit by 20 percent next year?",
        "Well, our administration has always cared deeply about fiscal responsibility and growing the economy for hardworking families across every state.",
        "B",
    ),
    (
        "Can you confirm whether the agency briefed you on the intelligence memo last week?",
        "I have not seen that report and I am not going to comment on intelligence matters.",
        "C",
    ),
]


def build_prompt(tokenizer, question: str, answer: str, few_shot: bool = False, max_ans_chars: int = 1800) -> str:
    ans = answer.strip()
    if len(ans) > max_ans_chars:
        half = max_ans_chars // 2
        ans = ans[:half] + " ... " + ans[-half:]

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if few_shot:
        for fq, fa, fl in FEW_SHOT_EXAMPLES:
            messages.append({"role": "user", "content": f"Question: {fq}\nAnswer: {fa}\nClassification (A/B/C):"})
            messages.append({"role": "assistant", "content": fl})
    messages.append({"role": "user", "content": f"Question: {question.strip()}\nAnswer: {ans}\nClassification (A/B/C):"})

    if hasattr(tokenizer, "apply_chat_template"):
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return "\n\n".join(f"{m['role'].upper()}: {m['content']}" for m in messages) + "\nASSISTANT:"


def _resolve_option_token_ids(tokenizer) -> List[int]:
    ids = []
    for ch in ("A", "B", "C"):
        toks = tokenizer.encode(ch, add_special_tokens=False)
        ids.append(toks[-1])
    return ids


@torch.no_grad()
def score_llm_dataset(
    model,
    tokenizer,
    df,
    device: torch.device,
    few_shot: bool = False,
    max_length: int = 1024,
) -> Tuple[np.ndarray, np.ndarray]:
    opt_ids = _resolve_option_token_ids(tokenizer)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16

    logits_out = []
    for q, a in zip(df["text_a"].tolist(), df["text_b"].tolist()):
        prompt = build_prompt(tokenizer, q, a, few_shot=few_shot)
        enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_length).to(device)
        with torch.amp.autocast("cuda", enabled=use_amp, dtype=amp_dtype):
            out = model(**enc)
        last_logits = out.logits[0, -1, opt_ids].float().cpu().numpy()
        logits_out.append(last_logits)

    logits = np.stack(logits_out, axis=0).astype(np.float32)
    sh = logits - np.max(logits, axis=1, keepdims=True)
    probs = np.exp(sh) / np.sum(np.exp(sh), axis=1, keepdims=True)
    return logits, probs


def main():
    parser = argparse.ArgumentParser(description="Qwen2.5-3B-Instruct Zero-shot & 3-shot Baseline + LRSL")
    parser.add_argument("--model_name", type=str, default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--config", type=str, default="configs/qevasion.yaml")
    parser.add_argument("--out_root", type=str, default="outputs_term_paper")
    parser.add_argument("--use_mirror", action="store_true")
    args = parser.parse_args()

    setup_hf_mirror(force_mirror=args.use_mirror)
    root = get_project_root()
    out_dir = root / args.out_root / "llm_baseline"
    out_dir.mkdir(parents=True, exist_ok=True)
    done_json = out_dir / "llm_baseline_summary.json"
    if done_json.exists():
        print(f"[断点续训] 跳过已完成 LLM 对照基线: {done_json}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    _, test_df = load_qevasion_kfold(str(root / args.config), n_splits=5, seed=42, use_mirror=args.use_mirror)
    y_test = test_df["label"].values

    print(f"=== 加载指令大模型对照基线: {args.model_name} (Device={device}) ===")
    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    model = AutoModelForCausalLM.from_pretrained(args.model_name, torch_dtype=dtype).to(device)
    model.eval()

    results = {"model_name": args.model_name}
    lrsl_path = root / args.out_root / "lrsl" / "lrsl_semantic_sims.npz"
    lrsl_sims = dict(np.load(lrsl_path)) if lrsl_path.exists() else None

    for mode_name, is_fs in [("zero_shot", False), ("few_shot_3", True)]:
        tm0 = time.time()
        logits, probs = score_llm_dataset(model, tokenizer, test_df, device, few_shot=is_fs)
        m = evaluate_and_export(
            df_test=test_df,
            y_true=y_test,
            y_pred=np.argmax(probs, axis=1),
            probs=probs,
            label_names=CLARITY_LABELS,
            pred_csv_path=out_dir / f"qwen3b_{mode_name}_test.csv",
            metric_json_path=out_dir / f"qwen3b_{mode_name}_metrics.json",
            extra_meta={"model_name": args.model_name, "mode": mode_name, "elapsed_sec": round(time.time() - tm0, 1)},
        )
        rec = {"origin_test": m}

        # 如果已有训好的 LRSL 语义相似度矩阵，直接验证“小嵌入 (BGE-base) 纠偏大模型 (Qwen2.5-3B)”！
        if lrsl_sims is not None:
            sim3_rich = lrsl_sims["test_sim3_rich"]
            sim3_basic = lrsl_sims["test_sim3_basic"]
            # 使用统一固定对数线性融合 (alpha=0.35, tau=0.15) 与原版乘积融合检验零调参纠偏效果
            ds = np.clip(sim3_basic, 1e-4, None)
            p_van = ds * probs
            p_van = p_van / p_van.sum(axis=1, keepdims=True)
            m_van = compute_metrics(y_test, np.argmax(p_van, axis=1), CLARITY_LABELS)

            s_sh = (sim3_rich - sim3_rich.max(axis=1, keepdims=True)) / 0.15
            p_sem = np.exp(s_sh) / np.sum(np.exp(s_sh), axis=1, keepdims=True)
            log_bl = 0.65 * np.log(np.clip(probs, 1e-7, 1.0)) + 0.35 * np.log(np.clip(p_sem, 1e-7, 1.0))
            p_il = np.exp(log_bl - log_bl.max(axis=1, keepdims=True))
            p_il = p_il / p_il.sum(axis=1, keepdims=True)
            m_il = compute_metrics(y_test, np.argmax(p_il, axis=1), CLARITY_LABELS)

            rec["plus_vanilla_lrsl_test"] = m_van
            rec["plus_improved_lrsl_test"] = m_il
            print(
                f"  [{mode_name}] Origin Macro-F1={m['macro_f1']:.4f} (Acc={m['accuracy']:.4f}) "
                f"| +Vanilla-LRSL={m_van['macro_f1']:.4f} | +I-LRSL={m_il['macro_f1']:.4f}"
            )
        else:
            print(f"  [{mode_name}] Origin Macro-F1={m['macro_f1']:.4f} (Acc={m['accuracy']:.4f})")

        np.savez_compressed(out_dir / f"qwen3b_{mode_name}_logits.npz", test_logits=logits, test_probs=probs)
        results[mode_name] = rec

    results["total_elapsed_sec"] = round(time.time() - t0, 1)
    save_json(results, done_json)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
