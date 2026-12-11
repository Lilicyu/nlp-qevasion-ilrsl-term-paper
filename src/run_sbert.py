"""
冻结预训练句向量基线 (Bi-Encoder: Sentence-Transformer + 句对交互特征 + 逻辑回归)：
设计思路：
  相比 TF-IDF 只看字面词频，使用预训练句向量模型 (默认 BAAI/bge-small-en-v1.5 或 all-MiniLM-L6-v2)
  分别将问题 (text_a) 与回答 (text_b) 编码为稠密语义向量 u 和 v，然后构造经典句对交互特征：
      feature = [u, v, |u - v|, u * v, cosine_similarity(u, v)]
  最后接标准化与平衡权重逻辑回归。
  优点：不需要更新大模型参数，速度快，且能清晰展示“双塔冻结表示”与“交叉注意力端到端微调”的性能差距。
"""

import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from src.adapter import TextPairAdapter
from src.metrics import evaluate_and_export
from src.utils import get_project_root, set_seed, setup_hf_mirror


def build_interaction_features(model: SentenceTransformer, df: pd.DataFrame, batch_size: int = 64) -> np.ndarray:
    """分别编码 text_a 和 text_b，并拼接 [u, v, |u-v|, u*v, cos(u,v)] 交互特征。"""
    u = model.encode(df["text_a"].tolist(), batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    v = model.encode(df["text_b"].tolist(), batch_size=batch_size, show_progress_bar=True, normalize_embeddings=True)
    abs_diff = np.abs(u - v)
    elem_prod = u * v
    cos_sim = np.sum(u * v, axis=1, keepdims=True)
    return np.hstack([u, v, abs_diff, elem_prod, cos_sim])


def main():
    parser = argparse.ArgumentParser(description="运行 Sentence-Transformer 冻结句向量基线")
    parser.add_argument("--config", type=str, default="configs/qevasion.yaml")
    parser.add_argument("--model_name", type=str, default="sentence-transformers/all-MiniLM-L6-v2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--mirror", action="store_true")
    parser.add_argument("--run_name", type=str, default=None)
    args = parser.parse_args()

    set_seed(args.seed)
    setup_hf_mirror(force_mirror=args.mirror)
    root = get_project_root()
    out_dir = root / "outputs"

    adapter = TextPairAdapter(root / args.config)
    tr_df, va_df, te_df, _ = adapter.load(seed=args.seed, use_mirror=args.mirror)
    full_tr_df = pd.concat([tr_df, va_df], ignore_index=True)

    run_name = args.run_name or f"{adapter.task_name}_sbert_lr"
    print(f"\n>>> 开始运行冻结预训练表示基线: {run_name} ({args.model_name})")
    t0 = time.time()

    st_model = SentenceTransformer(args.model_name)
    X_tr = build_interaction_features(st_model, full_tr_df, batch_size=args.batch_size)
    X_te = build_interaction_features(st_model, te_df, batch_size=args.batch_size)

    scaler = StandardScaler()
    X_tr = scaler.fit_transform(X_tr)
    X_te = scaler.transform(X_te)

    clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=3000, random_state=args.seed)
    clf.fit(X_tr, full_tr_df["label"].values)

    y_pred = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    elapsed = round(time.time() - t0, 2)

    metrics = evaluate_and_export(
        model_name=run_name,
        df=te_df,
        y_pred=y_pred,
        probs=probs,
        id2label=adapter.id2label,
        out_dir=out_dir,
        extra_meta={
            "model_type": "Frozen Sentence-Transformer (Bi-Encoder) + Interaction Features + LR",
            "backbone": args.model_name,
            "feature_dim": int(X_tr.shape[1]),
            "seed": args.seed,
            "elapsed_sec": elapsed,
        },
        plot_title=f"Confusion Matrix: {run_name}",
    )
    print(
        f"[{run_name}] 完成！耗时 {elapsed}s | "
        f"Accuracy={metrics['accuracy']:.4f} | Macro-F1={metrics['macro_f1']:.4f}"
    )


if __name__ == "__main__":
    main()
