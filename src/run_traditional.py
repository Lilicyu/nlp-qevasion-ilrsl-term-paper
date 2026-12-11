"""
传统机器学习基线与系统消融实验模块（本地 CPU 几秒即可跑通）：
主任务 (QEvasion)：
  1. 多数类基线 (Majority Class) —— 揭示 Accuracy 虚高但 Macro-F1 极低的类别不平衡陷阱；
  2. TF-IDF + LR 主基线 ((1,2)-gram, class_weight="balanced", Q+A 拼接)；
  3. 消融实验 A：unigram (1,1) vs unigram+bigram (1,2)；
  4. 消融实验 B：去掉 class_weight（不加权）vs 启用 class_weight="balanced"；
  5. 消融实验 C：仅输入 Answer vs Question + Answer 联合拼接；
  6. 表面特征可解释性分析：导出逻辑回归给每个类别赋予最高权重的 Top-15 词汇；
迁移任务 (QNLI，复用完全相同的接口)：
  7. QNLI 多数类基线；
  8. QNLI 词袋直接迁移（冻结 QEvasion 词表，在 QNLI 上仅重训分类头）；
  9. QNLI 适配重训（在 QNLI 上重新拟合 TF-IDF + LR）。
"""

import argparse
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from src.adapter import TextPairAdapter
from src.metrics import evaluate_and_export
from src.utils import get_project_root, save_json, set_seed, setup_plot_style


def build_pair_text(df: pd.DataFrame, mode: str = "qa") -> list[str]:
    """将问题与回答按指定模式构造为输入字符串。"""
    if mode == "answer_only":
        return [f"[A] {b}" for b in df["text_b"]]
    return [f"[Q] {a} [SEP] [A] {b}" for a, b in zip(df["text_a"], df["text_b"])]


def run_tfidf_experiment(
    name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id2label: dict,
    out_dir: Path,
    ngram_range=(1, 2),
    class_weight="balanced",
    input_mode: str = "qa",
    max_features: int = 30000,
    seed: int = 42,
    extract_top_terms: bool = False,
):
    """运行单次 TF-IDF + 逻辑回归实验并导出完整结果。"""
    t0 = time.time()
    X_tr_txt = build_pair_text(train_df, mode=input_mode)
    X_te_txt = build_pair_text(test_df, mode=input_mode)

    vec = TfidfVectorizer(
        ngram_range=ngram_range,
        max_features=max_features,
        sublinear_tf=True,
        min_df=2,
        lowercase=True,
    )
    X_tr = vec.fit_transform(X_tr_txt)
    X_te = vec.transform(X_te_txt)

    clf = LogisticRegression(
        C=1.0,
        class_weight=class_weight,
        max_iter=2000,
        random_state=seed,
    )
    clf.fit(X_tr, train_df["label"].values)

    y_pred = clf.predict(X_te)
    probs = clf.predict_proba(X_te)
    elapsed = round(time.time() - t0, 2)

    extra_meta = {
        "model_type": "TF-IDF + LogisticRegression",
        "ngram_range": list(ngram_range),
        "class_weight": str(class_weight),
        "input_mode": input_mode,
        "vocab_size": int(len(vec.vocabulary_)),
        "max_features": max_features,
        "seed": seed,
        "elapsed_sec": elapsed,
    }
    metrics = evaluate_and_export(
        model_name=name,
        df=test_df,
        y_pred=y_pred,
        probs=probs,
        id2label=id2label,
        out_dir=out_dir,
        extra_meta=extra_meta,
        plot_title=f"Confusion Matrix: {name}",
    )

    top_terms = None
    if extract_top_terms:
        feat_names = np.array(vec.get_feature_names_out())
        top_terms = {}
        for idx, cls_id in enumerate(clf.classes_):
            coefs = clf.coef_[idx] if clf.coef_.shape[0] > 1 else clf.coef_[0]
            top_idx = np.argsort(coefs)[-15:][::-1]
            top_terms[id2label[int(cls_id)]] = [
                {"term": str(feat_names[i]), "weight": round(float(coefs[i]), 4)} for i in top_idx
            ]
        save_json(top_terms, out_dir / "analysis" / f"{name}_top_terms.json")

    return metrics, vec, clf


def plot_ablation_chart(rows: list[dict], out_path: Path) -> None:
    """绘制传统基线与消融实验的 Accuracy vs Macro-F1 对比柱状图。"""
    setup_plot_style()
    df = pd.DataFrame(rows)
    fig, ax = plt.subplots(figsize=(10.5, 5.0))

    x = np.arange(len(df))
    w = 0.35
    b1 = ax.bar(x - w / 2, df["accuracy"], w, label="Accuracy (辅助指标)", color="#8FAADC", edgecolor="white")
    b2 = ax.bar(x + w / 2, df["macro_f1"], w, label="Macro-F1 (主指标)", color="#2B5B84", edgecolor="white")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(df["label"], rotation=12, ha="right")
    ax.set_ylim(0, 0.85)
    ax.set_ylabel("评测分数")
    ax.set_title("QEvasion 传统基线与消融对比：Accuracy 与 Macro-F1 分化现象")
    ax.legend(frameon=True, facecolor="white")
    ax.grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="运行多数类与 TF-IDF + LR 基线及消融实验")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    root = get_project_root()
    out_dir = root / "outputs"

    # 1. 加载 QEvasion（使用完整官方训练集，与官方测试集保持严格一致）
    qe_adapter = TextPairAdapter(root / "configs" / "qevasion.yaml")
    qe_tr, qe_va, qe_te, _ = qe_adapter.load(seed=args.seed, use_mirror=args.mirror)
    qe_full_tr = pd.concat([qe_tr, qe_va], ignore_index=True)

    # --- 实验 0：多数类基线 ---
    maj_label = int(qe_full_tr["label"].value_counts().idxmax())
    y_pred_maj = np.full(len(qe_te), maj_label, dtype=int)
    probs_maj = np.zeros((len(qe_te), qe_adapter.num_labels))
    probs_maj[:, maj_label] = 1.0
    m_maj = evaluate_and_export(
        "qevasion_majority",
        qe_te,
        y_pred_maj,
        probs_maj,
        qe_adapter.id2label,
        out_dir,
        extra_meta={"model_type": "Majority Class Baseline", "majority_label": qe_adapter.id2label[maj_label], "seed": args.seed},
        plot_title="QEvasion 多数类基线 (Majority Class)",
    )

    # --- 实验 1：TF-IDF + LR 主基线 ((1,2)-gram, balanced, Q+A) ---
    m_main, qe_vec, _ = run_tfidf_experiment(
        "qevasion_tfidf_lr_main",
        qe_full_tr,
        qe_te,
        qe_adapter.id2label,
        out_dir,
        ngram_range=(1, 2),
        class_weight="balanced",
        input_mode="qa",
        seed=args.seed,
        extract_top_terms=True,
    )

    # --- 消融 A：Unigram (1,1) ---
    m_uni, _, _ = run_tfidf_experiment(
        "qevasion_tfidf_lr_unigram",
        qe_full_tr,
        qe_te,
        qe_adapter.id2label,
        out_dir,
        ngram_range=(1, 1),
        class_weight="balanced",
        input_mode="qa",
        seed=args.seed,
    )

    # --- 消融 B：去掉 class_weight ---
    m_noweight, _, _ = run_tfidf_experiment(
        "qevasion_tfidf_lr_no_weight",
        qe_full_tr,
        qe_te,
        qe_adapter.id2label,
        out_dir,
        ngram_range=(1, 2),
        class_weight=None,
        input_mode="qa",
        seed=args.seed,
    )

    # --- 消融 C：仅输入 Answer（不给 Question）---
    m_ans_only, _, _ = run_tfidf_experiment(
        "qevasion_tfidf_lr_answer_only",
        qe_full_tr,
        qe_te,
        qe_adapter.id2label,
        out_dir,
        ngram_range=(1, 2),
        class_weight="balanced",
        input_mode="answer_only",
        seed=args.seed,
    )

    summary_rows = [
        {"model": "qevasion_majority", "label": "多数类基线\n(Majority)", "accuracy": m_maj["accuracy"], "macro_p": m_maj["macro_precision"], "macro_r": m_maj["macro_recall"], "macro_f1": m_maj["macro_f1"]},
        {"model": "qevasion_tfidf_lr_no_weight", "label": "TF-IDF+LR\n(无类别加权)", "accuracy": m_noweight["accuracy"], "macro_p": m_noweight["macro_precision"], "macro_r": m_noweight["macro_recall"], "macro_f1": m_noweight["macro_f1"]},
        {"model": "qevasion_tfidf_lr_answer_only", "label": "TF-IDF+LR\n(仅输入回答)", "accuracy": m_ans_only["accuracy"], "macro_p": m_ans_only["macro_precision"], "macro_r": m_ans_only["macro_recall"], "macro_f1": m_ans_only["macro_f1"]},
        {"model": "qevasion_tfidf_lr_unigram", "label": "TF-IDF+LR\n(Unigram+加权)", "accuracy": m_uni["accuracy"], "macro_p": m_uni["macro_precision"], "macro_r": m_uni["macro_recall"], "macro_f1": m_uni["macro_f1"]},
        {"model": "qevasion_tfidf_lr_main", "label": "TF-IDF+LR主基线\n(1-2gram+加权)", "accuracy": m_main["accuracy"], "macro_p": m_main["macro_precision"], "macro_r": m_main["macro_recall"], "macro_f1": m_main["macro_f1"]},
    ]
    plot_ablation_chart(summary_rows, out_dir / "figures" / "fig_traditional_ablation.png")

    # 2. 迁移任务 QNLI（复用同一套适配器加载）
    qnli_adapter = TextPairAdapter(root / "configs" / "qnli.yaml")
    qnli_tr, qnli_va, qnli_te, _ = qnli_adapter.load(seed=args.seed, use_mirror=args.mirror)
    qnli_full_tr = pd.concat([qnli_tr, qnli_va], ignore_index=True)

    # QNLI 多数类
    q_maj = int(qnli_full_tr["label"].value_counts().idxmax())
    m_qnli_maj = evaluate_and_export(
        "qnli_majority",
        qnli_te,
        np.full(len(qnli_te), q_maj, dtype=int),
        None,
        qnli_adapter.id2label,
        out_dir,
        extra_meta={"model_type": "QNLI Majority Baseline", "seed": args.seed},
        plot_title="QNLI 多数类基线",
    )

    # QNLI 冻结 QEvasion 词表直接迁移（仅在 QNLI 上重训分类头）
    X_q_tr_frozen = qe_vec.transform(build_pair_text(qnli_full_tr, "qa"))
    X_q_te_frozen = qe_vec.transform(build_pair_text(qnli_te, "qa"))
    clf_frozen = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=args.seed)
    clf_frozen.fit(X_q_tr_frozen, qnli_full_tr["label"].values)
    m_qnli_frozen = evaluate_and_export(
        "qnli_tfidf_frozen_vocab",
        qnli_te,
        clf_frozen.predict(X_q_te_frozen),
        clf_frozen.predict_proba(X_q_te_frozen),
        qnli_adapter.id2label,
        out_dir,
        extra_meta={"model_type": "Frozen QEvasion TF-IDF Vocab + QNLI LR", "seed": args.seed},
        plot_title="QNLI 词袋词表直接迁移",
    )

    # QNLI 适配重训 TF-IDF + LR
    m_qnli_adapt, _, _ = run_tfidf_experiment(
        "qnli_tfidf_lr_adapted",
        qnli_full_tr,
        qnli_te,
        qnli_adapter.id2label,
        out_dir,
        ngram_range=(1, 2),
        class_weight="balanced",
        input_mode="qa",
        seed=args.seed,
    )

    all_rows = summary_rows + [
        {"model": "qnli_majority", "label": "QNLI多数类", "accuracy": m_qnli_maj["accuracy"], "macro_p": m_qnli_maj["macro_precision"], "macro_r": m_qnli_maj["macro_recall"], "macro_f1": m_qnli_maj["macro_f1"]},
        {"model": "qnli_tfidf_frozen_vocab", "label": "QNLI冻结词表迁移", "accuracy": m_qnli_frozen["accuracy"], "macro_p": m_qnli_frozen["macro_precision"], "macro_r": m_qnli_frozen["macro_recall"], "macro_f1": m_qnli_frozen["macro_f1"]},
        {"model": "qnli_tfidf_lr_adapted", "label": "QNLI适配重训TF-IDF", "accuracy": m_qnli_adapt["accuracy"], "macro_p": m_qnli_adapt["macro_precision"], "macro_r": m_qnli_adapt["macro_recall"], "macro_f1": m_qnli_adapt["macro_f1"]},
    ]
    res_df = pd.DataFrame(all_rows)
    res_df.to_csv(out_dir / "metrics" / "traditional_summary.csv", index=False, encoding="utf-8-sig")

    print("\n================ 传统基线与消融汇总 ================")
    print(res_df[["model", "accuracy", "macro_p", "macro_r", "macro_f1"]].to_string(index=False))


if __name__ == "__main__":
    main()
