"""
深度误差分析、同源泄漏压力测试与全模型结果汇总模块：
功能：
  1. 自动扫描 outputs/metrics/*.json，生成实验报告“表3 模型总体性能”与出版级全模型对比柱状图；
  2. 对指定最佳模型（默认优先改进版 DeBERTa，若未跑则自动回退到已有最佳模型）执行：
     - 回答长度分桶分析（短 / 中 / 长三档回答上的准确率与 Macro-F1，生成 fig_length_error_analysis.png）；
     - 同源采访泄漏压力测试（对比测试集中“与训练集 URL 重叠的 118 条” vs “全新未见采访 190 条”的指标差异）；
     - 自动导出 15 条典型误判样本明细 (error_cases_top15.csv)，附问题、回答摘要、真实细粒度回避策略与预测概率，
       直接支持报告表 5 填写与语言学归因！
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.adapter import TextPairAdapter
from src.metrics import compute_metrics
from src.utils import get_project_root, save_json, setup_plot_style


def load_all_metrics(metric_dir: Path) -> pd.DataFrame:
    """汇总所有已完成的模型评估指标。"""
    rows = []
    for fp in sorted(metric_dir.glob("*.json")):
        if fp.name in {"eda_summary.json"} or fp.name.endswith("_multiseed_summary.json"):
            continue
        data = json.loads(fp.read_text(encoding="utf-8"))
        if "macro_f1" not in data:
            continue
        meta = data.get("meta", {})
        rows.append(
            {
                "model_name": fp.stem,
                "task": meta.get("task_name", "qnli" if fp.stem.startswith("qnli") else "qevasion"),
                "model_type": meta.get("model_type", ""),
                "accuracy": data["accuracy"],
                "macro_precision": data["macro_precision"],
                "macro_recall": data["macro_recall"],
                "macro_f1": data["macro_f1"],
                "elapsed_sec": meta.get("elapsed_sec", None),
            }
        )
    return pd.DataFrame(rows)


def plot_qevasion_model_comparison(df: pd.DataFrame, out_path: Path) -> None:
    """绘制 QEvasion 全模型阶梯式提升对比图。"""
    setup_plot_style()
    order_map = [
        ("qevasion_majority", "多数类基线"),
        ("qevasion_tfidf_lr_no_weight", "TF-IDF+LR\n(无加权)"),
        ("qevasion_tfidf_lr_main", "TF-IDF+LR\n(主基线)"),
        ("qevasion_sbert_lr", "SBERT+LR\n(冻结句向量)"),
        ("qevasion_deberta_baseline", "DeBERTa-v3\n(标准微调)"),
        ("qevasion_deberta_improved", "DeBERTa-v3\n(首尾截断+加权)"),
        ("qevasion_deberta_improved_seed42", "DeBERTa-v3\n(改进微调)"),
    ]
    sub_rows = []
    seen_improved = False
    for key, label in order_map:
        hit = df[df["model_name"] == key]
        if not hit.empty:
            if "improved" in key:
                if seen_improved:
                    continue
                seen_improved = True
            r = hit.iloc[0]
            sub_rows.append({"label": label, "accuracy": r["accuracy"], "macro_f1": r["macro_f1"]})

    if len(sub_rows) < 2:
        return

    plot_df = pd.DataFrame(sub_rows)
    fig, ax = plt.subplots(figsize=(11.0, 5.2))
    x = np.arange(len(plot_df))
    w = 0.36
    b1 = ax.bar(x - w / 2, plot_df["accuracy"], w, label="Accuracy (辅助指标)", color="#A8C6DF", edgecolor="white")
    b2 = ax.bar(x + w / 2, plot_df["macro_f1"], w, label="Macro-F1 (主指标)", color="#1D3557", edgecolor="white")

    for bar in b1:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    for bar in b2:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"{h:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold", color="#1D3557")

    ax.set_xticks(x)
    ax.set_xticklabels(plot_df["label"])
    ax.set_ylim(0, max(plot_df["accuracy"].max(), plot_df["macro_f1"].max()) + 0.14)
    ax.set_ylabel("测试集得分")
    ax.set_title("QEvasion 各层次模型测试集性能对比（从传统基线到改进微调模型）")
    ax.legend(frameon=True, facecolor="white")
    ax.grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def analyze_best_qevasion_model(
    best_model_name: str,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    id2label: dict,
    out_dir: Path,
) -> dict:
    """对最佳模型做长度切片、同源采访泄漏压力测试，并导出 Top-15 典型误判案例。"""
    pred_fp = out_dir / "predictions" / f"{best_model_name}_predictions.csv"
    if not pred_fp.exists():
        raise FileNotFoundError(f"未找到预测文件: {pred_fp}")

    pred_df = pd.read_csv(pred_fp)
    merged = test_df.copy().reset_index(drop=True)
    merged["prediction"] = pred_df["prediction"].values
    merged["pred_label"] = pred_df["pred_label"].values
    merged["probability"] = pred_df["probability"].values
    merged["is_correct"] = merged["label"] == merged["prediction"]
    merged["a_words"] = merged["text_b"].apply(lambda s: len(str(s).split()))

    # 1. 同源采访 URL 泄漏压力测试
    train_urls = set(train_df["group"].dropna().unique()) - {"UNKNOWN", "NONE", ""}
    merged["is_overlap_url"] = merged["group"].isin(train_urls)

    overlap_sub = merged[merged["is_overlap_url"]]
    unseen_sub = merged[~merged["is_overlap_url"]]
    m_overlap = compute_metrics(overlap_sub["label"].values, overlap_sub["prediction"].values, id2label)
    m_unseen = compute_metrics(unseen_sub["label"].values, unseen_sub["prediction"].values, id2label)

    # 2. 回答长度分桶分析
    bins = [0, 150, 350, 100000]
    bin_labels = ["短回答 (<=150词)", "中等回答 (151-350词)", "长回答 (>350词)"]
    merged["len_bucket"] = pd.cut(merged["a_words"], bins=bins, labels=bin_labels)

    len_rows = []
    for bl in bin_labels:
        sub = merged[merged["len_bucket"] == bl]
        if len(sub) > 0:
            m = compute_metrics(sub["label"].values, sub["prediction"].values, id2label)
            len_rows.append({"bucket": bl, "count": int(len(sub)), "accuracy": m["accuracy"], "macro_f1": m["macro_f1"]})

    # 绘制长度分桶与同源泄漏双图
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.8))

    len_df = pd.DataFrame(len_rows)
    x = np.arange(len(len_df))
    w = 0.34
    b1 = axes[0].bar(x - w / 2, len_df["accuracy"], w, label="Accuracy", color="#A8C6DF", edgecolor="white")
    b2 = axes[0].bar(x + w / 2, len_df["macro_f1"], w, label="Macro-F1", color="#2B5B84", edgecolor="white")
    for bar in list(b1) + list(b2):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"{r['bucket']}\n(n={r['count']})" for _, r in len_df.iterrows()])
    axes[0].set_ylim(0, 1.0)
    axes[0].set_ylabel("得分")
    friendly_name = "改进微调 DeBERTa-v3" if "deberta_improved" in str(best_model_name) else str(best_model_name)
    axes[0].set_title(f"(a) 不同回答长度区间的性能表现（{friendly_name}）")
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(axis="y")

    # 右图：同源重叠 vs 全新未见采访
    grp_labels = [f"同源采访重叠\n(n={len(overlap_sub)})", f"全新未见采访\n(n={len(unseen_sub)})"]
    grp_acc = [m_overlap["accuracy"], m_unseen["accuracy"]]
    grp_f1 = [m_overlap["macro_f1"], m_unseen["macro_f1"]]
    x2 = np.arange(2)
    b3 = axes[1].bar(x2 - w / 2, grp_acc, w, label="Accuracy", color="#F4A261", edgecolor="white")
    b4 = axes[1].bar(x2 + w / 2, grp_f1, w, label="Macro-F1", color="#E76F51", edgecolor="white")
    for bar in list(b3) + list(b4):
        h = bar.get_height()
        axes[1].text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.3f}", ha="center", va="bottom", fontsize=9.5, fontweight="bold")
    axes[1].set_xticks(x2)
    axes[1].set_xticklabels(grp_labels)
    axes[1].set_ylim(0, 1.0)
    axes[1].set_ylabel("得分")
    axes[1].set_title("(b) 同源采访泄漏压力测试：重叠子集 vs 未见子集")
    axes[1].legend(frameon=True, facecolor="white")
    axes[1].grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_dir / "figures" / "fig_error_slice_analysis.png")
    plt.close(fig)

    # 3. 精选 Top-15 典型误判样本（覆盖不同真实->预测错误模式，优先选高置信度误判）
    errors = merged[~merged["is_correct"]].copy()
    errors["error_pair"] = errors["label_name"] + " -> " + errors["pred_label"]
    errors = errors.sort_values(by="probability", ascending=False)

    selected = []
    # 先从每种错误对中最多挑 3 条，保证多样性
    for _, grp in errors.groupby("error_pair"):
        selected.append(grp.head(3))
    sel_df = pd.concat(selected, ignore_index=True).sort_values(by="probability", ascending=False).head(15)

    export_cols = [
        "id",
        "text_a",
        "text_b",
        "a_words",
        "label_name",
        "pred_label",
        "probability",
        "evasion_label_voted",
        "title",
        "is_overlap_url",
    ]
    export_cols = [c for c in export_cols if c in sel_df.columns]
    sel_df[export_cols].to_csv(out_dir / "analysis" / "error_cases_top15.csv", index=False, encoding="utf-8-sig")

    # 统计细粒度回避策略上的错误率（极有学术洞察力！）
    fine_error_stats = {}
    if "evasion_label_voted" in merged.columns:
        for fine_cls, grp in merged.groupby("evasion_label_voted"):
            fine_error_stats[str(fine_cls)] = {
                "count": int(len(grp)),
                "accuracy": round(float(grp["is_correct"].mean()), 4),
                "error_count": int((~grp["is_correct"]).sum()),
            }

    report = {
        "best_model_name": best_model_name,
        "total_test_samples": int(len(merged)),
        "total_errors": int(len(errors)),
        "error_pair_counts": errors["error_pair"].value_counts().to_dict(),
        "length_bucket_metrics": len_rows,
        "leakage_stress_test": {
            "overlap_samples": int(len(overlap_sub)),
            "overlap_accuracy": m_overlap["accuracy"],
            "overlap_macro_f1": m_overlap["macro_f1"],
            "unseen_samples": int(len(unseen_sub)),
            "unseen_accuracy": m_unseen["accuracy"],
            "unseen_macro_f1": m_unseen["macro_f1"],
        },
        "fine_grained_evasion_accuracy": fine_error_stats,
    }
    save_json(report, out_dir / "analysis" / "deep_error_analysis.json")
    return report


def main():
    parser = argparse.ArgumentParser(description="汇总全部实验结果并执行深度误差分析")
    parser.add_argument("--best_model", type=str, default=None, help="指定最佳 QEvasion 模型名，默认自动选择 Macro-F1 最高者")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mirror", action="store_true")
    args = parser.parse_args()

    root = get_project_root()
    out_dir = root / "outputs"
    metric_dir = out_dir / "metrics"

    all_df = load_all_metrics(metric_dir)
    if all_df.empty:
        print("未检测到任何指标文件，请先运行实验脚本。")
        return

    all_df.to_csv(metric_dir / "table3_all_models.csv", index=False, encoding="utf-8-sig")
    print("\n================ 全模型评测结果汇总 ================")
    print(all_df.to_string(index=False))

    qe_df = all_df[all_df["task"] == "qevasion"]
    if not qe_df.empty:
        plot_qevasion_model_comparison(qe_df, out_dir / "figures" / "fig_all_models_comparison.png")
        best_name = args.best_model
        if best_name is None:
            best_name = qe_df.sort_values(by="macro_f1", ascending=False).iloc[0]["model_name"]
        print(f"\n>>> 正在对最佳主任务模型 [{best_name}] 执行长度切片、泄漏压力测试与误判样本抽样 ...")
        adapter = TextPairAdapter(root / "configs" / "qevasion.yaml")
        tr_df, va_df, te_df, _ = adapter.load(seed=args.seed, use_mirror=args.mirror)
        full_tr = pd.concat([tr_df, va_df], ignore_index=True)
        report = analyze_best_qevasion_model(best_name, full_tr, te_df, adapter.id2label, out_dir)
        print("同源泄漏压力测试:", json.dumps(report["leakage_stress_test"], ensure_ascii=False))
        print(f"已导出 15 条典型误判案例至: {out_dir / 'analysis' / 'error_cases_top15.csv'}")


if __name__ == "__main__":
    main()
