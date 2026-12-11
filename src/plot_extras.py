"""
高分报告专属补充可视化模块：
  1. fig0_system_architecture.png : 配置驱动跨场景迁移系统架构流程图（矢量高清）
  2. fig4_tfidf_top_terms.png     : TF-IDF+LR 三类别表面特征 Top-10 权重可视化
  3. fig5_fine_grained_and_conf.png: (GPU结果回来后自动生成) 细粒度9类回避策略识别难度排行 + 模型置信度校准分析
"""

import json
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.utils import get_project_root, save_json, setup_plot_style


def draw_box(ax, x, y, w, h, title, subtitle="", facecolor="#EEF4FA", edgecolor="#2B5B84", title_color="#1D3557", fontsize=10):
    box = mpatches.FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle="round,pad=0.015,rounding_size=0.02",
        facecolor=facecolor,
        edgecolor=edgecolor,
        linewidth=1.5,
    )
    ax.add_patch(box)
    if subtitle:
        ax.text(x + w / 2, y + h * 0.65, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)
        ax.text(x + w / 2, y + h * 0.30, subtitle, ha="center", va="center", fontsize=fontsize - 1.5, color="#444444")
    else:
        ax.text(x + w / 2, y + h / 2, title, ha="center", va="center", fontsize=fontsize, fontweight="bold", color=title_color)


def draw_arrow(ax, x1, y1, x2, y2, color="#4A5568"):
    ax.annotate(
        "",
        xy=(x2, y2),
        xytext=(x1, y1),
        arrowprops=dict(arrowstyle="-|>,head_width=0.25,head_length=0.45", color=color, lw=1.6),
    )


def plot_system_architecture(out_path: Path) -> None:
    """绘制配置驱动的对话问答回避检测与跨场景迁移整体架构图。"""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    # 顶层标题
    ax.text(0.5, 0.95, "对话问答回避检测与跨场景迁移统一实验框架 (Config-Driven Architecture)", ha="center", va="center", fontsize=14, fontweight="bold", color="#1D3557")

    # 阶段背景框
    stage_bg = [
        (0.015, 0.10, 0.20, 0.78, "1. 异构数据源", "#F8FAFC", "#CBD5E1"),
        (0.245, 0.10, 0.19, 0.78, "2. 统一适配器", "#F0FDF4", "#86EFAC"),
        (0.465, 0.10, 0.28, 0.78, "3. 多层次建模与改进", "#EFF6FF", "#93C5FD"),
        (0.775, 0.10, 0.21, 0.78, "4. 统一评估与解释", "#FFF7ED", "#FDBA74"),
    ]
    for sx, sy, sw, sh, stitle, fc, ec in stage_bg:
        bg = mpatches.FancyBboxPatch((sx, sy), sw, sh, boxstyle="round,pad=0.01,rounding_size=0.02", facecolor=fc, edgecolor=ec, linewidth=1.2, linestyle="--")
        ax.add_patch(bg)
        ax.text(sx + sw / 2, sy + sh - 0.045, stitle, ha="center", va="center", fontsize=10.5, fontweight="bold", color="#334155")

    # 1. 异构数据源
    draw_box(ax, 0.03, 0.54, 0.17, 0.22, "主任务: QEvasion", "question + interview_answer\n3分类清晰度 + 9类回避\n(3,448 train / 308 test)", "#E8F1F8", "#2B5B84", fontsize=9.5)
    draw_box(ax, 0.03, 0.20, 0.17, 0.22, "迁移任务: GLUE-QNLI", "question + sentence\n2分类答案蕴含判断\n(12,000 train / 5,463 test)", "#FEF2F2", "#DC2626", "#991B1B", fontsize=9.5)

    # 2. 统一适配器
    draw_box(ax, 0.26, 0.56, 0.16, 0.17, "YAML 配置文件", "qevasion.yaml / qnli.yaml\n仅配置字段与标签映射", "#DCFCE7", "#16A34A", "#166534", fontsize=9.5)
    draw_box(ax, 0.26, 0.22, 0.16, 0.24, "TextPairAdapter", "统一标准化接口:\ntext_a / text_b\nlabel / group (防泄漏)", "#BBF7D0", "#15803D", "#14532D", fontsize=9.5)

    # 3. 多层次建模与改进
    draw_box(ax, 0.485, 0.65, 0.24, 0.13, "传统基线与消融", "多数类 / TF-IDF + LR (1-2gram, 加权)", "#FFFFFF", "#64748B", "#334155", fontsize=9.2)
    draw_box(ax, 0.485, 0.46, 0.24, 0.13, "冻结预训练表示 (Bi-Encoder)", "SBERT [u, v, |u-v|, u*v, cos] + LR", "#FFFFFF", "#3B82F6", "#1E40AF", fontsize=9.2)
    draw_box(ax, 0.485, 0.16, 0.24, 0.24, "改进微调 (Cross-Encoder)", "DeBERTa-v3-base 句对微调\n① Head+Tail 首尾截断保留尾部态度\n② 平滑反频率类别加权 + 早停", "#DBEAFE", "#1D4ED8", "#1E3A8A", fontsize=9.2)

    # 4. 统一评估与解释
    draw_box(ax, 0.79, 0.60, 0.18, 0.18, "规范评测与导出", "主指标 Macro-F1 / 混淆矩阵\npredictions.csv + 多种子统计", "#FFEDD5", "#EA580C", "#9A3412", fontsize=9.2)
    draw_box(ax, 0.79, 0.37, 0.18, 0.18, "深度误差与切片", "回答长度分桶 / URL泄漏压测\n9类细粒度难点 + 置信度分析", "#FFEDD5", "#EA580C", "#9A3412", fontsize=9.2)
    draw_box(ax, 0.79, 0.15, 0.18, 0.17, "跨场景迁移验证", "零样本语义投影 vs 适配微调\n(预留 train_ratio 大作业接口)", "#FEE2E2", "#DC2626", "#991B1B", fontsize=9.2)

    # 连接箭头（避开 FancyBboxPatch 的 pad=0.015 边距，确保箭头精准停在边框外沿）
    draw_arrow(ax, 0.218, 0.65, 0.242, 0.65)
    draw_arrow(ax, 0.218, 0.31, 0.242, 0.34)
    draw_arrow(ax, 0.340, 0.542, 0.340, 0.478)
    draw_arrow(ax, 0.438, 0.34, 0.467, 0.71)
    draw_arrow(ax, 0.438, 0.34, 0.467, 0.52)
    draw_arrow(ax, 0.438, 0.34, 0.467, 0.28)
    draw_arrow(ax, 0.743, 0.71, 0.772, 0.69)
    draw_arrow(ax, 0.743, 0.52, 0.772, 0.46)
    draw_arrow(ax, 0.743, 0.28, 0.772, 0.24)

    # 底部注释
    ax.text(0.5, 0.04, "框架说明：通过将字段与标签映射抽离至 YAML 配置，主任务与迁移任务共用同一套训练、评估、绘图与误差分析代码。", ha="center", va="center", fontsize=9.5, color="#475569", style="italic")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def plot_tfidf_top_terms(top_terms_path: Path, out_path: Path) -> None:
    """绘制 TF-IDF + LR 各类别权重最高的 Top-10 表面词条形图。"""
    if not top_terms_path.exists():
        return
    setup_plot_style()
    data = json.loads(top_terms_path.read_text(encoding="utf-8"))

    order = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
    colors = {"Clear Reply": "#2A9D8F", "Ambivalent Reply": "#E9C46A", "Clear Non-Reply": "#E76F51"}
    titles = {
        "Clear Reply": "(a) Clear Reply 高权重词\n(主要为开头直接肯定/否定词)",
        "Ambivalent Reply": "(b) Ambivalent Reply 高权重词\n(多为泛政治表达与常见衔接词)",
        "Clear Non-Reply": "(c) Clear Non-Reply 高权重词\n(主要为常见拒答/无知短语)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(14.0, 4.8))
    for ax, cls in zip(axes, order):
        items = data.get(cls, [])[:10][::-1]
        terms = [it["term"] for it in items]
        weights = [it["weight"] for it in items]
        bars = ax.barh(terms, weights, color=colors[cls], edgecolor="white", height=0.68)
        for bar in bars:
            w = bar.get_width()
            ax.text(w + max(weights) * 0.02, bar.get_y() + bar.get_height() / 2, f"{w:.2f}", va="center", fontsize=8.8)
        ax.set_xlim(0, max(weights) * 1.22)
        ax.set_xlabel("逻辑回归正权重系数 (coef_)")
        ax.set_title(titles[cls], fontsize=10.5)
        ax.grid(axis="x")

    plt.suptitle("TF-IDF + 逻辑回归的各类别高权重表面词特征对比", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_fine_grained_and_confidence(out_dir: Path, best_model_name: str) -> dict | None:
    """绘制 9 类细粒度回避策略识别准确率排行榜 + 预测置信度分布对比。"""
    deep_fp = out_dir / "analysis" / "deep_error_analysis.json"
    pred_fp = out_dir / "predictions" / f"{best_model_name}_predictions.csv"
    if not deep_fp.exists() or not pred_fp.exists():
        return None

    setup_plot_style()
    deep = json.loads(deep_fp.read_text(encoding="utf-8"))
    fine = deep.get("fine_grained_evasion_accuracy", {})
    pred_df = pd.read_csv(pred_fp)
    pred_df["is_correct"] = pred_df["gold"] == pred_df["prediction"]

    fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.0), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # 左图：细粒度 9 类准确率排行
    if fine:
        rows = [{"cls": k, "acc": v["accuracy"] * 100, "count": v["count"]} for k, v in fine.items()]
        fdf = pd.DataFrame(rows).sort_values("acc", ascending=True)
        bar_colors = ["#E76F51" if a < 40 else ("#E9C46A" if a < 65 else "#2A9D8F") for a in fdf["acc"]]
        bars = axes[0].barh(fdf["cls"], fdf["acc"], color=bar_colors, edgecolor="white", height=0.66)
        for bar, cnt in zip(bars, fdf["count"]):
            w = bar.get_width()
            axes[0].text(w + 1.5, bar.get_y() + bar.get_height() / 2, f"{w:.1f}% (n={cnt})", va="center", fontsize=9)
        axes[0].set_xlim(0, 118)
        axes[0].set_xlabel("高层三分类预测准确率 (%)")
        friendly_name = "改进微调 DeBERTa-v3" if "deberta_improved" in str(best_model_name) else str(best_model_name)
        axes[0].set_title(f"(a) 细粒度回避策略识别难度排行（{friendly_name}）")
        axes[0].grid(axis="x")

    # 右图：预测正确 vs 预测错误的置信度分布对比
    corr_prob = pred_df.loc[pred_df["is_correct"], "probability"]
    err_prob = pred_df.loc[~pred_df["is_correct"], "probability"]

    bins = np.linspace(0.3, 1.0, 15)
    axes[1].hist(corr_prob, bins=bins, alpha=0.65, color="#2A9D8F", edgecolor="white", label=f"预测正确 (均值={corr_prob.mean():.3f})")
    axes[1].hist(err_prob, bins=bins, alpha=0.65, color="#E76F51", edgecolor="white", label=f"预测错误 (均值={err_prob.mean():.3f})")
    axes[1].axvline(corr_prob.mean(), color="#1B7A6E", linestyle="--", lw=1.6)
    axes[1].axvline(err_prob.mean(), color="#C0392B", linestyle="--", lw=1.6)
    axes[1].set_xlabel("模型最大类别预测概率 (置信度)")
    axes[1].set_ylabel("测试样本频数")
    axes[1].set_title("(b) 模型预测置信度校准对比（正确 vs 错误）")
    axes[1].legend(frameon=True, facecolor="white")
    axes[1].grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_dir / "figures" / "fig5_fine_grained_and_conf.png")
    plt.close(fig)

    conf_summary = {
        "best_model_name": best_model_name,
        "correct_count": int(len(corr_prob)),
        "error_count": int(len(err_prob)),
        "correct_mean_prob": round(float(corr_prob.mean()), 4),
        "error_mean_prob": round(float(err_prob.mean()), 4),
        "high_conf_errors_gt_0.8": int((err_prob >= 0.8).sum()),
        "high_conf_error_rate_pct": round(float((err_prob >= 0.8).mean() * 100), 2) if len(err_prob) else 0.0,
    }
    save_json(conf_summary, out_dir / "analysis" / "confidence_calibration.json")
    return conf_summary


def main():
    root = get_project_root()
    out_dir = root / "outputs"
    plot_system_architecture(out_dir / "figures" / "fig0_system_architecture.png")
    plot_tfidf_top_terms(out_dir / "analysis" / "qevasion_tfidf_lr_main_top_terms.json", out_dir / "figures" / "fig4_tfidf_top_terms.png")

    deep_fp = out_dir / "analysis" / "deep_error_analysis.json"
    if deep_fp.exists():
        best_name = json.loads(deep_fp.read_text(encoding="utf-8")).get("best_model_name")
        if best_name:
            res = plot_fine_grained_and_confidence(out_dir, best_name)
            print("Confidence analysis:", res)
    print("Extra figures generated OK!")


if __name__ == "__main__":
    main()
