"""
探索性数据分析 (EDA) 模块：
1. 生成实验报告“表1 数据统计记录”（同时覆盖主任务 QEvasion 与迁移任务 QNLI）；
2. 自动检查缺失值、空文本、重复样本、总统分布以及同源采访 URL 泄漏风险；
3. 绘制 3 张出版级 300 DPI 高清分析图表：
   - fig1_label_distribution.png : 高层三分类 Train/Test 对比 + 细粒度 9 类按高层着色分布
   - fig2_length_distribution.png: 问题/回答长度分布(带截断线) + 按清晰度分组箱线图
   - fig3_group_and_leakage.png  : 各总统清晰度结构堆叠图 + 测试集同源采访 URL 重叠率
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.adapter import TextPairAdapter
from src.utils import get_project_root, save_json, set_seed, setup_plot_style


def word_count(series: pd.Series) -> pd.Series:
    """按空白切分统计英文词数。"""
    return series.fillna("").astype(str).apply(lambda s: len(s.split()))


def summarize_split(df: pd.DataFrame, split_label: str) -> dict:
    """汇总单个数据划分的核心统计指标（直接对应报告表1）。"""
    q_words = word_count(df["text_a"])
    a_words = word_count(df["text_b"])
    q_chars = df["text_a"].str.len()
    a_chars = df["text_b"].str.len()

    missing_core = int(
        (df["text_a"].str.len() == 0).sum()
        + (df["text_b"].str.len() == 0).sum()
        + df["label"].isna().sum()
    )
    dup_pairs = int(df.duplicated(subset=["text_a", "text_b"]).sum())

    return {
        "split": split_label,
        "samples": int(len(df)),
        "missing_samples": missing_core,
        "duplicate_pairs": dup_pairs,
        "avg_q_words": round(float(q_words.mean()), 2),
        "median_q_words": round(float(q_words.median()), 1),
        "avg_a_words": round(float(a_words.mean()), 2),
        "median_a_words": round(float(a_words.median()), 1),
        "p95_a_words": round(float(np.percentile(a_words, 95)), 1),
        "max_a_words": int(a_words.max()),
        "avg_q_chars": round(float(q_chars.mean()), 1),
        "avg_a_chars": round(float(a_chars.mean()), 1),
    }


def plot_label_distribution(train_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> None:
    """图1：高层 clarity_label 分布（Train vs Test）与细粒度 evasion_label 九类分布。"""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2), gridspec_kw={"width_ratios": [1.0, 1.35]})

    # 左图：高层三分类占比对比
    order = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
    tr_cnt = train_df["label_name"].value_counts().reindex(order, fill_value=0)
    te_cnt = test_df["label_name"].value_counts().reindex(order, fill_value=0)
    tr_pct = tr_cnt / len(train_df) * 100
    te_pct = te_cnt / len(test_df) * 100

    x = np.arange(len(order))
    width = 0.36
    bars1 = axes[0].bar(x - width / 2, tr_pct.values, width, label=f"Train (n={len(train_df)})", color="#2B5B84", edgecolor="white")
    bars2 = axes[0].bar(x + width / 2, te_pct.values, width, label=f"Test (n={len(test_df)})", color="#E07A5F", edgecolor="white")

    for bar, cnt in zip(bars1, tr_cnt.values):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=9)
    for bar, cnt in zip(bars2, te_cnt.values):
        h = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%\n({cnt})", ha="center", va="bottom", fontsize=9)

    axes[0].set_xticks(x)
    axes[0].set_xticklabels(order, rotation=10)
    axes[0].set_ylim(0, 82)
    axes[0].set_ylabel("样本占比 (%)")
    axes[0].set_title("(a) 高层清晰度标签 (clarity_label) 分布对比")
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(axis="y")

    # 右图：训练集细粒度 9 类分布（按所属高层三分类上色）
    fine_to_coarse = (
        train_df.groupby("evasion_label")["label_name"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )
    fine_cnt = train_df["evasion_label"].value_counts().sort_values(ascending=True)
    color_map = {
        "Clear Reply": "#2A9D8F",
        "Ambivalent Reply": "#E9C46A",
        "Clear Non-Reply": "#E76F51",
    }
    colors = [color_map.get(fine_to_coarse.get(k, ""), "#888888") for k in fine_cnt.index]

    bars3 = axes[1].barh(fine_cnt.index, fine_cnt.values, color=colors, edgecolor="white", height=0.68)
    for bar in bars3:
        w = bar.get_width()
        pct = w / len(train_df) * 100
        axes[1].text(w + 18, bar.get_y() + bar.get_height() / 2, f"{int(w)} ({pct:.1f}%)", va="center", fontsize=9)

    axes[1].set_xlim(0, fine_cnt.max() * 1.24)
    axes[1].set_xlabel("训练集样本数")
    axes[1].set_title("(b) 细粒度回避策略 (evasion_label) 分布（按高层类别着色）")
    axes[1].grid(axis="x")

    # 自定义图例说明颜色对应高层类别
    from matplotlib.patches import Patch

    legend_handles = [Patch(facecolor=v, label=k) for k, v in color_map.items()]
    axes[1].legend(handles=legend_handles, title="对应高层标签", loc="lower right", frameon=True, facecolor="white")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_length_distribution(train_df: pd.DataFrame, out_path: Path) -> None:
    """图2：问题/回答词长分布与按 clarity_label 分组的回答长度箱线对比。"""
    setup_plot_style()
    df = train_df.copy()
    df["q_words"] = word_count(df["text_a"])
    df["a_words"] = word_count(df["text_b"])

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))

    # 左图：回答长度分布直方图 + KDE + 截断警戒线
    clipped_a = df["a_words"].clip(upper=1000)
    sns.histplot(clipped_a, bins=40, kde=True, color="#2B5B84", alpha=0.55, edgecolor="white", ax=axes[0])
    axes[0].axvline(df["a_words"].mean(), color="#E76F51", linestyle="--", linewidth=1.8, label=f"均值 = {df['a_words'].mean():.1f} 词")
    axes[0].axvline(df["a_words"].median(), color="#2A9D8F", linestyle="-.", linewidth=1.8, label=f"中位数 = {df['a_words'].median():.0f} 词")
    axes[0].axvline(200, color="#6D597A", linestyle=":", linewidth=1.8, label="常规256 Token截断约~200词")
    axes[0].set_xlabel("回答词数 (为便于展示，大于1000词截断至1000)")
    axes[0].set_ylabel("样本频数")
    axes[0].set_title(f"(a) 回答文本长度右偏分布（问题均值仅 {df['q_words'].mean():.1f} 词）")
    axes[0].legend(frameon=True, facecolor="white")
    axes[0].grid(axis="y")

    # 右图：按 clarity_label 分组的回答词长箱线图（过滤极端离群点以便清晰比较分布）
    order = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
    palette = {"Clear Reply": "#2A9D8F", "Ambivalent Reply": "#E9C46A", "Clear Non-Reply": "#E76F51"}
    sns.boxplot(
        data=df,
        x="label_name",
        y="a_words",
        order=order,
        hue="label_name",
        palette=palette,
        legend=False,
        width=0.5,
        showfliers=False,
        showmeans=True,
        meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "#222222", "markersize": 6.5, "markeredgewidth": 1.3},
        ax=axes[1],
    )
    # 标注每类的中位数与均值
    for idx, cls in enumerate(order):
        sub = df.loc[df["label_name"] == cls, "a_words"]
        axes[1].text(
            idx,
            845,
            f"均值: {sub.mean():.0f}\n中位: {sub.median():.0f}",
            ha="center",
            va="top",
            fontsize=9,
            bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8F9FA", edgecolor="#CCCCCC"),
        )
    axes[1].set_ylim(0, 900)
    axes[1].set_xlabel("高层清晰度类别 (clarity_label)")
    axes[1].set_ylabel("回答词数 (纵轴显示 0–900 词范围，统计含全量样本)")
    axes[1].set_title("(b) 不同清晰度类别的回答长度分布对比")
    axes[1].grid(axis="y")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_group_and_leakage(train_df: pd.DataFrame, test_df: pd.DataFrame, out_path: Path) -> dict:
    """图3：总统群体回答清晰度构成 + 测试集同源采访 URL 重叠率（数据泄漏核查）。"""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9), gridspec_kw={"width_ratios": [1.3, 1.0]})

    # 左图：训练集不同总统的三类占比堆叠柱状图
    order = ["Clear Reply", "Ambivalent Reply", "Clear Non-Reply"]
    pres_col = train_df["president"].fillna("Unknown").astype(str)
    pres_counts = pres_col.value_counts()
    ct = pd.crosstab(pres_col, train_df["label_name"]).reindex(index=pres_counts.index, columns=order, fill_value=0)
    ct_pct = ct.div(ct.sum(axis=1), axis=0) * 100

    colors = ["#2A9D8F", "#E9C46A", "#E76F51"]
    bottom = np.zeros(len(ct_pct))
    x = np.arange(len(ct_pct))
    for cls, col in zip(order, colors):
        vals = ct_pct[cls].values
        axes[0].bar(x, vals, bottom=bottom, label=cls, color=col, edgecolor="white", width=0.55)
        for xi, (v, b) in enumerate(zip(vals, bottom)):
            if v >= 6.5:
                axes[0].text(xi, b + v / 2, f"{v:.1f}%", ha="center", va="center", fontsize=9, fontweight="bold", color="#222222")
        bottom += vals

    xlabels = [f"{name.split()[-1]}\n(n={pres_counts[name]})" for name in ct_pct.index]
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(xlabels)
    axes[0].set_ylim(0, 108)
    axes[0].set_ylabel("各类别占比 (%)")
    axes[0].set_title("(a) 训练集不同发言人的回答清晰度结构")
    axes[0].legend(loc="upper center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False, fontsize=9)
    axes[0].grid(axis="y")

    # 右图：测试集同源采访 URL 重叠分析
    train_urls = set(train_df["group"].dropna().unique()) - {"UNKNOWN", "NONE", ""}
    test_overlap_mask = test_df["group"].isin(train_urls)
    n_overlap = int(test_overlap_mask.sum())
    n_unseen = int((~test_overlap_mask).sum())
    overlap_rate = round(n_overlap / len(test_df) * 100, 2)

    sizes = [n_overlap, n_unseen]
    labels = [f"同源采访重叠\n({n_overlap}条, {overlap_rate:.1f}%)", f"全新未见采访\n({n_unseen}条, {100-overlap_rate:.1f}%)"]
    wedges, texts = axes[1].pie(
        sizes,
        labels=labels,
        colors=["#E76F51", "#2B5B84"],
        startangle=90,
        wedgeprops=dict(width=0.46, edgecolor="white", linewidth=2),
        textprops=dict(fontsize=10, fontweight="bold"),
    )
    axes[1].text(0, 0, f"Test总计\n{len(test_df)}条", ha="center", va="center", fontsize=11, fontweight="bold", color="#333333")
    axes[1].set_title("(b) 测试集与训练集同源采访 (URL) 重叠检测")

    plt.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)

    test_pres_missing = float(test_df["president"].isna().mean()) if "president" in test_df.columns else 1.0
    return {
        "train_president_counts": {str(k): int(v) for k, v in pres_counts.items()},
        "test_president_missing_rate": round(test_pres_missing, 4),
        "test_overlap_url_samples": n_overlap,
        "test_unseen_url_samples": n_unseen,
        "test_overlap_url_rate_pct": overlap_rate,
    }


def main():
    parser = argparse.ArgumentParser(description="运行 QEvasion 与 QNLI 探索性数据分析")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mirror", action="store_true", help="强制使用 hf-mirror 国内镜像")
    args = parser.parse_args()

    set_seed(args.seed)
    root = get_project_root()
    fig_dir = root / "outputs" / "figures"
    metric_dir = root / "outputs" / "metrics"
    fig_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)

    print("[1/3] 正在通过统一适配器加载主任务 QEvasion ...")
    qe_adapter = TextPairAdapter(root / "configs" / "qevasion.yaml")
    qe_tr, qe_va, qe_te, qe_meta = qe_adapter.load(seed=args.seed, use_mirror=args.mirror)
    qe_full_tr = pd.concat([qe_tr, qe_va], ignore_index=True)

    print("[2/3] 正在通过统一适配器加载迁移任务 QNLI ...")
    qnli_adapter = TextPairAdapter(root / "configs" / "qnli.yaml")
    qnli_tr, qnli_va, qnli_te, qnli_meta = qnli_adapter.load(seed=args.seed, use_mirror=args.mirror)
    qnli_used_tr = pd.concat([qnli_tr, qnli_va], ignore_index=True)

    print("[3/3] 正在计算表1统计、检查同源泄漏并生成出版级高清图表 ...")
    table1 = [
        summarize_split(qe_full_tr, "QEvasion-train (官方全量)"),
        summarize_split(qe_te, "QEvasion-test (官方测试)"),
        summarize_split(qnli_used_tr, f"QNLI-train (分层抽样自{qnli_meta['raw_train_size']})"),
        summarize_split(qnli_te, "QNLI-test (官方validation)"),
    ]
    table1_df = pd.DataFrame(table1)
    table1_df.to_csv(metric_dir / "table1_eda_stats.csv", index=False, encoding="utf-8-sig")

    # 绘图
    plot_label_distribution(qe_full_tr, qe_te, fig_dir / "fig1_label_distribution.png")
    plot_length_distribution(qe_full_tr, fig_dir / "fig2_length_distribution.png")
    leakage_info = plot_group_and_leakage(qe_full_tr, qe_te, fig_dir / "fig3_group_and_leakage.png")

    # 细粒度与高层分布统计导出
    eda_summary = {
        "qevasion_meta": qe_meta,
        "qnli_meta": qnli_meta,
        "table1": table1,
        "qevasion_train_clarity_dist": qe_full_tr["label_name"].value_counts().to_dict(),
        "qevasion_test_clarity_dist": qe_te["label_name"].value_counts().to_dict(),
        "qevasion_train_evasion_dist": qe_full_tr["evasion_label"].value_counts().to_dict(),
        "qnli_train_label_dist": qnli_used_tr["label_name"].value_counts().to_dict(),
        "qnli_test_label_dist": qnli_te["label_name"].value_counts().to_dict(),
        "leakage_and_group_analysis": leakage_info,
    }
    save_json(eda_summary, metric_dir / "eda_summary.json")

    print("\n================ 表1 数据统计记录 ================")
    print(table1_df[["split", "samples", "missing_samples", "avg_q_words", "avg_a_words", "median_a_words", "max_a_words"]].to_string(index=False))
    print("\n================ 同源泄漏检查 ================")
    print(f"测试集 president 缺失率: {leakage_info['test_president_missing_rate'] * 100:.1f}%")
    print(
        f"测试集与训练集同采访 URL 重叠: {leakage_info['test_overlap_url_samples']}/{len(qe_te)} "
        f"({leakage_info['test_overlap_url_rate_pct']}%)"
    )
    print(f"\n高清图表已保存至: {fig_dir}")


if __name__ == "__main__":
    main()
