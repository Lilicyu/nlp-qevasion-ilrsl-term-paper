"""
统一评估与出版级图表绘制模块：
1. 计算 Accuracy、Macro-P / Macro-R / Macro-F1 及每类 Precision / Recall / F1；
2. 按实验规范导出 predictions.csv (id, gold, gold_label, prediction, pred_label, prob_*)；
3. 绘制高颜值混淆矩阵热力图（同时标注样本数量与行归一化召回率百分比）。
"""

from pathlib import Path
from typing import Dict, List, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.utils import save_json, setup_plot_style


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: Dict[int, str],
) -> Dict:
    """计算主指标 (Macro-F1)、辅助指标 (Accuracy) 与各类别细粒度指标。"""
    labels = sorted(id2label.keys())
    acc = float(accuracy_score(y_true, y_pred))
    macro_p, macro_r, macro_f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average="macro", zero_division=0
    )
    per_p, per_r, per_f1, per_sup = precision_recall_fscore_support(
        y_true, y_pred, labels=labels, average=None, zero_division=0
    )
    cm = confusion_matrix(y_true, y_pred, labels=labels)

    per_class = {}
    for idx, lab in enumerate(labels):
        per_class[id2label[lab]] = {
            "label_id": int(lab),
            "support": int(per_sup[idx]),
            "precision": round(float(per_p[idx]), 4),
            "recall": round(float(per_r[idx]), 4),
            "f1": round(float(per_f1[idx]), 4),
        }

    return {
        "accuracy": round(acc, 4),
        "macro_precision": round(float(macro_p), 4),
        "macro_recall": round(float(macro_r), 4),
        "macro_f1": round(float(macro_f1), 4),
        "per_class": per_class,
        "confusion_matrix": cm.tolist(),
    }


def save_predictions(
    df: pd.DataFrame,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray],
    id2label: Dict[int, str],
    out_path: str | Path,
) -> pd.DataFrame:
    """
    导出严格符合评分规范的预测文件 predictions.csv。
    包含字段：id, gold, gold_label, prediction, pred_label, probability(预测类置信度), prob_*
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    pred_df = pd.DataFrame(
        {
            "id": df["id"].values,
            "gold": df["label"].values.astype(int),
            "gold_label": [id2label[int(y)] for y in df["label"].values],
            "prediction": y_pred.astype(int),
            "pred_label": [id2label[int(y)] for y in y_pred],
        }
    )

    if probs is not None:
        probs = np.asarray(probs)
        pred_df["probability"] = [round(float(probs[i, int(y_pred[i])]), 4) for i in range(len(y_pred))]
        for lab in sorted(id2label.keys()):
            col_name = f"prob_{lab}_{id2label[lab].replace(' ', '_')}"
            pred_df[col_name] = np.round(probs[:, lab], 4)
    else:
        pred_df["probability"] = 1.0

    pred_df.to_csv(out_path, index=False, encoding="utf-8-sig")
    return pred_df


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    id2label: Dict[int, str],
    title: str,
    out_path: str | Path,
) -> None:
    """绘制出版级混淆矩阵：格子内同时展示 绝对数量 与 行归一化比例 (%)。"""
    setup_plot_style()
    labels = sorted(id2label.keys())
    class_names: List[str] = [id2label[i] for i in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    cm_norm = cm.astype(float) / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    annot = np.empty_like(cm, dtype=object)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            annot[i, j] = f"{cm[i, j]}\n({cm_norm[i, j] * 100:.1f}%)"

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    sns.heatmap(
        cm_norm,
        annot=annot,
        fmt="",
        cmap="Blues",
        vmin=0.0,
        vmax=1.0,
        xticklabels=class_names,
        yticklabels=class_names,
        linewidths=0.8,
        linecolor="#EAEAEA",
        cbar_kws={"label": "行归一化比例 (Recall)"},
        annot_kws={"size": 10.5, "weight": "bold"},
        ax=ax,
    )
    ax.set_xlabel("预测类别 (Predicted Label)", labelpad=8)
    ax.set_ylabel("真实类别 (True Label)", labelpad=8)
    ax.set_title(title, pad=12)
    plt.xticks(rotation=15, ha="right")
    plt.yticks(rotation=0)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)


def evaluate_and_export(
    model_name: str,
    df: pd.DataFrame,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray],
    id2label: Dict[int, str],
    out_dir: str | Path,
    extra_meta: Optional[Dict] = None,
    plot_title: Optional[str] = None,
) -> Dict:
    """一站式评估、保存 metrics.json、predictions.csv 与混淆矩阵图。"""
    out_dir = Path(out_dir)
    metrics = compute_metrics(df["label"].values, y_pred, id2label)
    if extra_meta:
        metrics["meta"] = extra_meta

    save_json(metrics, out_dir / "metrics" / f"{model_name}.json")
    save_predictions(df, y_pred, probs, id2label, out_dir / "predictions" / f"{model_name}_predictions.csv")
    plot_confusion_matrix(
        df["label"].values,
        y_pred,
        id2label,
        title=plot_title or f"Confusion Matrix: {model_name}",
        out_path=out_dir / "figures" / f"cm_{model_name}.png",
    )
    return metrics
