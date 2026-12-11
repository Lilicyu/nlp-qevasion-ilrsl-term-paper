"""统一适配 src.metrics 接口的辅助封装，确保所有大作业脚本参数 100% 对齐。"""

from pathlib import Path
from typing import Dict, List, Optional, Union

import numpy as np
import pandas as pd

from src.metrics import compute_metrics as _src_compute_metrics
from src.metrics import save_predictions
from src.utils import save_json


def _to_id2label(labels_or_dict: Union[List[str], Dict[int, str]]) -> Dict[int, str]:
    if isinstance(labels_or_dict, dict):
        return {int(k): str(v) for k, v in labels_or_dict.items()}
    return {i: str(name) for i, name in enumerate(labels_or_dict)}


def compute_metrics_compat(y_true: np.ndarray, y_pred: np.ndarray, label_names) -> Dict:
    return _src_compute_metrics(np.asarray(y_true), np.asarray(y_pred), _to_id2label(label_names))


def export_eval_bundle(
    df_test: pd.DataFrame,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: Optional[np.ndarray],
    label_names,
    pred_csv_path: Union[str, Path],
    metric_json_path: Union[str, Path],
    extra_meta: Optional[Dict] = None,
) -> Dict:
    id2label = _to_id2label(label_names)
    metrics = _src_compute_metrics(np.asarray(y_true), np.asarray(y_pred), id2label)
    if extra_meta:
        metrics["meta"] = extra_meta
    save_predictions(df_test, np.asarray(y_pred), probs, id2label, pred_csv_path)
    save_json(metrics, metric_json_path)
    return metrics
