"""
统一数据适配器模块 (Unified Text-Pair Data Adapter)：
核心思想：无论源数据集是政治访谈回避检测 (QEvasion)，还是问答蕴含匹配 (QNLI)，
只要通过 YAML 配置文件定义字段映射，就能输出完全一致的标准表结构：
    id | text_a | text_b | label | label_name | group | (+ 可选元数据)
从而保证下游的特征提取、模型训练、指标评估、误差分析代码 100% 复用。
"""

from collections import Counter
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
from datasets import load_dataset
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from src.utils import get_timestamp, load_yaml, setup_hf_mirror


def _majority_vote(values) -> Optional[str]:
    """对测试集三名标注员 (annotator1/2/3) 的细粒度标签做多数投票还原。"""
    valid = [str(v).strip() for v in values if v is not None and str(v).strip() != ""]
    if not valid:
        return None
    counts = Counter(valid)
    return counts.most_common(1)[0][0]


class TextPairAdapter:
    """配置驱动的文本对分类数据适配器。"""

    def __init__(self, config_path: str | Path):
        self.config_path = Path(config_path)
        self.cfg = load_yaml(self.config_path)
        self.task_name: str = self.cfg["task_name"]
        self.id2label: Dict[int, str] = {int(k): v for k, v in self.cfg["id2label"].items()}
        self.num_labels: int = len(self.id2label)

    def _standardize_split(self, raw_df: pd.DataFrame, split_name: str) -> pd.DataFrame:
        """将单个原始划分标准化为统一的 text_a / text_b / label / group 格式。"""
        col_a = self.cfg["text_a_column"]
        col_b = self.cfg["text_b_column"]
        col_y = self.cfg["label_column"]
        col_g = self.cfg.get("group_column")
        label_map = self.cfg["label_mapping"]

        df = pd.DataFrame()
        df["id"] = [f"{self.task_name}_{split_name}_{i:05d}" for i in range(len(raw_df))]
        df["text_a"] = raw_df[col_a].fillna("").astype(str).str.strip()
        df["text_b"] = raw_df[col_b].fillna("").astype(str).str.strip()

        # 标签映射（同时兼容字符串标签和整数标签）
        def map_label(val):
            if val in label_map:
                return int(label_map[val])
            if str(val) in label_map:
                return int(label_map[str(val)])
            raise ValueError(f"发现未在配置中定义的标签值: {val!r}")

        df["label"] = raw_df[col_y].apply(map_label).astype(int)
        df["label_name"] = df["label"].map(self.id2label)

        if col_g and col_g in raw_df.columns:
            df["group"] = raw_df[col_g].fillna("UNKNOWN").astype(str)
        else:
            df["group"] = "NONE"

        # 保留附加元数据字段用于 EDA、泄漏检查与误差分析
        for extra in self.cfg.get("extra_columns", []):
            if extra in raw_df.columns:
                df[extra] = raw_df[extra].values

        # QEvasion 特有增强：测试集 evasion_label 官方留空，通过三名标注员多数投票还原
        if (
            self.task_name == "qevasion"
            and "evasion_label" in df.columns
            and {"annotator1", "annotator2", "annotator3"}.issubset(df.columns)
        ):
            missing_mask = df["evasion_label"].isna() | (df["evasion_label"].astype(str).str.strip() == "")
            if missing_mask.any():
                voted = df.loc[missing_mask, ["annotator1", "annotator2", "annotator3"]].apply(
                    lambda row: _majority_vote(row.values), axis=1
                )
                df.loc[missing_mask, "evasion_label_voted"] = voted
                df.loc[~missing_mask, "evasion_label_voted"] = df.loc[~missing_mask, "evasion_label"]
            else:
                df["evasion_label_voted"] = df["evasion_label"]

        return df

    def load(
        self,
        seed: Optional[int] = None,
        train_ratio: float = 1.0,
        use_mirror: bool = False,
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, Dict]:
        """
        加载并标准化数据集，返回 (train_df, val_df, test_df, meta_info)。
        注意：
        - 测试集 (test_df) 严格保持官方原样，绝不参与训练或验证；
        - 若配置了 group_split_val=true，则按采访 url 分组划分验证集，避免同源泄漏；
        - train_ratio 支持 (0, 1] 比例分层抽样（为期末大作业的数据效率实验预留接口）。
        """
        setup_hf_mirror(force_mirror=use_mirror)
        seed = seed if seed is not None else int(self.cfg.get("default_seed", 42))

        ds_name = self.cfg["dataset_name"]
        ds_cfg = self.cfg.get("dataset_config")
        if ds_cfg:
            raw_ds = load_dataset(ds_name, ds_cfg)
        else:
            raw_ds = load_dataset(ds_name)

        raw_train_df = raw_ds[self.cfg["train_split"]].to_pandas()
        raw_test_df = raw_ds[self.cfg["test_split"]].to_pandas()

        full_train_df = self._standardize_split(raw_train_df, "train")
        test_df = self._standardize_split(raw_test_df, "test")

        # 记录原始全量统计（抽样前）
        raw_train_count = len(full_train_df)

        # 若配置了迁移训练集抽样上限（例如 QNLI 取 12,000 条），执行分层抽样保持标签分布一致
        sample_size = self.cfg.get("train_sample_size")
        if sample_size is not None and sample_size < len(full_train_df):
            splitter = StratifiedShuffleSplit(n_splits=1, train_size=int(sample_size), random_state=seed)
            keep_idx, _ = next(splitter.split(full_train_df, full_train_df["label"]))
            full_train_df = full_train_df.iloc[keep_idx].reset_index(drop=True)

        # 切分内部验证集（用于早停与最佳检查点选择）
        val_ratio = float(self.cfg.get("val_ratio", 0.15))
        if self.cfg.get("group_split_val", False) and full_train_df["group"].nunique() > 5:
            gss = GroupShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            tr_idx, va_idx = next(gss.split(full_train_df, full_train_df["label"], groups=full_train_df["group"]))
        else:
            sss = StratifiedShuffleSplit(n_splits=1, test_size=val_ratio, random_state=seed)
            tr_idx, va_idx = next(sss.split(full_train_df, full_train_df["label"]))

        train_df = full_train_df.iloc[tr_idx].reset_index(drop=True)
        val_df = full_train_df.iloc[va_idx].reset_index(drop=True)

        # 数据效率抽样（仅缩减训练子集，验证集与测试集保持恒定以保证公平对比）
        if 0 < train_ratio < 1.0:
            sub_splitter = StratifiedShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
            sub_idx, _ = next(sub_splitter.split(train_df, train_df["label"]))
            train_df = train_df.iloc[sub_idx].reset_index(drop=True)

        meta_info = {
            "task_name": self.task_name,
            "display_name": self.cfg["display_name"],
            "dataset_name": ds_name,
            "dataset_config": ds_cfg,
            "loaded_at": get_timestamp(),
            "seed": seed,
            "train_ratio": train_ratio,
            "raw_train_size": int(raw_train_count),
            "used_full_train_size": int(len(full_train_df)),
            "train_size": int(len(train_df)),
            "val_size": int(len(val_df)),
            "test_size": int(len(test_df)),
            "num_labels": self.num_labels,
            "id2label": self.id2label,
        }
        return train_df, val_df, test_df, meta_info
