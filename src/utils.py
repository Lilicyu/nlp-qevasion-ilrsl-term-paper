"""
通用工具模块：
1. 固定全链路随机种子（Python / NumPy / PyTorch），保障实验严格可复现；
2. 配置 HuggingFace 镜像（便于国内云端 GPU 环境稳定下载模型与数据集）；
3. 配置 matplotlib 中英文字体与出版级学术绘图风格；
4. 统一 JSON / YAML 读写与路径管理。
"""

import json
import os
import random
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import matplotlib
import numpy as np
import yaml

# 默认使用无界面后端，避免服务器/云端环境绘图报错
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def setup_hf_mirror(force_mirror: bool = False) -> str:
    """配置 HuggingFace 端点。如未显式指定，则可按需回退到 hf-mirror。"""
    if force_mirror and not os.environ.get("HF_ENDPOINT"):
        os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
    return os.environ.get("HF_ENDPOINT", "https://huggingface.co")


def set_seed(seed: int = 42) -> None:
    """固定 Python、NumPy 与 PyTorch 的所有随机种子，确保结果可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed(seed)
            torch.cuda.manual_seed_all(seed)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def setup_plot_style() -> None:
    """设置清晰、克制、出版级的高清学术图表风格，同时兼容中文显示。"""
    plt.rcParams.update(
        {
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "font.sans-serif": [
                "Microsoft YaHei",
                "WenQuanYi Zen Hei",
                "Noto Sans CJK SC",
                "SimHei",
                "DejaVu Sans",
            ],
            "axes.unicode_minus": False,
            "axes.edgecolor": "#333333",
            "axes.linewidth": 0.9,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "xtick.labelsize": 10,
            "ytick.labelsize": 10,
            "legend.fontsize": 9.5,
            "grid.alpha": 0.3,
            "grid.linestyle": "--",
        }
    )


def get_project_root() -> Path:
    """返回项目根目录路径。"""
    return Path(__file__).resolve().parent.parent


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """读取 YAML 配置文件。"""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Dict[str, Any], path: str | Path) -> None:
    """以美观缩进格式保存 JSON 结果文件。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def get_timestamp() -> str:
    """获取当前标准化时间戳。"""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")
