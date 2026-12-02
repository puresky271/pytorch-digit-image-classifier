"""通用工具模块：随机种子固定、运行环境检测、参数统计与结果持久化。"""

from __future__ import annotations

import json
import os
import platform
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"


def ensure_dirs() -> None:
    """确保项目输出目录存在。"""
    for d in (DATA_DIR, CHECKPOINT_DIR, RESULTS_DIR, FIGURES_DIR):
        d.mkdir(parents=True, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子以保证实验可复现。"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    """自动选择计算设备（无独显时回退至 CPU，并合理设置线程数）。"""
    if torch.cuda.is_available():
        return torch.device("cuda")
    num_cpus = os.cpu_count() or 4
    torch.set_num_threads(min(num_cpus, 16))
    return torch.device("cpu")


def count_parameters(model: nn.Module) -> int:
    """统计模型可训练参数总量。"""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def collect_env_info() -> dict[str, Any]:
    """收集当前软硬件与 PyTorch 环境信息，用于环境验证与报告记录。"""
    import torchvision

    info = {
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "torchvision_version": torchvision.__version__,
        "cuda_available": torch.cuda.is_available(),
        "device": str(get_device()),
        "cpu_logical_cores": os.cpu_count() or 1,
        "torch_num_threads": torch.get_num_threads(),
        "mkldnn_enabled": bool(torch.backends.mkldnn.is_available()),
    }
    return info


def save_json(data: dict[str, Any], path: Path) -> None:
    """将实验指标写入 UTF-8 JSON 文件。"""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)


def load_json(path: Path) -> dict[str, Any]:
    """从 JSON 文件读取实验指标。"""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)
