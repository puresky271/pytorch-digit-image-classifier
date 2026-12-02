"""实验一（MNIST MLP vs CNN 对比）与实验二（MNIST 超参数消融实验）主入口。"""

from __future__ import annotations

import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from .datasets import MNIST_MEAN, MNIST_STD, get_mnist_loaders
from .engine import fit_model
from .models import MNISTCNN, MNISTMLP
from .utils import (
    CHECKPOINT_DIR,
    DATA_DIR,
    RESULTS_DIR,
    collect_env_info,
    ensure_dirs,
    get_device,
    save_json,
    set_seed,
)


def _build_in_memory_mnist_ablation(
    train_subset_size: int = 15000, val_size: int = 10000, seed: int = 42
) -> tuple[TensorDataset, TensorDataset, TensorDataset, tuple[str, ...]]:
    """将 MNIST 预先标准化并驻留内存，消除逐样本 PIL 解码开销，加速多组消融实验。"""
    raw_train = datasets.MNIST(root=DATA_DIR, train=True, download=True)
    raw_test = datasets.MNIST(root=DATA_DIR, train=False, download=True)

    mean, std = MNIST_MEAN[0], MNIST_STD[0]
    x_all = (raw_train.data.float().unsqueeze(1) / 255.0 - mean) / std
    y_all = raw_train.targets.long()

    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(x_all), generator=gen)
    val_idx = perm[:val_size]
    train_idx = perm[val_size : val_size + train_subset_size]

    x_test = (raw_test.data.float().unsqueeze(1) / 255.0 - mean) / std
    y_test = raw_test.targets.long()

    train_ds = TensorDataset(x_all[train_idx], y_all[train_idx])
    val_ds = TensorDataset(x_all[val_idx], y_all[val_idx])
    test_ds = TensorDataset(x_test, y_test)
    return train_ds, val_ds, test_ds, tuple(str(i) for i in range(10))


def run_main_comparison(device: torch.device, epochs: int = 12) -> dict:
    """实验一：在同划分、同优化器条件下对比 MLP 与改进 CNN。"""
    print("=" * 72)
    print("实验一：MNIST 手写数字识别 —— MLP vs CNN 同条件对比")
    print("=" * 72)

    bundle = get_mnist_loaders(batch_size=128, val_size=10000, seed=42)
    criterion = nn.CrossEntropyLoss()

    # 1. 全连接网络 (MLP)
    set_seed(42)
    mlp = MNISTMLP(hidden1=256, hidden2=128, dropout=0.2)
    mlp_opt = torch.optim.Adam(mlp.parameters(), lr=1e-3, weight_decay=1e-4)
    mlp_sched = torch.optim.lr_scheduler.CosineAnnealingLR(mlp_opt, T_max=epochs)
    mlp_res = fit_model(
        model=mlp,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        test_loader=bundle.test_loader,
        criterion=criterion,
        optimizer=mlp_opt,
        device=device,
        epochs=epochs,
        class_names=bundle.classes,
        scheduler=mlp_sched,
        checkpoint_path=CHECKPOINT_DIR / "mnist_mlp.pt",
        tag="MNIST-MLP",
    )

    # 2. 改进卷积神经网络 (CNN)
    set_seed(42)
    cnn = MNISTCNN(dropout=0.3)
    cnn_opt = torch.optim.Adam(cnn.parameters(), lr=1e-3, weight_decay=1e-4)
    cnn_sched = torch.optim.lr_scheduler.CosineAnnealingLR(cnn_opt, T_max=epochs)
    cnn_res = fit_model(
        model=cnn,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        test_loader=bundle.test_loader,
        criterion=criterion,
        optimizer=cnn_opt,
        device=device,
        epochs=epochs,
        class_names=bundle.classes,
        scheduler=cnn_sched,
        checkpoint_path=CHECKPOINT_DIR / "mnist_cnn.pt",
        tag="MNIST-CNN",
    )

    payload = {
        "dataset": {
            "name": "MNIST",
            "num_train": bundle.num_train,
            "num_val": bundle.num_val,
            "num_test": bundle.num_test,
            "batch_size": 128,
            "epochs": epochs,
            "loss": "CrossEntropyLoss",
            "optimizer": "Adam(lr=1e-3, weight_decay=1e-4) + CosineAnnealingLR",
        },
        "mlp": mlp_res,
        "cnn": cnn_res,
    }
    save_json(payload, RESULTS_DIR / "mnist_results.json")
    return payload


def run_ablation_study(
    device: torch.device, epochs: int = 5, train_subset_size: int = 10000
) -> dict:
    """实验二：基于 MNIST-CNN 的超参数消融对比（优化器 / 学习率 / Batch Size）。"""
    print("\n" + "=" * 72)
    print(f"实验二：MNIST 超参数消融实验（{train_subset_size} 训练子集 / 全量测试集 / {epochs} Epochs）")
    print("=" * 72)

    train_ds, val_ds, test_ds, classes = _build_in_memory_mnist_ablation(
        train_subset_size=train_subset_size, val_size=5000, seed=42
    )
    val_loader = DataLoader(val_ds, batch_size=256, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=256, shuffle=False)
    criterion = nn.CrossEntropyLoss()

    ablation: dict[str, list[dict]] = {
        "optimizers": [],
        "learning_rates": [],
        "batch_sizes": [],
    }
    cache: dict[tuple[str, float, int], dict] = {}

    def run_single(label: str, opt_name: str, lr: float, batch_size: int) -> dict:
        key = (opt_name, lr, batch_size)
        if key in cache:
            reused = dict(cache[key])
            reused["label"] = label
            print(f"[Ablation-{label}] 复用同配置基准结果 -> Test Acc={reused['test_acc']*100:.2f}%", flush=True)
            return reused

        set_seed(42)
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
        model = MNISTCNN(dropout=0.3)
        if opt_name == "sgd":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        elif opt_name == "sgd_momentum":
            optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=1e-4)
        else:
            optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)

        res = fit_model(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            test_loader=test_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            epochs=epochs,
            class_names=classes,
            tag=f"Ablation-{label}",
        )
        entry = {
            "label": label,
            "optimizer": opt_name,
            "lr": lr,
            "batch_size": batch_size,
            "best_val_acc": res["best_val_acc"],
            "test_acc": res["test"]["test_acc"],
            "total_time_sec": res["total_time_sec"],
            "val_acc_curve": res["history"]["val_acc"],
            "train_loss_curve": res["history"]["train_loss"],
        }
        cache[key] = entry
        return entry

    # A. 优化器对比
    for label, opt_name, lr in [
        ("SGD (lr=0.01)", "sgd", 1e-2),
        ("SGD+Momentum (lr=0.01)", "sgd_momentum", 1e-2),
        ("Adam (lr=0.001)", "adam", 1e-3),
    ]:
        ablation["optimizers"].append(run_single(label, opt_name, lr, batch_size=128))

    # B. 学习率对比（固定 Adam, BS=128）
    for label, lr in [
        ("LR = 1e-2", 1e-2),
        ("LR = 1e-3", 1e-3),
        ("LR = 1e-4", 1e-4),
    ]:
        ablation["learning_rates"].append(run_single(label, "adam", lr, batch_size=128))

    # C. Batch Size 对比（固定 Adam, lr=1e-3）
    for bs in (32, 64, 256):
        ablation["batch_sizes"].append(run_single(f"BS = {bs}", "adam", 1e-3, batch_size=bs))

    payload = {
        "epochs": epochs,
        "train_subset_size": train_subset_size,
        "ablation": ablation,
    }
    save_json(payload, RESULTS_DIR / "mnist_ablation.json")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser(description="MNIST 对比实验与超参数消融实验")
    parser.add_argument("--ablation-only", action="store_true", help="仅运行超参数消融实验")
    args = parser.parse_args()

    ensure_dirs()
    device = get_device()
    env_info = collect_env_info()
    save_json(env_info, RESULTS_DIR / "env_info.json")
    print("环境信息:", env_info)

    if not args.ablation_only:
        run_main_comparison(device=device, epochs=12)
    run_ablation_study(device=device, epochs=5, train_subset_size=10000)


if __name__ == "__main__":
    main()
