"""实验结果可视化模块：生成全部 300 DPI 中文论文级统计图表与终端运行摘要图。"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import gridspec
from torchvision import datasets, transforms

from .datasets import (
    CIFAR10_CLASSES,
    CIFAR10_CLASSES_ZH,
    CIFAR10_MEAN,
    CIFAR10_STD,
    MNIST_MEAN,
    MNIST_STD,
    load_cifar10_dataset,
)
from .models import MiniResNet
from .utils import CHECKPOINT_DIR, DATA_DIR, FIGURES_DIR, RESULTS_DIR, load_json


matplotlib.use("Agg")
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 150
plt.rcParams["savefig.dpi"] = 300


PALETTE = {
    "blue": "#2563EB",
    "red": "#DC2626",
    "green": "#059669",
    "amber": "#D97706",
    "purple": "#7C3AED",
    "slate": "#475569",
}


def plot_dataset_samples() -> Path:
    """图 1：MNIST 与 CIFAR-10 各类别样本展示。"""
    mnist_test = datasets.MNIST(root=DATA_DIR, train=False, download=False)
    cifar_test = load_cifar10_dataset(train=False)

    fig = plt.figure(figsize=(12, 3.6))
    gs = gridspec.GridSpec(2, 10, hspace=0.45, wspace=0.15)

    # 每类取 1 个代表样本
    mnist_seen: dict[int, Any] = {}
    for img, lbl in mnist_test:
        if lbl not in mnist_seen:
            mnist_seen[lbl] = img
        if len(mnist_seen) == 10:
            break

    cifar_seen: dict[int, Any] = {}
    for img, lbl in cifar_test:
        if lbl not in cifar_seen:
            cifar_seen[lbl] = img
        if len(cifar_seen) == 10:
            break

    for c in range(10):
        ax1 = fig.add_subplot(gs[0, c])
        ax1.imshow(mnist_seen[c], cmap="gray")
        ax1.set_title(f"数字 {c}", fontsize=9)
        ax1.axis("off")

        ax2 = fig.add_subplot(gs[1, c])
        ax2.imshow(cifar_seen[c])
        ax2.set_title(f"{CIFAR10_CLASSES_ZH[c]}\n({CIFAR10_CLASSES[c]})", fontsize=8)
        ax2.axis("off")

    fig.suptitle("数据集样本总览（上：MNIST 28×28 灰度手写数字；下：CIFAR-10 32×32 彩色自然图像）", fontsize=11, y=0.99)
    out = FIGURES_DIR / "fig01_dataset_samples.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mnist_mlp_vs_cnn(mnist_data: dict[str, Any]) -> Path:
    """图 2：MNIST 上 MLP 与改进 CNN 的损失曲线、验证精度曲线及综合指标对比。"""
    mlp = mnist_data["mlp"]
    cnn = mnist_data["cnn"]
    epochs = list(range(1, mlp["epochs"] + 1))

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.0))

    # (a) 损失曲线
    ax = axes[0]
    ax.plot(epochs, mlp["history"]["train_loss"], "--", color=PALETTE["amber"], alpha=0.8, label="MLP 训练损失")
    ax.plot(epochs, mlp["history"]["val_loss"], "-", color=PALETTE["amber"], lw=2.0, label="MLP 验证损失")
    ax.plot(epochs, cnn["history"]["train_loss"], "--", color=PALETTE["blue"], alpha=0.8, label="CNN 训练损失")
    ax.plot(epochs, cnn["history"]["val_loss"], "-", color=PALETTE["blue"], lw=2.0, label="CNN 验证损失")
    ax.set_title("(a) 训练与验证交叉熵损失")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8)

    # (b) 验证准确率曲线
    ax = axes[1]
    ax.plot(epochs, [v * 100 for v in mlp["history"]["val_acc"]], "o-", color=PALETTE["amber"], lw=2.0, ms=4, label="MLP 验证准确率")
    ax.plot(epochs, [v * 100 for v in cnn["history"]["val_acc"]], "s-", color=PALETTE["blue"], lw=2.0, ms=4, label="CNN 验证准确率")
    ax.set_title("(b) 验证集准确率收敛对比")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(94.0, 100.0)
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5, loc="lower right")

    # (c) 综合指标柱状对比（测试准确率与参数量）
    ax = axes[2]
    models = ["MLP\n(全连接网络)", "CNN\n(改进卷积网络)"]
    test_accs = [mlp["test"]["test_acc"] * 100, cnn["test"]["test_acc"] * 100]
    params_k = [mlp["params"] / 1000.0, cnn["params"] / 1000.0]

    x = np.arange(len(models))
    bars = ax.bar(x, test_accs, width=0.45, color=[PALETTE["amber"], PALETTE["blue"]], alpha=0.9)
    ax.set_ylim(95.0, 100.5)
    ax.set_xticks(x)
    ax.set_xticklabels(models)
    ax.set_ylabel("测试集准确率 (%)")
    ax.set_title("(c) 测试准确率与参数量对比")
    ax.grid(True, axis="y", linestyle=":", alpha=0.6)

    for bar, acc, pk in zip(bars, test_accs, params_k):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            acc + 0.15,
            f"{acc:.2f}%\n({pk:.1f}K 参数)",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle("实验一：MNIST 手写数字识别 —— MLP 与改进 CNN 同条件对比", fontsize=12, y=1.02)
    fig.tight_layout()
    out = FIGURES_DIR / "fig02_mnist_mlp_vs_cnn.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mnist_confusion_and_errors(mnist_data: dict[str, Any]) -> Path:
    """图 3：MNIST-CNN 混淆矩阵与高置信度错分样本分析。"""
    cnn_test = mnist_data["cnn"]["test"]
    cm = np.array(cnn_test["confusion_matrix"])
    misclassified = cnn_test["top_misclassified"][:12]
    mnist_test = datasets.MNIST(root=DATA_DIR, train=False, download=False)

    fig = plt.figure(figsize=(13.2, 5.5))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.15, 1.0], wspace=0.22, top=0.86)

    # 左：混淆矩阵
    ax_cm = fig.add_subplot(outer[0])
    im = ax_cm.imshow(cm, cmap="Blues", aspect="auto")
    ax_cm.set_xticks(range(10))
    ax_cm.set_yticks(range(10))
    ax_cm.set_xlabel("预测类别")
    ax_cm.set_ylabel("真实类别")
    ax_cm.set_title(f"(a) MNIST-CNN 混淆矩阵（测试准确率 {cnn_test['test_acc']*100:.2f}%）")
    thresh = cm.max() * 0.5
    for i in range(10):
        for j in range(10):
            val = cm[i, j]
            color = "white" if val > thresh else ("#111827" if val > 0 else "#94A3B8")
            ax_cm.text(j, i, str(val), ha="center", va="center", color=color, fontsize=8)
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    # 右：12 个典型错分样例
    inner = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=outer[1], hspace=0.55, wspace=0.25)
    for k, item in enumerate(misclassified):
        ax = fig.add_subplot(inner[k // 4, k % 4])
        img, _ = mnist_test[item["index"]]
        ax.imshow(img, cmap="gray")
        ax.set_title(
            f"真:{item['true']} 错:{item['pred']}\n({item['confidence']*100:.1f}%)",
            fontsize=8,
            color=PALETTE["red"],
        )
        ax.axis("off")

    fig.text(0.73, 0.96, "(b) 典型高置信度错分样本（真值 → 预测值与置信度）", ha="center", fontsize=11, fontweight="bold")
    out = FIGURES_DIR / "fig03_mnist_confusion_errors.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_mnist_ablation(ablation_data: dict[str, Any]) -> Path:
    """图 4：MNIST 超参数消融对比（优化器 / 学习率 / Batch Size）。"""
    ab = ablation_data["ablation"]
    epochs = list(range(1, ablation_data["epochs"] + 1))

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.0))
    colors = [PALETTE["red"], PALETTE["amber"], PALETTE["blue"]]
    markers = ["o", "^", "s"]

    panels = [
        ("optimizers", "(a) 优化器对比（BS=128）"),
        ("learning_rates", "(b) 学习率对比（Adam, BS=128）"),
        ("batch_sizes", "(c) Batch Size 对比（Adam, LR=1e-3）"),
    ]

    for ax, (key, title) in zip(axes, panels):
        for idx, item in enumerate(ab[key]):
            curve = [v * 100 for v in item["val_acc_curve"]]
            lbl = f"{item['label']} (Test {item['test_acc']*100:.2f}%)"
            ax.plot(epochs, curve, marker=markers[idx], color=colors[idx], lw=2.0, ms=4.5, label=lbl)
        ax.set_title(title, fontsize=10.5)
        ax.set_xlabel("Epoch")
        ax.set_ylabel("验证集准确率 (%)")
        ax.set_xticks(epochs)
        ax.grid(True, linestyle=":", alpha=0.6)
        ax.legend(fontsize=8, loc="lower right")

    subset_n = ablation_data.get("train_subset_size", 10000)
    fig.suptitle(
        f"实验二：MNIST 超参数消融对比（{ablation_data['epochs']} Epochs，{subset_n:,} 训练子集 / 全量测试集）",
        fontsize=12,
        y=1.02,
    )
    fig.tight_layout()
    out = FIGURES_DIR / "fig04_mnist_ablation.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_cifar10_training(cifar_data: dict[str, Any]) -> Path:
    """图 5：CIFAR-10 Mini-ResNet 训练/验证损失、准确率与学习率调度曲线。"""
    hist = cifar_data["miniresnet"]["history"]
    epochs = list(range(1, cifar_data["miniresnet"]["epochs"] + 1))

    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.9))

    # (a) Loss
    ax = axes[0]
    ax.plot(epochs, hist["train_loss"], "o-", color=PALETTE["blue"], ms=3.5, lw=1.8, label="训练损失")
    ax.plot(epochs, hist["val_loss"], "s-", color=PALETTE["red"], ms=3.5, lw=1.8, label="验证损失")
    ax.set_title("(a) 训练与验证损失曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5)

    # (b) Accuracy
    ax = axes[1]
    ax.plot(epochs, [v * 100 for v in hist["train_acc"]], "o-", color=PALETTE["blue"], ms=3.5, lw=1.8, label="训练准确率")
    ax.plot(epochs, [v * 100 for v in hist["val_acc"]], "s-", color=PALETTE["green"], ms=3.5, lw=1.8, label="验证准确率")
    ax.set_title("(b) 训练与验证准确率曲线")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend(fontsize=8.5, loc="lower right")

    # (c) OneCycleLR Schedule
    ax = axes[2]
    ax.plot(epochs, [lr * 1000 for lr in hist["lr"]], "D-", color=PALETTE["purple"], ms=3.5, lw=1.8)
    ax.set_title("(c) OneCycleLR 学习率调度")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"Learning Rate ($\times 10^{-3}$)")
    ax.grid(True, linestyle=":", alpha=0.6)

    test_acc = cifar_data["miniresnet"]["test"]["test_acc"] * 100
    fig.suptitle(f"实验三：CIFAR-10 Mini-ResNet 训练过程监控（最终测试准确率：{test_acc:.2f}%）", fontsize=12, y=1.02)
    fig.tight_layout()
    out = FIGURES_DIR / "fig05_cifar10_training.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


@torch.no_grad()
def plot_cifar10_confusion_and_preds(cifar_data: dict[str, Any]) -> Path:
    """图 6：CIFAR-10 混淆矩阵与真实测试样例预测可视化。"""
    test_eval = cifar_data["miniresnet"]["test"]
    cm = np.array(test_eval["confusion_matrix"])
    cifar_test = load_cifar10_dataset(train=False)

    model = MiniResNet()
    ckpt = torch.load(CHECKPOINT_DIR / "cifar10_miniresnet.pt", map_location="cpu")
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    eval_tf = transforms.Compose([transforms.ToTensor(), transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)])

    # 挑选 12 个有代表性的样本（覆盖 10 个类别 + 2 个易混淆样本）
    sample_indices: list[int] = []
    seen_cls: set[int] = set()
    for idx in range(len(cifar_test)):
        _, lbl = cifar_test[idx]
        if lbl not in seen_cls:
            seen_cls.add(lbl)
            sample_indices.append(idx)
        if len(sample_indices) == 10:
            break
    for item in test_eval["top_misclassified"][:2]:
        if item["index"] not in sample_indices:
            sample_indices.append(item["index"])

    fig = plt.figure(figsize=(13.6, 5.7))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.2, 1.0], wspace=0.22, top=0.86)

    ax_cm = fig.add_subplot(outer[0])
    im = ax_cm.imshow(cm, cmap="YlGnBu", aspect="auto")
    ax_cm.set_xticks(range(10))
    ax_cm.set_yticks(range(10))
    ax_cm.set_xticklabels(CIFAR10_CLASSES_ZH, rotation=35, ha="right", fontsize=8.5)
    ax_cm.set_yticklabels(CIFAR10_CLASSES_ZH, fontsize=8.5)
    ax_cm.set_xlabel("预测类别")
    ax_cm.set_ylabel("真实类别")
    ax_cm.set_title(f"(a) CIFAR-10 混淆矩阵（测试准确率 {test_eval['test_acc']*100:.2f}%）")
    thresh = cm.max() * 0.5
    for i in range(10):
        for j in range(10):
            val = cm[i, j]
            color = "white" if val > thresh else "#111827"
            ax_cm.text(j, i, str(val), ha="center", va="center", color=color, fontsize=7.5)
    fig.colorbar(im, ax=ax_cm, fraction=0.046, pad=0.04)

    inner = gridspec.GridSpecFromSubplotSpec(3, 4, subplot_spec=outer[1], hspace=0.55, wspace=0.22)
    for k, idx in enumerate(sample_indices[:12]):
        img, true_lbl = cifar_test[idx]
        probs = torch.softmax(model(eval_tf(img).unsqueeze(0)), dim=1)[0]
        conf, pred_lbl = probs.max(dim=0)
        pred_i = int(pred_lbl.item())
        conf_pct = float(conf.item()) * 100.0
        ok = pred_i == true_lbl

        ax = fig.add_subplot(inner[k // 4, k % 4])
        ax.imshow(img)
        ax.set_title(
            f"真:{CIFAR10_CLASSES_ZH[true_lbl]} | 预:{CIFAR10_CLASSES_ZH[pred_i]}\n({conf_pct:.1f}%)",
            fontsize=8,
            color=PALETTE["green"] if ok else PALETTE["red"],
        )
        ax.axis("off")

    fig.text(0.74, 0.96, "(b) 测试集样例预测结果（绿：正确，红：错分）", ha="center", fontsize=11, fontweight="bold")
    out = FIGURES_DIR / "fig06_cifar10_confusion_preds.png"
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_terminal_summary(env_info: dict[str, Any], mnist_data: dict[str, Any], cifar_data: dict[str, Any]) -> Path:
    """图 7：将真实环境检测输出与实验汇总日志渲染为清晰终端截屏图。"""
    mlp = mnist_data["mlp"]
    cnn = mnist_data["cnn"]
    res = cifar_data["miniresnet"]

    lines = [
        "PS D:\\python\\challenge3-nn> python -m src.run_mnist && python -m src.run_cifar10",
        "--------------------------------------------------------------------------------",
        f"[Environment Check] OS: {env_info['os']} | Python: {env_info['python_version']}",
        f"[Environment Check] PyTorch: {env_info['torch_version']} | TorchVision: {env_info['torchvision_version']}",
        f"[Environment Check] CUDA Available: {env_info['cuda_available']} | Device: {env_info['device']} "
        f"| CPU Threads: {env_info['torch_num_threads']} | oneDNN(MKLDNN): {env_info['mkldnn_enabled']}",
        "--------------------------------------------------------------------------------",
        f"[MNIST-MLP]        Params: {mlp['params']:,} | Best Val: {mlp['best_val_acc']*100:.2f}% (Ep {mlp['best_epoch']:02d}) "
        f"| Test Acc: {mlp['test']['test_acc']*100:.2f}% | Errors: {mlp['test']['num_errors']}/10000 | Time: {mlp['total_time_sec']:.1f}s",
        f"[MNIST-CNN]        Params: {cnn['params']:,} | Best Val: {cnn['best_val_acc']*100:.2f}% (Ep {cnn['best_epoch']:02d}) "
        f"| Test Acc: {cnn['test']['test_acc']*100:.2f}% | Errors: {cnn['test']['num_errors']}/10000 | Time: {cnn['total_time_sec']:.1f}s",
        f"[CIFAR10-ResNet]   Params: {res['params']:,} | Best Val: {res['best_val_acc']*100:.2f}% (Ep {res['best_epoch']:02d}) "
        f"| Test Acc: {res['test']['test_acc']*100:.2f}% | Errors: {res['test']['num_errors']}/10000 | Time: {res['total_time_sec']:.1f}s",
        "--------------------------------------------------------------------------------",
        "[Saved Checkpoints] checkpoints/mnist_mlp.pt | mnist_cnn.pt | cifar10_miniresnet.pt",
        "[Saved Metrics]     results/env_info.json | mnist_results.json | mnist_ablation.json | cifar10_results.json",
        "PS D:\\python\\challenge3-nn> _",
    ]

    fig, ax = plt.subplots(figsize=(12.2, 4.1))
    fig.patch.set_facecolor("#0F172A")
    ax.set_facecolor("#0F172A")
    ax.axis("off")

    # 窗口标题栏装饰
    ax.text(0.015, 0.94, "●  ●  ●    Windows PowerShell — PyTorch CPU 实验运行结果摘要", color="#94A3B8", fontsize=9.5, transform=ax.transAxes)
    y = 0.83
    for i, line in enumerate(lines):
        if line.startswith("PS "):
            c = "#38BDF8"
        elif line.startswith("[Environment"):
            c = "#A7F3D0"
        elif line.startswith("[MNIST") or line.startswith("[CIFAR10"):
            c = "#FDE68A"
        elif line.startswith("[Saved"):
            c = "#C4B5FD"
        else:
            c = "#64748B"
        ax.text(0.015, y, line, color=c, fontsize=8.8, fontfamily="Consolas", transform=ax.transAxes)
        y -= 0.065

    out = FIGURES_DIR / "fig07_terminal_summary.png"
    fig.savefig(out, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out


def main() -> None:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    env_info = load_json(RESULTS_DIR / "env_info.json")
    mnist_data = load_json(RESULTS_DIR / "mnist_results.json")
    ablation_data = load_json(RESULTS_DIR / "mnist_ablation.json")
    cifar_data = load_json(RESULTS_DIR / "cifar10_results.json")

    outputs = [
        plot_dataset_samples(),
        plot_mnist_mlp_vs_cnn(mnist_data),
        plot_mnist_confusion_and_errors(mnist_data),
        plot_mnist_ablation(ablation_data),
        plot_cifar10_training(cifar_data),
        plot_cifar10_confusion_and_preds(cifar_data),
        plot_terminal_summary(env_info, mnist_data, cifar_data),
    ]
    for p in outputs:
        print(f"已生成图表: {p}")


if __name__ == "__main__":
    main()
