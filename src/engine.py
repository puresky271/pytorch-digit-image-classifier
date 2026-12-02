"""通用训练、验证与测试评估引擎。"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import classification_report, confusion_matrix
from torch.utils.data import DataLoader

from .utils import count_parameters


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    scheduler: Any | None = None,
    step_scheduler_per_batch: bool = False,
) -> tuple[float, float]:
    """执行单个 Epoch 的前向传播、损失计算、反向传播与参数更新。"""
    model.train()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(inputs)
        loss = criterion(logits, targets)
        loss.backward()
        optimizer.step()

        if scheduler is not None and step_scheduler_per_batch:
            scheduler.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def evaluate_loss_acc(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, float]:
    """在验证集或测试集上评估平均损失与准确率。"""
    model.eval()
    total_loss = 0.0
    correct = 0
    total = 0

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

    return total_loss / total, correct / total


@torch.no_grad()
def full_test_evaluation(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    class_names: tuple[str, ...],
) -> dict[str, Any]:
    """输出完整测试集评估指标：准确率、混淆矩阵、各类别 P/R/F1 与置信度记录。"""
    model.eval()
    total_loss = 0.0
    all_targets: list[int] = []
    all_preds: list[int] = []
    all_confs: list[float] = []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        targets = targets.to(device)
        logits = model(inputs)
        loss = criterion(logits, targets)
        probs = torch.softmax(logits, dim=1)
        confs, preds = probs.max(dim=1)

        total_loss += loss.item() * targets.size(0)
        all_targets.extend(targets.cpu().tolist())
        all_preds.extend(preds.cpu().tolist())
        all_confs.extend(confs.cpu().tolist())

    y_true = np.array(all_targets)
    y_pred = np.array(all_preds)
    y_conf = np.array(all_confs)

    test_acc = float((y_true == y_pred).mean())
    test_loss = float(total_loss / len(y_true))
    cm = confusion_matrix(y_true, y_pred).tolist()
    report = classification_report(
        y_true, y_pred, target_names=list(class_names), output_dict=True, digits=4
    )

    misclassified_indices = np.where(y_true != y_pred)[0]
    # 选取高置信度错例，便于误差分析
    misclassified_sorted = sorted(
        misclassified_indices.tolist(),
        key=lambda idx: float(y_conf[idx]),
        reverse=True,
    )[:24]
    misclassified = [
        {
            "index": int(idx),
            "true": int(y_true[idx]),
            "pred": int(y_pred[idx]),
            "confidence": round(float(y_conf[idx]), 4),
        }
        for idx in misclassified_sorted
    ]

    return {
        "test_loss": round(test_loss, 5),
        "test_acc": round(test_acc, 5),
        "num_errors": int(len(misclassified_indices)),
        "num_samples": int(len(y_true)),
        "confusion_matrix": cm,
        "classification_report": report,
        "top_misclassified": misclassified,
    }


def fit_model(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    test_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    epochs: int,
    class_names: tuple[str, ...],
    scheduler: Any | None = None,
    step_scheduler_per_batch: bool = False,
    checkpoint_path: Path | None = None,
    tag: str = "Model",
) -> dict[str, Any]:
    """完整训练闭环：记录逐轮指标、保存最佳验证权重并在测试集上完成最终评估。"""
    model = model.to(device)
    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
        "lr": [],
        "epoch_time_sec": [],
    }

    best_val_acc = -1.0
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    total_start = time.perf_counter()

    for epoch in range(1, epochs + 1):
        ep_start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]

        train_loss, train_acc = train_one_epoch(
            model=model,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            device=device,
            scheduler=scheduler,
            step_scheduler_per_batch=step_scheduler_per_batch,
        )
        if scheduler is not None and not step_scheduler_per_batch:
            scheduler.step()

        val_loss, val_acc = evaluate_loss_acc(model, val_loader, criterion, device)
        ep_time = time.perf_counter() - ep_start

        history["train_loss"].append(round(train_loss, 5))
        history["train_acc"].append(round(train_acc, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_acc"].append(round(val_acc, 5))
        history["lr"].append(round(float(current_lr), 6))
        history["epoch_time_sec"].append(round(ep_time, 2))

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())

        print(
            f"[{tag}] Epoch {epoch:02d}/{epochs:02d} | "
            f"LR={current_lr:.5f} | "
            f"Train Loss={train_loss:.4f} Acc={train_acc*100:.2f}% | "
            f"Val Loss={val_loss:.4f} Acc={val_acc*100:.2f}% | "
            f"{ep_time:.1f}s",
            flush=True,
        )

    total_time = time.perf_counter() - total_start
    model.load_state_dict(best_state)

    if checkpoint_path is not None:
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model_state_dict": best_state,
                "best_val_acc": best_val_acc,
                "best_epoch": best_epoch,
                "classes": class_names,
            },
            checkpoint_path,
        )

    test_eval = full_test_evaluation(model, test_loader, criterion, device, class_names)
    print(
        f"[{tag}] Best Val Acc={best_val_acc*100:.2f}% (Epoch {best_epoch}) | "
        f"Test Acc={test_eval['test_acc']*100:.2f}% ({test_eval['num_errors']}/{test_eval['num_samples']} errors) | "
        f"Total Time={total_time:.1f}s",
        flush=True,
    )

    return {
        "name": tag,
        "params": count_parameters(model),
        "epochs": epochs,
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 5),
        "total_time_sec": round(total_time, 2),
        "history": history,
        "test": test_eval,
    }
