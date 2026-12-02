"""实验三：CIFAR-10 彩色自然图像分类拓展实验（数据增强 + Mini-ResNet + OneCycleLR）。"""

from __future__ import annotations

import torch
import torch.nn as nn

from .datasets import CIFAR10_CLASSES_ZH, get_cifar10_loaders
from .engine import fit_model
from .models import MiniResNet
from .utils import (
    CHECKPOINT_DIR,
    RESULTS_DIR,
    ensure_dirs,
    get_device,
    save_json,
    set_seed,
)


def main(epochs: int = 14, batch_size: int = 128) -> None:
    ensure_dirs()
    set_seed(42)
    device = get_device()

    print("=" * 72)
    print("实验三：CIFAR-10 彩色自然图像分类 —— Mini-ResNet + 数据增强")
    print("=" * 72)

    bundle = get_cifar10_loaders(batch_size=batch_size, val_size=5000, seed=42)
    model = MiniResNet(num_classes=10, dropout=0.2)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=4e-3,
        epochs=epochs,
        steps_per_epoch=len(bundle.train_loader),
        pct_start=0.25,
    )

    res = fit_model(
        model=model,
        train_loader=bundle.train_loader,
        val_loader=bundle.val_loader,
        test_loader=bundle.test_loader,
        criterion=criterion,
        optimizer=optimizer,
        device=device,
        epochs=epochs,
        class_names=bundle.classes,
        scheduler=scheduler,
        step_scheduler_per_batch=True,
        checkpoint_path=CHECKPOINT_DIR / "cifar10_miniresnet.pt",
        tag="CIFAR10-MiniResNet",
    )

    payload = {
        "dataset": {
            "name": "CIFAR-10",
            "num_train": bundle.num_train,
            "num_val": bundle.num_val,
            "num_test": bundle.num_test,
            "batch_size": batch_size,
            "epochs": epochs,
            "augmentation": "RandomCrop(32, padding=4) + RandomHorizontalFlip + Normalize",
            "loss": "CrossEntropyLoss(label_smoothing=0.05)",
            "optimizer": "AdamW(weight_decay=2e-4) + OneCycleLR(max_lr=4e-3)",
            "classes": list(bundle.classes),
            "classes_zh": list(CIFAR10_CLASSES_ZH),
        },
        "miniresnet": res,
    }
    save_json(payload, RESULTS_DIR / "cifar10_results.json")


if __name__ == "__main__":
    main()
