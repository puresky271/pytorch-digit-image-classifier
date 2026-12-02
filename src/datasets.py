"""数据集加载与划分模块：支持 MNIST 与 CIFAR-10 的标准化、数据增强与 Train/Val/Test 划分。"""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .utils import DATA_DIR


MNIST_MEAN = (0.1307,)
MNIST_STD = (0.3081,)

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
CIFAR10_CLASSES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)
CIFAR10_CLASSES_ZH = (
    "飞机",
    "汽车",
    "鸟类",
    "猫",
    "鹿",
    "狗",
    "青蛙",
    "马",
    "船",
    "卡车",
)


@dataclass
class DataBundle:
    """封装训练、验证与测试 DataLoader 及元信息。"""

    train_loader: DataLoader
    val_loader: DataLoader
    test_loader: DataLoader
    num_train: int
    num_val: int
    num_test: int
    classes: tuple[str, ...]


def get_mnist_loaders(
    batch_size: int = 128,
    val_size: int = 10000,
    seed: int = 42,
    num_workers: int = 0,
) -> DataBundle:
    """加载 MNIST 并规范划分为 50,000 训练 / 10,000 验证 / 10,000 测试。"""
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )
    train_tf = transforms.Compose(
        [
            transforms.RandomAffine(degrees=8, translate=(0.06, 0.06)),
            transforms.ToTensor(),
            transforms.Normalize(MNIST_MEAN, MNIST_STD),
        ]
    )

    full_train_aug = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=train_tf)
    full_train_eval = datasets.MNIST(root=DATA_DIR, train=True, download=True, transform=eval_tf)
    test_ds = datasets.MNIST(root=DATA_DIR, train=False, download=True, transform=eval_tf)

    total_train = len(full_train_aug)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total_train, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_subset = Subset(full_train_aug, train_indices)
    val_subset = Subset(full_train_eval, val_indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_subset, batch_size=256, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False, num_workers=num_workers
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_train=len(train_indices),
        num_val=len(val_indices),
        num_test=len(test_ds),
        classes=tuple(str(i) for i in range(10)),
    )


class ParquetCIFAR10(Dataset):
    """从官方 uoft-cs/cifar10 Parquet 文件快速加载并内存缓存 CIFAR-10。"""

    def __init__(self, parquet_path, transform: Any | None = None) -> None:
        import pyarrow.parquet as pq

        table = pq.read_table(parquet_path)
        img_col = table.column("img").to_pylist()
        self.images = np.stack(
            [np.array(Image.open(io.BytesIO(item["bytes"])).convert("RGB"), dtype=np.uint8) for item in img_col],
            axis=0,
        )
        self.labels: list[int] = [int(v) for v in table.column("label").to_pylist()]
        self.transform = transform

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> tuple[Any, int]:
        img = Image.fromarray(self.images[idx])
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[idx]


def load_cifar10_dataset(train: bool, transform: Any | None = None) -> Dataset:
    """优先使用本地 Parquet 镜像缓存，否则回退至 torchvision 标准下载接口。"""
    pq_file = DATA_DIR / "cifar10_parquet" / ("train.parquet" if train else "test.parquet")
    if pq_file.exists():
        return ParquetCIFAR10(pq_file, transform=transform)
    return datasets.CIFAR10(root=DATA_DIR, train=train, download=True, transform=transform)


def get_cifar10_loaders(
    batch_size: int = 128,
    val_size: int = 5000,
    seed: int = 42,
    num_workers: int = 0,
) -> DataBundle:
    """加载 CIFAR-10 并划分为 45,000 训练 / 5,000 验证 / 10,000 测试，训练集含数据增强。"""
    train_tf = transforms.Compose(
        [
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )
    eval_tf = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
        ]
    )

    full_train_aug = load_cifar10_dataset(train=True, transform=train_tf)
    full_train_eval = load_cifar10_dataset(train=True, transform=eval_tf)
    test_ds = load_cifar10_dataset(train=False, transform=eval_tf)

    total_train = len(full_train_aug)
    generator = torch.Generator().manual_seed(seed)
    perm = torch.randperm(total_train, generator=generator).tolist()
    val_indices = perm[:val_size]
    train_indices = perm[val_size:]

    train_subset = Subset(full_train_aug, train_indices)
    val_subset = Subset(full_train_eval, val_indices)

    train_loader = DataLoader(
        train_subset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_subset, batch_size=256, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=256, shuffle=False, num_workers=num_workers
    )

    return DataBundle(
        train_loader=train_loader,
        val_loader=val_loader,
        test_loader=test_loader,
        num_train=len(train_indices),
        num_val=len(val_indices),
        num_test=len(test_ds),
        classes=CIFAR10_CLASSES,
    )
