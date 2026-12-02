# PyTorch 手写体数字识别与彩色图像分类系统

[![Python](https://img.shields.io/badge/Python-3.11%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.11%2B%20CPU-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

面向《挑战课题—Python编程》**挑战课题 (III)：神经网络编程 —— 基于 PyTorch 的手写体数字识别 / 图像分类系统程序设计** 的完整可复现实现。项目针对**无独立显卡（纯 CPU）**开发环境进行了结构与算力优化，覆盖从数据划分、模型对比、超参数消融、复杂彩色图像拓展到 Tkinter 桌面交互识别及自动化 Word / XeLaTeX 报告生成的完整工程闭环。

---

## 核心实验结果

所有实验均在 **Windows 11 + 16 逻辑核 CPU + PyTorch 2.11.0+cpu（启用 oneDNN / MKLDNN）**、固定随机种子 `seed=42` 条件下实测完成：

| 实验任务 | 模型结构 | 参数量 | 数据划分（Train / Val / Test） | 最佳验证准确率 | 独立测试准确率 | CPU 耗时 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **实验一：MNIST** | `MNISTMLP`（三层全连接 + BN + Dropout） | 235,914 | 50k / 10k / 10k | 98.67% | 98.79%（错分 121） | 191.3 s |
| **实验一：MNIST** | `MNISTCNN`（改进卷积网络 + BN + Dropout） | **188,650**（↓20.0%） | 50k / 10k / 10k | **99.51%** | **99.56%**（仅错分 **44**） | 457.4 s |
| **实验三：CIFAR-10** | `MiniResNet`（3 阶段残差网络 + 数据增强 + OneCycleLR） | 866,058 | 45k / 5k / 10k | **88.10%** | **87.31%**（Macro F1 87.28%） | 1163.5 s |

### 实验二：MNIST-CNN 超参数消融对比（5 Epochs，10,000 训练子集 / 全量测试集）

| 分组 | 配置 | 最佳验证准确率 | 测试集准确率 | 训练耗时 |
| :--- | :--- | :---: | :---: | :---: |
| 优化器 | `SGD (lr=0.01)` | 95.38% | 95.83% | 31.6 s |
| 优化器 | `SGD + Momentum (lr=0.01)` | 97.92% | 98.23% | 30.1 s |
| 优化器 | `Adam (lr=0.001)` | **98.40%** | **98.47%** | 31.0 s |
| 学习率 | `LR = 1e-2`（Adam） | 97.06% | 97.58% | 28.0 s |
| 学习率 | `LR = 1e-3`（Adam） | **98.40%** | **98.47%** | 31.0 s |
| 学习率 | `LR = 1e-4`（Adam） | 96.62% | 97.01% | 30.0 s |
| Batch Size | `BS = 32`（Adam, `lr=1e-3`） | **98.42%** | **98.66%** | 43.0 s |
| Batch Size | `BS = 64`（Adam, `lr=1e-3`） | 98.28% | 98.47% | 29.9 s |
| Batch Size | `BS = 256`（Adam, `lr=1e-3`） | 98.12% | 98.34% | **28.8 s** |

---

## 实验图表与交互系统预览

<p align="center">
  <img src="results/figures/fig02_mnist_mlp_vs_cnn.png" width="95%" alt="MNIST MLP vs CNN Comparison" />
</p>

<p align="center">
  <img src="results/figures/fig05_cifar10_training.png" width="95%" alt="CIFAR-10 MiniResNet Training Curves" />
</p>

<p align="center">
  <img src="results/figures/fig08_gui_mnist.png" width="48%" alt="Tkinter GUI MNIST" />
  <img src="results/figures/fig09_gui_cifar10.png" width="48%" alt="Tkinter GUI CIFAR-10" />
</p>

---

## 项目目录结构

```text
.
├── src/
│   ├── utils.py            # 随机种子、CPU 线程配置、环境验证与 JSON 工具
│   ├── datasets.py         # MNIST / CIFAR-10 数据划分、标准化与数据增强
│   ├── models.py           # MNISTMLP、MNISTCNN、ResidualBlock 与 MiniResNet
│   ├── engine.py           # 通用训练、验证、最佳权重保存与混淆矩阵评估引擎
│   ├── run_mnist.py        # 实验一（MLP vs CNN）与实验二（超参数消融）入口
│   ├── run_cifar10.py      # 实验三（CIFAR-10 Mini-ResNet 分类）入口
│   ├── visualize.py        # 生成 7 张 300 DPI 中文论文图表与终端摘要图
│   └── gui_app.py          # Tkinter 双模式桌面识别系统（手写画板 + 图片分类）
├── scripts/
│   ├── generate_docx.py    # 自动生成排版规范的 Word 设计报告 (.docx)
│   └── generate_latex.py   # 自动生成 XeLaTeX 源码并编译 PDF 成品 (.pdf)
├── checkpoints/            # 训练好的模型权重（mnist_mlp.pt / mnist_cnn.pt / cifar10_miniresnet.pt）
├── results/                # 原始 JSON 实验指标与全部高清图表（results/figures/）
├── report/
│   └── main.tex            # XeLaTeX 报告源码（顶部宏变量可一键修改班级/学号/姓名）
├── output/
│   ├── 挑战课题III_设计报告.docx
│   └── 挑战课题III_设计报告.pdf
├── requirements.txt
└── LICENSE
```

---

## 快速开始

### 1. 安装依赖（无独显 CPU 环境）

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

### 2. 复现全部实验

```bash
# 实验一（MNIST MLP vs CNN）+ 实验二（9 组超参数消融）
python -m src.run_mnist

# 实验三（CIFAR-10 Mini-ResNet 彩色图像分类）
python -m src.run_cifar10

# 生成全部 300 DPI 实验图表
python -m src.visualize
```

### 3. 启动桌面交互识别系统

仓库已内置训练好的模型权重（`checkpoints/`），克隆后无需重新训练即可直接体验：

```bash
python -m src.gui_app
```

- **MNIST 手写数字识别**：按住鼠标左键在黑底画板书写数字 `0~9`，支持切换 `CNN` / `MLP` 模型并实时查看 Top-3 概率。
- **CIFAR-10 彩色图像分类**：支持上传本地图片（JPG/PNG/BMP 等）或随机加载测试集样例，由 `MiniResNet` 输出 Top-5 中英文类别预测。

### 4. 重新生成 Word 与 LaTeX PDF 设计报告

```bash
python scripts/generate_docx.py
python scripts/generate_latex.py
```

> 若需填写封面上的班级、学号、姓名，可直接编辑 `report/main.tex` 顶部的 `\StudentClass`、`\StudentID`、`\StudentName` 宏后在 `report/` 目录执行两遍 `xelatex main.tex`，或直接打开 `output/挑战课题III_设计报告.docx` 编辑封面。

---

## License

本项目基于 [MIT License](LICENSE) 开源。
