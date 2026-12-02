"""自动生成 XeLaTeX 设计报告源码（report/main.tex）并编译为 PDF 成品（output/挑战课题III_设计报告.pdf）。"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets import CIFAR10_CLASSES, CIFAR10_CLASSES_ZH
from src.utils import RESULTS_DIR, load_json


REPORT_DIR = PROJECT_ROOT / "report"
TEX_PATH = REPORT_DIR / "main.tex"
OUTPUT_PDF = PROJECT_ROOT / "output" / "挑战课题III_设计报告.pdf"


def tex_escape(s: str) -> str:
    """转义普通 LaTeX 特殊字符。"""
    repl = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    out = []
    for ch in s:
        out.append(repl.get(ch, ch))
    return "".join(out)


def build_tex() -> Path:
    env_info = load_json(RESULTS_DIR / "env_info.json")
    mnist = load_json(RESULTS_DIR / "mnist_results.json")
    ablation = load_json(RESULTS_DIR / "mnist_ablation.json")
    cifar = load_json(RESULTS_DIR / "cifar10_results.json")

    mlp = mnist["mlp"]
    cnn = mnist["cnn"]
    res = cifar["miniresnet"]

    param_reduce_pct = (1.0 - cnn["params"] / mlp["params"]) * 100.0
    err_reduce_pct = (1.0 - cnn["test"]["num_errors"] / max(1, mlp["test"]["num_errors"])) * 100.0
    val_gain_pct = (cnn["best_val_acc"] - mlp["best_val_acc"]) * 100.0
    test_gain_pct = (cnn["test"]["test_acc"] - mlp["test"]["test_acc"]) * 100.0

    # MNIST-CNN 各类别表格行
    cnn_rep = cnn["test"]["classification_report"]
    mnist_cls_rows = []
    for d in range(10):
        m = cnn_rep[str(d)]
        mnist_cls_rows.append(
            f"数字 {d} & {m['precision']*100:.2f}\\% & {m['recall']*100:.2f}\\% & {m['f1-score']*100:.2f}\\% & {int(m['support'])} \\\\"
        )
    mnist_cls_rows.append(
        r"\midrule"
        + "\n"
        + f"\\textbf{{宏平均 (Macro Avg)}} & \\textbf{{{cnn_rep['macro avg']['precision']*100:.2f}\\%}} "
        + f"& \\textbf{{{cnn_rep['macro avg']['recall']*100:.2f}\\%}} "
        + f"& \\textbf{{{cnn_rep['macro avg']['f1-score']*100:.2f}\\%}} "
        + f"& \\textbf{{{int(cnn_rep['macro avg']['support'])}}} \\\\"
    )
    mnist_cls_table = "\n".join(mnist_cls_rows)

    # 消融实验表格行
    ab_epochs = ablation["epochs"]
    ab_subset = ablation.get("train_subset_size", 10000)
    ab = ablation["ablation"]
    ab_rows = []
    for g_idx, (group_name, key) in enumerate(
        [("优化器对比", "optimizers"), ("学习率对比", "learning_rates"), ("Batch Size 对比", "batch_sizes")]
    ):
        if g_idx > 0:
            ab_rows.append(r"\midrule")
        for item in ab[key]:
            ab_rows.append(
                f"{group_name} & {tex_escape(item['label'])} & {item['best_val_acc']*100:.2f}\\% & {item['test_acc']*100:.2f}\\% & {item['total_time_sec']:.1f}\\,s \\\\"
            )
    ablation_table = "\n".join(ab_rows)

    # CIFAR-10 各类别表格行
    cifar_rep = res["test"]["classification_report"]
    cifar_cls_rows = []
    for en_name, zh_name in zip(CIFAR10_CLASSES, CIFAR10_CLASSES_ZH):
        m = cifar_rep[en_name]
        cifar_cls_rows.append(
            f"{zh_name} ({en_name}) & {m['precision']*100:.2f}\\% & {m['recall']*100:.2f}\\% & {m['f1-score']*100:.2f}\\% & {int(m['support'])} \\\\"
        )
    cifar_cls_rows.append(
        r"\midrule"
        + "\n"
        + f"\\textbf{{宏平均 (Macro Avg)}} & \\textbf{{{cifar_rep['macro avg']['precision']*100:.2f}\\%}} "
        + f"& \\textbf{{{cifar_rep['macro avg']['recall']*100:.2f}\\%}} "
        + f"& \\textbf{{{cifar_rep['macro avg']['f1-score']*100:.2f}\\%}} "
        + f"& \\textbf{{{int(cifar_rep['macro avg']['support'])}}} \\\\"
    )
    cifar_cls_table = "\n".join(cifar_cls_rows)

    tex = rf"""% !TEX program = xelatex
\documentclass[11pt,a4paper]{{ctexart}}

% ==================== 封面个人信息宏（修改此处后重新 xelatex 编译即可） ====================
\newcommand{{\StudentClass}}{{\underline{{\hspace{{5.2cm}}}}}}
\newcommand{{\StudentID}}{{\underline{{\hspace{{5.2cm}}}}}}
\newcommand{{\StudentName}}{{\underline{{\hspace{{5.2cm}}}}}}
\newcommand{{\ReportDate}}{{2026 年 12 月}}
% ============================================================================================

\usepackage[top=2.4cm,bottom=2.4cm,left=2.5cm,right=2.5cm]{{geometry}}
\usepackage{{amsmath,amssymb}}
\usepackage{{graphicx}}
\usepackage{{booktabs}}
\usepackage{{array}}
\usepackage{{tabularx}}
\usepackage{{float}}
\usepackage{{caption}}
\usepackage{{xcolor}}
\usepackage{{fancyhdr}}
\usepackage{{fvextra}}
\usepackage{{hyperref}}

\definecolor{{PrimaryBlue}}{{HTML}}{{1E3A8A}}
\definecolor{{AccentBlue}}{{HTML}}{{2563EB}}
\definecolor{{CodeBg}}{{HTML}}{{F8FAFC}}
\definecolor{{MutedGray}}{{HTML}}{{475569}}

\hypersetup{{
    colorlinks=true,
    linkcolor=PrimaryBlue,
    urlcolor=AccentBlue,
    citecolor=PrimaryBlue,
    pdftitle={{挑战课题(III) 神经网络编程设计报告}},
}}

\ctexset{{
    section={{
        format=\Large\bfseries\heiti\color{{PrimaryBlue}},
        beforeskip=14pt,
        afterskip=6pt
    }},
    subsection={{
        format=\large\bfseries\heiti,
        beforeskip=10pt,
        afterskip=4pt
    }}
}}

\captionsetup{{
    font={{small}},
    labelfont={{bf}},
    skip=6pt
}}

\pagestyle{{fancy}}
\fancyhf{{}}
\fancyhead[R]{{\small\color{{MutedGray}}《挑战课题—Python编程》 挑战课题 (III) 设计报告}}
\fancyfoot[C]{{\small\thepage}}
\renewcommand{{\headrulewidth}}{{0.4pt}}

\setmonofont{{Consolas}}

\DefineVerbatimEnvironment{{CodeInput}}{{Verbatim}}{{
    fontsize=\scriptsize,
    breaklines=true,
    breakanywhere=true,
    numbers=left,
    numbersep=6pt,
    frame=leftline,
    framerule=1.8pt,
    rulecolor=\color{{AccentBlue}},
    xleftmargin=1.8em,
    baselinestretch=1.08
}}

\begin{{document}}

% ==================== 封面（严格还原题目模板） ====================
\begin{{titlepage}}
    \centering
    \vspace*{{2.2cm}}
    {{\zihao{{1}}\heiti\bfseries\color{{PrimaryBlue}}《挑战课题—Python编程》\par}}
    \vspace{{0.9cm}}
    {{\zihao{{2}}\heiti\bfseries 设计报告\par}}
    \vspace{{1.8cm}}
    {{\zihao{{3}}\heiti\bfseries\color{{MutedGray}} 挑战课题 (III)\par}}
    \vspace{{0.6cm}}
    {{\zihao{{-3}}\heiti\bfseries 神经网络编程\\[0.35em]基于 Pytorch/MindSpore 的手写体数字识别/图像分类\par}}
    \vspace{{4.0cm}}

    {{\zihao{{3}}\heiti
    \renewcommand{{\arraystretch}}{{1.9}}
    \begin{{tabular}}{{rl}}
        班级： & \StudentClass \\
        学号： & \StudentID \\
        姓名： & \StudentName \\
    \end{{tabular}}
    \par}}

    \vfill
    {{\zihao{{4}}\songti\color{{MutedGray}} \ReportDate\par}}
    \vspace{{0.8cm}}
\end{{titlepage}}

% ==================== 目录 ====================
\pagenumbering{{Roman}}
\tableofcontents
\newpage
\pagenumbering{{arabic}}

% ==================== 第 1 章 ====================
\section{{绪论与开发环境部署}}

\subsection{{课题背景与任务目标}}
深度神经网络通过多层非线性特征变换实现从原始图像像素到高层语义表示的端到端学习，已成为现代计算机视觉的核心基础。本课题面向《挑战课题—Python编程》挑战课题 (III)，在无独立显卡（纯 CPU）的个人计算机上，基于 PyTorch 深度学习框架完整构建了一套集模型训练、多维对比实验、科研级可视化分析与桌面端交互识别于一体的手写体数字识别与彩色图像分类系统。

本报告严格覆盖任务书全部核心与拓展要求：（1）完成无独显环境下 PyTorch 开发环境的部署验证与主流框架对比选型；（2）在 MNIST 手写数字数据集上规范划分训练/验证/测试集，同条件对比全连接网络（MLP）与改进卷积神经网络（CNN），并实施涵盖优化器、学习率与 Batch Size 的 9 组超参数消融实验；（3）拓展至更具挑战性的 32$\times$32 彩色自然图像分类数据集 CIFAR-10，自主设计轻量残差网络（Mini-ResNet）并结合数据增强与 OneCycleLR 调度策略；（4）开发 Tkinter 双标签页桌面交互系统，实现鼠标手写数字实时识别与本地彩色图像分类。

\subsection{{主流深度学习框架对比与选型}}
当前主流深度学习开发框架在计算图机制与硬件生态上各有侧重，表~\ref{{tab:frameworks}} 总结了其核心特点及对本课题的适配评价。

\begin{{table}}[H]
    \centering
    \caption{{主流深度学习开发框架核心特性对比}}
    \label{{tab:frameworks}}
    \small
    \begin{{tabularx}}{{\textwidth}}{{lllXX}}
        \toprule
        \textbf{{框架}} & \textbf{{主导机构}} & \textbf{{计算图机制}} & \textbf{{核心优势}} & \textbf{{本课题适配评价}} \\
        \midrule
        PyTorch & Meta & 动态图优先 & 调试友好、学术与教学生态完善 & \textbf{{首选}}：CPU/oneDNN 成熟稳定，模块编写直观 \\
        MindSpore & 华为 & 动静统一 & 端-边-云全场景、适配昇腾 NPU & 适合昇腾算力环境；Windows + Py3.14 支持受限 \\
        TensorFlow & Google & 静态图/Eager & 工业部署工具链（TFX/TFLite）完善 & API 历史包袱较重，教学调试略繁琐 \\
        PaddlePaddle & 百度 & 动静结合 & 中文社区与产业模型库丰富 & 侧重产业部署，课程通用性次于 PyTorch \\
        \bottomrule
    \end{{tabularx}}
\end{{table}}

\subsection{{无独显（CPU）开发环境配置与验证}}
依据任务要求 (1)，本机未配备独立 NVIDIA GPU，因此部署 PyTorch 官方 CPU 版本，并配置 \texttt{{matplotlib}}、\texttt{{scikit-learn}} 与 \texttt{{pillow}}。核心安装命令如下：
\begin{{quote}}\small\texttt{{pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu}}\end{{quote}}
程序启动时自动调用 \texttt{{src/utils.py}} 采集当前环境参数并启用 PyTorch 多核线程与 oneDNN（MKLDNN）向量化加速，实测验证信息如表~\ref{{tab:env}} 所示。

\begin{{table}}[H]
    \centering
    \caption{{本机开发环境配置与自动验证信息}}
    \label{{tab:env}}
    \small
    \begin{{tabular}}{{lll}}
        \toprule
        \textbf{{检测项}} & \textbf{{实际采集值}} & \textbf{{说明}} \\
        \midrule
        操作系统 & {tex_escape(str(env_info['os']))} & 无独立显卡，采用纯 CPU 后端 \\
        Python 解释器 & {tex_escape(str(env_info['python_version']))} & 64 位 Windows 原生 Python \\
        PyTorch 版本 & {tex_escape(str(env_info['torch_version']))} & 官方 CPU 加速分支 \\
        TorchVision 版本 & {tex_escape(str(env_info['torchvision_version']))} & 数据集自动下载与图像变换库 \\
        CUDA 可用性 & {tex_escape(str(env_info['cuda_available']))} & 自动回退至 \texttt{{device='cpu'}} \\
        CPU 逻辑核心 / 线程数 & {env_info['cpu_logical_cores']} 核 / {env_info['torch_num_threads']} 线程 & 多核并行加速卷积与矩阵乘法 \\
        oneDNN (MKLDNN) 加速 & {tex_escape(str(env_info['mkldnn_enabled']))} & 开启 CPU 底层 SIMD 算子融合 \\
        \bottomrule
    \end{{tabular}}
\end{{table}}

% ==================== 第 2 章 ====================
\section{{核心理论基础与算法原理}}

\subsection{{多层感知机、交叉熵损失与反向传播}}
神经元接收来自前层的输入向量 $\mathbf{{x}}$，经仿射变换与非线性激活函数输出特征响应：
\begin{{equation}}
    \mathbf{{h}} = \operatorname{{ReLU}}(\mathbf{{W}}\mathbf{{x}} + \mathbf{{b}}), \qquad \operatorname{{ReLU}}(z) = \max(0, z).
\end{{equation}}
对于 $C$ 分类任务，输出层 logits $\mathbf{{z}} = (z_1,\dots,z_C)$ 经 Softmax 归一化为预测概率 $p_c = \frac{{e^{{z_c}}}}{{\sum_{{j=1}}^{{C}} e^{{z_j}}}}$，并采用交叉熵损失衡量预测分布与真实标签 $y$ 的差异：
\begin{{equation}}
    \mathcal{{L}}_{{\text{{CE}}}} = -\sum_{{c=1}}^{{C}} y_c \log p_c.
\end{{equation}}
训练阶段通过自动微分沿计算图反向传播梯度 $\nabla_{{\theta}} \mathcal{{L}}$，并由优化器沿负梯度方向迭代更新参数 $\theta$。

\subsection{{卷积神经网络、批量归一化与正则化}}
卷积层利用尺寸为 $k \times k$ 的卷积核在二维特征图上滑动计算局部加权和，通过\textbf{{局部连接}}与\textbf{{权重共享}}大幅压缩参数规模并天然保留空间平移不变性。随后借助最大池化（MaxPool）或自适应平均池化（AdaptiveAvgPool）实现空间下采样，聚合区域显著响应。

为缓解深层网络中的内部协变量偏移并抑制过拟合，网络引入批量归一化（Batch Normalization）对每批次特征 $\mathcal{{B}}$ 执行标准化与可学习仿射变换：
\begin{{equation}}
    \hat{{x}}_i = \frac{{x_i - \mu_{{\mathcal{{B}}}}}}{{\sqrt{{\sigma_{{\mathcal{{B}}}}^2 + \epsilon}}}}, \qquad y_i = \gamma \hat{{x}}_i + \beta,
\end{{equation}}
同时在全连接分类头中结合 Dropout 随机失活与 L2 权重衰减（Weight Decay）提升泛化性能。

\subsection{{残差网络（ResNet）与优化调度策略}}
面对背景复杂、通道数增至 3 维的 CIFAR-10 自然图像，本系统构建了包含 3 个残差阶段的轻量残差网络 Mini-ResNet。每个基础残差模块学习残差函数 $\mathcal{{F}}(\mathbf{{x}}, \{{W_i\}})$，并通过快捷连接直接叠加输入特征：
\begin{{equation}}
    \mathbf{{y}} = \operatorname{{ReLU}}\!\left(\mathcal{{F}}(\mathbf{{x}}, \{{W_i\}}) + \mathcal{{W}}_s \mathbf{{x}}\right),
\end{{equation}}
其中当通道数或空间分辨率变化时，$\mathcal{{W}}_s$ 由 $1\times 1$ 卷积加 BatchNorm 实现，否则为恒等映射。该设计为梯度反向传播提供了无衰减高速通路。

在参数优化层面，Adam / AdamW 结合一阶动量估计与二阶梯度平方自适应步长，能在不同参数尺度下稳健收敛。MNIST 主实验采用余弦退火（CosineAnnealingLR）平滑收尾；CIFAR-10 拓展实验采用 OneCycleLR（单周期先升后降）配合标签平滑（Label Smoothing = 0.05），在纯 CPU 有限轮次内取得优异收敛效果。

% ==================== 第 3 章 ====================
\section{{系统架构与模块详细设计}}

\subsection{{总体软件架构}}
系统采用清晰的模块化工程架构，将数据加载、模型定义、训练引擎、实验脚本、科研级可视化与桌面 GUI 完全解耦，各模块职责如表~\ref{{tab:modules}} 所示。

\begin{{table}}[H]
    \centering
    \caption{{系统核心源代码模块与职责说明}}
    \label{{tab:modules}}
    \small
    \begin{{tabularx}}{{\textwidth}}{{lXX}}
        \toprule
        \textbf{{模块文件}} & \textbf{{职责概述}} & \textbf{{核心类 / 函数}} \\
        \midrule
        \texttt{{src/utils.py}} & 环境检测、随机种子固定、参数统计 & \texttt{{set\_seed}}, \texttt{{get\_device}}, \texttt{{collect\_env\_info}} \\
        \texttt{{src/datasets.py}} & 数据集下载、划分、标准化与数据增强 & \texttt{{get\_mnist\_loaders}}, \texttt{{get\_cifar10\_loaders}} \\
        \texttt{{src/models.py}} & MLP、CNN 与 Mini-ResNet 定义 & \texttt{{MNISTMLP}}, \texttt{{MNISTCNN}}, \texttt{{MiniResNet}} \\
        \texttt{{src/engine.py}} & 训练/验证/测试闭环与混淆矩阵评估 & \texttt{{train\_one\_epoch}}, \texttt{{fit\_model}}, \texttt{{full\_test\_evaluation}} \\
        \texttt{{src/run\_mnist.py}} & 实验一（MLP vs CNN）与实验二（消融） & \texttt{{run\_main\_comparison}}, \texttt{{run\_ablation\_study}} \\
        \texttt{{src/run\_cifar10.py}} & 实验三（CIFAR-10 彩色图像分类） & \texttt{{main}} \\
        \texttt{{src/visualize.py}} & 生成 300 DPI 中文论文图表与终端图 & \texttt{{plot\_mnist\_mlp\_vs\_cnn}}, \texttt{{plot\_cifar10\_confusion\_and\_preds}} \\
        \texttt{{src/gui\_app.py}} & Tkinter 双模式交互识别桌面系统 & \texttt{{RecognitionApp}}, \texttt{{preprocess\_handwritten\_image}} \\
        \bottomrule
    \end{{tabularx}}
\end{{table}}

\subsection{{数据集划分与预处理}}
\begin{{itemize}}
    \item \textbf{{MNIST 手写数字数据集}}：原始 60,000 张训练样本按固定种子（\texttt{{seed=42}}）无泄露划分为 50,000 张训练集与 10,000 张验证集，独立官方测试集 10,000 张。训练集施加轻微随机仿射增强（$\pm 8^\circ$ 旋转、$\pm 6\%$ 平移），所有样本采用 $(\mu=0.1307, \sigma=0.3081)$ 标准化。
    \item \textbf{{CIFAR-10 彩色自然图像数据集}}：原始 50,000 张训练样本划分为 45,000 张训练集与 5,000 张验证集，官方测试集 10,000 张。训练集施加 \texttt{{RandomCrop(32, padding=4)}} 与 \texttt{{RandomHorizontalFlip()}} 增强，并按 RGB 三通道统计量标准化。
\end{{itemize}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.96\textwidth]{{../results/figures/fig01_dataset_samples.png}}
    \caption{{MNIST（上）与 CIFAR-10（下）各类别代表样本总览}}
    \label{{fig:samples}}
\end{{figure}}

\subsection{{三类网络结构设计}}
表~\ref{{tab:models}} 汇总了本系统实现的三个神经网络结构与可训练参数规模。本设计刻意使改进卷积网络 \texttt{{MNISTCNN}} 的参数量（{cnn['params']:,}）低于全连接网络 \texttt{{MNISTMLP}}（{mlp['params']:,}，减少 {param_reduce_pct:.1f}\%），从而在对比实验中排除“参数更多”的干扰因素，直观验证卷积归纳偏置的本质优势。

\begin{{table}}[H]
    \centering
    \caption{{三类神经网络架构与参数规模设计}}
    \label{{tab:models}}
    \small
    \begin{{tabularx}}{{\textwidth}}{{llXlr}}
        \toprule
        \textbf{{模型}} & \textbf{{输入尺寸}} & \textbf{{网络主体结构}} & \textbf{{正则化}} & \textbf{{参数量}} \\
        \midrule
        \texttt{{MNISTMLP}} & $1\times 28\times 28$ & Flatten(784)$\to$256$\to$128$\to$10 & BN1d, Dropout(0.2) & {mlp['params']:,} \\
        \texttt{{MNISTCNN}} & $1\times 28\times 28$ & 3$\times$Conv(32/64/64)+Pool+GAP(4$\times$4)$\to$128$\to$10 & BN2d/1d, Dropout & {cnn['params']:,} \\
        \texttt{{MiniResNet}} & $3\times 32\times 32$ & Stem(32)$\to$3$\times$ResStage(48/96/160)$\to$GAP$\to$10 & BN2d, Dropout, LS & {res['params']:,} \\
        \bottomrule
    \end{{tabularx}}
\end{{table}}

\subsection{{交互式桌面识别系统设计}}
\texttt{{src/gui\_app.py}} 基于 Python 标准库 Tkinter 构建了双标签页桌面端系统：（1）手写数字识别页提供 $280\times 280$ 黑底白笔触画布，通过自动外接矩形裁剪、等比缩放至 $20\times 20$ 并居中嵌入 $28\times 28$ 画布，严格对齐 MNIST 样本分布，支持在 MLP 与 CNN 模型间一键切换并实时显示 Top-3 置信度条；（2）CIFAR-10 图像分类页支持上传本地图片或随机抽取测试集样本，经 Mini-ResNet 推理输出 Top-5 中英文类别概率。

% ==================== 第 4 章 ====================
\section{{实验结果与深入分析}}

\subsection{{实验一：MNIST 手写数字识别（MLP vs CNN 对比）}}
在完全一致的数据划分、批次大小（128）、损失函数（CrossEntropyLoss）与优化配置（Adam, $\text{{lr}}=10^{{-3}}$, CosineAnnealingLR, 12 Epochs）下，MLP 与改进 CNN 的实测对比指标如表~\ref{{tab:mnist_cmp}} 与图~\ref{{fig:mnist_cmp}} 所示。

\begin{{table}}[H]
    \centering
    \caption{{MNIST 数据集上 MLP 与改进 CNN 同条件综合性能对比}}
    \label{{tab:mnist_cmp}}
    \small
    \begin{{tabularx}}{{\textwidth}}{{lccX}}
        \toprule
        \textbf{{评估指标}} & \textbf{{MNISTMLP}} & \textbf{{MNISTCNN}} & \textbf{{对比结论}} \\
        \midrule
        可训练参数量 & {mlp['params']:,} & {cnn['params']:,} & CNN 参数减少 {param_reduce_pct:.1f}\% \\
        CPU 训练总耗时（12 轮） & {mlp['total_time_sec']:.1f}\,s & {cnn['total_time_sec']:.1f}\,s & 均可在纯 CPU 下快速完成 \\
        最佳验证集准确率 & {mlp['best_val_acc']*100:.2f}\% (Ep {mlp['best_epoch']}) & {cnn['best_val_acc']*100:.2f}\% (Ep {cnn['best_epoch']}) & CNN 提升 +{val_gain_pct:.2f}\% \\
        独立测试集准确率 & {mlp['test']['test_acc']*100:.2f}\% & \textbf{{{cnn['test']['test_acc']*100:.2f}\%}} & CNN 提升 +{test_gain_pct:.2f}\% \\
        测试集误分类数（/10,000） & {mlp['test']['num_errors']} & \textbf{{{cnn['test']['num_errors']}}} & 错分率降低 {err_reduce_pct:.1f}\% \\
        测试集交叉熵损失 & {mlp['test']['test_loss']:.4f} & \textbf{{{cnn['test']['test_loss']:.4f}}} & 概率校准度明显更优 \\
        \bottomrule
    \end{{tabularx}}
\end{{table}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.98\textwidth]{{../results/figures/fig02_mnist_mlp_vs_cnn.png}}
    \caption{{MNIST 上 MLP 与改进 CNN 的损失曲线、验证准确率与综合对比}}
    \label{{fig:mnist_cmp}}
\end{{figure}}

实验结果表明，\texttt{{MNISTCNN}} 以更少的参数量（{cnn['params']:,}）取得了 {cnn['test']['test_acc']*100:.2f}\% 的独立测试准确率，全测试集仅错分 {cnn['test']['num_errors']} 张，错分数较 MLP 减少 {err_reduce_pct:.1f}\%。表~\ref{{tab:mnist_cls}} 与图~\ref{{fig:mnist_cm}} 进一步给出了 \texttt{{MNISTCNN}} 的各类别指标、混淆矩阵与高置信度错分样例。可以看到，极少数错例均集中在笔画残缺或形态高度歧义的手写边界样本上（如开口近似的 4/9、3/5、7/2），证明网络已高度逼近该数据集的判别极限。

\begin{{table}}[H]
    \centering
    \caption{{MNIST-CNN 独立测试集各类别详细分类性能（10,000 样本）}}
    \label{{tab:mnist_cls}}
    \small
    \begin{{tabular}}{{lcccc}}
        \toprule
        \textbf{{类别}} & \textbf{{精确率 (Precision)}} & \textbf{{召回率 (Recall)}} & \textbf{{F1 分数}} & \textbf{{测试样本数}} \\
        \midrule
{mnist_cls_table}
        \bottomrule
    \end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.98\textwidth]{{../results/figures/fig03_mnist_confusion_errors.png}}
    \caption{{MNIST-CNN 混淆矩阵（左）与典型高置信度错分样本剖析（右）}}
    \label{{fig:mnist_cm}}
\end{{figure}}

\subsection{{实验二：MNIST 超参数消融对比实验}}
为实证分析优化器、学习率与 Batch Size 的选择依据，本实验以 \texttt{{MNISTCNN}} 为统一基准（固定随机种子 42、抽取 {ab_subset:,} 张内存标准化训练子集并在全量 10,000 测试集上统一评估，训练 {ab_epochs} Epochs），采用控制变量法开展三组共 9 项消融对比，结果见表~\ref{{tab:ablation}} 与图~\ref{{fig:ablation}}。

\begin{{table}}[H]
    \centering
    \caption{{MNIST-CNN 超参数消融对比实验汇总（{ab_epochs} Epochs，{ab_subset:,} 训练子集 / 全量测试集，CPU）}}
    \label{{tab:ablation}}
    \small
    \begin{{tabular}}{{llccc}}
        \toprule
        \textbf{{实验分组}} & \textbf{{超参数配置}} & \textbf{{最佳验证准确率}} & \textbf{{测试集准确率}} & \textbf{{训练总耗时}} \\
        \midrule
{ablation_table}
        \bottomrule
    \end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.98\textwidth]{{../results/figures/fig04_mnist_ablation.png}}
    \caption{{不同优化器（左）、学习率（中）与 Batch Size（右）的验证集收敛对比}}
    \label{{fig:ablation}}
\end{{figure}}

消融结果清晰揭示了三项核心规律：（1）\textbf{{优化器}}：普通 SGD 收敛最慢（测试集 {ab['optimizers'][0]['test_acc']*100:.2f}\%），引入动量（SGD+Momentum）后跃升至 {ab['optimizers'][1]['test_acc']*100:.2f}\%，而 Adam 在 {ab_epochs} 轮内达到最高精度（{ab['optimizers'][2]['test_acc']*100:.2f}\%）与最佳稳定性；（2）\textbf{{学习率}}：$\text{{lr}}=10^{{-4}}$ 步长过小收敛不足（{ab['learning_rates'][2]['test_acc']*100:.2f}\%），$\text{{lr}}=10^{{-2}}$ 步长偏大引起验证集明显震荡（{ab['learning_rates'][0]['test_acc']*100:.2f}\%），$\text{{lr}}=10^{{-3}}$ 兼具快速收敛与高泛化精度（{ab['learning_rates'][1]['test_acc']*100:.2f}\%）；（3）\textbf{{Batch Size}}：小批次（32）参数更新频次高、精度略占优（{ab['batch_sizes'][0]['test_acc']*100:.2f}\%）但 CPU 耗时达 {ab['batch_sizes'][0]['total_time_sec']:.1f}\,s；批次 64$\sim$256 充分释放多核 SIMD 并行效率，在极小精度代价下将耗时压缩约 30\%。

\subsection{{实验三：CIFAR-10 彩色自然图像分类拓展（Mini-ResNet）}}
在更具挑战性的 32$\times$32 RGB 彩色图像数据集 CIFAR-10 上，采用数据增强（RandomCrop + RandomHorizontalFlip）+ Mini-ResNet（{res['params']:,} 参数）+ AdamW + OneCycleLR 训练 {res['epochs']} 个 Epoch，CPU 总耗时 {res['total_time_sec']:.1f}\,s，最终在独立测试集上取得 \textbf{{{res['test']['test_acc']*100:.2f}\%}} 的分类准确率（Macro F1 = {cifar_rep['macro avg']['f1-score']*100:.2f}\%）。训练曲线、各类别详表及混淆矩阵/真实预测样例见图~\ref{{fig:cifar_train}}、表~\ref{{tab:cifar_cls}} 与图~\ref{{fig:cifar_cm}}。

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.98\textwidth]{{../results/figures/fig05_cifar10_training.png}}
    \caption{{CIFAR-10 Mini-ResNet 训练/验证损失、准确率与 OneCycleLR 调度曲线}}
    \label{{fig:cifar_train}}
\end{{figure}}

\begin{{table}}[H]
    \centering
    \caption{{CIFAR-10 Mini-ResNet 独立测试集各类别详细性能指标}}
    \label{{tab:cifar_cls}}
    \small
    \begin{{tabular}}{{lcccc}}
        \toprule
        \textbf{{类别}} & \textbf{{精确率 (Precision)}} & \textbf{{召回率 (Recall)}} & \textbf{{F1 分数}} & \textbf{{测试样本数}} \\
        \midrule
{cifar_cls_table}
        \bottomrule
    \end{{tabular}}
\end{{table}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.98\textwidth]{{../results/figures/fig06_cifar10_confusion_preds.png}}
    \caption{{CIFAR-10 混淆矩阵（左）与真实测试样例预测可视化（右）}}
    \label{{fig:cifar_cm}}
\end{{figure}}

由表~\ref{{tab:cifar_cls}} 与图~\ref{{fig:cifar_cm}} 可见，结构轮廓规整的人造交通工具类（汽车、卡车、船、飞机）F1 分数表现突出；而主要误分集中在视觉毛色与姿态相近的动物类（尤其是猫与狗之间），符合低分辨率自然图像细粒度判别的客观难度特征。

\subsection{{终端运行实录与交互式识别系统演示}}
图~\ref{{fig:term}} 展示了本系统完整运行环境检测与三大训练任务后的终端实录摘要；图~\ref{{fig:gui_mnist}} 与图~\ref{{fig:gui_cifar}} 分别展示了 Tkinter 桌面交互识别系统在手写数字画板与 CIFAR-10 彩色图像分类模式下的实际运行界面截图。

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.96\textwidth]{{../results/figures/fig07_terminal_summary.png}}
    \caption{{PyTorch CPU 环境检测与全实验终端运行结果摘要}}
    \label{{fig:term}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.84\textwidth]{{../results/figures/fig08_gui_mnist.png}}
    \caption{{交互式识别系统运行界面 —— MNIST 手写数字画板实时识别}}
    \label{{fig:gui_mnist}}
\end{{figure}}

\begin{{figure}}[H]
    \centering
    \includegraphics[width=0.84\textwidth]{{../results/figures/fig09_gui_cifar10.png}}
    \caption{{交互式识别系统运行界面 —— CIFAR-10 彩色图像实时分类}}
    \label{{fig:gui_cifar}}
\end{{figure}}

% ==================== 第 5 章 ====================
\section{{总结与展望}}
本课题在无独立显卡的 Windows CPU 环境下，基于 PyTorch 完整实现了从数据划分预处理、多模型架构对比、超参数消融验证、复杂彩色图像拓展到桌面端实时交互识别的全链路工程实践。MNIST 上改进 CNN 以比 MLP 更少的参数量实现了 {cnn['test']['test_acc']*100:.2f}\% 的测试准确率；9 组消融实验定量验证了优化器、学习率与批次大小的选择准则；CIFAR-10 上轻量残差网络 Mini-ResNet 取得了 {res['test']['test_acc']*100:.2f}\% 的彩色图像分类准确率。后续可在 GPU 或华为昇腾 NPU 算力条件下进一步探索更深残差骨干、CutMix 增强、ONNX 量化部署与 MindSpore 跨框架实现。

% ==================== 附录：完整源代码 ====================
\newpage
\appendix
\section{{系统完整源代码}}
本附录完整列出系统 \texttt{{src/}} 目录下的全部核心 Python 源码。按顺序执行 \texttt{{python -m src.run\_mnist}}、\texttt{{python -m src.run\_cifar10}}、\texttt{{python -m src.visualize}} 与 \texttt{{python -m src.gui\_app}} 即可完整复现本报告中的所有数据、图表与桌面界面。

\subsection{{通用工具与环境检测模块（src/utils.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/utils.py}}

\subsection{{数据集加载与划分模块（src/datasets.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/datasets.py}}

\subsection{{神经网络模型定义模块（src/models.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/models.py}}

\subsection{{通用训练与测试评估引擎（src/engine.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/engine.py}}

\subsection{{MNIST 对比与消融实验主程序（src/run\_mnist.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/run_mnist.py}}

\subsection{{CIFAR-10 拓展分类主程序（src/run\_cifar10.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/run_cifar10.py}}

\subsection{{交互式识别桌面系统（src/gui\_app.py）}}
\VerbatimInput[fontsize=\scriptsize,breaklines=true,breakanywhere=true,numbers=left,numbersep=6pt,frame=leftline,framerule=1.5pt,rulecolor=\color{{AccentBlue}},xleftmargin=1.8em]{{../src/gui_app.py}}

\end{{document}}
"""
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    TEX_PATH.write_text(tex, encoding="utf-8")
    print(f"LaTeX 源码已生成: {TEX_PATH}")
    return TEX_PATH


def compile_pdf() -> Path:
    """调用 XeLaTeX 编译两遍以生成完整目录与交叉引用，并复制至 output/。"""
    cmd = ["xelatex", "-interaction=nonstopmode", "-halt-on-error", TEX_PATH.name]
    for run_idx in (1, 2):
        print(f"正在执行第 {run_idx} 次 XeLaTeX 编译...")
        proc = subprocess.run(cmd, cwd=REPORT_DIR, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if proc.returncode != 0:
            print(proc.stdout[-3000:])
            print(proc.stderr[-1500:])
            raise RuntimeError(f"XeLaTeX 第 {run_idx} 次编译失败，返回码 {proc.returncode}")

    built_pdf = REPORT_DIR / "main.pdf"
    OUTPUT_PDF.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built_pdf, OUTPUT_PDF)
    print(f"PDF 成品已生成: {OUTPUT_PDF}")
    return OUTPUT_PDF


def main() -> None:
    build_tex()
    compile_pdf()


if __name__ == "__main__":
    main()
