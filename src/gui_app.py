"""交互式识别演示系统（Tkinter GUI）：手写数字识别画板 + CIFAR-10 彩色图像分类器。"""

from __future__ import annotations

import argparse
import random
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageGrab, ImageOps, ImageTk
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
from .models import MNISTCNN, MNISTMLP, MiniResNet
from .utils import CHECKPOINT_DIR, DATA_DIR, FIGURES_DIR


def preprocess_handwritten_image(pil_img: Image.Image) -> tuple[torch.Tensor, Image.Image]:
    """将画板灰度图按 MNIST 风格居中缩放至 28x28，返回标准化张量与预览图。"""
    arr = np.array(pil_img.convert("L"))
    coords = np.argwhere(arr > 20)
    if coords.size == 0:
        empty = Image.new("L", (28, 28), 0)
        tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])(empty)
        return tensor.unsqueeze(0), empty

    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = pil_img.crop((x0, y0, x1, y1))

    # 保持纵横比缩放到 20x20 内，再居中放入 28x28 黑底画布（与 MNIST 预处理一致）
    w, h = cropped.size
    scale = 20.0 / max(w, h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = cropped.resize((new_w, new_h), Image.Resampling.LANCZOS)

    canvas_28 = Image.new("L", (28, 28), 0)
    paste_x = (28 - new_w) // 2
    paste_y = (28 - new_h) // 2
    canvas_28.paste(resized, (paste_x, paste_y))

    tensor = transforms.Compose([transforms.ToTensor(), transforms.Normalize(MNIST_MEAN, MNIST_STD)])(canvas_28)
    return tensor.unsqueeze(0), canvas_28


class RecognitionApp(tk.Tk):
    """基于 PyTorch 与 Tkinter 的双功能图像识别桌面系统。"""

    def __init__(self) -> None:
        super().__init__()
        self.title("神经网络图像识别系统 —— MNIST 手写数字 & CIFAR-10 彩色图像分类")
        self.tk.call("tk", "scaling", 1.25)
        self.resizable(True, True)
        self.configure(bg="#F5F7FA")

        self.device = torch.device("cpu")
        self._load_models()

        self.cifar_test_ds = None
        if (DATA_DIR / "cifar10_parquet" / "test.parquet").exists() or (DATA_DIR / "cifar-10-batches-py").exists():
            self.cifar_test_ds = load_cifar10_dataset(train=False)

        self._build_ui()

    def _load_models(self) -> None:
        self.mnist_models: dict[str, torch.nn.Module] = {}

        cnn = MNISTCNN()
        cnn_ckpt = CHECKPOINT_DIR / "mnist_cnn.pt"
        if cnn_ckpt.exists():
            cnn.load_state_dict(torch.load(cnn_ckpt, map_location=self.device)["model_state_dict"])
        cnn.eval()
        self.mnist_models["CNN (改进卷积网络)"] = cnn

        mlp = MNISTMLP()
        mlp_ckpt = CHECKPOINT_DIR / "mnist_mlp.pt"
        if mlp_ckpt.exists():
            mlp.load_state_dict(torch.load(mlp_ckpt, map_location=self.device)["model_state_dict"])
        mlp.eval()
        self.mnist_models["MLP (全连接网络)"] = mlp

        self.cifar_model = MiniResNet()
        cifar_ckpt = CHECKPOINT_DIR / "cifar10_miniresnet.pt"
        if cifar_ckpt.exists():
            self.cifar_model.load_state_dict(
                torch.load(cifar_ckpt, map_location=self.device)["model_state_dict"]
            )
        self.cifar_model.eval()

    def _build_ui(self) -> None:
        style = ttk.Style(self)
        style.theme_use("clam")
        style.configure("TNotebook", background="#F5F7FA")
        style.configure("TNotebook.Tab", font=("Microsoft YaHei", 10, "bold"), padding=(16, 8))
        style.configure("TFrame", background="#F5F7FA")
        style.configure("TLabel", background="#F5F7FA", font=("Microsoft YaHei", 10))
        style.configure("Title.TLabel", font=("Microsoft YaHei", 13, "bold"), foreground="#1F2937")
        style.configure("Pred.TLabel", font=("Microsoft YaHei", 28, "bold"), foreground="#2563EB")

        header = tk.Frame(self, bg="#1E3A8A", height=48)
        header.pack(fill=tk.X)
        tk.Label(
            header,
            text="基于 PyTorch 的手写体数字识别与 CIFAR-10 图像分类系统",
            bg="#1E3A8A",
            fg="white",
            font=("Microsoft YaHei", 13, "bold"),
        ).pack(side=tk.LEFT, padx=18, pady=10)
        tk.Label(
            header,
            text=f"PyTorch {torch.__version__} | CPU 推理模式",
            bg="#1E3A8A",
            fg="#DBEAFE",
            font=("Consolas", 9),
        ).pack(side=tk.RIGHT, padx=18)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=14, pady=12)

        self.tab_mnist = ttk.Frame(self.notebook)
        self.tab_cifar = ttk.Frame(self.notebook)
        self.notebook.add(self.tab_mnist, text="  MNIST 手写数字识别  ")
        self.notebook.add(self.tab_cifar, text="  CIFAR-10 彩色图像分类  ")

        self._build_mnist_tab()
        self._build_cifar_tab()

    # -------------------- Tab 1: MNIST --------------------
    def _build_mnist_tab(self) -> None:
        left = ttk.Frame(self.tab_mnist)
        left.pack(side=tk.LEFT, padx=20, pady=14)

        ttk.Label(left, text="手写输入区（按住鼠标左键书写 0~9）", style="Title.TLabel").pack(anchor=tk.W, pady=(0, 8))
        self.canvas_size = 280
        self.canvas = tk.Canvas(
            left,
            width=self.canvas_size,
            height=self.canvas_size,
            bg="black",
            cursor="crosshair",
            highlightthickness=2,
            highlightbackground="#CBD5E1",
        )
        self.canvas.pack()

        self.draw_image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.drawer = ImageDraw.Draw(self.draw_image)
        self.last_pos: tuple[int, int] | None = None

        self.canvas.bind("<ButtonPress-1>", self._on_draw_start)
        self.canvas.bind("<B1-Motion>", self._on_draw_move)
        self.canvas.bind("<ButtonRelease-1>", self._on_draw_end)

        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(btn_row, text="开始识别", command=self.predict_mnist).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="清空画板", command=self.clear_canvas).pack(side=tk.LEFT)

        right = ttk.Frame(self.tab_mnist)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=16, pady=14)

        model_row = ttk.Frame(right)
        model_row.pack(fill=tk.X, pady=(0, 12))
        ttk.Label(model_row, text="选择模型：").pack(side=tk.LEFT)
        self.mnist_model_var = tk.StringVar(value="CNN (改进卷积网络)")
        self.mnist_combo = ttk.Combobox(
            model_row,
            textvariable=self.mnist_model_var,
            values=list(self.mnist_models.keys()),
            state="readonly",
            width=24,
        )
        self.mnist_combo.pack(side=tk.LEFT, padx=6)
        self.mnist_combo.bind("<<ComboboxSelected>>", lambda _e: self.predict_mnist())

        res_card = tk.Frame(right, bg="white", bd=1, relief=tk.SOLID, padx=16, pady=12)
        res_card.pack(fill=tk.X, pady=(0, 12))
        tk.Label(res_card, text="识别结果", bg="white", fg="#64748B", font=("Microsoft YaHei", 10)).pack(anchor=tk.W)
        self.mnist_pred_label = tk.Label(
            res_card, text="等待输入", bg="white", fg="#2563EB", font=("Microsoft YaHei", 24, "bold")
        )
        self.mnist_pred_label.pack(anchor=tk.W, pady=(4, 2))
        self.mnist_conf_label = tk.Label(
            res_card, text="置信度：--", bg="white", fg="#334155", font=("Microsoft YaHei", 10)
        )
        self.mnist_conf_label.pack(anchor=tk.W)

        tk.Label(
            right, text="Top-3 类别概率分布", bg="#F5F7FA", fg="#1F2937", font=("Microsoft YaHei", 10, "bold")
        ).pack(anchor=tk.W, pady=(2, 6))

        self.mnist_bars: list[tuple[tk.Label, ttk.Progressbar, tk.Label]] = []
        for _ in range(3):
            row = ttk.Frame(right)
            row.pack(fill=tk.X, pady=4)
            lbl = ttk.Label(row, text="--", width=8)
            lbl.pack(side=tk.LEFT)
            bar = ttk.Progressbar(row, orient=tk.HORIZONTAL, length=240, mode="determinate", maximum=100)
            bar.pack(side=tk.LEFT, padx=8)
            val = ttk.Label(row, text="0.00%", width=8)
            val.pack(side=tk.LEFT)
            self.mnist_bars.append((lbl, bar, val))

    def _on_draw_start(self, event: tk.Event) -> None:
        self.last_pos = (event.x, event.y)
        r = 10
        self.canvas.create_oval(event.x - r, event.y - r, event.x + r, event.y + r, fill="white", outline="white")
        self.drawer.ellipse([event.x - r, event.y - r, event.x + r, event.y + r], fill=255)

    def _on_draw_move(self, event: tk.Event) -> None:
        if self.last_pos is None:
            self.last_pos = (event.x, event.y)
            return
        x0, y0 = self.last_pos
        self.canvas.create_line(x0, y0, event.x, event.y, fill="white", width=20, capstyle=tk.ROUND, smooth=True)
        self.drawer.line([x0, y0, event.x, event.y], fill=255, width=20)
        self.last_pos = (event.x, event.y)

    def _on_draw_end(self, _event: tk.Event) -> None:
        self.last_pos = None
        self.predict_mnist()

    def clear_canvas(self) -> None:
        self.canvas.delete("all")
        self.draw_image = Image.new("L", (self.canvas_size, self.canvas_size), 0)
        self.drawer = ImageDraw.Draw(self.draw_image)
        self.mnist_pred_label.config(text="等待输入")
        self.mnist_conf_label.config(text="置信度：--")
        for lbl, bar, val in self.mnist_bars:
            lbl.config(text="--")
            bar["value"] = 0
            val.config(text="0.00%")

    def draw_stroke_points(self, strokes: list[list[tuple[int, int]]]) -> None:
        """程序化绘制笔迹（用于演示与自动测试）。"""
        self.clear_canvas()
        for stroke in strokes:
            for (x0, y0), (x1, y1) in zip(stroke[:-1], stroke[1:]):
                self.canvas.create_line(x0, y0, x1, y1, fill="white", width=20, capstyle=tk.ROUND, smooth=True)
                self.drawer.line([x0, y0, x1, y1], fill=255, width=20)
        self.predict_mnist()

    @torch.no_grad()
    def predict_mnist(self) -> None:
        tensor, _ = preprocess_handwritten_image(self.draw_image)
        model = self.mnist_models[self.mnist_model_var.get()]
        probs = torch.softmax(model(tensor), dim=1)[0]
        top_probs, top_indices = probs.topk(3)

        best_digit = int(top_indices[0].item())
        best_conf = float(top_probs[0].item()) * 100.0
        self.mnist_pred_label.config(text=f"数字 {best_digit}")
        self.mnist_conf_label.config(
            text=f"置信度：{best_conf:.2f}%  |  模型：{self.mnist_model_var.get()}"
        )
        for i, (lbl, bar, val) in enumerate(self.mnist_bars):
            d = int(top_indices[i].item())
            p = float(top_probs[i].item()) * 100.0
            lbl.config(text=f"数字 {d}")
            bar["value"] = p
            val.config(text=f"{p:.2f}%")

    # -------------------- Tab 2: CIFAR-10 --------------------
    def _build_cifar_tab(self) -> None:
        left = ttk.Frame(self.tab_cifar)
        left.pack(side=tk.LEFT, padx=20, pady=14)

        ttk.Label(left, text="输入图像预览（自动缩放至 32×32）", style="Title.TLabel").pack(anchor=tk.W, pady=(0, 8))
        self.cifar_img_label = tk.Label(
            left,
            text="请选择本地图片\n或随机加载测试集样例",
            bg="#E2E8F0",
            fg="#475569",
            width=32,
            height=14,
            font=("Microsoft YaHei", 10),
            relief=tk.SOLID,
            bd=1,
        )
        self.cifar_img_label.pack()

        btn_row = ttk.Frame(left)
        btn_row.pack(fill=tk.X, pady=(10, 0))
        ttk.Button(btn_row, text="上传本地图片", command=self.upload_cifar_image).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(btn_row, text="随机加载测试集样本", command=self.load_random_cifar_sample).pack(side=tk.LEFT)

        right = ttk.Frame(self.tab_cifar)
        right.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=16, pady=14)

        res_card = tk.Frame(right, bg="white", bd=1, relief=tk.SOLID, padx=16, pady=12)
        res_card.pack(fill=tk.X, pady=(0, 12))
        tk.Label(
            res_card, text="Mini-ResNet 分类结果", bg="white", fg="#64748B", font=("Microsoft YaHei", 10)
        ).pack(anchor=tk.W)
        self.cifar_pred_label = tk.Label(
            res_card, text="等待图像输入", bg="white", fg="#059669", font=("Microsoft YaHei", 22, "bold")
        )
        self.cifar_pred_label.pack(anchor=tk.W, pady=(4, 2))
        self.cifar_info_label = tk.Label(
            res_card, text="置信度：--", bg="white", fg="#334155", font=("Microsoft YaHei", 10)
        )
        self.cifar_info_label.pack(anchor=tk.W)

        tk.Label(
            right, text="Top-5 类别概率分布", bg="#F5F7FA", fg="#1F2937", font=("Microsoft YaHei", 10, "bold")
        ).pack(anchor=tk.W, pady=(2, 6))

        self.cifar_bars: list[tuple[tk.Label, ttk.Progressbar, tk.Label]] = []
        for _ in range(5):
            row = ttk.Frame(right)
            row.pack(fill=tk.X, pady=4)
            lbl = ttk.Label(row, text="--", width=16)
            lbl.pack(side=tk.LEFT)
            bar = ttk.Progressbar(row, orient=tk.HORIZONTAL, length=200, mode="determinate", maximum=100)
            bar.pack(side=tk.LEFT, padx=8)
            val = ttk.Label(row, text="0.00%", width=8)
            val.pack(side=tk.LEFT)
            self.cifar_bars.append((lbl, bar, val))

        self._cifar_tk_img = None

    def upload_cifar_image(self) -> None:
        file_path = filedialog.askopenfilename(
            title="选择待分类图像",
            filetypes=[("图像文件", "*.png *.jpg *.jpeg *.bmp *.webp")],
        )
        if not file_path:
            return
        try:
            img = Image.open(file_path).convert("RGB")
            self.predict_cifar_image(img, ground_truth=None)
        except Exception as exc:
            messagebox.showerror("加载失败", f"无法打开图像：{exc}")

    def load_random_cifar_sample(self, fixed_idx: int | None = None) -> None:
        if self.cifar_test_ds is None:
            messagebox.showinfo("提示", "未检测到本地 CIFAR-10 测试集，请先运行训练脚本或直接上传本地图片。")
            return
        idx = fixed_idx if fixed_idx is not None else random.randint(0, len(self.cifar_test_ds) - 1)
        img, label = self.cifar_test_ds[idx]
        gt = f"{CIFAR10_CLASSES_ZH[label]} ({CIFAR10_CLASSES[label]})"
        self.predict_cifar_image(img, ground_truth=gt)

    @torch.no_grad()
    def predict_cifar_image(self, pil_img: Image.Image, ground_truth: str | None = None) -> None:
        preview = ImageOps.fit(pil_img, (256, 256), method=Image.Resampling.NEAREST)
        self._cifar_tk_img = ImageTk.PhotoImage(preview)
        self.cifar_img_label.config(image=self._cifar_tk_img, text="", width=256, height=256)

        tf = transforms.Compose(
            [
                transforms.Resize((32, 32)),
                transforms.ToTensor(),
                transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
            ]
        )
        tensor = tf(pil_img).unsqueeze(0)
        probs = torch.softmax(self.cifar_model(tensor), dim=1)[0]
        top_probs, top_indices = probs.topk(5)

        best_idx = int(top_indices[0].item())
        best_conf = float(top_probs[0].item()) * 100.0
        self.cifar_pred_label.config(text=f"{CIFAR10_CLASSES_ZH[best_idx]} ({CIFAR10_CLASSES[best_idx]})")
        gt_text = f"  |  真实标签：{ground_truth}" if ground_truth else ""
        self.cifar_info_label.config(text=f"置信度：{best_conf:.2f}%{gt_text}")

        for i, (lbl, bar, val) in enumerate(self.cifar_bars):
            c = int(top_indices[i].item())
            p = float(top_probs[i].item()) * 100.0
            lbl.config(text=f"{CIFAR10_CLASSES_ZH[c]} ({CIFAR10_CLASSES[c]})")
            bar["value"] = p
            val.config(text=f"{p:.2f}%")


def _capture_hwnd_printwindow(app: tk.Tk) -> Image.Image | None:
    """使用 Win32 PrintWindow 直接捕获 Tkinter 窗口本体，不依赖桌面截屏权限。"""
    try:
        import ctypes
        from ctypes import wintypes

        hwnd = int(app.winfo_id())
        # 获取顶级窗口句柄（含标题栏）
        parent = ctypes.windll.user32.GetParent(hwnd)
        target_hwnd = parent if parent else hwnd

        rect = wintypes.RECT()
        ctypes.windll.user32.GetWindowRect(target_hwnd, ctypes.byref(rect))
        w = rect.right - rect.left
        h = rect.bottom - rect.top
        if w <= 0 or h <= 0:
            return None

        hwnd_dc = ctypes.windll.user32.GetWindowDC(target_hwnd)
        mfc_dc = ctypes.windll.gdi32.CreateCompatibleDC(hwnd_dc)
        bmp = ctypes.windll.gdi32.CreateCompatibleBitmap(hwnd_dc, w, h)
        old_bmp = ctypes.windll.gdi32.SelectObject(mfc_dc, bmp)

        # PW_RENDERFULLCONTENT = 2
        ok = ctypes.windll.user32.PrintWindow(target_hwnd, mfc_dc, 2)
        if not ok:
            ok = ctypes.windll.user32.PrintWindow(target_hwnd, mfc_dc, 0)

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        bmi = BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        bmi.biWidth = w
        bmi.biHeight = -h
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = 0

        buf = ctypes.create_string_buffer(w * h * 4)
        ctypes.windll.gdi32.GetDIBits(mfc_dc, bmp, 0, h, buf, ctypes.byref(bmi), 0)

        ctypes.windll.gdi32.SelectObject(mfc_dc, old_bmp)
        ctypes.windll.gdi32.DeleteObject(bmp)
        ctypes.windll.gdi32.DeleteDC(mfc_dc)
        ctypes.windll.user32.ReleaseDC(target_hwnd, hwnd_dc)

        img = Image.frombuffer("RGBA", (w, h), buf, "raw", "BGRA", 0, 1).convert("RGB")
        # 若整张图纯黑/纯白则判定无效
        arr = np.array(img)
        if arr.std() < 2.0:
            return None
        return img
    except Exception:
        return None


def capture_demo_screenshots() -> None:
    """启动真实 GUI 窗口，分别演示手写数字与 CIFAR-10 样本识别并截取界面图。"""
    try:
        import ctypes

        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

    app = RecognitionApp()
    app.update_idletasks()
    req_w = max(920, app.winfo_reqwidth() + 24)
    req_h = max(560, app.winfo_reqheight() + 24)
    app.geometry(f"{req_w}x{req_h}+80+60")
    app.lift()
    app.update()

    # 1. 手写数字 “5” 演示
    stroke_five = [
        [(185, 65), (95, 65), (90, 132), (140, 122), (185, 145), (185, 195), (145, 222), (92, 212)],
    ]
    app.draw_stroke_points(stroke_five)
    app.update()
    app.after(300)
    app.update()
    print(f"[GUI-MNIST] {app.mnist_pred_label.cget('text')} | {app.mnist_conf_label.cget('text')}")

    def grab_window(out_path: Path) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        img = _capture_hwnd_printwindow(app)
        if img is None:
            x = app.winfo_rootx()
            y = app.winfo_rooty()
            w = app.winfo_width()
            h = app.winfo_height()
            img = ImageGrab.grab(bbox=(x, y, x + w, y + h))
        img.save(out_path)
        print(f"已保存 GUI 截图: {out_path} ({img.size[0]}x{img.size[1]})")

    grab_window(FIGURES_DIR / "fig08_gui_mnist.png")

    # 2. 切换至 CIFAR-10 标签页并加载一个清晰样本（测试集第 1 张：船）
    app.notebook.select(1)
    app.load_random_cifar_sample(fixed_idx=1)
    app.update()
    app.after(300)
    app.update()
    print(f"[GUI-CIFAR10] {app.cifar_pred_label.cget('text')} | {app.cifar_info_label.cget('text')}")
    grab_window(FIGURES_DIR / "fig09_gui_cifar10.png")

    app.destroy()


def main() -> None:
    parser = argparse.ArgumentParser(description="神经网络图像识别交互系统")
    parser.add_argument("--demo-capture", action="store_true", help="自动演示并保存报告用 GUI 截图")
    args = parser.parse_args()
    if args.demo_capture:
        capture_demo_screenshots()
    else:
        app = RecognitionApp()
        app.mainloop()


if __name__ == "__main__":
    main()
