#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
底片除尘 · Film Dust Cleaner
============================

给胶片扫描件 / 底片扫描件去除灰尘、颗粒与细小杂物，只修改检测到的缺陷像素，
不缩放、不全局降噪、不全局锐化，最大限度保留原图的细节与清晰度。

用法
----
    python film_dust.py                          # 打开图形界面
    python film_dust.py scan.tif -o clean.tif    # 单张处理
    python film_dust.py --batch ./scans -o ./clean

依赖：numpy、opencv-python、Pillow（图形界面另需 Python 自带的 tkinter）

算法要点
--------
1. 多尺度 DoG 带通找“小而孤立”的异常；
2. Hessian 形状 + 结构张量一致性过滤掉文字/边缘/纹理；
3. 局部极值检验（核心必须明显亮于/暗于周围环带），避免误伤细节；
4. 只修复蒙版内像素：默认 Telea 局部修补，较大灰尘再用 Poisson 纹理合成；
5. 支持手绘保护蒙版 / 橡皮擦：绿色区域完全不除尘，软边与修复区域自然混合；
6. 16-bit 输入按局部动态范围处理，输出保持 16-bit。
"""

from __future__ import annotations

import argparse
import importlib.util
import io
import math
import os
import queue
import sys
import threading
import time
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
from PIL import Image, ImageOps

# 如果运行过 setup_gpu.bat，优先加载工作区里的 CUDA 版 torch，
# 避免被系统里已有的 CPU 版 torch 抢先导入。
_LOCAL_GPU_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gpu_torch")
if os.path.isdir(_LOCAL_GPU_DIR):
    sys.path.insert(0, _LOCAL_GPU_DIR)

try:
    from PIL import ImageCms
except Exception:  # 极少数 Pillow 构建不带 littlecms
    ImageCms = None

try:
    import cv2
    # 留出 CPU 给 Tk 主线程，避免全分辨率处理时界面失去响应。
    try:
        _threads = max(1, min(6, (os.cpu_count() or 8) // 2))
        cv2.setNumThreads(_threads)
    except Exception:
        pass
except Exception:  # pragma: no cover
    cv2 = None

try:
    sys.setswitchinterval(0.001)  # 让 Tk 事件循环更频繁地拿到 GIL
except Exception:
    pass

try:
    import tkinter as tk
    from tkinter import filedialog, messagebox, ttk
    from PIL import ImageTk

    TK_AVAILABLE = True
except Exception:  # 无 tkinter 时仍可使用命令行
    tk = None
    ttk = None
    filedialog = None
    messagebox = None
    ImageTk = None
    TK_AVAILABLE = False


APP_NAME = "底片除尘"
VERSION = "1.5"
SUPPORTED_EXT = (".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp")
LAMA_MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "models", "big-lama.pt")


# ---------------------------------------------------------------------------
# 基础工具
# ---------------------------------------------------------------------------
def require_cv2() -> None:
    if cv2 is None:
        raise RuntimeError(
            "缺少 opencv-python。请先运行：\n"
            "  pip install numpy opencv-python Pillow"
        )


def luminance(rgb: np.ndarray) -> np.ndarray:
    """Rec.709 亮度。"""
    return rgb[..., 0] * 0.2126 + rgb[..., 1] * 0.7152 + rgb[..., 2] * 0.0722


def clip01(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0, out=x)


def default_output(path: str, suffix: str = "_clean") -> str:
    stem, ext = os.path.splitext(path)
    return f"{stem}{suffix}{ext}"


def fmt_int(n: int) -> str:
    return f"{int(n):,}"


# ---------------------------------------------------------------------------
# 图像读写
# ---------------------------------------------------------------------------
@dataclass
class ImageMeta:
    path: str = ""
    bit_depth: int = 8
    icc: bytes | None = None
    is_gray: bool = False
    has_alpha: bool = False
    alpha: np.ndarray | None = None
    width: int = 0
    height: int = 0


@dataclass
class Loaded:
    rgb: np.ndarray
    meta: ImageMeta


def _apply_exif_orientation(arr: np.ndarray, orientation: int) -> np.ndarray:
    """按 EXIF orientation 旋转/翻转 numpy 数组。"""
    if orientation == 1:
        return arr
    if orientation == 2:
        return arr[:, ::-1]
    if orientation == 3:
        return arr[::-1, ::-1]
    if orientation == 4:
        return arr[::-1, :]
    if orientation == 5:
        return arr.swapaxes(0, 1)
    if orientation == 6:
        return np.rot90(arr, k=3)
    if orientation == 7:
        return arr.swapaxes(0, 1)[::-1, ::-1]
    if orientation == 8:
        return np.rot90(arr, k=1)
    return arr


def _load_16bit(path: str, pil: Image.Image) -> Optional[np.ndarray]:
    """尝试用 OpenCV 读 16-bit 像素；返回 float RGB 或 None。"""
    if cv2 is None:
        return None
    try:
        with open(path, "rb") as f:
            data = f.read()
        arr = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
    except Exception:
        try:
            arr = cv2.imread(path, cv2.IMREAD_UNCHANGED)
        except Exception:
            return None
    if arr is None:
        return None
    if arr.dtype != np.uint16:
        return None
    if arr.ndim == 2:
        rgb = np.repeat(arr[..., None], 3, axis=2).astype(np.float32) / 65535.0
    elif arr.ndim == 3 and arr.shape[2] >= 3:
        rgb = arr[..., :3][..., ::-1].astype(np.float32) / 65535.0
    else:
        return None
    # EXIF orientation（扫描件通常为 1）
    try:
        orientation = int(pil.getexif().get(274, 1))
    except Exception:
        orientation = 1
    if orientation != 1:
        rgb = _apply_exif_orientation(rgb, orientation)
    return np.ascontiguousarray(rgb)


def load_image(path: str) -> Loaded:
    """读取图片为 float32 RGB [0,1]，并记录位深 / ICC / 灰度 / Alpha。"""
    require_cv2()
    pil = Image.open(path)
    pil = ImageOps.exif_transpose(pil)
    icc = pil.info.get("icc_profile")
    is_gray = pil.mode in ("L", "I", "I;16", "I;16B", "I;16L", "F")
    has_alpha = pil.mode in ("RGBA", "LA") or "transparency" in pil.info
    alpha = None

    rgb16 = _load_16bit(path, pil)
    if rgb16 is not None:
        rgb = rgb16
        bit_depth = 16
    else:
        # Pillow 对 16-bit RGB 支持有限；这里主要处理 8-bit 和 16-bit 灰度。
        if pil.mode.startswith("I;16") or pil.mode == "I":
            arr = np.asarray(pil).astype(np.float32)
            peak = 65535.0 if pil.mode.startswith("I;16") else max(float(arr.max()), 1.0)
            rgb = np.repeat(np.clip(arr / peak, 0, 1)[..., None], 3, axis=2)
            bit_depth = 16
        else:
            if has_alpha:
                arr = np.asarray(pil.convert("RGBA")).astype(np.float32) / 255.0
                alpha = arr[..., 3].copy()
                rgb = arr[..., :3].copy()
            else:
                rgb = np.asarray(pil.convert("RGB")).astype(np.float32) / 255.0
            bit_depth = 8

    rgb = np.ascontiguousarray(rgb, dtype=np.float32)
    h, w = rgb.shape[:2]
    meta = ImageMeta(
        path=path,
        bit_depth=bit_depth,
        icc=icc,
        is_gray=is_gray,
        has_alpha=has_alpha and alpha is not None,
        alpha=alpha,
        width=w,
        height=h,
    )
    return Loaded(rgb=rgb, meta=meta)


def _write_png16(path: str, rgb: np.ndarray) -> None:
    arr = (np.clip(rgb, 0, 1) * 65535.0 + 0.5).astype(np.uint16)
    bgr = arr[..., ::-1]
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise IOError("16-bit PNG 编码失败")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def _write_tiff16(path: str, rgb: np.ndarray) -> None:
    arr = (np.clip(rgb, 0, 1) * 65535.0 + 0.5).astype(np.uint16)
    bgr = arr[..., ::-1]
    params = [cv2.IMWRITE_TIFF_COMPRESSION, 5]  # LZW
    ok, buf = cv2.imencode(".tiff", bgr, params)
    if not ok:
        raise IOError("16-bit TIFF 编码失败")
    with open(path, "wb") as f:
        f.write(buf.tobytes())


def save_image(rgb: np.ndarray, path: str, meta: ImageMeta, quality: int = 95) -> str:
    """保存图片。8-bit 保留 ICC；16-bit 保留位深。返回实际使用的位深说明。"""
    require_cv2()
    ext = os.path.splitext(path)[1].lower()
    if ext == "":
        path += ".tif"
        ext = ".tif"

    if meta.bit_depth == 16 and ext not in (".tif", ".tiff", ".png"):
        # JPEG/WebP 不支持 16-bit；退回 8-bit
        meta = ImageMeta(**{**meta.__dict__, "bit_depth": 8})

    if meta.bit_depth == 16:
        if meta.is_gray:
            if ext == ".png":
                ok, buf = cv2.imencode(".png", (np.clip(rgb[..., 0], 0, 1) * 65535.0 + 0.5).astype(np.uint16))
                if not ok:
                    raise IOError("16-bit 灰度 PNG 编码失败")
                with open(path, "wb") as f:
                    f.write(buf.tobytes())
            else:
                arr = (np.clip(rgb[..., 0], 0, 1) * 65535.0 + 0.5).astype(np.uint16)
                ok, buf = cv2.imencode(".tiff", arr, [cv2.IMWRITE_TIFF_COMPRESSION, 5])
                if not ok:
                    raise IOError("16-bit 灰度 TIFF 编码失败")
                with open(path, "wb") as f:
                    f.write(buf.tobytes())
        elif ext == ".png":
            _write_png16(path, rgb)
        else:
            _write_tiff16(path, rgb)
        return "16-bit"

    arr8 = (np.clip(rgb, 0, 1) * 255.0 + 0.5).astype(np.uint8)
    if meta.is_gray:
        im = Image.fromarray(arr8[..., 0], mode="L")
    elif meta.has_alpha and meta.alpha is not None and ext in (".png", ".tif", ".tiff", ".webp"):
        alpha = (np.clip(meta.alpha, 0, 1) * 255.0 + 0.5).astype(np.uint8)
        im = Image.fromarray(np.dstack([arr8, alpha]), mode="RGBA")
    else:
        im = Image.fromarray(arr8, mode="RGB")
    kwargs = {"icc_profile": meta.icc} if meta.icc else {}
    if ext in (".jpg", ".jpeg"):
        im.convert("RGB").save(path, quality=int(quality), subsampling=0, **kwargs)
    elif ext == ".png":
        im.save(path, optimize=True, **kwargs)
    elif ext in (".tif", ".tiff"):
        im.save(path, compression="tiff_lzw", **kwargs)
    else:
        im.save(path, **kwargs)
    return "8-bit"


def save_mask(mask: np.ndarray, path: str) -> None:
    Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L").save(path)


# ---------------------------------------------------------------------------
# 分析：只做一次，参数调整时复用
# ---------------------------------------------------------------------------
@dataclass
class Analysis:
    gray: np.ndarray          # uint8
    resp: np.ndarray          # uint8, 多尺度 DoG 带通响应
    shape: np.ndarray         # float32, Hessian 圆度 0..1
    coh: np.ndarray           # float32, 结构张量一致性 0..1
    detail: np.ndarray        # uint8, 强边缘密度 0..255
    noise_mad: float
    width: int
    height: int


def to_gray8(rgb: np.ndarray, bit_depth: int = 8) -> np.ndarray:
    lum = luminance(rgb).astype(np.float32)
    if bit_depth == 16:
        # 16-bit 扫描件动态范围可能很小；按分位拉伸到 0..255 再检测。
        sample = lum[::4, ::4]
        lo, hi = np.percentile(sample, [0.2, 99.8])
        if hi - lo < 1e-5:
            lo, hi = float(lum.min()), float(lum.max())
        if hi - lo < 1e-5:
            return np.zeros(lum.shape, np.uint8)
        lum = (lum - lo) / (hi - lo)
    return np.clip(lum * 255.0 + 0.5, 0, 255).astype(np.uint8)


def _analyze_cpu(rgb: np.ndarray, bit_depth: int = 8) -> Analysis:
    """CPU 版检测图计算（OpenCV）。"""
    require_cv2()
    gray = to_gray8(rgb, bit_depth)
    h, w = gray.shape

    # 多尺度 DoG（高斯差分）带通响应：
    # 对点状灰尘敏感，同时比中值高通更适合 GPU 并行。
    gf = gray.astype(np.float32)
    resp_f = np.zeros_like(gf)
    for sigma in (0.7, 1.0, 1.5, 2.5, 4.0, 6.0, 8.0, 12.0, 18.0):
        a = cv2.GaussianBlur(gf, (0, 0), sigma)
        b = cv2.GaussianBlur(gf, (0, 0), sigma * 1.6)
        np.maximum(resp_f, np.abs(a - b), out=resp_f)
    resp = np.clip(resp_f * 4.0, 0, 255).astype(np.uint8)
    del gf, resp_f

    # Hessian 形状：圆形斑点响应高，细线/边缘低。
    r = cv2.GaussianBlur(resp.astype(np.float32), (0, 0), 1.2)
    dxx = cv2.Sobel(r, cv2.CV_32F, 2, 0, ksize=3)
    dyy = cv2.Sobel(r, cv2.CV_32F, 0, 2, ksize=3)
    dxy = cv2.Sobel(r, cv2.CV_32F, 1, 1, ksize=3)
    det = dxx * dyy - dxy * dxy
    trace = dxx + dyy
    shape = (4.0 * det / (trace * trace + 1e-6)).astype(np.float32)
    shape = np.clip(shape, 0.0, 1.0)
    del r, dxx, dyy, dxy, det, trace

    # 结构张量一致性：边缘/文字一致性高，圆形灰尘低。
    gx = cv2.Scharr(gray, cv2.CV_32F, 1, 0)
    gy = cv2.Scharr(gray, cv2.CV_32F, 0, 1)
    jxx = cv2.GaussianBlur(gx * gx, (0, 0), 1.5)
    jyy = cv2.GaussianBlur(gy * gy, (0, 0), 1.5)
    jxy = cv2.GaussianBlur(gx * gy, (0, 0), 1.5)
    coh = (np.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-3)).astype(np.float32)
    coh = np.clip(coh, 0.0, 1.0)
    # 强边缘密度：用来保护文字、线稿和复杂纹理；灰尘周围的空白区密度低。
    grad = cv2.magnitude(gx, gy)
    edges = (grad > 80.0).astype(np.float32)
    detail = cv2.GaussianBlur(edges, (0, 0), 10.0)
    detail = np.clip(detail * 255.0, 0, 255).astype(np.uint8)
    del gx, gy, jxx, jyy, jxy, grad, edges

    sample = resp[::4, ::4].astype(np.float32)
    med = float(np.median(sample))
    noise = float(np.median(np.abs(sample - med))) * 1.4826
    return Analysis(gray=gray, resp=resp, shape=shape, coh=coh, detail=detail,
                    noise_mad=noise, width=w, height=h)


# ---------------------------------------------------------------------------
# 可选 GPU 后端：CUDA 版 PyTorch
# ---------------------------------------------------------------------------
_GPU_INFO: dict | None = None


def gpu_info() -> dict:
    """返回 GPU 信息；只导入一次 torch。没有 CUDA 时安全回退。"""
    global _GPU_INFO
    if _GPU_INFO is not None:
        return _GPU_INFO
    info = {"available": False, "name": "CPU", "backend": "CPU",
            "detail": "未检测到 CUDA GPU", "torch": ""}
    try:
        if importlib.util.find_spec("torch") is None:
            info["detail"] = "未安装 PyTorch"
            _GPU_INFO = info
            return info
        import torch
        info["torch"] = str(torch.__version__)
        if torch.cuda.is_available():
            info.update({
                "available": True,
                "name": torch.cuda.get_device_name(0),
                "backend": "CUDA",
                "detail": f"CUDA {torch.version.cuda} · {torch.__version__}",
            })
        else:
            info["detail"] = "PyTorch 已安装，但 CUDA 不可用（可能是 CPU 版 torch）"
    except Exception as exc:
        info["detail"] = f"GPU 初始化失败：{exc}"
    _GPU_INFO = info
    return info


def _torch_gaussian_kernel(sigma: float, device, dtype):
    import torch
    radius = max(1, int(math.ceil(3.0 * sigma)))
    x = torch.arange(-radius, radius + 1, device=device, dtype=dtype)
    k = torch.exp(-(x * x) / (2.0 * sigma * sigma))
    return k / k.sum()


def _torch_blur(x, sigma: float):
    """可分离高斯模糊，replicate 边界。x: (1,1,H,W)。"""
    import torch
    import torch.nn.functional as F
    k = _torch_gaussian_kernel(sigma, x.device, x.dtype)
    r = k.numel() // 2
    y = F.pad(x, (r, r, 0, 0), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, 1, -1))
    y = F.pad(y, (0, 0, r, r), mode="replicate")
    y = F.conv2d(y, k.view(1, 1, -1, 1))
    return y


def _torch_conv3(x, kernel):
    import torch
    import torch.nn.functional as F
    k = torch.tensor(kernel, device=x.device, dtype=x.dtype).view(1, 1, 3, 3)
    x = F.pad(x, (1, 1, 1, 1), mode="replicate")
    return F.conv2d(x, k)


def _analyze_gpu(rgb: np.ndarray, bit_depth: int = 8, device: str = "cuda") -> Analysis:
    """CUDA 版分析。用 PyTorch 在 GPU 上算完所有滤波/导数/张量。"""
    import torch
    import torch.nn.functional as F

    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    dtype = torch.float32

    with torch.no_grad():
        arr = torch.from_numpy(np.ascontiguousarray(rgb)).to(device=dev, dtype=dtype)
        x = arr.permute(2, 0, 1).unsqueeze(0)  # 1,3,H,W
        gray = (0.2126 * x[:, 0:1] + 0.7152 * x[:, 1:2] + 0.0722 * x[:, 2:3])
        if bit_depth == 16:
            sample = gray[..., ::4, ::4].flatten()
            lo = torch.quantile(sample, 0.002)
            hi = torch.quantile(sample, 0.998)
            if float(hi - lo) < 1e-5:
                lo, hi = gray.min(), gray.max()
            if float(hi - lo) < 1e-5:
                gray8 = torch.zeros_like(gray)
            else:
                gray8 = torch.clamp((gray - lo) / (hi - lo) * 255.0, 0, 255)
        else:
            gray8 = torch.clamp(gray * 255.0, 0, 255)
        del arr, x, gray

        resp = torch.zeros_like(gray8)
        for sigma in (0.7, 1.0, 1.5, 2.5, 4.0, 6.0, 8.0, 12.0, 18.0):
            a = _torch_blur(gray8, sigma)
            b = _torch_blur(gray8, sigma * 1.6)
            resp = torch.maximum(resp, (a - b).abs())
            del a, b
        resp8 = torch.clamp(torch.round(resp * 4.0), 0, 255)
        del resp

        r = _torch_blur(resp8, 1.2)
        dxx = _torch_conv3(r, [[1, -2, 1], [2, -4, 2], [1, -2, 1]])
        dyy = _torch_conv3(r, [[1, 2, 1], [-2, -4, -2], [1, 2, 1]])
        dxy = _torch_conv3(r, [[1, 0, -1], [0, 0, 0], [-1, 0, 1]])
        det = dxx * dyy - dxy * dxy
        trace = dxx + dyy
        shape = torch.clamp(4.0 * det / (trace * trace + 1e-6), 0.0, 1.0)
        del r, dxx, dyy, dxy, det, trace

        gx = _torch_conv3(gray8, [[-3, 0, 3], [-10, 0, 10], [-3, 0, 3]])
        gy = _torch_conv3(gray8, [[-3, -10, -3], [0, 0, 0], [3, 10, 3]])
        jxx = _torch_blur(gx * gx, 1.5)
        jyy = _torch_blur(gy * gy, 1.5)
        jxy = _torch_blur(gx * gy, 1.5)
        coh = torch.sqrt((jxx - jyy) ** 2 + 4.0 * jxy * jxy) / (jxx + jyy + 1e-3)
        coh = torch.clamp(coh, 0.0, 1.0)

        grad = torch.sqrt(gx * gx + gy * gy)
        edges = (grad > 80.0).to(dtype)
        detail = _torch_blur(edges, 10.0) * 255.0
        del gx, gy, jxx, jyy, jxy, grad, edges

        gray_np = torch.clamp(torch.round(gray8), 0, 255).to(torch.uint8).cpu().numpy()
        resp_np = resp8.to(torch.uint8).cpu().numpy()
        shape_np = shape.cpu().numpy().astype(np.float32)
        coh_np = coh.cpu().numpy().astype(np.float32)
        detail_np = torch.clamp(torch.round(detail), 0, 255).to(torch.uint8).cpu().numpy()
        gray_np = gray_np[0, 0]
        resp_np = resp_np[0, 0]
        shape_np = shape_np[0, 0]
        coh_np = coh_np[0, 0]
        detail_np = detail_np[0, 0]

    sample = resp_np[::4, ::4].astype(np.float32)
    med = float(np.median(sample))
    noise = float(np.median(np.abs(sample - med))) * 1.4826
    return Analysis(gray=gray_np, resp=resp_np, shape=shape_np, coh=coh_np,
                    detail=detail_np, noise_mad=noise,
                    width=int(gray_np.shape[1]), height=int(gray_np.shape[0]))


def analyze_image(rgb: np.ndarray, bit_depth: int = 8,
                  device: str = "auto") -> Analysis:
    """分析入口。

    device:
      auto  - 有可用 CUDA 就用 GPU，否则 CPU
      gpu   - 强制尝试 GPU，失败时抛错
      cpu   - 只用 CPU
    """
    if device in ("auto", "gpu"):
        info = gpu_info()
        if info.get("available"):
            try:
                return _analyze_gpu(rgb, bit_depth)
            except Exception:
                if device == "gpu":
                    raise
                # 自动模式静默回退，避免 GPU 驱动问题阻塞工作流
        elif device == "gpu":
            raise RuntimeError(f"CUDA GPU 不可用：{info.get('detail', '未知原因')}")
    return _analyze_cpu(rgb, bit_depth)


# ---------------------------------------------------------------------------
# 参数与检测
# ---------------------------------------------------------------------------
@dataclass
class DustParams:
    sensitivity: float = 60.0   # 0..100
    max_size: int = 120         # px，覆盖污渍/大颗粒
    protect: float = 50.0       # 0..100，越大越保护细节
    polarity: str = "both"      # both / bright / dark
    grow: int = 1               # 蒙版额外扩展像素
    method: str = "texture"     # texture / smooth
    max_area: int = 0           # 0 = 自动


@dataclass
class ScratchParams:
    """手动划线修复参数。"""
    snap: float = 70.0          # 0..100，越大越贴合手绘引导线
    width: float = 4.0          # 修复带宽度（预览像素）
    grain: float = 70.0         # 0..100，高频颗粒回填强度
    band: float = 10.0          # 引导线两侧搜索半径（预览像素）
    override_protect: bool = False  # 本笔临时覆盖绿色保护层


@dataclass
class ScratchGuide:
    """一条橙色手绘引导线（预览坐标）。"""
    points: list[tuple[float, float]]


@dataclass
class SpotStroke:
    """一笔蓝色污点修复；保存笔刷 stamps，撤销时重建绝对蒙版。"""
    stamps: list[tuple[float, float, float, float]]  # x, y, radius, core


@dataclass
class SpotParams:
    size: float = 50.0
    hardness: float = 60.0
    feather: float = 70.0
    engine: str = "auto"       # auto / lama / ns
    override_protect: bool = False  # 本笔临时覆盖绿色保护层


@dataclass
class ScratchMaskStats:
    guides: int = 0
    count: int = 0
    length: float = 0.0
    mask_px: int = 0
    fallback: int = 0


@dataclass
class DetectStats:
    count: int = 0
    stains: int = 0
    mask_px: int = 0
    threshold: float = 0.0
    noise: float = 0.0
    coherence: float = 0.0
    excess: float = 0.0
    time: float = 0.0
    scratches: int = 0
    scratch_px: int = 0
    scratch_length: float = 0.0
    spots: int = 0
    spot_px: int = 0
    spot_engine: str = ""


def _thresholds(p: DustParams, noise: float):
    protect = float(np.clip(p.protect, 0, 100))
    base = float(np.interp(p.sensitivity, [0, 25, 50, 75, 100], [44, 34, 24, 16, 10]))
    base *= 1.0 + (protect - 50.0) / 100.0 * 0.18
    # 灵敏度越高，噪声地板越让位给用户；保护=0 时不再用噪声地板压住阈值。
    noise_k = float(np.interp(p.sensitivity, [0, 25, 50, 75, 100], [3.0, 2.5, 2.0, 1.3, 0.8]))
    thr = max(base, noise_k * min(noise, 8.0) + 2.0)

    # 保护=0：大幅放宽文字/边缘/纹理保护，尽量不漏明显灰尘和污渍。
    coh_max = 0.88 - 0.0060 * protect          # 60 -> 0.52, 0 -> 0.88
    ex_min = 2.0 + 0.13 * protect              # 60 -> 9.8, 0 -> 2.0
    shape_min = 0.02 + 0.18 * protect / 100.0  # 60 -> 0.128, 0 -> 0.02
    detail_max = 0.90 - 0.0045 * protect       # 60 -> 0.63, 0 -> 0.90
    return thr, coh_max, ex_min, shape_min, detail_max


def _has_hole(comp: np.ndarray) -> bool:
    """组件内部是否有封闭空洞（0、o、e、8 等字符会保护掉）。"""
    if comp.size == 0:
        return False
    inv = (comp == 0).astype(np.uint8)
    inv = np.pad(inv, 1, mode="constant", constant_values=1)
    n, lab, st, _ = cv2.connectedComponentsWithStats(inv, 4)
    border = set(np.unique(np.concatenate([lab[0, :], lab[-1, :], lab[:, 0], lab[:, -1]])))
    for i in range(1, n):
        if i not in border and int(st[i, 4]) >= 2:
            return True
    return False


def _solidity(comp: np.ndarray) -> float:
    """面积 / 凸包面积；圆环、弧线、文字碎片的实心度低。"""
    cnts, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return 0.0
    pts = np.vstack(cnts)
    area = float(cv2.contourArea(pts))
    hull = cv2.convexHull(pts)
    harea = float(cv2.contourArea(hull))
    if harea < 1e-6:
        return 0.0
    return area / harea


def _component_ok(comp: np.ndarray, area: int, ww: int, hh: int,
                  max_size: int, protect: float, min_area: int = 2) -> bool:
    if area < min_area or area > max(12, int(max_size * max_size * 0.9)):
        return False
    if ww > max_size or hh > max_size:
        return False
    if area / float(max(1, ww * hh)) < 0.10:
        return False
    if protect > 5 and _has_hole(comp):
        return False
    if protect > 5 and area >= 5 and _solidity(comp) < 0.55:
        return False
    dt = cv2.distanceTransform(comp, cv2.DIST_L2, 5)
    md = float(dt.max())
    thin_limit = 7.0 - 2.0 * float(np.clip(protect, 0, 100)) / 100.0
    if area / (md * md + 0.2) > thin_limit:
        return False
    return True


def _detect_stains(analysis: Analysis, p: DustParams, thr: float,
                   detail_max: float) -> tuple[np.ndarray, int]:
    """检测较大的低/中频污渍，补充 DoG 点状灰尘漏掉的大块脏污。"""
    gray = analysis.gray
    h, w = gray.shape
    max_size = int(np.clip(p.max_size, 32, 400))
    sigma = float(np.clip(max_size * 0.12, 8.0, 36.0))
    bg = cv2.GaussianBlur(gray.astype(np.float32), (0, 0), sigma)
    diff = np.abs(gray.astype(np.float32) - bg)
    # 灵敏度/保护会影响污渍阈值；保护=0 时更激进。
    stain_thr = max(7.0, thr * (0.55 if p.protect <= 20 else 0.80))
    binary = (diff >= stain_thr).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(binary, 8)
    out = np.zeros((h, w), np.uint8)
    count = 0
    area_min = max(24, int(max_size * 0.35))
    area_max = min(60000, max(400, int(max_size * max_size * 2.5)))
    bbox_max = max(24, max_size * 2)
    for i in range(1, n):
        x, y, ww, hh, area = (int(v) for v in st[i])
        if area < area_min or area > area_max:
            continue
        if ww < 6 or hh < 6 or ww > bbox_max or hh > bbox_max:
            continue
        if area / float(ww * hh) < 0.20:
            continue
        comp = (lab[y:y + hh, x:x + ww] == i).astype(np.uint8)
        if _solidity(comp) < 0.50 or _has_hole(comp):
            continue
        # 保护细节较高时，避开文字/线稿密集区。
        if detail_max < 0.85:
            pad = 3
            x0, x1 = max(0, x - pad), min(w, x + ww + pad)
            y0, y1 = max(0, y - pad), min(h, y + hh + pad)
            dens = float(analysis.detail[y0:y1, x0:x1].mean()) / 255.0
            if dens > detail_max:
                continue
        out[lab == i] = 1
        count += 1
    if count:
        out = cv2.dilate(out, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    return out, count


def detect_dust(analysis: Analysis, p: DustParams) -> tuple[np.ndarray, DetectStats]:
    """返回 (mask uint8 0/1, 统计)。只检测，不修改图像。"""
    require_cv2()
    t0 = time.time()
    gray = analysis.gray
    h, w = gray.shape
    thr, coh_max, ex_min, shape_min, detail_max = _thresholds(p, analysis.noise_mad)

    # 保护=0 的强力模式下，低纹理区域的形状不可靠（很小的点 Hessian 容易为 0），
    # 允许用“低边缘密度 + 低方向一致性”作为形状豁免。
    cand = ((analysis.resp >= thr) &
            (analysis.shape >= shape_min) &
            (analysis.coh <= coh_max)).astype(np.uint8) * 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(cand, 8)

    out = np.zeros((h, w), np.uint8)
    max_size = int(np.clip(p.max_size, 2, 200))
    protect = float(np.clip(p.protect, 0, 100))
    candidates = []

    # 向量化预筛：先用连通域统计排除绝大多数文字/边缘碎片，
    # 避免对几万个候选逐个做距离变换和百分比统计。
    if n > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        widths = stats[1:, cv2.CC_STAT_WIDTH]
        heights = stats[1:, cv2.CC_STAT_HEIGHT]
        max_area = max(12, int(max_size * max_size * 0.9))
        keep = ((areas >= 2) & (areas <= max_area) &
                (widths <= max_size) & (heights <= max_size) &
                (areas / np.maximum(1, widths * heights) >= 0.10))
        indices = np.flatnonzero(keep) + 1
    else:
        indices = np.array([], dtype=int)

    for i in indices:
        x, y, ww, hh, area = (int(v) for v in stats[i])
        comp = (labels[y:y + hh, x:x + ww] == i).astype(np.uint8)
        if not _component_ok(comp, area, ww, hh, max_size, protect, 2):
            continue

        # 环带统计：核心必须明显亮于 / 暗于周围
        pad = 8
        core = comp
        cp = cv2.copyMakeBorder(core, 8, 8, 8, 8, cv2.BORDER_CONSTANT, value=0)
        inner = cv2.dilate(cp, np.ones((7, 7), np.uint8))
        outer = cv2.dilate(cp, np.ones((17, 17), np.uint8))
        ring = (outer > 0) & (inner == 0)
        rx0, ry0 = x - 8, y - 8
        rx0c, ry0c = max(0, rx0), max(0, ry0)
        rx1c, ry1c = min(w, rx0 + ring.shape[1]), min(h, ry0 + ring.shape[0])
        rr = ring[ry0c - ry0:ry1c - ry0, rx0c - rx0:rx1c - rx0]
        if rr.sum() < 10:
            continue
        vals = gray[ry0c:ry1c, rx0c:rx1c][rr].astype(np.float32)
        p5, p95 = np.percentile(vals, [5, 95])
        # 文字/线稿/纹理密集区域：保护，不把标点、笔画当灰尘。
        density = float(analysis.detail[ry0c:ry1c, rx0c:rx1c][rr].mean()) / 255.0
        if density > detail_max:
            continue
        core_vals = gray[y:y + hh, x:x + ww][core.astype(bool)].astype(np.float32)
        cm = float(np.median(core_vals))
        bright_ex = cm - p95
        dark_ex = p5 - cm
        excess = max(bright_ex, dark_ex)
        if p.polarity == "bright" and bright_ex < ex_min:
            continue
        if p.polarity == "dark" and dark_ex < ex_min:
            continue
        if p.polarity == "both" and excess < ex_min:
            continue

        candidates.append({
            "label": i,
            "area": area,
            "cx": x + ww * 0.5,
            "cy": y + hh * 0.5,
            "excess": excess,
        })

    # 小碎片如果彼此靠得很近，多半是文字/标点的一部分，整组保护；
    # 保护=0 时关闭这个保护，尽量不漏灰。
    cluster_dist = 7.0 * min(1.0, protect / 50.0)
    kept = []
    for c in candidates:
        if c["area"] <= 4:
            near = False
            for o in candidates:
                if o is c:
                    continue
                if (c["cx"] - o["cx"]) ** 2 + (c["cy"] - o["cy"]) ** 2 < cluster_dist ** 2:
                    near = True
                    break
            if near:
                continue
            if c["excess"] < ex_min * 1.20:
                continue
        kept.append(c)

    if kept:
        lut = np.zeros(n, np.uint8)
        lut[np.array([c["label"] for c in kept], dtype=np.int64)] = 1
        out = lut[labels]
    count = len(kept)

    # 自适应扩展：把灰尘的柔和边缘包进蒙版（限制在 3..5 px）
    if count:
        out = _grow_halo(out, analysis, thr)

    # 大块污渍补充检测（与点状灰尘分开算，避免被大组件合并规则漏掉）。
    stains = 0
    if max_size >= 32:
        stain_mask, stains = _detect_stains(analysis, p, thr, detail_max)
        if stains:
            out = np.maximum(out, stain_mask)

    st = DetectStats(
        count=count,
        stains=stains,
        mask_px=int(out.sum()),
        threshold=float(thr),
        noise=float(analysis.noise_mad),
        coherence=float(coh_max),
        excess=float(ex_min),
        time=time.time() - t0,
    )
    return out, st


def _grow_halo(mask: np.ndarray, analysis: Analysis, thr: float) -> np.ndarray:
    """按“同极性 + 仍有高通响应”扩展灰尘边缘，最多 3..5 px。"""
    gray = analysis.gray
    resp = analysis.resp
    h, w = mask.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    grown = mask.copy()
    for i in range(1, n):
        x, y, ww, hh, area = (int(v) for v in st[i])
        pad = 8
        x0, x1 = max(0, x - pad), min(w, x + ww + pad)
        y0, y1 = max(0, y - pad), min(h, y + hh + pad)
        comp = (lab[y0:y1, x0:x1] == i)
        core = comp
        if not core.any():
            continue
        cp = cv2.copyMakeBorder(core.astype(np.uint8), 6, 6, 6, 6,
                                cv2.BORDER_CONSTANT, value=0)
        inner = cv2.dilate(cp, np.ones((5, 5), np.uint8))
        outer = cv2.dilate(cp, np.ones((15, 15), np.uint8))
        ring = (outer > 0) & (inner == 0)
        ry0, rx0 = y0 - 6, x0 - 6
        ry0c, rx0c = max(0, ry0), max(0, rx0)
        ry1c, rx1c = min(h, ry0 + ring.shape[0]), min(w, rx0 + ring.shape[1])
        rr = ring[ry0c - ry0:ry1c - ry0, rx0c - rx0:rx1c - rx0]
        if rr.sum() < 10:
            continue
        rv = gray[ry0c:ry1c, rx0c:rx1c][rr].astype(np.float32)
        rmed = float(np.median(rv))
        vals = gray[y0:y1, x0:x1][core].astype(np.float32)
        cm = float(np.median(vals))
        if abs(cm - rmed) < 2.0:
            continue
        sign = 1.0 if cm > rmed else -1.0
        lowc = rmed + sign * max(2.5, 0.22 * abs(cm - rmed))
        lowr = max(5.0, thr * 0.45)
        region = (sign * (gray[y0:y1, x0:x1].astype(np.float32) - lowc) >= 0) & \
                 (resp[y0:y1, x0:x1] >= lowr)
        rad = 3 if max(ww, hh) < 12 else 5
        disk = cv2.dilate(core.astype(np.uint8),
                          cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rad + 1, 2 * rad + 1)))
        region &= disk.astype(bool)
        nn, ll = cv2.connectedComponents(region.astype(np.uint8), 8)
        keep = np.unique(ll[core])
        keep = keep[keep > 0]
        for k in keep:
            grown[y0:y1, x0:x1][ll == k] = 1
    return grown


# ---------------------------------------------------------------------------
# 修复
# ---------------------------------------------------------------------------
@dataclass
class RepairStats:
    mask_px: int = 0
    textured: int = 0
    time: float = 0.0


def prepare_repair_mask(mask: np.ndarray, grow: int = 1) -> np.ndarray:
    """大颗粒自动多扩 1 px，覆盖柔和边缘；小颗粒按 grow。"""
    if not mask.any():
        return mask.astype(np.uint8)
    m8 = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m8, 8)
    base = max(0, int(grow))
    if base:
        out = cv2.dilate(m8, cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (2 * base + 1, 2 * base + 1)))
    else:
        out = m8.copy()

    # 大颗粒额外扩 1 px：用标签 LUT 一次性取出来，避免逐连通域做全图操作。
    large_lut = np.zeros(n, np.uint8)
    for i in range(1, n):
        if int(st[i, cv2.CC_STAT_AREA]) >= 12:
            large_lut[i] = 1
    if large_lut.any():
        large = large_lut[lab]
        extra = cv2.dilate(large, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
        out = np.maximum(out, extra)
    return out


def _inpaint_radius(mask: np.ndarray) -> int:
    n, lab, st, _ = cv2.connectedComponentsWithStats((mask > 0).astype(np.uint8), 8)
    if n <= 1:
        return 3
    max_dim = int(st[1:, 2:4].max())
    return int(np.clip(round(max_dim * 0.45), 3, 8))


def telea8(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = (mask > 0).astype(np.uint8) * 255
    if not m.any():
        return rgb.copy()
    u8 = np.clip(rgb * 255.0 + 0.5, 0, 255).astype(np.uint8)
    out = cv2.inpaint(u8, m, _inpaint_radius(mask), cv2.INPAINT_TELEA)
    return out.astype(np.float32) / 255.0


def telea16_local(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """16-bit：每个连通域按局部动态范围缩放到 8-bit 再做 Telea，保留局部层次。"""
    out = rgb.copy()
    m = (mask > 0).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    for i in range(1, n):
        x, y, ww, hh, area = (int(v) for v in st[i])
        pad = 5
        x0, x1 = max(0, x - pad), min(rgb.shape[1], x + ww + pad)
        y0, y1 = max(0, y - pad), min(rgb.shape[0], y + hh + pad)
        roi = rgb[y0:y1, x0:x1]
        lo = float(roi.min())
        hi = float(roi.max())
        if hi - lo < 1e-6:
            continue
        sub = np.clip((roi - lo) / (hi - lo) * 255.0 + 0.5, 0, 255).astype(np.uint8)
        sm = (m[y0:y1, x0:x1] > 0).astype(np.uint8) * 255
        fill = cv2.inpaint(sub, sm, max(3, min(6, max(ww, hh) // 2 + 2)),
                           cv2.INPAINT_TELEA).astype(np.float32) / 255.0
        fill = fill * (hi - lo) + lo
        mm = sm > 0
        out[y0:y1, x0:x1][mm] = fill[mm]
    return out


def _poisson_component(roi: np.ndarray, unknown: np.ndarray,
                       guide: np.ndarray, iters: int = 90) -> np.ndarray:
    """解 Laplace(F)=Laplace(guide)，unknown 内部未知、外部为 Dirichlet 边界。"""
    F = roi.astype(np.float32).copy()
    G = guide.astype(np.float32)
    F[unknown] = G[unknown]
    Fp = np.pad(F, ((1, 1), (1, 1), (0, 0)), mode="edge")
    Gp = np.pad(G, ((1, 1), (1, 1), (0, 0)), mode="edge")
    up = Fp[:-2, 1:-1]
    down = Fp[2:, 1:-1]
    left = Fp[1:-1, :-2]
    right = Fp[1:-1, 2:]
    gu = Gp[:-2, 1:-1]
    gd = Gp[2:, 1:-1]
    gl = Gp[1:-1, :-2]
    gr = Gp[1:-1, 2:]
    lap_g = 4.0 * Gp[1:-1, 1:-1] - (gu + gd + gl + gr)
    for _ in range(max(8, int(iters))):
        new = (up + down + left + right + lap_g) * 0.25
        F[unknown] = new[unknown]
        Fp[1:-1, 1:-1] = F
        up = Fp[:-2, 1:-1]
        down = Fp[2:, 1:-1]
        left = Fp[1:-1, :-2]
        right = Fp[1:-1, 2:]
    return F


def _donor_for(rgb: np.ndarray, mask: np.ndarray,
               x: int, y: int, ww: int, hh: int,
               pad: int = 4, avoid: np.ndarray | None = None) -> Optional[tuple]:
    """为单个连通域找一块边界最匹配的干净 donor。"""
    h, w = mask.shape
    m = mask > 0
    x0, y0 = max(0, x - pad), max(0, y - pad)
    x1, y1 = min(w, x + ww + pad), min(h, y + hh + pad)
    cw, ch = x1 - x0, y1 - y0
    unk = m[y0:y1, x0:x1]
    band = cv2.dilate(unk.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & ~unk
    ys, xs = np.nonzero(band)
    if len(xs) < 8:
        return None
    tgt = rgb[y0:y1, x0:x1]
    best = None
    best_score = 1e9
    dists = [max(7, int(max(ww, hh) * 1.8)),
             max(12, int(max(ww, hh) * 3.0)),
             max(18, int(max(ww, hh) * 4.5))]
    for dist in dists:
        for ang in np.linspace(0, 2 * np.pi, 20, endpoint=False):
            dx = int(round(np.cos(ang) * dist))
            dy = int(round(np.sin(ang) * dist))
            dx0, dy0 = x0 + dx, y0 + dy
            if dx0 < 0 or dy0 < 0 or dx0 + cw > w or dy0 + ch > h:
                continue
            dm = m[dy0:dy0 + ch, dx0:dx0 + cw]
            if dm.any():
                continue
            if avoid is not None and avoid[dy0:dy0 + ch, dx0:dx0 + cw].any():
                continue
            donor = rgb[dy0:dy0 + ch, dx0:dx0 + cw]
            aa = tgt[ys, xs].astype(np.float32)
            bb = donor[ys, xs].astype(np.float32)
            diff = aa - bb
            shift = np.median(diff, axis=0, keepdims=True)
            score = float(np.mean((diff - shift) ** 2))
            if score < best_score:
                best_score = score
                best = (dx0, dy0, donor.copy(), shift)
    return best_score, best, (x0, y0, x1, y1)


def repair_image(rgb: np.ndarray, mask: np.ndarray, p: DustParams,
                 bit_depth: int = 8,
                 protect: np.ndarray | None = None) -> tuple[np.ndarray, RepairStats]:
    """修复灰尘。

    protect 是可选的 0..1 软保护蒙版（同尺寸，1=完全不除尘）。
    保护蒙版会与自动灰尘蒙版相乘，并在边缘做软过渡，避免硬分块。
    """
    require_cv2()
    t0 = time.time()
    if not mask.any() and protect is None:
        return rgb.copy(), RepairStats(time=time.time() - t0)

    m_auto = prepare_repair_mask(mask, p.grow)
    if protect is not None:
        pm = np.asarray(protect, dtype=np.float32)
        if pm.shape[:2] != rgb.shape[:2]:
            raise ValueError("保护蒙版尺寸与图像不一致")
        pm = np.clip(pm, 0.0, 1.0)
        alpha = m_auto.astype(np.float32) * (1.0 - pm)
    else:
        pm = None
        alpha = m_auto.astype(np.float32)

    m_work = alpha > 0.02
    if not m_work.any():
        return rgb.copy(), RepairStats(time=time.time() - t0)

    base = telea16_local(rgb, m_work) if bit_depth == 16 else telea8(rgb, m_work)
    textured = 0

    if p.method == "texture" and m_work.any():
        out = base.copy()
        n, lab, st, _ = cv2.connectedComponentsWithStats(m_work.astype(np.uint8), 8)
        avoid = (pm > 0.2) if pm is not None else None
        for i in range(1, n):
            x, y, ww, hh, area = (int(v) for v in st[i])
            # 小灰尘用 Telea 已经足够自然；Poisson 纹理合成只处理较大的灰尘，
            # 这样高分辨率/大量灰尘时不会把时间花在几百个 2–5 px 的点上。
            if area < 100:
                continue
            got = _donor_for(rgb, m_work, x, y, ww, hh, avoid=avoid)
            if got is None:
                continue
            score, best, (x0, y0, x1, y1) = got
            if best is None or score > 0.0040:
                continue
            dx0, dy0, donor, shift = best
            roi = base[y0:y1, x0:x1]
            unk = (lab[y0:y1, x0:x1] == i)
            if unk.sum() < 2 or (~unk).sum() < 8:
                continue
            guide = np.clip(donor + shift, 0, 1)
            iters = 70 if area < 60 else 130
            filled = _poisson_component(roi, unk, guide, iters)
            out[y0:y1, x0:x1][unk] = np.clip(filled[unk], 0, 1)
            textured += 1
    else:
        out = base

    # 只在保护蒙版的软边缘内混合：alpha=1 完全替换，alpha=0 保留原像素。
    if protect is not None:
        a = alpha[..., None]
        out = rgb * (1.0 - a) + out * a
        np.clip(out, 0, 1, out=out)

    stats = RepairStats(mask_px=int((alpha > 0.02).sum()), textured=textured,
                        time=time.time() - t0)
    return out, stats


# ---------------------------------------------------------------------------
# 手动划线修复
# ---------------------------------------------------------------------------
def _resample_polyline(points: list[tuple[float, float]], step: float = 1.0,
                       extend: float = 0.0) -> np.ndarray:
    """把折线重采样成约 step 像素间距的点；可选向两端延长。"""
    p = np.asarray(points, dtype=np.float32)
    if len(p) < 2:
        return p
    keep = np.r_[True, np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-4]
    p = p[keep]
    if len(p) < 2:
        return p
    if extend > 0.5:
        t0 = p[0] - p[1]
        t1 = p[-1] - p[-2]
        n0 = float(np.linalg.norm(t0))
        n1 = float(np.linalg.norm(t1))
        if n0 > 1e-6:
            p = np.vstack([p[0] + t0 / n0 * extend, p])
        if n1 > 1e-6:
            p = np.vstack([p, p[-1] + t1 / n1 * extend])
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    useful = seg > 1e-5
    p = np.vstack([p[0], p[1:][useful]])
    if len(p) < 2:
        return p
    seg = np.linalg.norm(np.diff(p, axis=0), axis=1)
    cum = np.r_[0.0, np.cumsum(seg)]
    total = float(cum[-1])
    if total <= 0.5:
        return p
    n = max(2, int(np.ceil(total / max(0.35, step))) + 1)
    s = np.linspace(0.0, total, n, dtype=np.float32)
    x = np.interp(s, cum, p[:, 0]).astype(np.float32)
    y = np.interp(s, cum, p[:, 1]).astype(np.float32)
    return np.stack([x, y], axis=1)


def _resample_guide_points(guide: ScratchGuide) -> np.ndarray:
    return _resample_polyline(guide.points, 1.0, extend=0.0)


def build_scratch_mask(rgb: np.ndarray, guides: list[ScratchGuide],
                       sp: ScratchParams, bit_depth: int = 8,
                       band: float | None = None,
                       width: float | None = None,
                       kernel_size: int | None = None) -> tuple[np.ndarray, ScratchMaskStats]:
    """以手绘线为中心，在 ±band 内用 top-hat / black-hat 响应找脊线。

    返回 0..1 软蒙版。找不到足够强的脊线时回退到用户引导线本身，
    所以即使划痕很淡也不会“画了没反应”。
    """
    require_cv2()
    h, w = rgb.shape[:2]
    stats = ScratchMaskStats(guides=len(guides))
    if not guides:
        return np.zeros((h, w), np.float32), stats

    band = float(sp.band if band is None else band)
    base_width = float(sp.width if width is None else width)
    band = max(2.0, band)
    base_width = max(1.0, base_width)

    gray = to_gray8(rgb, bit_depth)
    if kernel_size is None:
        ksize = int(np.clip(round(base_width * 2.0 + 3.0), 9, 17))
    else:
        ksize = int(np.clip(round(kernel_size), 3, 31))
    if ksize % 2 == 0:
        ksize += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    black = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel)
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel)
    resp = np.maximum(black, top).astype(np.float32) / 255.0
    resp = cv2.GaussianBlur(resp, (0, 0), 0.65)

    mask = np.zeros((h, w), np.uint8)
    snap = float(np.clip(sp.snap, 0.0, 100.0)) / 100.0
    offsets = np.arange(-band, band + 1, dtype=np.float32)
    n_off = len(offsets)
    center = n_off // 2
    prior = (1.0 - snap) * 1.25 * (offsets / band) ** 2
    trans_penalty = 0.11

    for guide in guides:
        pts = _resample_guide_points(guide)
        if len(pts) < 2:
            continue
        tang = np.gradient(pts, axis=0).astype(np.float32)
        tn = np.linalg.norm(tang, axis=1, keepdims=True)
        tang = tang / np.maximum(tn, 1e-6)
        normal = np.stack([-tang[:, 1], tang[:, 0]], axis=1)

        # 端点额外找 0.8 个带宽，让程序自己决定划痕在哪里结束。
        pts_ext = _resample_polyline(guide.points, 1.0, extend=band * 0.8)
        if len(pts_ext) < 2:
            pts_ext = pts
        tang2 = np.gradient(pts_ext, axis=0).astype(np.float32)
        tn2 = np.linalg.norm(tang2, axis=1, keepdims=True)
        tang2 = tang2 / np.maximum(tn2, 1e-6)
        normal2 = np.stack([-tang2[:, 1], tang2[:, 0]], axis=1)

        map_x = pts_ext[:, 0:1] + normal2[:, 0:1] * offsets[None, :]
        map_y = pts_ext[:, 1:2] + normal2[:, 1:2] * offsets[None, :]
        map_x = np.ascontiguousarray(map_x, dtype=np.float32)
        map_y = np.ascontiguousarray(map_y, dtype=np.float32)
        scores = cv2.remap(resp, map_x, map_y, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
        scores = np.nan_to_num(scores, nan=0.0, posinf=0.0, neginf=0.0)

        n = len(pts_ext)
        cost = scores - prior[None, :]
        cost[:, center] += 0.045 * snap
        dp = np.full((n, n_off), -1e9, dtype=np.float32)
        back = np.zeros((n, n_off), dtype=np.int16)
        dp[0] = cost[0]
        for i in range(1, n):
            prev = dp[i - 1]
            for d in range(n_off):
                lo = max(0, d - 3)
                hi = min(n_off, d + 4)
                cand = prev[lo:hi] - trans_penalty * np.abs(
                    np.arange(lo, hi, dtype=np.float32) - d)
                j = int(np.argmax(cand))
                dp[i, d] = cost[i, d] + cand[j]
                back[i, d] = lo + j

        dsel = np.zeros(n, dtype=np.int16)
        dsel[-1] = int(np.argmax(dp[-1]))
        for i in range(n - 1, 0, -1):
            dsel[i - 1] = back[i, dsel[i]]
        chosen = scores[np.arange(n), dsel]

        # 去掉两端低置信度的部分：只裁端点，不裁中间的短弱点，
        # 避免一条连续划痕被错误地断成两段。
        thr = max(0.065, float(np.max(chosen)) * 0.28)
        good = chosen >= thr
        best_a, best_b = 0, n
        if good.any():
            idx = np.flatnonzero(good)
            best_a, best_b = int(idx[0]), int(idx[-1]) + 1
        if best_b - best_a >= max(6, int(n * 0.12)):
            path = pts_ext[best_a:best_b] + normal2[best_a:best_b] * offsets[dsel[best_a:best_b], None]
            stats.count += 1
            stats.length += float(best_b - best_a)
        else:
            # 响应太弱：仍然按用户画的线修，避免完全无反馈。
            path = pts
            stats.count += 1
            stats.fallback += 1
            stats.length += float(len(pts))

        poly = np.round(path).astype(np.int32)
        if len(poly) >= 2:
            cv2.polylines(mask, [poly], False, 255,
                          thickness=max(1, int(round(base_width))),
                          lineType=cv2.LINE_AA)

    soft = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 0.9)
    soft = np.clip(soft, 0.0, 1.0)
    stats.mask_px = int((soft > 0.05).sum())
    return soft.astype(np.float32), stats


def scale_scratch_guides(guides: list[ScratchGuide], sx: float,
                         sy: float) -> list[ScratchGuide]:
    out = []
    for g in guides:
        out.append(ScratchGuide([(float(x) * sx, float(y) * sy) for x, y in g.points]))
    return out


def repair_scratch(rgb: np.ndarray, mask: np.ndarray, sp: ScratchParams,
                   bit_depth: int = 8,
                   protect: np.ndarray | None = None) -> tuple[np.ndarray, RepairStats]:
    """修复划痕：局部 Telea 打底 + 法线方向高频颗粒回填。"""
    require_cv2()
    t0 = time.time()
    if mask is None or float(mask.max(initial=0.0)) <= 0.01:
        return rgb.copy(), RepairStats(time=time.time() - t0)
    m = np.clip(np.asarray(mask, dtype=np.float32), 0.0, 1.0)
    if m.shape[:2] != rgb.shape[:2]:
        raise ValueError("划痕蒙版尺寸与图像不一致")
    if protect is not None:
        pm = np.clip(np.asarray(protect, dtype=np.float32), 0.0, 1.0)
        if pm.shape[:2] != rgb.shape[:2]:
            raise ValueError("保护蒙版尺寸与图像不一致")
        # 临时覆盖只作用于划痕软蒙版本身：边缘 alpha 仍按 m 平滑衰减。
        alpha = m if sp.override_protect else (m * (1.0 - pm))
    else:
        alpha = m
    m_work = alpha > 0.02
    if not m_work.any():
        return rgb.copy(), RepairStats(time=time.time() - t0)

    if bit_depth == 16:
        base = telea16_local(rgb, m_work)
    else:
        base = telea8(rgb, m_work)

    # 高频颗粒：从划痕一侧的干净带搬过来，避免修成一条塑料带。
    grain = float(np.clip(sp.grain, 0.0, 100.0)) / 100.0
    if grain > 0.01:
        hf = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.0)
        ys, xs = np.nonzero(m_work)
        if len(xs) >= 8:
            xs_f = xs.astype(np.float32)
            ys_f = ys.astype(np.float32)
            cov = np.cov(np.vstack([xs_f, ys_f]))
            try:
                vals, vecs = np.linalg.eigh(cov)
                norm = vecs[:, int(np.argmin(vals))]
                norm = norm / max(1e-6, float(np.linalg.norm(norm)))
                dist = max(4.0, float(sp.width) * 0.75 + 6.0)
                gray = to_gray8(rgb, bit_depth).astype(np.float32)
                detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
                shifted = []
                for sign in (-1.0, 1.0):
                    dx = float(norm[0] * dist * sign)
                    dy = float(norm[1] * dist * sign)
                    M = np.float32([[1, 0, dx], [0, 1, dy]])
                    hf_s = cv2.warpAffine(hf, M, (rgb.shape[1], rgb.shape[0]),
                                          flags=cv2.INTER_LINEAR,
                                          borderMode=cv2.BORDER_REFLECT_101)
                    det_s = cv2.warpAffine(detail, M, (rgb.shape[1], rgb.shape[0]),
                                           flags=cv2.INTER_LINEAR,
                                           borderMode=cv2.BORDER_REFLECT_101)
                    score = float(np.mean(det_s[m_work]))
                    shifted.append((score, hf_s))
                # 选结构更少的一侧，减少把文字/边缘搬进划痕的概率。
                hf_donor = shifted[0][1] if shifted[0][0] <= shifted[1][0] else shifted[1][1]
                base = base + hf_donor * (grain * alpha[..., None])
                np.clip(base, 0.0, 1.0, out=base)
            except Exception:
                pass

    a = alpha[..., None]
    out = rgb * (1.0 - a) + base * a
    np.clip(out, 0.0, 1.0, out=out)
    return out, RepairStats(mask_px=int(m_work.sum()), textured=0,
                            time=time.time() - t0)


# ---------------------------------------------------------------------------
# 污点修复：LaMa / OpenCV NS + 纹理
# ---------------------------------------------------------------------------
_LAMA_STATE = {"model": None, "device": None, "path": None, "error": ""}
_LAMA_LOCK = threading.Lock()


def lama_model_path() -> str:
    return os.environ.get("LAMA_MODEL", LAMA_MODEL_PATH)


def lama_available() -> bool:
    p = lama_model_path()
    try:
        return os.path.isfile(p) and os.path.getsize(p) > 100 * 1024 * 1024
    except Exception:
        return False


def lama_status() -> dict:
    return {
        "available": lama_available(),
        "path": lama_model_path(),
        "loaded": bool(_LAMA_STATE.get("model") is not None),
        "device": _LAMA_STATE.get("device") or "",
        "error": _LAMA_STATE.get("error") or "",
    }


def _load_lama():
    """首次使用时加载 TorchScript LaMa，缓存到模块级。"""
    path = lama_model_path()
    if not lama_available():
        return None, None, "未找到 LaMa 权重"
    with _LAMA_LOCK:
        if _LAMA_STATE.get("model") is not None:
            return _LAMA_STATE["model"], _LAMA_STATE["device"], ""
        try:
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            model = torch.jit.load(path, map_location=device)
            model.eval()
            model.to(device)
            _LAMA_STATE["model"] = model
            _LAMA_STATE["device"] = device
            _LAMA_STATE["path"] = path
            _LAMA_STATE["error"] = ""
            return model, device, ""
        except Exception as exc:
            _LAMA_STATE["error"] = str(exc)
            return None, None, str(exc)


def _ceil_mod(n: int, mod: int = 8) -> int:
    return int(np.ceil(max(1, n) / mod) * mod)


def _mask_bbox(mask: np.ndarray, pad: int) -> tuple[int, int, int, int]:
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return 0, 0, 0, 0
    h, w = mask.shape[:2]
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    y1 = min(h, int(ys.max()) + pad + 1)
    return x0, y0, x1, y1


def _lama_inpaint_roi(rgb: np.ndarray, mask: np.ndarray,
                      max_side: int = 1024):
    """裁剪 ROI，padding 到 8 的倍数，交给 LaMa；返回 ROI 和 bbox。"""
    model, device, err = _load_lama()
    if model is None:
        raise RuntimeError(err or "LaMa 不可用")
    import torch
    x0, y0, x1, y1 = _mask_bbox(mask, pad=20)
    roi = rgb[y0:y1, x0:x1].astype(np.float32)
    mr = (mask[y0:y1, x0:x1] > 0.02).astype(np.uint8)
    h, w = roi.shape[:2]
    scale = 1.0
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        nw, nh = max(8, int(round(w * scale))), max(8, int(round(h * scale)))
        roi = cv2.resize(roi, (nw, nh), interpolation=cv2.INTER_AREA)
        mr = cv2.resize(mr, (nw, nh), interpolation=cv2.INTER_NEAREST)
        h, w = nh, nw
    ph = _ceil_mod(h) - h
    pw = _ceil_mod(w) - w
    img_p = np.pad(roi, ((0, ph), (0, pw), (0, 0)), mode="symmetric")
    m_p = np.pad(mr, ((0, ph), (0, pw)), mode="constant", constant_values=0)
    t_img = torch.from_numpy(img_p).permute(2, 0, 1).unsqueeze(0).float().to(device)
    t_mask = torch.from_numpy(m_p.astype(np.float32)).unsqueeze(0).unsqueeze(0).to(device)
    with torch.inference_mode():
        out = model(t_img, t_mask)
    if isinstance(out, (tuple, list)):
        out = out[0]
    out = out[0].detach().float().cpu().numpy()
    out = np.transpose(np.clip(out, 0.0, 1.0), (1, 2, 0))
    out = out[:h, :w]
    if scale != 1.0:
        out = cv2.resize(out, (x1 - x0, y1 - y0), interpolation=cv2.INTER_LINEAR)
    return np.clip(out, 0.0, 1.0).astype(np.float32), (x0, y0, x1, y1)


def _ns_inpaint_roi(rgb: np.ndarray, mask: np.ndarray, bit_depth: int):
    """OpenCV NS，不用 Telea；16-bit 局部缩放。"""
    x0, y0, x1, y1 = _mask_bbox(mask, pad=10)
    roi = rgb[y0:y1, x0:x1].astype(np.float32)
    mr = (mask[y0:y1, x0:x1] > 0.02).astype(np.uint8)
    h, w = roi.shape[:2]
    if bit_depth == 16:
        lo = float(roi.min())
        hi = float(roi.max())
        if hi - lo < 1e-6:
            return roi.copy(), (x0, y0, x1, y1)
        u8 = np.clip((roi - lo) / (hi - lo) * 255.0 + 0.5, 0, 255).astype(np.uint8)
    else:
        lo, hi = 0.0, 1.0
        u8 = np.clip(roi * 255.0 + 0.5, 0, 255).astype(np.uint8)
    radius = int(np.clip(max(h, w) // 18, 4, 14))
    fill = cv2.inpaint(u8, mr * 255, radius, cv2.INPAINT_NS)
    out = fill.astype(np.float32) / 255.0
    if bit_depth == 16:
        out = out * (hi - lo) + lo
    return out, (x0, y0, x1, y1)


def _spot_texture_grain(rgb: np.ndarray, mask: np.ndarray,
                        strength: float = 0.8) -> np.ndarray | None:
    """从污点外侧搬高频颗粒；NS 打底后用来拒绝塑料感。"""
    m = mask > 0.02
    ys, xs = np.nonzero(m)
    if len(xs) < 8:
        return None
    xs_f = xs.astype(np.float32)
    ys_f = ys.astype(np.float32)
    cov = np.cov(np.vstack([xs_f, ys_f]))
    vals, vecs = np.linalg.eigh(cov)
    norm = vecs[:, int(np.argmin(vals))]
    norm = norm / max(1e-6, float(np.linalg.norm(norm)))
    hf = rgb - cv2.GaussianBlur(rgb, (0, 0), 1.0)
    gray = to_gray8(rgb, 8).astype(np.float32)
    detail = np.abs(gray - cv2.GaussianBlur(gray, (0, 0), 1.6))
    dist = max(5.0, float(np.sqrt(m.sum())) * 0.75 + 4.0)
    choices = []
    for sign in (-1.0, 1.0):
        dx = float(norm[0] * dist * sign)
        dy = float(norm[1] * dist * sign)
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        hf_s = cv2.warpAffine(hf, M, (rgb.shape[1], rgb.shape[0]),
                              flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)
        det_s = cv2.warpAffine(detail, M, (rgb.shape[1], rgb.shape[0]),
                               flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REFLECT_101)
        choices.append((float(np.mean(det_s[m])), hf_s))
    hf_donor = choices[0][1] if choices[0][0] <= choices[1][0] else choices[1][1]
    return (hf_donor * strength).astype(np.float32)


def rasterize_spot_strokes(strokes: list[SpotStroke], h: int, w: int,
                           sx: float = 1.0, sy: float = 1.0,
                           sr: float = 1.0) -> np.ndarray:
    """蓝色笔划 → 绝对 0..1 软蒙版。"""
    mask = np.zeros((h, w), np.float32)
    for stroke in strokes:
        for x, y, r, core in stroke.stamps:
            x *= sx
            y *= sy
            r *= sr
            core *= sr
            x0 = max(0, int(np.floor(x - r)))
            x1 = min(w, int(np.ceil(x + r)) + 1)
            y0 = max(0, int(np.floor(y - r)))
            y1 = min(h, int(np.ceil(y + r)) + 1)
            if x1 <= x0 or y1 <= y0:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
            denom = max(r - core, 1e-6)
            t = np.clip((d - core) / denom, 0.0, 1.0)
            a = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
            np.maximum(mask[y0:y1, x0:x1], a, out=mask[y0:y1, x0:x1])
    return mask


def repair_spot(rgb: np.ndarray, mask: np.ndarray, sp: SpotParams,
                bit_depth: int = 8, protect: np.ndarray | None = None,
                allow_lama: bool = True):
    """污点修复：LaMa 优先，失败则 NS + 高频纹理；不使用 Telea。"""
    require_cv2()
    t0 = time.time()
    if mask is None or float(np.max(mask)) <= 0.01:
        return rgb.copy(), RepairStats(time=time.time() - t0), "none"
    m = np.clip(np.asarray(mask, np.float32), 0.0, 1.0)
    if protect is not None and not sp.override_protect:
        pm = np.clip(np.asarray(protect, np.float32), 0.0, 1.0)
        m = m * (1.0 - pm)
    m_bin = m > 0.02
    if not m_bin.any():
        return rgb.copy(), RepairStats(time=time.time() - t0), "none"

    engine = "ns"
    base = rgb.copy()
    wanted = str(sp.engine or "auto").lower()
    if allow_lama and wanted in ("auto", "lama") and lama_available():
        try:
            roi, (x0, y0, x1, y1) = _lama_inpaint_roi(rgb, m_bin)
            base[y0:y1, x0:x1] = roi
            engine = "lama"
        except Exception:
            engine = "ns"
    if engine == "ns":
        roi, (x0, y0, x1, y1) = _ns_inpaint_roi(rgb, m_bin, bit_depth)
        base[y0:y1, x0:x1] = roi

    # NS 比较平滑；从外侧搬高频颗粒。LaMa 只加很轻的一层。
    strength = 0.85 if engine == "ns" else 0.26
    grain = _spot_texture_grain(base, m_bin, strength=strength)
    if grain is not None:
        base = base + grain * m[..., None]
        np.clip(base, 0.0, 1.0, out=base)

    a = m[..., None]
    out = rgb * (1.0 - a) + base * a
    np.clip(out, 0.0, 1.0, out=out)
    return out, RepairStats(mask_px=int(m_bin.sum()), textured=1,
                            time=time.time() - t0), engine


# ---------------------------------------------------------------------------
# 预览辅助
# ---------------------------------------------------------------------------
def downscale_rgb(rgb: np.ndarray, max_side: int = 1600) -> np.ndarray:
    h, w = rgb.shape[:2]
    if max(h, w) <= max_side:
        return rgb
    s = max_side / float(max(h, w))
    nw, nh = max(1, int(round(w * s))), max(1, int(round(h * s)))
    small = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(small, dtype=np.float32)


def scale_mask(mask: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """缩放蒙版，保证细小的灰尘不会在缩放时消失。"""
    w, h = size
    if mask.shape[1] == w and mask.shape[0] == h:
        return mask
    small = cv2.resize(mask.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA)
    return (small > 0.01).astype(np.uint8)


# ---------------------------------------------------------------------------
# 命令行
# ---------------------------------------------------------------------------
def _params_from_args(a: argparse.Namespace) -> DustParams:
    return DustParams(
        sensitivity=float(a.sensitivity),
        max_size=int(a.max_size),
        protect=float(a.protect),
        polarity=a.polarity,
        grow=int(a.grow),
        method=a.method,
    )


def process_file(src: str, dst: str, p: DustParams, quality: int = 95,
                 mask_path: str | None = None, verbose: bool = True,
                 device: str = "auto") -> tuple[ImageMeta, DetectStats, RepairStats]:
    loaded = load_image(src)
    analysis = analyze_image(loaded.rgb, loaded.meta.bit_depth, device=device)
    mask, ds = detect_dust(analysis, p)
    out, rs = repair_image(loaded.rgb, mask, p, loaded.meta.bit_depth)
    save_image(out, dst, loaded.meta, quality=quality)
    if mask_path:
        save_mask(prepare_repair_mask(mask, p.grow), mask_path)
    if verbose:
        print(f"{os.path.basename(src)} -> {os.path.basename(dst)}")
        print(f"  尺寸 {loaded.meta.width}×{loaded.meta.height}  {loaded.meta.bit_depth}-bit")
        print(f"  灰尘 {ds.count} 处 / 污渍 {ds.stains} 处 / "
              f"{fmt_int(ds.mask_px)} 像素  "
              f"阈值 {ds.threshold:.1f}  噪声 {ds.noise:.2f}")
        print(f"  耗时 检测 {ds.time:.2f}s  修复 {rs.time:.2f}s  "
              f"纹理合成 {rs.textured} 处")
    return loaded.meta, ds, rs


def run_single_cli(args: argparse.Namespace) -> int:
    src = args.input
    if not os.path.isfile(src):
        print(f"找不到文件：{src}", file=sys.stderr)
        return 2
    dst = args.output or default_output(src, args.suffix)
    if os.path.abspath(dst) == os.path.abspath(src):
        print("输出路径不能与输入相同。", file=sys.stderr)
        return 2
    parent = os.path.dirname(os.path.abspath(dst))
    if parent:
        os.makedirs(parent, exist_ok=True)
    try:
        process_file(src, dst, _params_from_args(args), quality=args.quality,
                     mask_path=args.mask_out, device=args.device)
    except Exception as exc:
        print(f"处理失败：{exc}", file=sys.stderr)
        return 1
    print(f"已保存：{dst}")
    return 0


def run_batch_cli(args: argparse.Namespace) -> int:
    src_dir = args.batch
    if not os.path.isdir(src_dir):
        print(f"找不到目录：{src_dir}", file=sys.stderr)
        return 2
    dst_dir = args.output or (src_dir.rstrip("\\/") + "_clean")
    os.makedirs(dst_dir, exist_ok=True)
    files = [
        os.path.join(src_dir, f)
        for f in sorted(os.listdir(src_dir))
        if f.lower().endswith(SUPPORTED_EXT)
    ]
    if not files:
        print("该目录里没有支持的图片。", file=sys.stderr)
        return 2
    p = _params_from_args(args)
    ok = fail = 0
    for i, src in enumerate(files, 1):
        dst = os.path.join(dst_dir, os.path.basename(default_output(src, args.suffix)))
        print(f"[{i}/{len(files)}] {os.path.basename(src)}")
        try:
            process_file(src, dst, p, quality=args.quality, verbose=False,
                         device=args.device)
            ok += 1
        except Exception as exc:
            fail += 1
            print(f"  失败：{exc}", file=sys.stderr)
    print(f"完成：成功 {ok}，失败 {fail}\n输出目录：{dst_dir}")
    return 0 if fail == 0 else 1


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="底片除尘：只修复灰尘像素，不全局降噪、不损失清晰度。",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("input", nargs="?", help="输入图片；省略则打开图形界面")
    p.add_argument("-o", "--output", help="输出文件或批量输出目录")
    p.add_argument("--batch", metavar="DIR", help="批量处理该目录")
    p.add_argument("--sensitivity", type=float, default=60.0, help="灵敏度 0..100")
    p.add_argument("--max-size", type=int, default=120, help="最大灰尘/污渍尺寸（像素）")
    p.add_argument("--protect", type=float, default=50.0, help="保护细节 0..100，越大越保守")
    p.add_argument("--polarity", choices=("both", "bright", "dark"), default="both",
                   help="检测极性：both=亮点和暗点都除")
    p.add_argument("--grow", type=int, default=1, help="蒙版额外扩展像素 0..3")
    p.add_argument("--method", choices=("texture", "smooth"), default="texture",
                   help="texture=纹理合成（默认），smooth=平滑修补")
    p.add_argument("--quality", type=int, default=95, help="JPEG 质量")
    p.add_argument("--suffix", default="_clean", help="默认输出文件名后缀")
    p.add_argument("--mask-out", help="另存蒙版 PNG")
    p.add_argument("--device", choices=("auto", "gpu", "cpu"), default="auto",
                   help="计算设备：auto=有 CUDA 就用 GPU；gpu=强制 GPU；cpu=纯 CPU")
    p.add_argument("--gui", action="store_true", help="即使给了图片也打开图形界面")
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return p


# ---------------------------------------------------------------------------
# 图形界面
# ---------------------------------------------------------------------------
if TK_AVAILABLE:

    BG = "#17181c"
    PANEL = "#212329"
    CARD = "#262932"
    BORDER = "#333844"
    FG = "#e8eaed"
    MUTED = "#9aa0a6"
    ACCENT = "#5aa9ff"
    WARN = "#ffb454"
    FONT = "Microsoft YaHei UI"
    PREVIEW_MAX = 1600

    class App(tk.Tk):
        def __init__(self, initial: str | None = None, device: str = "auto"):
            super().__init__()
            self.title(f"{APP_NAME}  ·  Film Dust Cleaner")
            self.geometry("1340x900")
            self.minsize(1000, 680)
            self.configure(bg=BG)
            self.device = device if device in ("auto", "gpu", "cpu") else "auto"
            self.gpu = {"available": False, "name": "CPU", "backend": "CPU",
                        "detail": "检测中"}

            self.meta: ImageMeta | None = None
            self.full: np.ndarray | None = None
            self.analysis: Analysis | None = None
            self.preview_src: np.ndarray | None = None
            self.preview_out: np.ndarray | None = None
            self.preview_mask: np.ndarray | None = None
            self.preview_auto_mask: np.ndarray | None = None
            self.protect: np.ndarray | None = None
            self.protect_history: list[tuple[int, int, int, int, np.ndarray]] = []
            self.scratch_guides: list[ScratchGuide] = []
            self.scratch_history: list[list[ScratchGuide]] = []
            self._scratch_points: list[tuple[float, float]] = []
            self._scratch_drawing = False
            self.spot_strokes: list[SpotStroke] = []
            self.spot_mask: np.ndarray | None = None
            self._spot_drawing = False
            self._spot_stamps: list[tuple[float, float, float, float]] = []
            self._spot_last: tuple[float, float] | None = None
            self.tool = "pan"
            self._painting = False
            self._last_paint: tuple[float, float] | None = None
            self._stroke_before: np.ndarray | None = None
            self._stroke_bbox: list[int] | None = None
            self._brush_cursor = None
            self._mouse_xy: tuple[int, int] | None = None
            self.show_protect = True
            self.show_scratch = True
            self.show_spot = True
            self._pan_state = None
            self._pending_repair_only = False
            self.detect_stats: DetectStats | None = None
            self.repair_stats: RepairStats | None = None
            self.path: str | None = None
            self.show_before = False
            self.show_mask = False
            self.view_scale = 1.0
            self.view_ox = 0.0
            self.view_oy = 0.0
            self._needs_fit = True
            self._photo = None
            self._drag = None
            self._generation = 0
            self._busy = False
            self._pending_preview = False
            self._pending_save: str | None = None
            self._preview_job = None
            self._result_q: queue.Queue = queue.Queue()
            self._task_q: queue.Queue = queue.Queue()
            self._analysis_gen = 0
            self._save_gen = 0
            self._closing = False

            self._init_vars()
            self._init_style()
            self._build_ui()
            self._bind_keys()
            self.protocol("WM_DELETE_WINDOW", self._on_close)

            self._worker = threading.Thread(target=self._worker_loop, daemon=True)
            self._worker.start()
            self.after(60, self._poll_results)
            self.after(250, self._probe_gpu)
            if initial:
                self.after(100, lambda: self.load_path(initial))

        def _probe_gpu(self):
            threading.Thread(
                target=lambda: self._result_q.put(("gpu_info", 0, gpu_info())),
                daemon=True,
            ).start()

        # -- 变量 ---------------------------------------------------------
        def _init_vars(self):
            self.v_sens = tk.DoubleVar(value=60.0)
            self.v_size = tk.IntVar(value=120)
            self.v_protect = tk.DoubleVar(value=50.0)
            self.v_polarity = tk.StringVar(value="both")
            self.v_grow = tk.IntVar(value=1)
            self.v_method = tk.StringVar(value="texture")
            self.v_show_mask = tk.BooleanVar(value=False)
            self.v_before = tk.BooleanVar(value=False)
            self.v_tool = tk.StringVar(value="pan")
            self.v_brush = tk.DoubleVar(value=60.0)
            self.v_hardness = tk.DoubleVar(value=70.0)
            self.v_feather = tk.DoubleVar(value=55.0)
            self.v_show_protect = tk.BooleanVar(value=True)
            self.v_scratch_snap = tk.DoubleVar(value=70.0)
            self.v_scratch_width = tk.DoubleVar(value=4.0)
            self.v_scratch_grain = tk.DoubleVar(value=70.0)
            self.v_show_scratch = tk.BooleanVar(value=True)
            self.v_scratch_override = tk.BooleanVar(value=False)
            self.v_spot_size = tk.DoubleVar(value=50.0)
            self.v_spot_hardness = tk.DoubleVar(value=60.0)
            self.v_spot_feather = tk.DoubleVar(value=70.0)
            self.v_spot_engine = tk.StringVar(value="auto")
            self.v_show_spot = tk.BooleanVar(value=True)
            self.v_spot_override = tk.BooleanVar(value=False)

        def params(self) -> DustParams:
            return DustParams(
                sensitivity=float(self.v_sens.get()),
                max_size=int(self.v_size.get()),
                protect=float(self.v_protect.get()),
                polarity=self.v_polarity.get(),
                grow=max(0, min(3, int(self.v_grow.get()))),
                method=self.v_method.get(),
            )

        def scratch_params(self) -> ScratchParams:
            return ScratchParams(
                snap=float(self.v_scratch_snap.get()),
                width=float(self.v_scratch_width.get()),
                grain=float(self.v_scratch_grain.get()),
                band=10.0,
                override_protect=bool(self.v_scratch_override.get()),
            )

        def spot_params(self) -> SpotParams:
            return SpotParams(
                size=float(self.v_spot_size.get()),
                hardness=float(self.v_spot_hardness.get()),
                feather=float(self.v_spot_feather.get()),
                engine=self.v_spot_engine.get(),
                override_protect=bool(self.v_spot_override.get()),
            )

        # -- 样式 ---------------------------------------------------------
        def _init_style(self):
            self.style = ttk.Style(self)
            try:
                self.style.theme_use("clam")
            except Exception:
                pass
            self.style.configure("Tool.TButton", background=CARD, foreground=FG,
                                 bordercolor=BORDER, borderwidth=1, relief="flat",
                                 padding=(12, 7), font=(FONT, 9))
            self.style.map("Tool.TButton",
                           background=[("active", "#343945"), ("pressed", "#3d4350")],
                           bordercolor=[("active", "#4a5060")])
            self.style.configure("Accent.TButton", background=ACCENT, foreground="#0b1220",
                                 borderwidth=0, padding=(14, 7), font=(FONT, 9, "bold"))
            self.style.map("Accent.TButton", background=[("active", "#7dbdff")])
            self.style.configure("Vertical.TScrollbar", background=CARD, troughcolor=PANEL,
                                 bordercolor=PANEL, arrowcolor=MUTED)
            self.style.configure("Horizontal.TProgressbar", background=ACCENT,
                                 troughcolor="#2a2d35", bordercolor="#2a2d35")

        # -- 布局 ---------------------------------------------------------
        def _build_ui(self):
            self.grid_rowconfigure(1, weight=1)
            self.grid_columnconfigure(0, weight=1)

            bar = tk.Frame(self, bg=PANEL, height=56)
            bar.grid(row=0, column=0, columnspan=2, sticky="ew")
            bar.grid_propagate(False)
            ttk.Button(bar, text="打开图片", style="Tool.TButton",
                       command=self.open_file).pack(side="left", padx=(12, 6), pady=11)
            ttk.Button(bar, text="保存成片", style="Accent.TButton",
                       command=self.save_file).pack(side="left", padx=6, pady=11)
            ttk.Button(bar, text="批量处理", style="Tool.TButton",
                       command=self.batch_dialog).pack(side="left", padx=6, pady=11)
            tk.Frame(bar, bg=BORDER, width=1, height=26).pack(side="left", padx=10, pady=15)
            ttk.Button(bar, text="重置参数", style="Tool.TButton",
                       command=self.reset_params).pack(side="left", padx=6, pady=11)
            self.before_btn = ttk.Button(bar, text="看原图  (空格)", style="Tool.TButton",
                                         command=self.toggle_before)
            self.before_btn.pack(side="left", padx=6, pady=11)
            self.mask_btn = ttk.Button(bar, text="显示蒙版  (M)", style="Tool.TButton",
                                       command=self.toggle_mask)
            self.mask_btn.pack(side="left", padx=6, pady=11)
            ttk.Button(bar, text="划线修复  (S)", style="Tool.TButton",
                       command=lambda: self.set_tool("scratch")).pack(
                side="left", padx=6, pady=11)
            ttk.Button(bar, text="污点修复  (H)", style="Tool.TButton",
                       command=lambda: self.set_tool("spot")).pack(
                side="left", padx=6, pady=11)

            right = tk.Frame(bar, bg=PANEL)
            right.pack(side="right", padx=12)
            ttk.Button(right, text="100%", style="Tool.TButton",
                       command=lambda: self.set_zoom(1.0)).pack(side="right", padx=(6, 0))
            ttk.Button(right, text="适应窗口", style="Tool.TButton",
                       command=self.fit_view).pack(side="right", padx=(6, 0))
            self.zoom_label = tk.Label(right, text="—", bg=PANEL, fg=MUTED,
                                       font=(FONT, 9), width=14, anchor="e")
            self.zoom_label.pack(side="right", padx=(6, 0))
            self.device_label = tk.Label(right, text="GPU 检测中…", bg=PANEL, fg=MUTED,
                                         font=(FONT, 8), anchor="e")
            self.device_label.pack(side="right", padx=(6, 0))

            wrap = tk.Frame(self, bg="#0d0e10")
            wrap.grid(row=1, column=0, sticky="nsew")
            wrap.grid_rowconfigure(0, weight=1)
            wrap.grid_columnconfigure(0, weight=1)
            self.canvas = tk.Canvas(wrap, bg="#0d0e10", highlightthickness=0, bd=0)
            self.canvas.grid(row=0, column=0, sticky="nsew")
            self.canvas.bind("<Configure>", self._on_canvas_configure)
            self.canvas.bind("<ButtonPress-1>", self._on_press)
            self.canvas.bind("<B1-Motion>", self._on_drag)
            self.canvas.bind("<ButtonRelease-1>", self._on_release)
            self.canvas.bind("<ButtonPress-3>", self._on_pan_press)
            self.canvas.bind("<B3-Motion>", self._on_pan_drag)
            self.canvas.bind("<ButtonRelease-3>", lambda e: self._end_pan())
            self.canvas.bind("<Motion>", self._on_motion)
            self.canvas.bind("<Leave>", lambda e: self._hide_brush_cursor())
            self.canvas.bind("<MouseWheel>", self._on_wheel)
            self.canvas.bind("<Double-Button-1>", self._on_double_click)

            side = tk.Frame(self, bg=PANEL, width=356)
            side.grid(row=1, column=1, sticky="ns")
            side.grid_propagate(False)
            sc = tk.Canvas(side, bg=PANEL, highlightthickness=0, width=346)
            vsb = ttk.Scrollbar(side, orient="vertical", command=sc.yview)
            sc.configure(yscrollcommand=vsb.set)
            vsb.pack(side="right", fill="y")
            sc.pack(side="left", fill="both", expand=True)
            inner = tk.Frame(sc, bg=PANEL)
            win = sc.create_window((0, 0), window=inner, anchor="nw", width=338)
            inner.bind("<Configure>", lambda e: sc.configure(scrollregion=sc.bbox("all")))
            sc.bind("<Configure>", lambda e: sc.itemconfigure(win, width=max(e.width - 6, 200)))
            sc.bind("<MouseWheel>", lambda e: sc.yview_scroll(int(-e.delta / 120), "units"))

            self._build_detect_section(inner)
            self._build_repair_section(inner)
            self._build_protect_section(inner)
            self._build_scratch_section(inner)
            self._build_spot_section(inner)
            self._build_stats_section(inner)
            self._build_help_section(inner)

            status = tk.Frame(self, bg="#141519", height=30)
            status.grid(row=2, column=0, columnspan=2, sticky="ew")
            status.grid_propagate(False)
            self.status = tk.Label(status, text="就绪 · 打开一张底片/扫描件开始",
                                   bg="#141519", fg=MUTED, anchor="w",
                                   font=(FONT, 9), padx=12)
            self.status.pack(side="left", fill="both", expand=True)
            self.progress = ttk.Progressbar(status, mode="indeterminate", length=110)
            self.progress.pack(side="right", padx=(0, 8), pady=5)
            self.info = tk.Label(status, text="", bg="#141519", fg=MUTED,
                                 anchor="e", font=(FONT, 9), padx=12)
            self.info.pack(side="right")

        def _card(self, parent, title: str) -> tk.Frame:
            card = tk.Frame(parent, bg=CARD, highlightbackground=BORDER, highlightthickness=1)
            card.pack(fill="x", padx=10, pady=(10, 0))
            tk.Label(card, text=title, bg=CARD, fg=ACCENT, font=(FONT, 9, "bold"),
                     anchor="w").pack(fill="x", padx=10, pady=(9, 4))
            body = tk.Frame(card, bg=CARD)
            body.pack(fill="x", padx=10, pady=(0, 10))
            return body

        def _slider(self, parent, text, var, lo, hi, step, fmt, tip="", command=None):
            row = tk.Frame(parent, bg=CARD)
            row.pack(fill="x", pady=3)
            tk.Label(row, text=text, bg=CARD, fg=MUTED, width=6, anchor="w",
                     font=(FONT, 9)).pack(side="left")
            val = tk.Label(row, text=fmt(var.get()), bg=CARD, fg=FG, width=6,
                           anchor="e", font=(FONT, 9))
            val.pack(side="right")
            cmd = command if command is not None else (lambda v: self._params_changed())

            def on_change(v):
                val.config(text=fmt(float(v)))
                cmd(float(v))

            scale = tk.Scale(row, from_=lo, to=hi, resolution=step, orient="horizontal",
                             variable=var, showvalue=0, command=on_change,
                             bg=CARD, fg=FG, troughcolor="#454b57", activebackground=ACCENT,
                             highlightthickness=0, bd=0, sliderrelief="flat",
                             sliderlength=16, width=14)
            scale.pack(side="left", fill="x", expand=True, padx=6)
            if command is None:
                scale.bind("<ButtonRelease-1>", lambda e: self._params_changed(immediate=True))
            if tip:
                scale.bind("<Enter>", lambda e: self.status.config(text=tip))
                scale.bind("<Leave>", lambda e: self.status.config(text="就绪"))
            return scale

        def _seg(self, parent, text, var, values, command=None):
            row = tk.Frame(parent, bg=CARD)
            row.pack(fill="x", pady=(5, 0))
            tk.Label(row, text=text, bg=CARD, fg=MUTED, width=6, anchor="w",
                     font=(FONT, 9)).pack(side="left")
            cmd = command if command is not None else self._params_changed
            for label, value in values:
                tk.Radiobutton(
                    row, text=label, variable=var, value=value, indicatoron=0,
                    bg=CARD, fg=FG, selectcolor="#2b4a6e", activebackground="#343945",
                    activeforeground=FG, bd=0, highlightthickness=0, padx=8, pady=3,
                    font=(FONT, 9), command=cmd, cursor="hand2",
                ).pack(side="left", padx=(0, 4))

        def _build_detect_section(self, parent):
            body = self._card(parent, "除尘检测")
            self._slider(body, "灵敏度", self.v_sens, 0, 100, 1, lambda v: f"{v:.0f}",
                         "越高越能发现淡灰尘，也更容易误伤细节")
            self._slider(body, "最大尺寸", self.v_size, 2, 240, 1, lambda v: f"{v:.0f}px",
                         "只检测不超过这个尺寸的灰尘/污渍；大块污渍请调大")
            self._slider(body, "保护细节", self.v_protect, 0, 100, 1, lambda v: f"{v:.0f}",
                         "越高越保守：优先保住文字、边缘和纹理")
            self._seg(body, "检测", self.v_polarity,
                      (("明暗都除", "both"), ("只除亮点", "bright"), ("只除暗点", "dark")))
            tk.Label(body, text="黑白负片、彩色负片都适用；扫描件里的灰尘可能偏亮也可能偏暗。",
                     bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w", justify="left",
                     wraplength=290).pack(fill="x", pady=(8, 0))

        def _build_repair_section(self, parent):
            body = self._card(parent, "修复")
            self._seg(body, "方式", self.v_method,
                      (("纹理优先", "texture"), ("平滑", "smooth")))
            self._slider(body, "边缘扩展", self.v_grow, 0, 3, 1, lambda v: f"{v:.0f}px",
                         "蒙版向外多扩几像素，覆盖灰尘的柔和边缘；大颗粒会自动多扩 1px")
            tk.Label(body, text="纹理优先会从附近找一块相似纹理做 Poisson 合成；\n"
                                "平滑方式更稳，但大灰尘修补后可能略平。",
                     bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w", justify="left",
                     wraplength=290).pack(fill="x", pady=(8, 0))
            self.mask_check = tk.Checkbutton(
                body, text="在画面上叠加红色蒙版", variable=self.v_show_mask,
                indicatoron=0, bg=CARD, fg=FG, selectcolor="#5a1f24",
                activebackground="#343945", activeforeground=FG, bd=0,
                highlightthickness=0, padx=10, pady=4, font=(FONT, 9),
                command=self.toggle_mask, cursor="hand2",
            )
            self.mask_check.pack(anchor="w", pady=(8, 0))

        def _build_protect_section(self, parent):
            body = self._card(parent, "局部保护 · 屏蔽除尘")
            self._seg(body, "工具", self.v_tool,
                      (("浏览", "pan"), ("画笔", "protect"), ("橡皮", "erase")),
                      command=self._tool_changed)
            self._slider(body, "笔刷大小", self.v_brush, 4, 300, 1,
                         lambda v: f"{v:.0f}px",
                         "画笔/橡皮的直径；单位是预览图像像素",
                         command=self._brush_changed)
            self._slider(body, "硬度", self.v_hardness, 0, 100, 1,
                         lambda v: f"{v:.0f}",
                         "100 = 硬边；0 = 从笔刷中心就开始渐隐",
                         command=self._brush_changed)
            self._slider(body, "羽化", self.v_feather, 0, 100, 1,
                         lambda v: f"{v:.0f}",
                         "边缘过渡宽度；越大与除尘区域的衔接越柔和",
                         command=self._brush_changed)
            tk.Checkbutton(
                body, text="在画面上叠加绿色保护区域", variable=self.v_show_protect,
                indicatoron=0, bg=CARD, fg=FG, selectcolor="#1f4a32",
                activebackground="#343945", activeforeground=FG, bd=0,
                highlightthickness=0, padx=10, pady=4, font=(FONT, 9),
                command=self._toggle_show_protect, cursor="hand2",
            ).pack(anchor="w", pady=(7, 0))
            btns = tk.Frame(body, bg=CARD)
            btns.pack(fill="x", pady=(7, 0))
            self.undo_btn = ttk.Button(btns, text="撤销  (Ctrl+Z)", style="Tool.TButton",
                                       command=self.undo_protect)
            self.undo_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self.clear_btn = ttk.Button(btns, text="清除保护", style="Tool.TButton",
                                        command=self.clear_protect)
            self.clear_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))
            self.protect_info = tk.Label(body, text="保护区域 0 px", bg=CARD, fg=MUTED,
                                         font=("Consolas", 9), anchor="w")
            self.protect_info.pack(fill="x", pady=(6, 0))
            tk.Label(body,
                     text="绿色区域不会被除尘；右键拖动平移画面。\n"
                          "画笔和橡皮都使用上面的尺寸/硬度/羽化。",
                     bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w",
                     justify="left", wraplength=290).pack(fill="x", pady=(7, 0))

        def _build_scratch_section(self, parent):
            body = self._card(parent, "手动划线修复")
            self.scratch_tool_btn = ttk.Button(
                body, text="划线工具  (S)", style="Tool.TButton",
                command=lambda: self.set_tool("scratch"))
            self.scratch_tool_btn.pack(fill="x", pady=(1, 4))
            s1 = self._slider(body, "吸附强度", self.v_scratch_snap, 0, 100, 1,
                              lambda v: f"{v:.0f}",
                              "越大越贴合手绘线；越小越让 black-hat/top-hat 脊线自己找",
                              command=self._scratch_slider_changed)
            s2 = self._slider(body, "修复宽度", self.v_scratch_width, 1, 16, 1,
                              lambda v: f"{v:.0f}px",
                              "划痕核心修复宽度；建议 3–6 px，太宽会损失纹理",
                              command=self._scratch_slider_changed)
            s3 = self._slider(body, "颗粒重建", self.v_scratch_grain, 0, 100, 1,
                              lambda v: f"{v:.0f}",
                              "从划痕两侧干净区域搬回高频颗粒，避免修成塑料带",
                              command=self._scratch_slider_changed)
            for s in (s1, s2, s3):
                s.bind("<ButtonRelease-1>", lambda e: self._scratch_changed())
            tk.Checkbutton(
                body, text="显示橙色引导线", variable=self.v_show_scratch,
                indicatoron=0, bg=CARD, fg=FG, selectcolor="#5a3a16",
                activebackground="#343945", activeforeground=FG, bd=0,
                highlightthickness=0, padx=10, pady=4, font=(FONT, 9),
                command=self._toggle_show_scratch, cursor="hand2",
            ).pack(anchor="w", pady=(7, 0))
            tk.Checkbutton(
                body, text="本笔覆盖绿色保护层", variable=self.v_scratch_override,
                indicatoron=0, bg=CARD, fg="#ffb86b", selectcolor="#5a2a16",
                activebackground="#343945", activeforeground=FG, bd=0,
                highlightthickness=0, padx=10, pady=4, font=(FONT, 9),
                command=self._toggle_scratch_override, cursor="hand2",
            ).pack(anchor="w", pady=(5, 0))
            btns = tk.Frame(body, bg=CARD)
            btns.pack(fill="x", pady=(7, 0))
            self.scratch_undo_btn = ttk.Button(
                btns, text="撤销划线", style="Tool.TButton",
                command=self.undo_scratch)
            self.scratch_undo_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self.scratch_clear_btn = ttk.Button(
                btns, text="清除划线", style="Tool.TButton",
                command=self.clear_scratch)
            self.scratch_clear_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))
            self.scratch_info = tk.Label(body, text="划痕 0 条 · 有效 0 px",
                                         bg=CARD, fg=MUTED, font=("Consolas", 9),
                                         anchor="w")
            self.scratch_info.pack(fill="x", pady=(6, 0))
            tk.Label(body,
                     text="在划痕上随手画一道；程序以橙色线为中心，\n"
                          "在 ±10 px 内搜索 top-hat / black-hat 脊线，\n"
                          "自动定走向和端点。右键拖动平移。",
                     bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w",
                     justify="left", wraplength=290).pack(fill="x", pady=(7, 0))

        def _build_spot_section(self, parent):
            body = self._card(parent, "污点修复 · LaMa")
            self.spot_tool_btn = ttk.Button(
                body, text="污点画笔  (H)", style="Tool.TButton",
                command=lambda: self.set_tool("spot"))
            self.spot_tool_btn.pack(fill="x", pady=(1, 4))
            self._seg(body, "引擎", self.v_spot_engine,
                      (("自动", "auto"), ("LaMa", "lama"), ("NS+纹理", "ns")),
                      command=self._spot_engine_changed)
            s1 = self._slider(body, "画笔大小", self.v_spot_size, 8, 300, 1,
                              lambda v: f"{v:.0f}px",
                              "涂抹的绝对修复范围；蓝色区域会整块交给修复引擎",
                              command=self._spot_slider_changed)
            s2 = self._slider(body, "硬度", self.v_spot_hardness, 0, 100, 1,
                              lambda v: f"{v:.0f}",
                              "100=硬边；0=从笔刷中心开始渐隐",
                              command=self._spot_slider_changed)
            s3 = self._slider(body, "羽化", self.v_spot_feather, 0, 100, 1,
                              lambda v: f"{v:.0f}",
                              "边缘过渡宽度；越大与周围越融合",
                              command=self._spot_slider_changed)
            for s in (s1, s2, s3):
                s.bind("<ButtonRelease-1>", lambda e: self._spot_changed())
            tk.Checkbutton(
                body, text="显示蓝色修复区", variable=self.v_show_spot,
                indicatoron=0, bg=CARD, fg=FG, selectcolor="#173b63",
                activebackground="#343945", activeforeground=FG, bd=0,
                highlightthickness=0, padx=10, pady=4, font=(FONT, 9),
                command=self._toggle_show_spot, cursor="hand2",
            ).pack(anchor="w", pady=(7, 0))
            tk.Checkbutton(
                body, text="本笔覆盖绿色保护层", variable=self.v_spot_override,
                indicatoron=0, bg=CARD, fg="#ffb86b", selectcolor="#5a2a16",
                activebackground="#343945", activeforeground=FG, bd=0,
                highlightthickness=0, padx=10, pady=4, font=(FONT, 9),
                command=self._toggle_spot_override, cursor="hand2",
            ).pack(anchor="w", pady=(5, 0))
            btns = tk.Frame(body, bg=CARD)
            btns.pack(fill="x", pady=(7, 0))
            self.spot_undo_btn = ttk.Button(
                btns, text="撤销一笔", style="Tool.TButton",
                command=self.undo_spot)
            self.spot_undo_btn.pack(side="left", fill="x", expand=True, padx=(0, 4))
            self.spot_clear_btn = ttk.Button(
                btns, text="清除修复", style="Tool.TButton",
                command=self.clear_spot)
            self.spot_clear_btn.pack(side="left", fill="x", expand=True, padx=(4, 0))
            self.spot_info = tk.Label(body, text="污点 0 笔 · 蓝色 0 px",
                                      bg=CARD, fg=MUTED, font=("Consolas", 9),
                                      anchor="w")
            self.spot_info.pack(fill="x", pady=(6, 0))
            tk.Label(body,
                     text="左键涂抹；蓝色轨迹就是绝对蒙版，不做脊线搜索。\n"
                          "优先用 LaMa 预训练模型；模型缺失时回退 NS+纹理。\n"
                          "右键拖动平移；Ctrl+Shift+H 撤销一笔。",
                     bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w",
                     justify="left", wraplength=290).pack(fill="x", pady=(7, 0))

        def _build_stats_section(self, parent):
            body = self._card(parent, "本次检测")
            self.stat_count = tk.Label(body, text="灰尘 — 处", bg=CARD, fg=FG,
                                       font=(FONT, 10, "bold"), anchor="w")
            self.stat_count.pack(fill="x")
            self.stat_detail = tk.Label(body, text="蒙版 — 像素", bg=CARD, fg=MUTED,
                                        font=("Consolas", 9), anchor="w", justify="left")
            self.stat_detail.pack(fill="x", pady=(3, 0))
            self.stat_tech = tk.Label(body, text="", bg=CARD, fg=MUTED,
                                      font=(FONT, 8), anchor="w", justify="left",
                                      wraplength=290)
            self.stat_tech.pack(fill="x", pady=(4, 0))

        def _build_help_section(self, parent):
            body = self._card(parent, "清晰度说明")
            tk.Label(
                body,
                text="程序只改写蒙版内的灰尘像素，其余像素逐位保留；\n"
                     "不做全图降噪、模糊、缩放或锐化。\n\n"
                     "红色 = 自动检测到的灰尘；绿色 = 手动屏蔽、不除尘；\n"
                     "橙色 = 手绘划痕引导线；蓝色 = 污点修复的绝对蒙版。\n"
                     "画笔/橡皮的软边缘会与除尘区域自然混合。\n\n"
                     "快捷键：B 画笔 · E 橡皮 · S 划线 · H 污点 · V 浏览\n"
                     "Ctrl+Z 撤销保护 · Ctrl+Shift+Z 撤销划线 · Ctrl+Shift+H 撤销污点\n"
                     "空格 对比原图 · M 红蒙版 · F 适应窗口 · 1 100%",
                bg=CARD, fg=MUTED, font=(FONT, 8), anchor="w", justify="left",
                wraplength=292,
            ).pack(fill="x")

        def _bind_keys(self):
            self.bind("<Control-o>", lambda e: self.open_file())
            self.bind("<Control-s>", lambda e: self.save_file())
            self.bind("<space>", lambda e: self.toggle_before())
            self.bind("<Key-m>", lambda e: self.toggle_mask())
            self.bind("<Key-M>", lambda e: self.toggle_mask())
            self.bind("<Key-f>", lambda e: self.fit_view())
            self.bind("<Key-F>", lambda e: self.fit_view())
            self.bind("<Key-1>", lambda e: self.set_zoom(1.0))
            self.bind("<Key-b>", lambda e: self.set_tool("protect"))
            self.bind("<Key-B>", lambda e: self.set_tool("protect"))
            self.bind("<Key-e>", lambda e: self.set_tool("erase"))
            self.bind("<Key-E>", lambda e: self.set_tool("erase"))
            self.bind("<Key-s>", lambda e: self.set_tool("scratch"))
            self.bind("<Key-S>", lambda e: self.set_tool("scratch"))
            self.bind("<Key-h>", lambda e: self.set_tool("spot"))
            self.bind("<Key-H>", lambda e: self.set_tool("spot"))
            self.bind("<Key-v>", lambda e: self.set_tool("pan"))
            self.bind("<Key-V>", lambda e: self.set_tool("pan"))
            self.bind("<Escape>", lambda e: self.set_tool("pan"))
            self.bind("<Control-z>", lambda e: self.undo_protect())
            self.bind("<Control-Z>", lambda e: self.undo_protect())
            self.bind("<Control-Shift-Z>", lambda e: self.undo_scratch())
            self.bind("<Control-Shift-z>", lambda e: self.undo_scratch())
            self.bind("<Control-Shift-H>", lambda e: self.undo_spot())
            self.bind("<Control-Shift-h>", lambda e: self.undo_spot())

        # -- 任务调度 -----------------------------------------------------
        def _worker_loop(self):
            while not self._closing:
                task = self._task_q.get()
                if task is None:
                    break
                kind, gen, payload = task
                try:
                    if kind == "analyze":
                        rgb, bit_depth, device = payload
                        analysis = analyze_image(rgb, bit_depth, device=device)
                        self._result_q.put(("analysis", gen, analysis))
                    elif kind == "preview":
                        analysis, params, preview, protect, guides, sp, spot_strokes, spot_sp = payload
                        mask, ds = detect_dust(analysis, params)
                        sm = mask
                        out, rs = repair_image(preview, sm, params, bit_depth=8,
                                               protect=protect)
                        scratch_mask, ss = build_scratch_mask(preview, guides, sp)
                        if scratch_mask.any():
                            out, srs = repair_scratch(out, scratch_mask, sp,
                                                      bit_depth=8, protect=protect)
                            rs.mask_px += srs.mask_px
                            rs.time += srs.time
                        ds.scratches = ss.count
                        ds.scratch_px = ss.mask_px
                        ds.scratch_length = ss.length
                        if spot_strokes:
                            ph, pw = preview.shape[:2]
                            spot_mask = rasterize_spot_strokes(spot_strokes, ph, pw)
                            out, srs, engine = repair_spot(
                                out, spot_mask, spot_sp, bit_depth=8, protect=protect)
                            rs.mask_px += srs.mask_px
                            rs.time += srs.time
                            ds.spots = len(spot_strokes)
                            ds.spot_px = srs.mask_px
                            ds.spot_engine = engine
                        display_mask = prepare_repair_mask(sm, params.grow)
                        self._result_q.put(("preview", gen,
                                            (out, display_mask, ds, rs, sm)))
                    elif kind == "protect_preview":
                        params, preview, auto_mask, protect, ds, guides, sp, spot_strokes, spot_sp = payload
                        out, rs = repair_image(preview, auto_mask, params,
                                               bit_depth=8, protect=protect)
                        scratch_mask, ss = build_scratch_mask(preview, guides, sp)
                        if scratch_mask.any():
                            out, srs = repair_scratch(out, scratch_mask, sp,
                                                      bit_depth=8, protect=protect)
                            rs.mask_px += srs.mask_px
                            rs.time += srs.time
                        ds.scratches = ss.count
                        ds.scratch_px = ss.mask_px
                        ds.scratch_length = ss.length
                        if spot_strokes:
                            ph, pw = preview.shape[:2]
                            spot_mask = rasterize_spot_strokes(spot_strokes, ph, pw)
                            out, srs, engine = repair_spot(
                                out, spot_mask, spot_sp, bit_depth=8, protect=protect)
                            rs.mask_px += srs.mask_px
                            rs.time += srs.time
                            ds.spots = len(spot_strokes)
                            ds.spot_px = srs.mask_px
                            ds.spot_engine = engine
                        display_mask = prepare_repair_mask(auto_mask, params.grow)
                        self._result_q.put(("preview", gen,
                                            (out, display_mask, ds, rs, auto_mask)))
                    elif kind == "save":
                        params, path, full, meta, protect, device, guides, sp, spot_strokes, spot_sp = payload
                        if full is None:
                            raise RuntimeError("图像尚未准备好")
                        analysis = analyze_image(full, meta.bit_depth, device=device)
                        mask, ds = detect_dust(analysis, params)
                        if protect is not None:
                            protect = cv2.resize(
                                protect, (full.shape[1], full.shape[0]),
                                interpolation=cv2.INTER_LINEAR,
                            )
                        out, rs = repair_image(full, mask, params,
                                               bit_depth=meta.bit_depth,
                                               protect=protect)
                        if guides:
                            sx = full.shape[1] / max(1, self.preview_src.shape[1])
                            sy = full.shape[0] / max(1, self.preview_src.shape[0])
                            full_guides = scale_scratch_guides(guides, sx, sy)
                            sp_full = ScratchParams(
                                snap=sp.snap,
                                width=max(1.0, sp.width * (sx + sy) * 0.5),
                                grain=sp.grain,
                                band=max(3.0, sp.band * (sx + sy) * 0.5),
                                override_protect=sp.override_protect,
                            )
                            scratch_mask, ss = build_scratch_mask(
                                full, full_guides, sp_full, bit_depth=meta.bit_depth)
                            if scratch_mask.any():
                                out, srs = repair_scratch(
                                    out, scratch_mask, sp_full,
                                    bit_depth=meta.bit_depth, protect=protect)
                                rs.mask_px += srs.mask_px
                                rs.time += srs.time
                            ds.scratches = ss.count
                            ds.scratch_px = ss.mask_px
                            ds.scratch_length = ss.length
                        if spot_strokes:
                            sx = full.shape[1] / max(1, self.preview_src.shape[1])
                            sy = full.shape[0] / max(1, self.preview_src.shape[0])
                            spot_mask = rasterize_spot_strokes(
                                spot_strokes, full.shape[0], full.shape[1],
                                sx=sx, sy=sy, sr=(sx + sy) * 0.5)
                            if spot_mask.any():
                                out, srs, engine = repair_spot(
                                    out, spot_mask, spot_sp,
                                    bit_depth=meta.bit_depth, protect=protect)
                                rs.mask_px += srs.mask_px
                                rs.time += srs.time
                                ds.spots = len(spot_strokes)
                                ds.spot_px = srs.mask_px
                                ds.spot_engine = engine
                        save_image(out, path, meta, quality=95)
                        self._result_q.put(("saved", gen, (path, ds, rs)))
                except Exception as exc:
                    self._result_q.put(("error", gen, exc))
                finally:
                    self._task_q.task_done()

        def _submit(self, kind, payload):
            self._generation += 1
            gen = self._generation
            self._task_q.put((kind, gen, payload))
            self._set_busy(True)
            return gen

        def _poll_results(self):
            if self._closing:
                return
            try:
                while True:
                    kind, gen, payload = self._result_q.get_nowait()
                    self._handle_result(kind, gen, payload)
            except queue.Empty:
                pass
            self.after(60, self._poll_results)

        def _handle_result(self, kind, gen, payload):
            if kind == "gpu_info":
                info = payload
                self.gpu = info
                if info.get("available"):
                    name = info.get("name", "CUDA GPU")
                    if len(name) > 26:
                        name = name[:24] + "…"
                    self.device_label.config(text=f"GPU · {name}", fg="#63e6a7")
                elif self.device == "cpu":
                    self.device_label.config(text="CPU 模式", fg=MUTED)
                else:
                    self.device_label.config(text="CPU（CUDA 未启用）", fg=WARN)
                return
            self._set_busy(False)
            if kind == "error":
                messagebox.showerror(APP_NAME, f"处理失败：\n{payload}")
                self.status.config(text="处理失败")
                self._pump()
                return
            if kind == "analysis":
                if gen != self._analysis_gen:
                    self._pump()
                    return
                self.analysis = payload
                self.status.config(text="分析完成 · 正在生成预览")
                self._pending_preview = True
                self._pump()
                return
            if kind == "preview":
                if gen != self._generation:
                    self._pump()
                    return
                out, sm, ds, rs, auto_mask = payload
                self.preview_out = out
                self.preview_mask = sm
                self.preview_auto_mask = auto_mask
                self.detect_stats = ds
                self.repair_stats = rs
                self._update_stats()
                self._update_protect_stats()
                self._update_scratch_stats()
                self._update_spot_stats()
                self.info.config(
                    text=f"原图 {self.meta.width}×{self.meta.height}  ·  "
                         f"预览 {self.preview_src.shape[1]}×{self.preview_src.shape[0]}"
                )
                self.render_canvas()
                suffix = ("  ·  本笔覆盖保护"
                          if (bool(self.v_scratch_override.get())
                              or bool(self.v_spot_override.get())) else "")
                self.status.config(text="预览已更新 · 空格对比原图，M 看红蒙版" + suffix)
                self._pump()
                return
            if kind == "saved":
                if gen != self._save_gen:
                    self._pump()
                    return
                path, ds, rs = payload
                self.status.config(text=f"已保存：{path}")
                messagebox.showinfo(
                    APP_NAME,
                    f"已保存：\n{path}\n\n"
                    f"修复 {ds.count} 处灰尘 / {ds.stains} 处污渍 / "
                    f"{ds.scratches} 条划痕 / {ds.spots} 笔污点，"
                    f"蒙版 {fmt_int(rs.mask_px)} 像素。\n"
                    f"其余像素未改动。",
                )
                self._pump()

        def _pump(self):
            if self._busy or self.analysis is None or self.preview_src is None:
                return
            self._busy = True
            self.progress.start(12)
            if self._pending_save:
                path = self._pending_save
                self._pending_save = None
                self._save_gen += 1
                gen = self._save_gen
                protect = self.protect.copy() if self.protect is not None else None
                self._task_q.put(("save", gen,
                                  (self.params(), path, self.full,
                                   self.meta, protect, self.device,
                                   list(self.scratch_guides),
                                   self.scratch_params(),
                                   list(self.spot_strokes),
                                   self.spot_params())))
                self.status.config(text="正在以全分辨率处理并保存…")
                return
            if self._pending_repair_only and self.preview_auto_mask is not None:
                self._pending_repair_only = False
                gen = self._generation
                protect = self.protect.copy() if self.protect is not None else None
                self._task_q.put(("protect_preview", gen,
                                  (self.params(), self.preview_src.copy(),
                                   self.preview_auto_mask.copy(), protect,
                                   self.detect_stats, list(self.scratch_guides),
                                   self.scratch_params(),
                                   list(self.spot_strokes),
                                   self.spot_params())))
                self.status.config(text="正在应用局部保护…")
                return
            if self._pending_preview:
                self._pending_preview = False
                self._pending_repair_only = False
                gen = self._generation
                protect = self.protect.copy() if self.protect is not None else None
                self._task_q.put(("preview", gen,
                                  (self.analysis, self.params(),
                                   self.preview_src.copy(), protect,
                                   list(self.scratch_guides),
                                   self.scratch_params(),
                                   list(self.spot_strokes),
                                   self.spot_params())))
                self.status.config(text="正在检测灰尘并修复…")
                return
            self._busy = False
            self.progress.stop()

        def _set_busy(self, busy: bool):
            self._busy = busy
            if busy:
                self.progress.start(12)
            else:
                self.progress.stop()

        def _params_changed(self, immediate: bool = False):
            self._generation += 1
            self.preview_auto_mask = None
            self._pending_repair_only = False
            self._pending_preview = True
            if immediate:
                self._pump()
            if self._preview_job:
                try:
                    self.after_cancel(self._preview_job)
                except Exception:
                    pass
            self._preview_job = self.after(240, self._pump)

        # -- 载入 ---------------------------------------------------------
        def open_file(self):
            path = filedialog.askopenfilename(
                title="打开底片/扫描件",
                filetypes=[("图片", "*.jpg *.jpeg *.png *.tif *.tiff *.bmp *.webp"),
                           ("所有文件", "*.*")],
            )
            if path:
                self.load_path(path)

        def load_path(self, path: str):
            try:
                loaded = load_image(path)
            except Exception as exc:
                messagebox.showerror(APP_NAME, f"无法读取图片：\n{exc}")
                return
            self.meta = loaded.meta
            self.full = loaded.rgb
            self.path = path
            self.analysis = None
            self.preview_out = None
            self.preview_mask = None
            self.preview_auto_mask = None
            self.detect_stats = None
            self.repair_stats = None
            self.show_before = False
            self.v_before.set(False)
            self.before_btn.config(text="看原图  (空格)")
            self.preview_src = downscale_rgb(self.full, PREVIEW_MAX)
            ph, pw = self.preview_src.shape[:2]
            self.protect = np.zeros((ph, pw), np.float32)
            self.protect_history.clear()
            self.scratch_guides = []
            self.scratch_history.clear()
            self._scratch_points = []
            self._scratch_drawing = False
            self.spot_strokes = []
            self.spot_mask = np.zeros((ph, pw), np.float32)
            self._spot_drawing = False
            self._spot_stamps = []
            self._spot_last = None
            self.v_scratch_override.set(False)
            self.v_spot_override.set(False)
            self._pending_repair_only = False
            self._painting = False
            self._last_paint = None
            self._stroke_before = None
            self._stroke_bbox = None
            self._hide_brush_cursor()
            self.set_tool("pan", quiet=True)
            self._update_protect_stats()
            self._update_scratch_stats()
            self._update_spot_stats()
            self.title(f"{APP_NAME} — {os.path.basename(path)}")
            self._needs_fit = True
            self.fit_view(reset=True)
            self.render_canvas()
            self.status.config(text="正在分析预览（高分辨率保存时自动用 GPU）…")
            self._generation += 1
            self._analysis_gen += 1
            gen = self._analysis_gen
            self._set_busy(True)
            self._task_q.put(("analyze", gen,
                              (self.preview_src, 8, "cpu")))
            self.info.config(text=f"{self.meta.width}×{self.meta.height}  ·  "
                                  f"{self.meta.bit_depth}-bit  ·  预览优先")
            self.after(120, lambda: self.fit_view(reset=True))

        # -- 渲染 ---------------------------------------------------------
        def _canvas_size(self) -> tuple[int, int]:
            return max(10, self.canvas.winfo_width()), max(10, self.canvas.winfo_height())

        def _on_canvas_configure(self, _event=None):
            if self._needs_fit and self._canvas_size()[0] > 60 and self._canvas_size()[1] > 60:
                self.fit_view()
            else:
                self.render_canvas()

        def fit_view(self, reset: bool = False):
            if self.preview_out is None and self.preview_src is None:
                return
            img = self.preview_out if self.preview_out is not None else self.preview_src
            if img is None:
                return
            cw, ch = self._canvas_size()
            if cw <= 60 or ch <= 60:
                return
            h, w = img.shape[:2]
            s = min(cw / max(w, 1), ch / max(h, 1), 1.0)
            self.view_scale = max(0.02, s)
            self.view_ox = (cw - w * self.view_scale) / 2.0
            self.view_oy = (ch - h * self.view_scale) / 2.0
            self._needs_fit = False
            self.render_canvas()

        def set_zoom(self, scale: float):
            img = self.preview_out if self.preview_out is not None else self.preview_src
            if img is None:
                return
            cw, ch = self._canvas_size()
            h, w = img.shape[:2]
            # 以画布中心为锚点
            ix = (cw / 2 - self.view_ox) / max(self.view_scale, 1e-6)
            iy = (ch / 2 - self.view_oy) / max(self.view_scale, 1e-6)
            self.view_scale = max(0.02, min(16.0, scale))
            self.view_ox = cw / 2 - ix * self.view_scale
            self.view_oy = ch / 2 - iy * self.view_scale
            self.render_canvas()

        def _on_wheel(self, event):
            img = self.preview_out if self.preview_out is not None else self.preview_src
            if img is None:
                return
            factor = 1.25 if event.delta > 0 else 0.8
            cw, ch = self._canvas_size()
            ix = (event.x - self.view_ox) / max(self.view_scale, 1e-6)
            iy = (event.y - self.view_oy) / max(self.view_scale, 1e-6)
            self.view_scale = max(0.02, min(16.0, self.view_scale * factor))
            self.view_ox = event.x - ix * self.view_scale
            self.view_oy = event.y - iy * self.view_scale
            self.render_canvas()

        def _on_press(self, event):
            if self.tool == "scratch":
                self._start_scratch(event)
                return
            if self.tool == "spot":
                self._start_spot(event)
                return
            if self.tool in ("protect", "erase"):
                if self._start_stroke(event):
                    return
                return
            self._drag = (event.x, event.y, self.view_ox, self.view_oy)
            self.canvas.config(cursor="fleur")

        def _on_drag(self, event):
            if self._scratch_drawing:
                self._paint_scratch(event)
                return
            if self._spot_drawing:
                self._paint_spot(event)
                return
            if self._painting:
                self._paint_to(event)
                return
            if not self._drag:
                return
            x0, y0, ox, oy = self._drag
            self.view_ox = ox + (event.x - x0)
            self.view_oy = oy + (event.y - y0)
            self.render_canvas()

        def _on_release(self, event):
            if self._scratch_drawing:
                self._finish_scratch()
                self._update_brush_cursor(event)
                return
            if self._spot_drawing:
                self._finish_spot()
                self._update_brush_cursor(event)
                return
            if self._painting:
                self._finish_stroke()
                self._update_brush_cursor(event)
                return
            self._drag = None
            self.canvas.config(cursor="crosshair" if self.tool != "pan" else "")

        def _on_motion(self, event):
            self._mouse_xy = (event.x, event.y)
            if self._scratch_drawing:
                self._paint_scratch(event)
                return
            if self._spot_drawing:
                self._paint_spot(event)
                return
            if self._painting:
                self._paint_to(event)
                return
            self._update_brush_cursor(event)

        def _on_pan_press(self, event):
            self._pan_state = (event.x, event.y, self.view_ox, self.view_oy)
            self.canvas.config(cursor="fleur")

        def _on_pan_drag(self, event):
            if not hasattr(self, "_pan_state") or self._pan_state is None:
                return
            x0, y0, ox, oy = self._pan_state
            self.view_ox = ox + (event.x - x0)
            self.view_oy = oy + (event.y - y0)
            self.render_canvas()

        def _end_pan(self):
            self._pan_state = None
            self.canvas.config(cursor="crosshair" if self.tool != "pan" else "")

        def _on_double_click(self, _event):
            if self.tool == "pan":
                self.fit_view()

        def render_canvas(self):
            cw, ch = self._canvas_size()
            if self.preview_src is None:
                self.canvas.delete("all")
                self.canvas.create_text(cw / 2, ch / 2 - 12, text="打开一张底片/扫描件",
                                        fill="#6c7280", font=(FONT, 16))
                self.canvas.create_text(cw / 2, ch / 2 + 22,
                                        text="支持 JPG / PNG / TIFF · 建议 16-bit 扫描",
                                        fill="#4d525d", font=(FONT, 10))
                return
            if self.preview_out is None:
                self.canvas.delete("all")
                self.canvas.create_text(cw / 2, ch / 2, text="正在分析灰尘…",
                                        fill="#6c7280", font=(FONT, 14))
                return
            if self._needs_fit and cw > 60 and ch > 60:
                self.fit_view()
                return

            src = self.preview_src if self.show_before else self.preview_out
            vis = src
            if self.show_mask and not self.show_before and self.preview_mask is not None:
                vis = src.copy()
                m = self.preview_mask > 0
                vis[m] = vis[m] * 0.25 + np.array([1.0, 0.12, 0.10], np.float32) * 0.75
            if (self.show_protect or self._painting) and self.protect is not None:
                if vis is src:
                    vis = src.copy()
                a = (self.protect[..., None] * 0.48).astype(np.float32)
                green = np.array([0.12, 0.92, 0.42], np.float32)
                vis = vis * (1.0 - a) + green * a
            if self.show_spot and self.spot_mask is not None:
                sm = self.spot_mask
                if float(sm.max(initial=0.0)) > 0.01:
                    if vis is src:
                        vis = src.copy()
                    a = (sm[..., None] * 0.52).astype(np.float32)
                    blue = np.array([0.10, 0.42, 0.95], np.float32)
                    vis = vis * (1.0 - a) + blue * a
            src = vis

            h, w = src.shape[:2]
            scale = self.view_scale
            # 只渲染可见区域，避免高倍缩放时生成超大图
            ix0 = max(0, int(np.floor(-self.view_ox / max(scale, 1e-6))))
            iy0 = max(0, int(np.floor(-self.view_oy / max(scale, 1e-6))))
            ix1 = min(w, int(np.ceil((cw - self.view_ox) / max(scale, 1e-6))) + 1)
            iy1 = min(h, int(np.ceil((ch - self.view_oy) / max(scale, 1e-6))) + 1)
            if ix1 <= ix0 or iy1 <= iy0:
                self.canvas.delete("all")
                return
            crop = src[iy0:iy1, ix0:ix1]
            disp_w = max(1, int(round((ix1 - ix0) * scale)))
            disp_h = max(1, int(round((iy1 - iy0) * scale)))
            arr8 = np.clip(crop * 255.0 + 0.5, 0, 255).astype(np.uint8)
            im = Image.fromarray(arr8)
            resample = Image.Resampling.LANCZOS if scale < 1.0 else Image.Resampling.NEAREST
            im = im.resize((disp_w, disp_h), resample)
            self._photo = ImageTk.PhotoImage(im)

            self.canvas.delete("all")
            x = self.view_ox + ix0 * scale
            y = self.view_oy + iy0 * scale
            self.canvas.create_image(x, y, anchor="nw", image=self._photo)
            self.canvas.create_rectangle(x - 1, y - 1, x + disp_w, y + disp_h,
                                         outline="#33363d")
            self._draw_scratch_guides()
            self.zoom_label.config(text=f"{scale * 100:.0f}%  ·  预览")
            if self.tool != "pan":
                self._update_brush_cursor()

        def _draw_scratch_guides(self):
            if not self.show_scratch:
                return
            if not self.scratch_guides and not self._scratch_points:
                return
            scale = self.view_scale
            ox, oy = self.view_ox, self.view_oy
            band = 10.0
            guides = list(self.scratch_guides)
            if self._scratch_points:
                guides = guides + [ScratchGuide(list(self._scratch_points))]
            for g in guides:
                pts = g.points
                if len(pts) < 2:
                    continue
                step = max(1, len(pts) // 240)
                xy = []
                for x, y in pts[::step]:
                    xy.extend((ox + x * scale, oy + y * scale))
                if len(xy) >= 4:
                    hw = max(2, int(round(band * scale)))
                    if hw >= 4:
                        self.canvas.create_line(
                            *xy, fill="#b86412", width=hw, stipple="gray12",
                            capstyle="round", joinstyle="round",
                            smooth=True, splinesteps=8, tags="scratch_guides")
                    self.canvas.create_line(
                        *xy, fill="#ff9f43", width=3, capstyle="round",
                        joinstyle="round", smooth=True, splinesteps=8,
                        tags="scratch_guides")
                    xe, ye = xy[-2], xy[-1]
                    self.canvas.create_oval(xe - 3, ye - 3, xe + 3, ye + 3,
                                            outline="#ffd29b", width=1,
                                            tags="scratch_guides")

        def _update_stats(self):
            ds = self.detect_stats
            rs = self.repair_stats
            if not ds:
                self.stat_count.config(text="灰尘 — 处")
                self.stat_detail.config(text="蒙版 — 像素")
                self.stat_tech.config(text="")
                return
            self.stat_count.config(
                text=f"预览灰尘 {ds.count} 处 · 污渍 {ds.stains} 处 · "
                     f"划痕 {ds.scratches} 条 · 污点 {ds.spots} 笔"
            )
            self.stat_detail.config(
                text=f"自动蒙版 {fmt_int(ds.mask_px)} px  ·  实际修复 "
                     f"{fmt_int(rs.mask_px) if rs else 0} px\n"
                     f"划痕 {fmt_int(ds.scratch_px)} px  ·  "
                     f"污点 {fmt_int(ds.spot_px)} px  ·  阈值 {ds.threshold:.1f}\n"
                     f"噪声 {ds.noise:.2f}  ·  纹理合成 {rs.textured if rs else 0} 处"
            )
            self.stat_tech.config(
                text=f"检测 {ds.time:.2f}s  ·  修复 {rs.time:.2f}s" if rs else ""
            )

        # -- 局部保护 / 画笔 ------------------------------------------------
        def _tool_changed(self):
            self.set_tool(self.v_tool.get())

        def set_tool(self, tool: str, quiet: bool = False):
            if tool not in ("pan", "protect", "erase", "scratch", "spot"):
                tool = "pan"
            if self._painting:
                self._finish_stroke()
            if self._scratch_drawing:
                self._finish_scratch()
            if self._spot_drawing:
                self._finish_spot()
            self.tool = tool
            self.v_tool.set(tool)
            self._last_paint = None
            self._hide_brush_cursor()
            self.canvas.config(cursor="crosshair" if tool != "pan" else "")
            if hasattr(self, "scratch_tool_btn"):
                self.scratch_tool_btn.config(
                    text="划线中…  (S / Esc 退出)" if tool == "scratch" else "划线工具  (S)")
            if hasattr(self, "spot_tool_btn"):
                self.spot_tool_btn.config(
                    text="污点修复中…  (H / Esc 退出)" if tool == "spot" else "污点画笔  (H)")
            if not quiet:
                if tool == "protect":
                    self.status.config(text="保护画笔：涂绿的区域不除尘；右键拖动平移")
                elif tool == "erase":
                    self.status.config(text="橡皮擦：擦掉绿色保护；右键拖动平移")
                elif tool == "scratch":
                    self.status.config(
                        text="划线修复：在划痕上随手画一道橙色引导线；右键拖动平移"
                             + self._override_suffix())
                elif tool == "spot":
                    self.status.config(
                        text="污点修复：蓝色轨迹就是修复蒙版；松开鼠标后修复"
                             + self._override_suffix())
                else:
                    self.status.config(text="浏览模式：左键拖动平移，滚轮缩放")

        def _brush_changed(self, _value=None):
            if self.tool != "pan" and self._mouse_xy is not None:
                self._update_brush_cursor()
            if self.tool == "protect":
                self.status.config(
                    text=f"保护画笔 {self.v_brush.get():.0f}px  ·  "
                         f"硬度 {self.v_hardness.get():.0f}  ·  羽化 {self.v_feather.get():.0f}"
                )
            elif self.tool == "erase":
                self.status.config(
                    text=f"橡皮 {self.v_brush.get():.0f}px  ·  "
                         f"硬度 {self.v_hardness.get():.0f}  ·  羽化 {self.v_feather.get():.0f}"
                )

        def _toggle_show_protect(self):
            self.show_protect = bool(self.v_show_protect.get())
            self.render_canvas()

        def _brush_geometry(self) -> tuple[float, float]:
            r = max(2.0, float(self.v_brush.get()) * 0.5)
            hard = float(np.clip(self.v_hardness.get(), 0, 100)) / 100.0
            feather = float(np.clip(self.v_feather.get(), 0, 100)) / 100.0
            core = r * hard * (1.0 - 0.45 * feather)
            core = float(np.clip(core, 0.0, r))
            return r, core

        def _stamp(self, x: float, y: float, erase: bool) -> tuple[int, int, int, int] | None:
            if self.protect is None:
                return None
            h, w = self.protect.shape
            r, core = self._brush_geometry()
            x0 = max(0, int(np.floor(x - r)))
            x1 = min(w, int(np.ceil(x + r)) + 1)
            y0 = max(0, int(np.floor(y - r)))
            y1 = min(h, int(np.ceil(y + r)) + 1)
            if x1 <= x0 or y1 <= y0:
                return None
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
            denom = max(r - core, 1e-6)
            t = np.clip((d - core) / denom, 0.0, 1.0)
            a = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
            if erase:
                self.protect[y0:y1, x0:x1] *= (1.0 - a)
            else:
                np.maximum(self.protect[y0:y1, x0:x1], a,
                           out=self.protect[y0:y1, x0:x1])
            return x0, y0, x1, y1

        def _paint_line(self, p0: tuple[float, float], p1: tuple[float, float],
                        erase: bool) -> tuple[int, int, int, int] | None:
            r, _ = self._brush_geometry()
            dist = float(np.hypot(p1[0] - p0[0], p1[1] - p0[1]))
            spacing = max(1.0, r * 0.18)
            steps = max(1, int(np.ceil(dist / spacing)))
            bbox = None
            for k in range(steps + 1):
                t = k / steps
                x = p0[0] + (p1[0] - p0[0]) * t
                y = p0[1] + (p1[1] - p0[1]) * t
                b = self._stamp(x, y, erase)
                if b is None:
                    continue
                if bbox is None:
                    bbox = list(b)
                else:
                    bbox[0] = min(bbox[0], b[0])
                    bbox[1] = min(bbox[1], b[1])
                    bbox[2] = max(bbox[2], b[2])
                    bbox[3] = max(bbox[3], b[3])
            return tuple(bbox) if bbox is not None else None

        def _event_to_image(self, x: float, y: float) -> tuple[float, float] | None:
            if self.preview_src is None:
                return None
            ix = (x - self.view_ox) / max(self.view_scale, 1e-6)
            iy = (y - self.view_oy) / max(self.view_scale, 1e-6)
            h, w = self.preview_src.shape[:2]
            if 0 <= ix < w and 0 <= iy < h:
                return float(ix), float(iy)
            return None

        def _start_stroke(self, event) -> bool:
            if self.protect is None or self.preview_out is None:
                self.status.config(text="先打开一张图片")
                return False
            pt = self._event_to_image(event.x, event.y)
            if pt is None:
                return False
            self._painting = True
            self._last_paint = pt
            self._stroke_before = self.protect.copy()
            self._stroke_bbox = None
            b = self._stamp(pt[0], pt[1], self.tool == "erase")
            if b is not None:
                self._stroke_bbox = list(b)
            self.render_canvas()
            self._update_brush_cursor(event)
            return True

        def _paint_to(self, event):
            if not self._painting or self.protect is None:
                return
            pt = self._event_to_image(event.x, event.y)
            if pt is None:
                self._last_paint = None
                return
            p0 = self._last_paint if self._last_paint is not None else pt
            b = self._paint_line(p0, pt, self.tool == "erase")
            self._last_paint = pt
            if b is not None:
                if self._stroke_bbox is None:
                    self._stroke_bbox = list(b)
                else:
                    self._stroke_bbox[0] = min(self._stroke_bbox[0], b[0])
                    self._stroke_bbox[1] = min(self._stroke_bbox[1], b[1])
                    self._stroke_bbox[2] = max(self._stroke_bbox[2], b[2])
                    self._stroke_bbox[3] = max(self._stroke_bbox[3], b[3])
            self.render_canvas()
            self._update_brush_cursor(event)

        def _finish_stroke(self):
            if not self._painting:
                return
            self._painting = False
            self._last_paint = None
            before = self._stroke_before
            bbox = self._stroke_bbox
            self._stroke_before = None
            self._stroke_bbox = None
            if before is not None and bbox is not None and self.protect is not None:
                h, w = self.protect.shape
                x0 = max(0, min(w, int(bbox[0])))
                y0 = max(0, min(h, int(bbox[1])))
                x1 = max(0, min(w, int(bbox[2])))
                y1 = max(0, min(h, int(bbox[3])))
                if x1 > x0 and y1 > y0:
                    old = before[y0:y1, x0:x1]
                    new = self.protect[y0:y1, x0:x1]
                    if not np.array_equal(old, new):
                        self.protect_history.append(
                            (x0, y0, x1, y1, old.copy())
                        )
                        if len(self.protect_history) > 30:
                            self.protect_history.pop(0)
            self._update_protect_stats()
            self._protection_changed()

        def _toggle_scratch_override(self):
            on = bool(self.v_scratch_override.get())
            self.status.config(
                text="本笔覆盖保护：开 · 橙色划线可临时修改绿色区域"
                if on else "本笔覆盖保护：关 · 绿色区域保持不变")
            if self.analysis is not None:
                self._scratch_changed()

        def _toggle_spot_override(self):
            on = bool(self.v_spot_override.get())
            self.status.config(
                text="本笔覆盖保护：开 · 蓝色笔划可临时修改绿色区域"
                if on else "本笔覆盖保护：关 · 绿色区域保持不变")
            if self.analysis is not None:
                self._spot_changed()

        def _override_suffix(self) -> str:
            if self.tool == "scratch" and bool(self.v_scratch_override.get()):
                return "  ·  本笔覆盖保护"
            if self.tool == "spot" and bool(self.v_spot_override.get()):
                return "  ·  本笔覆盖保护"
            return ""

        def _spot_geometry(self) -> tuple[float, float]:
            r = max(4.0, float(self.v_spot_size.get()) * 0.5)
            hard = float(np.clip(self.v_spot_hardness.get(), 0, 100)) / 100.0
            feather = float(np.clip(self.v_spot_feather.get(), 0, 100)) / 100.0
            core = r * hard * (1.0 - 0.45 * feather)
            return r, float(np.clip(core, 0.0, r))

        def _stamp_spot(self, x: float, y: float, r: float, core: float):
            if self.spot_mask is None:
                return
            h, w = self.spot_mask.shape
            x0 = max(0, int(np.floor(x - r)))
            x1 = min(w, int(np.ceil(x + r)) + 1)
            y0 = max(0, int(np.floor(y - r)))
            y1 = min(h, int(np.ceil(y + r)) + 1)
            if x1 <= x0 or y1 <= y0:
                return
            yy, xx = np.mgrid[y0:y1, x0:x1]
            d = np.sqrt((xx - x) ** 2 + (yy - y) ** 2)
            denom = max(r - core, 1e-6)
            t = np.clip((d - core) / denom, 0.0, 1.0)
            a = (1.0 - t * t * (3.0 - 2.0 * t)).astype(np.float32)
            np.maximum(self.spot_mask[y0:y1, x0:x1], a,
                       out=self.spot_mask[y0:y1, x0:x1])

        def _start_spot(self, event):
            if self.preview_out is None or self.spot_mask is None:
                self.status.config(text="先打开一张图片")
                return
            pt = self._event_to_image(event.x, event.y)
            if pt is None:
                return
            self._spot_drawing = True
            self._spot_stamps = []
            self._spot_last = pt
            r, core = self._spot_geometry()
            self._stamp_spot(pt[0], pt[1], r, core)
            self._spot_stamps.append((pt[0], pt[1], r, core))
            self.render_canvas()
            self._update_brush_cursor(event)
            self.status.config(text="污点修复：涂满要移除的区域，松开后修复"
                                    + self._override_suffix())

        def _paint_spot(self, event):
            if not self._spot_drawing or self.spot_mask is None:
                return
            pt = self._event_to_image(event.x, event.y)
            if pt is None:
                return
            if self._spot_last is None:
                self._spot_last = pt
            r, core = self._spot_geometry()
            x0, y0 = self._spot_last
            dist = float(np.hypot(pt[0] - x0, pt[1] - y0))
            spacing = max(1.0, r * 0.18)
            steps = max(1, int(np.ceil(dist / spacing)))
            for k in range(1, steps + 1):
                t = k / steps
                x = x0 + (pt[0] - x0) * t
                y = y0 + (pt[1] - y0) * t
                self._stamp_spot(x, y, r, core)
                self._spot_stamps.append((x, y, r, core))
            self._spot_last = pt
            self.render_canvas()
            self._update_brush_cursor(event)

        def _finish_spot(self):
            if not self._spot_drawing:
                return
            self._spot_drawing = False
            self._spot_last = None
            stamps = self._spot_stamps
            self._spot_stamps = []
            if not stamps:
                self.render_canvas()
                return
            self.spot_strokes.append(SpotStroke(stamps))
            self._update_spot_stats()
            self.render_canvas()
            self._spot_changed()

        def _rebuild_spot_mask(self):
            if self.spot_mask is None:
                return
            h, w = self.spot_mask.shape
            self.spot_mask = rasterize_spot_strokes(self.spot_strokes, h, w)

        def _spot_changed(self):
            if self.analysis is None:
                return
            self._generation += 1
            self._params_changed(immediate=False)
            if self.v_spot_engine.get() == "ns":
                self.status.config(text="正在用 NS + 纹理修复污点…"
                                        + ("  ·  本笔覆盖保护"
                                           if bool(self.v_spot_override.get()) else ""))
            else:
                self.status.config(text="正在用 LaMa/NS 修复污点…"
                                        + ("  ·  本笔覆盖保护"
                                           if bool(self.v_spot_override.get()) else ""))

        def _spot_slider_changed(self, _value=None):
            self.status.config(
                text=f"污点画笔 {self.v_spot_size.get():.0f}px  ·  "
                     f"硬度 {self.v_spot_hardness.get():.0f}  ·  "
                     f"羽化 {self.v_spot_feather.get():.0f}"
            )

        def _spot_engine_changed(self):
            self._spot_changed()

        def _toggle_show_spot(self):
            self.show_spot = bool(self.v_show_spot.get())
            self.render_canvas()

        def undo_spot(self):
            if not self.spot_strokes:
                self.status.config(text="没有可撤销的污点修复")
                return
            self.spot_strokes.pop()
            self._rebuild_spot_mask()
            if self.detect_stats is not None:
                self.detect_stats.spots = len(self.spot_strokes)
                self.detect_stats.spot_px = 0 if not self.spot_strokes else self.detect_stats.spot_px
                if not self.spot_strokes:
                    self.detect_stats.spot_engine = ""
            self._update_spot_stats()
            self.render_canvas()
            self._spot_changed()
            self.status.config(text="已撤销上一笔污点修复" + self._override_suffix())

        def clear_spot(self):
            if not self.spot_strokes:
                self.status.config(text="污点修复区已经是空的")
                return
            self.spot_strokes = []
            if self.spot_mask is not None:
                self.spot_mask.fill(0.0)
            if self.detect_stats is not None:
                self.detect_stats.spots = 0
                self.detect_stats.spot_px = 0
                self.detect_stats.spot_engine = ""
            self._update_spot_stats()
            self.render_canvas()
            self._spot_changed()
            self.status.config(text="已清除全部污点修复" + self._override_suffix())

        def _update_spot_stats(self):
            if not hasattr(self, "spot_info"):
                return
            n = len(self.spot_strokes)
            px = int((self.spot_mask > 0.02).sum()) if self.spot_mask is not None else 0
            ds = self.detect_stats
            engine = ds.spot_engine if ds and ds.spot_engine else ""
            text = f"污点 {n} 笔 · 蓝色 {fmt_int(px)} px"
            if engine:
                text += f" · {engine}"
            self.spot_info.config(text=text)
            if hasattr(self, "spot_undo_btn"):
                self.spot_undo_btn.config(state="normal" if n else "disabled")
            if hasattr(self, "spot_clear_btn"):
                self.spot_clear_btn.config(state="normal" if px else "disabled")

        def _start_scratch(self, event):
            if self.preview_out is None or self.preview_src is None:
                self.status.config(text="先打开一张图片")
                return
            pt = self._event_to_image(event.x, event.y)
            if pt is None:
                return
            self._scratch_drawing = True
            self._scratch_points = [pt]
            self.render_canvas()
            self._update_brush_cursor(event)
            self.status.config(text="划线中：沿划痕拖动画一道；松开后自动吸附"
                                    + self._override_suffix())

        def _paint_scratch(self, event):
            if not self._scratch_drawing:
                return
            pt = self._event_to_image(event.x, event.y)
            if pt is None:
                return
            if not self._scratch_points:
                self._scratch_points = [pt]
            else:
                x0, y0 = self._scratch_points[-1]
                if (pt[0] - x0) ** 2 + (pt[1] - y0) ** 2 >= 0.6:
                    self._scratch_points.append(pt)
                    if len(self._scratch_points) > 4000:
                        self._scratch_points = self._scratch_points[::2]
            self.render_canvas()
            self._update_brush_cursor(event)

        def _finish_scratch(self):
            if not self._scratch_drawing:
                return
            self._scratch_drawing = False
            pts = self._scratch_points
            self._scratch_points = []
            if len(pts) < 2:
                self.render_canvas()
                self.status.config(text="划线太短，已忽略")
                return
            length = float(np.sum(np.linalg.norm(np.diff(np.asarray(pts, np.float32),
                                                        axis=0), axis=1)))
            if length < 3.0:
                self.render_canvas()
                self.status.config(text="划线太短，已忽略")
                return
            self.scratch_history.append(
                [ScratchGuide(list(g.points)) for g in self.scratch_guides]
            )
            if len(self.scratch_history) > 30:
                self.scratch_history.pop(0)
            self.scratch_guides.append(ScratchGuide(list(pts)))
            self._update_scratch_stats()
            self.render_canvas()
            self._scratch_changed()

        def _scratch_changed(self):
            if self.analysis is None:
                return
            self._generation += 1
            self._params_changed(immediate=False)
            suffix = "  ·  本笔覆盖保护" if bool(self.v_scratch_override.get()) else ""
            self.status.config(text="正在吸附橙色引导线并修复划痕…" + suffix)

        def _scratch_slider_changed(self, _value=None):
            self.status.config(
                text=f"划痕吸附 {self.v_scratch_snap.get():.0f}  ·  "
                     f"宽度 {self.v_scratch_width.get():.0f}px  ·  "
                     f"颗粒 {self.v_scratch_grain.get():.0f}"
            )

        def _toggle_show_scratch(self):
            self.show_scratch = bool(self.v_show_scratch.get())
            self.render_canvas()

        def undo_scratch(self):
            if not self.scratch_history:
                self.status.config(text="没有可撤销的划痕")
                return
            self.scratch_guides = self.scratch_history.pop()
            self._update_scratch_stats()
            self.render_canvas()
            self._scratch_changed()
            self.status.config(text="已撤销上一条划痕" + self._override_suffix())

        def clear_scratch(self):
            if not self.scratch_guides:
                self.status.config(text="划痕列表已经是空的")
                return
            self.scratch_history.append(
                [ScratchGuide(list(g.points)) for g in self.scratch_guides]
            )
            if len(self.scratch_history) > 30:
                self.scratch_history.pop(0)
            self.scratch_guides = []
            self._update_scratch_stats()
            self.render_canvas()
            self._scratch_changed()
            self.status.config(text="已清除全部划线 · 可撤销划线恢复"
                                    + self._override_suffix())

        def _update_scratch_stats(self):
            if not hasattr(self, "scratch_info"):
                return
            n = len(self.scratch_guides)
            ds = self.detect_stats
            px = ds.scratch_px if ds else 0
            length = ds.scratch_length if ds else 0.0
            detail = f"划痕 {n} 条 · 有效 {fmt_int(round(length))} px"
            if n and px:
                detail += f" · 蒙版 {fmt_int(px)} px"
            self.scratch_info.config(text=detail)
            if hasattr(self, "scratch_undo_btn"):
                self.scratch_undo_btn.config(
                    state="normal" if self.scratch_history else "disabled")
            if hasattr(self, "scratch_clear_btn"):
                self.scratch_clear_btn.config(state="normal" if n else "disabled")

        def _protection_changed(self):
            if self.protect is None:
                return
            self._generation += 1
            if self.preview_auto_mask is None or self.analysis is None:
                self._params_changed(immediate=True)
                return
            self._pending_repair_only = True
            self._pending_preview = False
            self._pump()
            if self._busy:
                self.status.config(text="正在应用局部保护…")

        def undo_protect(self):
            if not self.protect_history:
                self.status.config(text="没有可撤销的保护操作")
                return
            x0, y0, x1, y1, patch = self.protect_history.pop()
            if self.protect is not None:
                self.protect[y0:y1, x0:x1] = patch
            self._update_protect_stats()
            self.render_canvas()
            self._protection_changed()
            self.status.config(text="已撤销上一步保护操作")

        def clear_protect(self):
            if self.protect is None or not bool(self.protect.any()):
                self.status.config(text="保护蒙版已经是空的")
                return
            h, w = self.protect.shape
            self.protect_history.append(
                (0, 0, w, h, self.protect.copy())
            )
            if len(self.protect_history) > 30:
                self.protect_history.pop(0)
            self.protect.fill(0.0)
            self._update_protect_stats()
            self.render_canvas()
            self._protection_changed()
            self.status.config(text="已清除保护蒙版 · 可 Ctrl+Z 撤销")

        def _update_protect_stats(self):
            if not hasattr(self, "protect_info"):
                return
            if self.protect is None:
                n = 0
                pct = 0.0
            else:
                n = int((self.protect > 0.02).sum())
                total = max(1, self.protect.size)
                pct = n / total * 100.0
            self.protect_info.config(
                text=f"保护区域 {fmt_int(n)} px  ·  {pct:.1f}% 预览"
            )
            if hasattr(self, "undo_btn"):
                self.undo_btn.config(
                    state="normal" if self.protect_history else "disabled"
                )
            if hasattr(self, "clear_btn"):
                self.clear_btn.config(state="normal" if n else "disabled")

        def _update_brush_cursor(self, event=None):
            self.canvas.delete("brush_cursor")
            self._brush_cursor = None
            if self.tool == "pan" or self.preview_src is None:
                return
            if event is not None:
                self._mouse_xy = (event.x, event.y)
            if self._mouse_xy is None:
                return
            x, y = self._mouse_xy
            pt = self._event_to_image(x, y)
            if pt is None:
                return
            if self.tool == "scratch":
                color = "#ff9f43"
                rs = max(3.0, 10.0 * self.view_scale)
                self.canvas.create_oval(
                    x - rs, y - rs, x + rs, y + rs, outline=color, width=1,
                    dash=(5, 4), tags="brush_cursor")
                self.canvas.create_line(x - 5, y, x + 5, y, fill=color,
                                        width=1, tags="brush_cursor")
                self.canvas.create_line(x, y - 5, x, y + 5, fill=color,
                                        width=1, tags="brush_cursor")
                return
            if self.tool == "spot":
                r, core = self._spot_geometry()
                rs = max(3.0, r * self.view_scale)
                cs = max(1.5, core * self.view_scale)
                color = "#4d9dff"
                self.canvas.create_oval(x - rs, y - rs, x + rs, y + rs,
                                        outline=color, width=2, tags="brush_cursor")
                if cs > 1.5:
                    self.canvas.create_oval(x - cs, y - cs, x + cs, y + cs,
                                            outline=color, width=1, dash=(3, 3),
                                            tags="brush_cursor")
                self.canvas.create_line(x - 4, y, x + 4, y, fill=color,
                                        width=1, tags="brush_cursor")
                self.canvas.create_line(x, y - 4, x, y + 4, fill=color,
                                        width=1, tags="brush_cursor")
                return
            r, core = self._brush_geometry()
            rs = r * self.view_scale
            cs = core * self.view_scale
            color = "#57e08a" if self.tool == "protect" else "#ff7a66"
            self.canvas.create_oval(x - rs, y - rs, x + rs, y + rs,
                                    outline=color, width=2, tags="brush_cursor")
            if cs > 1.5:
                self.canvas.create_oval(x - cs, y - cs, x + cs, y + cs,
                                        outline=color, width=1, dash=(3, 3),
                                        tags="brush_cursor")
            self.canvas.create_line(x - 4, y, x + 4, y, fill=color,
                                    width=1, tags="brush_cursor")
            self.canvas.create_line(x, y - 4, x, y + 4, fill=color,
                                    width=1, tags="brush_cursor")

        def _hide_brush_cursor(self):
            if hasattr(self, "canvas"):
                self.canvas.delete("brush_cursor")
            self._brush_cursor = None

        # -- 操作 ---------------------------------------------------------
        def toggle_before(self):
            if self.preview_out is None:
                return
            self.show_before = not self.show_before
            self.v_before.set(self.show_before)
            self.before_btn.config(text="看正片  (空格)" if self.show_before else "看原图  (空格)")
            self.render_canvas()

        def toggle_mask(self):
            if self.preview_out is None:
                self.v_show_mask.set(False)
                self.show_mask = False
                return
            self.show_mask = not self.show_mask
            self.v_show_mask.set(self.show_mask)
            self.mask_btn.config(text="隐藏蒙版  (M)" if self.show_mask else "显示蒙版  (M)")
            self.render_canvas()

        def reset_params(self):
            self.v_sens.set(60.0)
            self.v_size.set(120)
            self.v_protect.set(50.0)
            self.v_polarity.set("both")
            self.v_grow.set(1)
            self.v_method.set("texture")
            self.v_scratch_snap.set(70.0)
            self.v_scratch_width.set(4.0)
            self.v_scratch_grain.set(70.0)
            self.v_scratch_override.set(False)
            self.v_spot_size.set(50.0)
            self.v_spot_hardness.set(60.0)
            self.v_spot_feather.set(70.0)
            self.v_spot_engine.set("auto")
            self.v_spot_override.set(False)
            self.v_show_mask.set(False)
            self.show_mask = False
            self.mask_btn.config(text="显示蒙版  (M)")
            self._params_changed(immediate=True)
            self.status.config(text="参数已重置")

        # -- 保存 / 批量 ---------------------------------------------------
        def save_file(self):
            if self.full is None or self.analysis is None:
                messagebox.showinfo(APP_NAME, "先打开一张图片。")
                return
            name = os.path.basename(self.path) if self.path else "image.tif"
            stem, ext = os.path.splitext(name)
            ext = ext.lower() if ext.lower() in SUPPORTED_EXT else ".tif"
            path = filedialog.asksaveasfilename(
                title="保存成片",
                defaultextension=ext,
                initialfile=f"{stem}_clean{ext}",
                filetypes=[("TIFF（16-bit 无损）", "*.tif"),
                           ("PNG", "*.png"), ("JPEG", "*.jpg")],
            )
            if not path:
                return
            self._pending_save = path
            self._pump()
            if self._busy:
                self.status.config(text="已排队：正在以全分辨率处理并保存…")

        def batch_dialog(self):
            src_dir = filedialog.askdirectory(title="选择底片/扫描件所在文件夹")
            if not src_dir:
                return
            dst_dir = filedialog.askdirectory(
                title="选择输出文件夹（取消则输出到同级 *_clean 目录）"
            )
            if not dst_dir:
                dst_dir = src_dir.rstrip("\\/") + "_clean"
            try:
                os.makedirs(dst_dir, exist_ok=True)
            except Exception as exc:
                messagebox.showerror(APP_NAME, f"无法创建输出目录：\n{exc}")
                return
            files = [
                os.path.join(src_dir, f)
                for f in sorted(os.listdir(src_dir))
                if f.lower().endswith(SUPPORTED_EXT)
            ]
            if not files:
                messagebox.showinfo(APP_NAME, "该文件夹里没有支持的图片。")
                return

            win = tk.Toplevel(self)
            win.title("批量处理")
            win.geometry("480x190")
            win.configure(bg=PANEL)
            win.transient(self)
            win.grab_set()
            label = tk.Label(win, text="准备中…", bg=PANEL, fg=FG,
                             font=(FONT, 9), anchor="w")
            label.pack(fill="x", padx=20, pady=(20, 8))
            bar = ttk.Progressbar(win, maximum=len(files))
            bar.pack(fill="x", padx=20)
            detail = tk.Label(win, text="", bg=PANEL, fg=MUTED,
                              font=(FONT, 8), anchor="w")
            detail.pack(fill="x", padx=20, pady=(6, 0))
            cancel = {"flag": False}
            ttk.Button(win, text="取消", style="Tool.TButton",
                       command=lambda: cancel.__setitem__("flag", True)).pack(pady=10)

            params = self.params()
            ok = fail = 0
            for i, src in enumerate(files, 1):
                if cancel["flag"]:
                    break
                label.config(text=f"{i}/{len(files)}  {os.path.basename(src)}")
                bar["value"] = i - 1
                detail.config(text="读取 / 分析 / 修复…")
                win.update()
                try:
                    loaded = load_image(src)
                    analysis = analyze_image(loaded.rgb, loaded.meta.bit_depth)
                    mask, _ = detect_dust(analysis, params)
                    out, _ = repair_image(loaded.rgb, mask, params, loaded.meta.bit_depth)
                    dst = os.path.join(dst_dir, os.path.basename(default_output(src, "_clean")))
                    save_image(out, dst, loaded.meta)
                    ok += 1
                except Exception as exc:
                    fail += 1
                    detail.config(text=f"失败：{exc}")
                    win.update()
                bar["value"] = i
            win.destroy()
            messagebox.showinfo(
                APP_NAME,
                f"批量完成：成功 {ok} 张，失败 {fail} 张。\n输出目录：{dst_dir}",
            )
            self.status.config(text=f"批量完成：{ok} 成功 / {fail} 失败")

        def _on_close(self):
            self._closing = True
            try:
                self._task_q.put(None)
            except Exception:
                pass
            self.destroy()

    # 任务队列在 __init__ 里按实例创建

else:  # pragma: no cover
    App = None


# ---------------------------------------------------------------------------
def main() -> int:
    try:
        require_cv2()
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    args = build_parser().parse_args()
    if args.batch:
        return run_batch_cli(args)
    if args.input and not args.gui:
        return run_single_cli(args)
    if not TK_AVAILABLE:
        print("当前 Python 没有 tkinter，无法打开图形界面。请用命令行：", file=sys.stderr)
        print("  python film_dust.py 输入.jpg -o 输出.jpg", file=sys.stderr)
        return 2
    app = App(initial=args.input if args.gui else None, device=args.device)
    app.mainloop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
