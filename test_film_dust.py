#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""最小自检：python test_film_dust.py

不需要 pytest。覆盖：
- 合成灰尘检出率
- 干净图上的误检量
- 8-bit / 16-bit 蒙版外像素逐位不变
- 16-bit 位深保持
- 局部保护：全保护区不变、软边正常混合
- 手动划线：±10px 吸附、8/16-bit、保护、坐标缩放
- 污点修复：绝对蒙版、NS+纹理、保护、16-bit
"""

from __future__ import annotations

import os
import shutil

import cv2
import numpy as np
from PIL import Image

import film_dust as fd
from make_dust_demo import add_synthetic_dust

TMP = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_test_tmp")


def _fresh_dir() -> str:
    if os.path.isdir(TMP):
        shutil.rmtree(TMP, ignore_errors=True)
    os.makedirs(TMP, exist_ok=True)
    return TMP


def _load_rgb(path):
    return fd.load_image(path).rgb


def test_detection_and_clean():
    clean = _load_rgb("sample/sample_positive.png")
    dirty, truth, objs = add_synthetic_dust(clean)
    an = fd.analyze_image(dirty, 8)
    p = fd.DustParams()
    mask, ds = fd.detect_dust(an, p)
    hit = sum(1 for (x0, y0, x1, y1), core in objs if mask[y0:y1, x0:x1][core].any())
    recall = hit / len(objs)
    print(f"合成灰尘：{hit}/{len(objs)} = {recall:.1%}，检测 {ds.count} 处")
    assert recall >= 0.68, "灰尘检出率过低"
    assert ds.count > 100

    # 强力模式：灵敏度 100 / 保护 0 / 大尺寸，检查是否确实更激进
    mask_max, ds_max = fd.detect_dust(
        an, fd.DustParams(sensitivity=100, protect=0, max_size=240))
    hit_max = sum(1 for (x0, y0, x1, y1), core in objs
                  if mask_max[y0:y1, x0:x1][core].any())
    print(f"强力模式：{hit_max}/{len(objs)}，灰尘 {ds_max.count} / 污渍 {ds_max.stains}")
    assert hit_max / len(objs) >= 0.75, "强力模式没有明显提升"

    # 干净图：默认参数下不应大面积改动
    an_clean = fd.analyze_image(clean, 8)
    mask_clean, ds_clean = fd.detect_dust(an_clean, p)
    prep = fd.prepare_repair_mask(mask_clean, p.grow)
    print(f"干净图误检：{ds_clean.count} 处，{prep.sum()} px")
    assert prep.sum() < clean.shape[0] * clean.shape[1] * 0.002


def test_outside_mask_exact_8bit():
    clean = _load_rgb("sample/sample_positive.png")
    dirty, _, _ = add_synthetic_dust(clean)
    td = _fresh_dir()
    src = os.path.join(td, "dirty.png")
    dst = os.path.join(td, "clean.png")
    mask_path = os.path.join(td, "mask.png")
    Image.fromarray((dirty * 255 + .5).astype(np.uint8)).save(src)
    loaded = fd.load_image(src)
    an = fd.analyze_image(loaded.rgb, 8)
    p = fd.DustParams()
    mask, ds = fd.detect_dust(an, p)
    out, rs = fd.repair_image(loaded.rgb, mask, p, 8)
    fd.save_image(out, dst, loaded.meta)
    fd.save_mask(fd.prepare_repair_mask(mask, p.grow), mask_path)
    a = np.asarray(Image.open(src).convert("RGB"))
    b = np.asarray(Image.open(dst).convert("RGB"))
    m = np.asarray(Image.open(mask_path).convert("L")) > 0
    assert np.array_equal(a[~m], b[~m]), "蒙版外像素被改动"
    print(f"8-bit 蒙版外逐位一致；修复蒙版 {m.sum():,} px")


def test_outside_mask_exact_16bit():
    clean = _load_rgb("sample/sample_positive.png")
    dirty, _, _ = add_synthetic_dust(clean)
    arr = (np.clip(dirty, 0, 1) * 65535 + .5).astype(np.uint16)
    td = _fresh_dir()
    src = os.path.join(td, "dirty.tif")
    dst = os.path.join(td, "clean.tif")
    cv2.imwrite(src, arr[..., ::-1])
    loaded = fd.load_image(src)
    assert loaded.meta.bit_depth == 16
    an = fd.analyze_image(loaded.rgb, 16)
    p = fd.DustParams()
    mask, _ = fd.detect_dust(an, p)
    out, _ = fd.repair_image(loaded.rgb, mask, p, 16)
    fd.save_image(out, dst, loaded.meta)
    back = cv2.imread(dst, cv2.IMREAD_UNCHANGED)
    assert back.dtype == np.uint16 and back.shape == arr.shape
    prep = fd.prepare_repair_mask(mask, p.grow)
    a = cv2.imread(src, cv2.IMREAD_UNCHANGED)
    assert np.array_equal(a[prep == 0], back[prep == 0]), "16-bit 蒙版外像素被改动"
    print(f"16-bit 输出保持；修复蒙版 {prep.sum():,} px")


def test_gray_output():
    img = Image.open("sample/sample_positive.png").convert("L")
    td = _fresh_dir()
    src = os.path.join(td, "gray.png")
    dst = os.path.join(td, "gray_clean.png")
    img.save(src)
    meta, _, _ = fd.process_file(src, dst, fd.DustParams(), verbose=False)
    out = Image.open(dst)
    assert out.mode == "L", "灰度输入应保持灰度输出"
    print("灰度输入输出模式保持")


def test_protect_mask():
    clean = _load_rgb("sample/sample_positive.png")
    dirty, _, _ = add_synthetic_dust(clean)
    an = fd.analyze_image(dirty, 8)
    p = fd.DustParams()
    mask, _ = fd.detect_dust(an, p)
    base, base_stats = fd.repair_image(dirty, mask, p, 8)

    protect = np.zeros(dirty.shape[:2], np.float32)
    h, w = protect.shape
    y0, y1 = int(h * 0.20), int(h * 0.42)
    x0, x1 = int(w * 0.55), int(w * 0.75)
    protect[y0:y1, x0:x1] = 1.0
    out, stats = fd.repair_image(dirty, mask, p, 8, protect=protect)

    assert np.array_equal(out[y0:y1, x0:x1], dirty[y0:y1, x0:x1]), "保护区域被改动"
    assert stats.mask_px < base_stats.mask_px, "保护蒙版没有减少修复面积"

    # 软边过渡：右端保护为 1，应回到原图；左端为 0，应保持正常修复。
    soft = np.zeros_like(protect)
    soft[y0:y1, x0:x1] = np.linspace(1, 0, x1 - x0, dtype=np.float32)[None, :]
    out2, _ = fd.repair_image(dirty, mask, p, 8, protect=soft)
    assert np.array_equal(out2[y0:y1, x0], dirty[y0:y1, x0])
    # 右边未保护端 alpha=0，应保留原像素（不是 8-bit 往返量化后的 base）
    assert np.max(np.abs(out2[y0:y1, x1 - 1] - dirty[y0:y1, x1 - 1])) < 1e-6
    print("局部保护：全保护区不变、软边正常混合")


def test_scratch_repair():
    """手绘引导线：±10px 内吸附、修复、颗粒重建。"""
    rng = np.random.default_rng(11)
    h, w = 320, 620
    base = np.full((h, w, 3), 0.46, np.float32)
    base += rng.normal(0, 0.018, (h, w, 3)).astype(np.float32)
    base = np.clip(base, 0, 1)
    img = base.copy()
    x0, y0, x1, y1 = 60, 55, 560, 300
    cv2.line(img, (x0, y0), (x1, y1), (0.94, 0.88, 0.72), 3, lineType=cv2.LINE_AA)
    truth = np.zeros((h, w), np.uint8)
    cv2.line(truth, (x0, y0), (x1, y1), 255, 3)

    # 手绘线故意偏离真实划痕约 4px。
    guide = fd.ScratchGuide([
        (x0, y0 + 4),
        (x0 + (x1 - x0) * 0.35, y0 + (y1 - y0) * 0.35 + 4),
        (x0 + (x1 - x0) * 0.70, y0 + (y1 - y0) * 0.70 + 4),
        (x1, y1 + 4),
    ])
    sp = fd.ScratchParams(snap=70, width=4, grain=70, band=10)
    mask, stats = fd.build_scratch_mask(img, [guide], sp)
    coverage = ((mask > 0.1) & (truth > 0)).sum() / max(1, (truth > 0).sum())
    print(f"划线吸附：{stats.count} 条，覆盖率 {coverage:.1%}，蒙版 {stats.mask_px:,} px")
    assert stats.count >= 1
    assert coverage >= 0.72, "划痕吸附没有覆盖真实划痕"

    out, rs = fd.repair_scratch(img, mask, sp)
    assert rs.mask_px > 0
    assert abs(float(out[truth > 0].mean()) - float(base[truth > 0].mean())) < 0.08, \
        "划痕没有被修掉"
    outside = mask == 0
    assert np.array_equal(out[outside], img[outside]), "划痕蒙版外像素被改动"

    # 全保护：划痕修复完全不碰图。
    protect = np.ones((h, w), np.float32)
    kept, rs2 = fd.repair_scratch(img, mask, sp, protect=protect)
    assert np.array_equal(kept, img)
    assert rs2.mask_px == 0

    # 临时覆盖：只改划痕蒙版内，保护层不被永久修改。
    ov = fd.ScratchParams(snap=70, width=4, grain=70, band=10,
                          override_protect=True)
    over, rs3 = fd.repair_scratch(img, mask, ov, protect=protect)
    assert rs3.mask_px > 0
    assert not np.array_equal(over[mask > 0.5], img[mask > 0.5])
    assert np.array_equal(over[mask == 0], img[mask == 0]), \
        "覆盖保护时划痕蒙版外被改动"

    # 16-bit 路径也要能跑，且蒙版外逐位不变。
    out16, _ = fd.repair_scratch(img, mask, sp, bit_depth=16)
    assert np.array_equal(out16[outside], img[outside]), "16-bit 划痕蒙版外被改动"

    # 引导线缩放：预览坐标 → 全分辨率坐标。
    scaled = fd.scale_scratch_guides([guide], 2.0, 3.0)
    assert scaled[0].points[0] == (x0 * 2.0, (y0 + 4) * 3.0)
    print("划线修复：吸附、8/16-bit、保护、坐标缩放正常")


def test_spot_repair():
    """蓝色绝对蒙版：NS+纹理路径、保护、16-bit、蒙版外不变。"""
    rng = np.random.default_rng(21)
    h, w = 260, 420
    img = np.full((h, w, 3), 0.48, np.float32)
    img += rng.normal(0, 0.02, (h, w, 3)).astype(np.float32)
    img = np.clip(img, 0, 1)
    cv2.circle(img, (220, 130), 20, (0.10, 0.06, 0.03), -1, lineType=cv2.LINE_AA)
    mask = np.zeros((h, w), np.float32)
    cv2.circle(mask, (220, 130), 26, 1.0, -1)
    sp = fd.SpotParams(size=60, hardness=60, feather=70, engine="ns")
    out, rs, engine = fd.repair_spot(img, mask, sp)
    assert engine == "ns"
    assert rs.mask_px > 0
    assert abs(float(out[mask > 0.5].mean()) - 0.48) < 0.08, "污点没有被修复"
    assert np.array_equal(out[mask == 0], img[mask == 0]), "污点蒙版外被改动"

    protect = np.ones((h, w), np.float32)
    kept, rs2, _ = fd.repair_spot(img, mask, sp, protect=protect)
    assert np.array_equal(kept, img)
    assert rs2.mask_px == 0

    ov = fd.SpotParams(size=60, hardness=60, feather=70, engine="ns",
                       override_protect=True)
    over, rs3, _ = fd.repair_spot(img, mask, ov, protect=protect)
    assert rs3.mask_px > 0
    assert not np.array_equal(over[mask > 0.5], img[mask > 0.5])
    assert np.array_equal(over[mask == 0], img[mask == 0]), \
        "覆盖保护时污点蒙版外被改动"

    out16, _, _ = fd.repair_spot(img, mask, sp, bit_depth=16)
    assert np.array_equal(out16[mask == 0], img[mask == 0]), "16-bit 污点蒙版外被改动"

    strokes = [fd.SpotStroke([(100.0, 100.0, 20.0, 8.0)])]
    m = fd.rasterize_spot_strokes(strokes, h, w)
    assert m.max() > 0.9 and m[100, 100] > 0.9
    print("污点修复：NS+纹理、保护、16-bit、绝对蒙版正常")


def test_torch_backend_cpu():
    """即使没有 CUDA，也验证 PyTorch 后端代码路径能跑通。"""
    try:
        import torch  # noqa: F401
    except Exception:
        print("未安装 torch，跳过 PyTorch 后端测试")
        return
    rgb = _load_rgb("sample/sample_positive.png")[100:400, 100:400]
    an = fd._analyze_gpu(rgb, 8, device="cpu")
    assert an.gray.shape == rgb.shape[:2]
    assert an.resp.shape == rgb.shape[:2]
    assert an.shape.shape == rgb.shape[:2]
    print("PyTorch 后端代码路径正常（CPU 张量验证）")


if __name__ == "__main__":
    test_detection_and_clean()
    test_outside_mask_exact_8bit()
    test_outside_mask_exact_16bit()
    test_gray_output()
    test_protect_mask()
    test_scratch_repair()
    test_spot_repair()
    test_torch_backend_cpu()
    print("全部通过。")
