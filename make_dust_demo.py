#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""生成除尘演示图，并验证默认参数的效果。

用法：python make_dust_demo.py
输出：sample/dust_before.png / dust_after.png / dust_mask.png / dust_comparison.png
"""

from __future__ import annotations

import os

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

import film_dust as fd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample")
os.makedirs(OUT, exist_ok=True)


def font(size: int):
    for path in (
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\msyhbd.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
    ):
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def add_synthetic_dust(rgb: np.ndarray, seed: int = 11,
                       n: int = 320) -> tuple[np.ndarray, np.ndarray, list]:
    """在图片上合成大小、明暗不一的灰尘，返回 dirty / truth / objects。"""
    rng = np.random.default_rng(seed)
    h, w = rgb.shape[:2]
    out = rgb.copy()
    truth = np.zeros((h, w), np.uint8)
    objects = []
    for i in range(n):
        bright = rng.random() < 0.58
        r = float(np.clip(rng.lognormal(0.55, 0.45), 0.7, 9.0))
        cx, cy = rng.uniform(3, w - 3), rng.uniform(3, h - 3)
        sigma = max(r / 2.0, 0.42)
        rad = int(np.ceil(sigma * 3.2))
        x0, x1 = max(0, int(cx) - rad), min(w, int(cx) + rad + 1)
        y0, y1 = max(0, int(cy) - rad), min(h, int(cy) + rad + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sigma ** 2)
        a = np.exp(-d2).astype(np.float32)
        a *= 1.0 + 0.10 * np.sin((xx - x0) * 1.7 + (yy - y0) * 1.1 + i)
        a = np.clip(a, 0, 1)
        color = np.array([.97, .97, .96] if bright else [.045, .04, .035], np.float32)
        color = np.clip(color + rng.normal(0, .015, 3), 0, 1).astype(np.float32)
        for c in range(3):
            out[y0:y1, x0:x1, c] = out[y0:y1, x0:x1, c] * (1 - a) + color[c] * a
        core = a > 0.45
        truth[y0:y1, x0:x1][core] = 255
        objects.append(((x0, y0, x1, y1), core))
    # 几根细纤维/毛发
    for _ in range(4):
        x0, y0 = rng.uniform(0, w), rng.uniform(0, h)
        pts = [(x0, y0)]
        ang = rng.uniform(0, 2 * np.pi)
        for _ in range(5):
            ang += rng.normal(0, .35)
            x0 += np.cos(ang) * rng.uniform(4, 12)
            y0 += np.sin(ang) * rng.uniform(4, 12)
            pts.append((x0, y0))
        overlay = np.zeros((h, w), np.uint8)
        for a, b in zip(pts, pts[1:]):
            cv2.line(overlay, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])),
                     255, 1, cv2.LINE_AA)
        d = cv2.GaussianBlur(overlay.astype(np.float32) / 255, (0, 0), .5)
        d = np.clip(d * 1.5, 0, 1)
        for c in range(3):
            out[..., c] = out[..., c] * (1 - d) + 0.03 * d
        truth = np.maximum(truth, (d > .5).astype(np.uint8) * 255)
    return np.clip(out, 0, 1), truth, objects


def main() -> None:
    clean = fd.load_image(os.path.join(OUT, "sample_positive.png")).rgb
    dirty, truth, objs = add_synthetic_dust(clean)
    Image.fromarray((dirty * 255 + .5).astype(np.uint8)).save(
        os.path.join(OUT, "dust_before.png"))

    analysis = fd.analyze_image(dirty, 8)
    params = fd.DustParams()
    mask, ds = fd.detect_dust(analysis, params)
    after, rs = fd.repair_image(dirty, mask, params, 8)
    Image.fromarray((np.clip(after, 0, 1) * 255 + .5).astype(np.uint8)).save(
        os.path.join(OUT, "dust_after.png"))

    ov = dirty.copy()
    m = mask > 0
    ov[m] = ov[m] * .25 + np.array([1.0, .12, .10], np.float32) * .75
    Image.fromarray((np.clip(ov, 0, 1) * 255 + .5).astype(np.uint8)).save(
        os.path.join(OUT, "dust_mask.png"))

    # 1:1 细节对比（左上角文字 + 灰阶）
    box = (60, 25, 760, 400)
    before_c = Image.fromarray((np.clip(dirty, 0, 1) * 255 + .5).astype(np.uint8)).crop(box)
    after_c = Image.fromarray((np.clip(after, 0, 1) * 255 + .5).astype(np.uint8)).crop(box)
    scale = 2
    before_c = before_c.resize((before_c.width * scale, before_c.height * scale),
                               Image.Resampling.NEAREST)
    after_c = after_c.resize((after_c.width * scale, after_c.height * scale),
                             Image.Resampling.NEAREST)
    gap, lab = 16, 52
    comp = Image.new("RGB", (before_c.width * 2 + gap, before_c.height + lab), (18, 19, 22))
    comp.paste(before_c, (0, lab))
    comp.paste(after_c, (before_c.width + gap, lab))
    d = ImageDraw.Draw(comp)
    d.text((14, 12), "BEFORE  ·  灰尘", font=font(24), fill=(255, 168, 120))
    d.text((before_c.width + gap + 14, 12), "AFTER  ·  只修复灰尘像素", font=font(24),
           fill=(120, 210, 255))
    comp.save(os.path.join(OUT, "dust_comparison.png"))

    hit = sum(1 for (x0, y0, x1, y1), core in objs
              if mask[y0:y1, x0:x1][core].any())
    prep = fd.prepare_repair_mask(mask, params.grow)
    changed = int((np.abs(after - dirty).max(axis=2) > 0).sum())
    print(f"灰尘对象：{hit}/{len(objs)} 被检测到")
    print(f"检测 {ds.count} 处，原始蒙版 {ds.mask_px:,} px，实际修复蒙版 {prep.sum():,} px")
    print(f"实际改动像素：{changed:,} / {dirty.shape[0] * dirty.shape[1]:,} "
          f"({changed / (dirty.shape[0] * dirty.shape[1]) * 100:.3f}%)")
    print(f"纹理合成：{rs.textured} 处")
    print(f"已生成：{OUT}")


if __name__ == "__main__":
    main()
