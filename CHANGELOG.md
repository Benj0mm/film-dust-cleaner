# Changelog

## 1.5.0 — 2026-10-31

First public source release.

- Automatic dust and stain removal with detail protection.
- Manual scratch repair with orange guide, ±10 px top-hat/black-hat ridge
  tracking, automatic endpoint trimming, and grain reconstruction.
- Spot-healing brush with blue absolute mask.
  - LaMa TorchScript backend (optional weights).
  - OpenCV NS + high-frequency texture fallback.
  - No Telea in the spot path.
- Temporary "override green protection" switch for both manual tools.
  - Default off.
  - Only the manual stroke mask overrides protection.
  - The protection layer itself is never modified.
  - Automatic dust removal still respects the protection layer.
- 8-bit / 16-bit preservation.
- Local protection brush and eraser with undo.
- Optional CUDA acceleration; automatic CPU fallback.
- Public open-source packaging: MIT code license, third-party notice,
  install scripts, model downloader, and synthetic samples.

## 1.4.0

- Added LaMa spot-repair brush.
- Added NS + texture fallback.
- Added `models/big-lama.pt` optional download.

## 1.3.0

- Added manual scratch guide repair.
- Added orange guide overlay and scratch parameters.

## 1.2.0

- Stronger dust detection at high sensitivity.
- Large-stain detector.

## 1.1.0

- CUDA analysis backend.
- Local protection mask and soft edge blending.
- 1600 px responsive preview.

## 1.0.0

- Initial local dust cleaner.
