#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Download the LaMa TorchScript weights used by the spot-repair brush.

The weights are intentionally not stored in this repository. They are large
(~205 MB) and have their own upstream license. The download is optional: if
the file is absent, the app automatically falls back to OpenCV NS + texture.

Usage:
    python download_lama.py
    python download_lama.py --force
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request

MODEL_URLS = (
    "https://huggingface.co/okaris/simple-lama/resolve/main/big-lama.pt",
    "https://hf-mirror.com/okaris/simple-lama/resolve/main/big-lama.pt",
)
SHA256 = "7ba7aa7ac37a4d41fdbbeba3a2af7ead18058552997e3a3cd1a3b2210c9e6b4c"
SIZE = 205_803_670
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "models", "big-lama.pt")


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            buf = f.read(4 * 1024 * 1024)
            if not buf:
                break
            h.update(buf)
    return h.hexdigest()


def _download(url: str, dst: str) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "film-dust-cleaner/1.5"})
    with urllib.request.urlopen(req, timeout=30) as r, open(dst, "wb") as f:
        total = int(r.headers.get("Content-Length", "0"))
        done = 0
        while True:
            buf = r.read(1024 * 1024)
            if not buf:
                break
            f.write(buf)
            done += len(buf)
            if total:
                print(f"\r  {done / 1e6:7.1f} / {total / 1e6:7.1f} MB",
                      end="", flush=True)
    print()


def main() -> int:
    ap = argparse.ArgumentParser(description="Download LaMa weights")
    ap.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    if os.path.exists(OUT) and not args.force:
        size = os.path.getsize(OUT)
        if size == SIZE:
            digest = _sha256(OUT)
            if digest.lower() == SHA256.lower():
                print(f"Already present: {OUT} ({size:,} bytes)")
                print(f"SHA256: {digest}")
                return 0
            print("Existing file has the right size but wrong SHA256; re-downloading.")
        else:
            print(f"Existing file has unexpected size ({size:,}); re-downloading.")

    tmp = OUT + ".part"
    last_error = None
    for url in MODEL_URLS:
        try:
            print(f"Downloading from {url}")
            _download(url, tmp)
            if os.path.getsize(tmp) != SIZE:
                raise RuntimeError(
                    f"size mismatch: {os.path.getsize(tmp):,} != {SIZE:,}")
            digest = _sha256(tmp)
            if digest.lower() != SHA256.lower():
                raise RuntimeError(f"SHA256 mismatch: {digest}")
            os.replace(tmp, OUT)
            print(f"Done: {OUT} ({SIZE:,} bytes)")
            print(f"SHA256: {digest}")
            return 0
        except Exception as exc:
            last_error = exc
            print(f"  failed: {exc}", file=sys.stderr)
            try:
                os.remove(tmp)
            except OSError:
                pass

    print("\nCould not download the model.", file=sys.stderr)
    print(f"Last error: {last_error}", file=sys.stderr)
    print("The app can still run with the NS + texture engine.", file=sys.stderr)
    print("Manual URL:", MODEL_URLS[0], file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
