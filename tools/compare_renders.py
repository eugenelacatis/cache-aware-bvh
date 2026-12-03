#!/usr/bin/env python3
"""Compare stock vs. compacted BVH renders (PPM/PNG) and generate report + web figures."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class RenderMetrics:
    label: str
    width: int
    height: int
    total_pixels: int
    mismatched_pixels: int
    mismatch_pct: float
    max_abs_error: int
    mae: float
    psnr_db: float | None  # None represents infinite PSNR (exact match)


def read_ppm(path: Path) -> np.ndarray:
    """Read a binary P6 or ASCII P3 PPM image into an (H, W, 3) uint8 RGB array."""
    raw = path.read_bytes()
    idx = 0
    n = len(raw)

    def next_token() -> bytes:
        nonlocal idx
        while idx < n:
            b = raw[idx]
            if b in b" \t\r\n":
                idx += 1
            elif b == ord("#"):
                while idx < n and raw[idx] != ord("\n"):
                    idx += 1
            else:
                break
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n#":
            idx += 1
        if start == idx:
            raise ValueError(f"{path}: unexpected end of PPM header")
        return raw[start:idx]

    magic = next_token()
    if magic not in (b"P6", b"P3"):
        raise ValueError(f"{path}: unsupported PPM magic {magic!r} (expected P6 or P3)")
    width = int(next_token())
    height = int(next_token())
    maxval = int(next_token())
    if width <= 0 or height <= 0 or maxval != 255:
        raise ValueError(f"{path}: unsupported PPM dimensions ({width}x{height}) or maxval ({maxval})")

    if magic == b"P6":
        if idx >= n or raw[idx] not in b" \t\r\n":
            raise ValueError(f"{path}: missing whitespace delimiter before P6 pixel data")
        idx += 1
        expected = width * height * 3
        payload = raw[idx : idx + expected]
        if len(payload) != expected:
            raise ValueError(f"{path}: truncated P6 payload ({len(payload)} < {expected} bytes)")
        return np.frombuffer(payload, dtype=np.uint8).reshape((height, width, 3)).copy()

    values = np.fromstring(raw[idx:].decode("ascii"), dtype=np.int32, sep=" ")
    if values.size != width * height * 3:
        raise ValueError(f"{path}: truncated P3 payload ({values.size} != {width * height * 3})")
    return np.clip(values, 0, 255).astype(np.uint8).reshape((height, width, 3))


def load_image(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".ppm":
        return read_ppm(path)
    arr = plt.imread(path)
    if arr.dtype != np.uint8:
        arr = np.clip(np.rint(arr * 255.0), 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[2] == 4:
        arr = arr[:, :, :3]
    return arr


def compare_images(label: str, stock: np.ndarray, compact: np.ndarray) -> tuple[RenderMetrics, np.ndarray]:
    if stock.shape != compact.shape:
        raise ValueError(f"{label}: image shapes differ ({stock.shape} vs {compact.shape})")
    if stock.ndim != 3 or stock.shape[2] != 3:
        raise ValueError(f"{label}: expected RGB image (H, W, 3), got {stock.shape}")

    diff = np.abs(stock.astype(np.int16) - compact.astype(np.int16))
    pixel_diff = np.any(diff > 0, axis=2)
    mismatched = int(np.count_nonzero(pixel_diff))
    total = int(stock.shape[0] * stock.shape[1])
    max_err = int(diff.max()) if diff.size else 0
    mae = float(diff.mean()) if diff.size else 0.0
    mse = float(np.mean(diff.astype(np.float64) ** 2)) if diff.size else 0.0
    psnr = None if mse == 0.0 else 10.0 * math.log10((255.0 ** 2) / mse)

    metrics = RenderMetrics(
        label=label,
        width=int(stock.shape[1]),
        height=int(stock.shape[0]),
        total_pixels=total,
        mismatched_pixels=mismatched,
        mismatch_pct=(100.0 * mismatched / total) if total else 0.0,
        max_abs_error=max_err,
        mae=mae,
        psnr_db=psnr,
    )
    return metrics, diff.astype(np.uint8)


def amplified_diff_image(diff: np.ndarray, gain: int) -> np.ndarray:
    return np.clip(diff.astype(np.int32) * gain, 0, 255).astype(np.uint8)


def slugify(label: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", label.lower()).strip("_")
    return slug or "scene"


def parse_pair_spec(spec: str) -> tuple[str, Path, Path]:
    parts = spec.split(":")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"invalid --pair '{spec}'; expected LABEL:STOCK_PATH:COMPACT_PATH")
    return parts[0].strip(), Path(parts[1]), Path(parts[2])


def write_comparison_figure(
    pairs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, RenderMetrics]],
    out_path: Path,
    gain: int,
) -> None:
    rows = len(pairs)
    fig, axes = plt.subplots(rows, 3, figsize=(13.8, 4.15 * rows), squeeze=False)
    fig.patch.set_facecolor("white")

    col_titles = [
        "Stock MSAH4 (128 B Node4 + 48 B Tri)",
        "Compact + Sibling Prepared (64 B Node4 + Indexed fp32)",
        f"{gain}x Amplified Pixel Diff",
    ]

    for row_idx, (label, stock, compact, diff_amp, metrics) in enumerate(pairs):
        imgs = [stock, compact, diff_amp]
        for col_idx, img in enumerate(imgs):
            ax = axes[row_idx, col_idx]
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_edgecolor("#CBD5E1")
                spine.set_linewidth(1.0)
            if row_idx == 0:
                ax.set_title(col_titles[col_idx], fontsize=11.5, fontweight="bold", pad=8)
            if col_idx == 0:
                ax.set_ylabel(label, fontsize=11.5, fontweight="bold", labelpad=8)

        psnr_txt = "inf dB (exact)" if metrics.psnr_db is None else f"{metrics.psnr_db:.2f} dB"
        badge = (
            f"Mismatched pixels: {metrics.mismatched_pixels:,} / {metrics.total_pixels:,} "
            f"({metrics.mismatch_pct:.4f}%)\n"
            f"Max channel error: {metrics.max_abs_error}  |  PSNR: {psnr_txt}"
        )
        badge_bg = "#ECFDF5" if metrics.mismatched_pixels == 0 else "#FEF2F2"
        badge_fg = "#065F46" if metrics.mismatched_pixels == 0 else "#991B1B"
        badge_ec = "#10B981" if metrics.mismatched_pixels == 0 else "#EF4444"
        axes[row_idx, 2].text(
            0.5,
            0.06,
            badge,
            transform=axes[row_idx, 2].transAxes,
            ha="center",
            va="bottom",
            fontsize=9.2,
            fontweight="bold",
            color=badge_fg,
            bbox=dict(boxstyle="round,pad=0.38", facecolor=badge_bg, edgecolor=badge_ec, lw=1.0, alpha=0.94),
        )

    fig.suptitle(
        "Visual Quality Verification: Conservative 8-Bit AABBs + Indexed fp32 Vertices Are Pixel-Lossless",
        fontsize=13.5,
        fontweight="bold",
        y=0.99 if rows > 1 else 0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94 if rows > 1 else 0.91])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def export_web_assets(
    pairs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, RenderMetrics]],
    web_dir: Path,
    gain: int,
) -> Path:
    web_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for label, stock, compact, diff_amp, metrics in pairs:
        slug = slugify(label)
        stock_name = f"{slug}_stock.png"
        compact_name = f"{slug}_compact.png"
        diff_name = f"{slug}_diff{gain}x.png"
        plt.imsave(web_dir / stock_name, stock)
        plt.imsave(web_dir / compact_name, compact)
        plt.imsave(web_dir / diff_name, diff_amp)
        entry = asdict(metrics)
        entry.update({
            "slug": slug,
            "diff_gain": gain,
            "stock_image": stock_name,
            "compact_image": compact_name,
            "diff_image": diff_name,
        })
        manifest.append(entry)
    manifest_path = web_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest_path


def run_cli(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare stock vs. compacted BVH renders.")
    parser.add_argument(
        "--pair",
        action="append",
        required=True,
        help="Comparison pair in the form LABEL:STOCK_PATH:COMPACT_PATH (repeatable)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("docs/plots/plot5_visual_quality_comparison.png"),
        help="Output path for the multi-panel comparison PNG",
    )
    parser.add_argument(
        "--web-dir",
        type=Path,
        default=None,
        help="Optional directory to export standalone PNGs + manifest.json for the web showcase",
    )
    parser.add_argument(
        "--gain",
        type=int,
        default=10,
        help="Amplification factor for the pixel-difference panel (default: 10)",
    )
    parser.add_argument(
        "--require-lossless",
        action="store_true",
        help="Exit with non-zero status if any pixel differs",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.gain < 1:
        parser.error("--gain must be >= 1")

    rendered: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, RenderMetrics]] = []
    any_mismatch = False
    for spec in args.pair:
        label, stock_path, compact_path = parse_pair_spec(spec)
        stock = load_image(stock_path)
        compact = load_image(compact_path)
        metrics, diff = compare_images(label, stock, compact)
        diff_amp = amplified_diff_image(diff, args.gain)
        rendered.append((label, stock, compact, diff_amp, metrics))
        psnr_txt = "inf" if metrics.psnr_db is None else f"{metrics.psnr_db:.2f}"
        print(
            f"[{label}] {metrics.width}x{metrics.height}: "
            f"mismatches={metrics.mismatched_pixels}/{metrics.total_pixels} "
            f"({metrics.mismatch_pct:.4f}%), max_err={metrics.max_abs_error}, "
            f"mae={metrics.mae:.6f}, psnr_db={psnr_txt}"
        )
        if metrics.mismatched_pixels > 0:
            any_mismatch = True

    write_comparison_figure(rendered, args.out, args.gain)
    print(f"Wrote {args.out}")
    if args.web_dir is not None:
        manifest_path = export_web_assets(rendered, args.web_dir, args.gain)
        print(f"Wrote web assets and {manifest_path}")

    return 1 if (args.require_lossless and any_mismatch) else 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
