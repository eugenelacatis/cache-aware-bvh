#!/usr/bin/env python3
"""Compare stock vs. compacted BVH renders (PPM/PNG) and generate report + web figures."""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import asdict, dataclass, replace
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

    stock_bytes: int | None = None
    compact_bytes: int | None = None
    hit_pixels: int | None = None


def with_render_stats(metrics: RenderMetrics, stock: Path, compact: Path) -> RenderMetrics:
    """Read the two sidecars produced by bvhrender --stats."""
    a, b = (json.loads(path.with_suffix(".json").read_text()) for path in (stock, compact))
    if not 0 < a["hits"] == b["hits"] <= metrics.total_pixels:
        raise ValueError(f"{metrics.label} needs matching, nonzero geometry hit counts")
    if min(a["tree_bytes"], b["tree_bytes"]) <= 0:
        raise ValueError(f"{metrics.label} has an invalid BVH footprint")
    return replace(metrics, stock_bytes=a["tree_bytes"], compact_bytes=b["tree_bytes"], hit_pixels=a["hits"])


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


def parse_pair_spec(spec: str, flag: str = "--pair") -> tuple[str, Path, Path]:
    parts = spec.split(":")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"invalid {flag} '{spec}'; expected LABEL:STOCK_PATH:COMPACT_PATH")
    return parts[0].strip(), Path(parts[1]), Path(parts[2])


def load_heat_pair(stock_path: Path, compact_path: Path, metrics: RenderMetrics) -> dict:
    """Read two bvhrender --mode sectors heatmaps and their --stats sidecars for one scene."""
    images = [load_image(path) for path in (stock_path, compact_path)]
    stats = [json.loads(path.with_suffix(".json").read_text()) for path in (stock_path, compact_path)]
    if any(image.shape != (metrics.height, metrics.width, 3) for image in images):
        raise ValueError(f"{metrics.label} heatmaps must match the render size")
    hits = {s["hits"] for s in stats}
    if len(hits) != 1 or (metrics.hit_pixels is not None and hits != {metrics.hit_pixels}):
        raise ValueError(f"{metrics.label} heatmaps must hit the same pixels as the renders")
    if stats[0]["scale_max"] != stats[1]["scale_max"]:
        raise ValueError(f"{metrics.label} heatmaps need one color scale")
    return {
        "images": images,
        "fields": {
            "stock_sectors_per_pixel": round(stats[0]["total"] / metrics.total_pixels, 2),
            "compact_sectors_per_pixel": round(stats[1]["total"] / metrics.total_pixels, 2),
            "sectors_scale_max": stats[0]["scale_max"],
        },
    }


def write_comparison_figure(
    pairs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, RenderMetrics]],
    out_path: Path,
    gain: int,
) -> None:
    rows = len(pairs)
    height = 1.35 + 3.38 * rows
    fig = plt.figure(figsize=(14, height), facecolor="white")
    ink = "#15283B"
    exact = all(m.mismatched_pixels == 0 for *_, m in pairs)
    title = "Stock and compact renders match pixel for pixel" if exact else "Pixel differences between BVH layouts"
    fig.text(.03, 1 - .4 / height, title, fontsize=20, weight="bold", color=ink)
    fig.text(.03, 1 - .72 / height,
             "Closest-hit shading with identical camera rays per pair. Black indicates zero error in all RGB channels.",
             fontsize=11, color="#41566C")
    columns = ("Stock MSAH4", "Compact + Sibling Prepared", f"{gain}× absolute RGB difference")
    width = .306
    for col, title in enumerate(columns):
        fig.text(.03 + col * .317, 1 - 1.17 / height, title, weight="bold", fontsize=13, color=ink)
    for row, (label, stock, compact, diff_amp, metrics) in enumerate(pairs):
        bottom = 1 - (3.73 + row * 3.38) / height
        for col, image in enumerate((stock, compact, diff_amp)):
            ax = fig.add_axes([.03 + col * .317, bottom, width, 2.41 / height])
            ax.imshow(image)
            ax.set_axis_off()
        y = bottom - .29 / height
        fig.text(.03, y, f"{label}   ·   {metrics.width} × {metrics.height}", weight="bold", color=ink, fontsize=11)
        if metrics.stock_bytes and metrics.compact_bytes:
            saved = 100 * (1 - metrics.compact_bytes / metrics.stock_bytes)
            fig.text(.347, y, f"BVH   {metrics.stock_bytes / 2**20:.2f} → {metrics.compact_bytes / 2**20:.2f} MiB"
                     f"   ({-saved:+.1f}%)", color=ink, fontsize=11)
        psnr = "∞" if metrics.psnr_db is None else f"{metrics.psnr_db:.2f} dB"
        fig.text(.664, y, f"{metrics.mismatched_pixels:,} pixel mismatches   ·   PSNR {psnr}",
                 fontsize=11, weight="bold", color="#00765D" if not metrics.mismatched_pixels else "#AD3025")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


# Same color stops as heatColor() in src/tools/bvhrender_main.cpp.
HEAT_STOPS = ((12, 18, 28), (56, 43, 111), (144, 51, 118), (224, 100, 71), (255, 230, 139))


def write_heat_figure(label: str, heat: dict, out_path: Path) -> None:
    """One row of stock and compact sector heatmaps with a shared byte scale."""
    from matplotlib.colors import LinearSegmentedColormap, Normalize

    stock, compact = heat["images"]
    fields = heat["fields"]
    max_bytes = fields["sectors_scale_max"] * 32
    aspect = stock.shape[0] / stock.shape[1]
    width, gap, left = .455, .03, .03
    height = 1.0 + 14 * width * aspect + 1.35
    fig = plt.figure(figsize=(14, height), facecolor="white")
    ink = "#15283B"
    columns = (("Stock MSAH4", stock, fields["stock_sectors_per_pixel"]),
               ("Compact + Sibling Prepared", compact, fields["compact_sectors_per_pixel"]))
    image_bottom = 1.35 / height
    image_height = 14 * width * aspect / height
    for col, (title, image, sectors) in enumerate(columns):
        x = left + col * (width + gap)
        fig.text(x, 1 - .42 / height, title, weight="bold", fontsize=13, color=ink)
        fig.text(x, 1 - .74 / height, f"{label}: {sectors * 32:,.0f} bytes per pixel on average",
                 fontsize=11, color="#41566C")
        ax = fig.add_axes([x, image_bottom, width, image_height])
        ax.imshow(image)
        ax.set_axis_off()
    cmap = LinearSegmentedColormap.from_list("sectors", [tuple(c / 255 for c in s) for s in HEAT_STOPS])
    bar = fig.add_axes([left, .8 / height, 2 * width + gap, .16 / height])
    colorbar = fig.colorbar(plt.cm.ScalarMappable(norm=Normalize(0, max_bytes), cmap=cmap),
                            cax=bar, orientation="horizontal")
    ticks = np.linspace(0, max_bytes, 5)
    colorbar.set_ticks(ticks)
    colorbar.set_ticklabels([f"{v:,.0f}" for v in ticks[:-1]] + [f"{max_bytes:,} or more"])
    colorbar.ax.get_xticklabels()[-1].set_horizontalalignment("right")
    colorbar.set_label("Tree bytes requested per pixel (32-byte sectors, before caching)", color=ink, fontsize=11)
    colorbar.outline.set_visible(False)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)


def export_web_assets(
    pairs: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, RenderMetrics]],
    web_dir: Path,
    gain: int,
    heat: dict[str, dict] | None = None,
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
        if heat and label in heat:
            names = (f"{slug}_stock_sectors.png", f"{slug}_compact_sectors.png")
            for name, image in zip(names, heat[label]["images"]):
                plt.imsave(web_dir / name, image)
            entry.update(heat[label]["fields"], stock_sectors_image=names[0], compact_sectors_image=names[1])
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
    parser.add_argument("--render-stats", action="store_true",
                        help="Read bvhrender JSON files next to each image and validate geometry hits")
    parser.add_argument(
        "--heat",
        action="append",
        default=[],
        help="Memory heatmap pair LABEL:STOCK_PATH:COMPACT_PATH from bvhrender --mode sectors --stats "
             "(repeatable, needs --web-dir)",
    )
    parser.add_argument(
        "--heat-figure",
        default=None,
        help="LABEL:PATH to also write that --heat scene as a one-row report figure",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)
    if args.gain < 1:
        parser.error("--gain must be >= 1")
    if args.heat and args.web_dir is None:
        parser.error("--heat needs --web-dir")

    rendered: list[tuple[str, np.ndarray, np.ndarray, np.ndarray, RenderMetrics]] = []
    any_mismatch = False
    for spec in args.pair:
        label, stock_path, compact_path = parse_pair_spec(spec)
        stock = load_image(stock_path)
        compact = load_image(compact_path)
        metrics, diff = compare_images(label, stock, compact)
        if args.render_stats:
            metrics = with_render_stats(metrics, stock_path, compact_path)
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

    if args.require_lossless and any_mismatch:
        return 1

    by_label = {label: metrics for label, *_, metrics in rendered}
    heat = {}
    for spec in args.heat:
        label, stock_path, compact_path = parse_pair_spec(spec, "--heat")
        if label not in by_label:
            raise ValueError(f"--heat label {label!r} has no matching --pair")
        heat[label] = load_heat_pair(stock_path, compact_path, by_label[label])
    if args.heat_figure:
        figure_label, _, figure_path = args.heat_figure.partition(":")
        if figure_label not in heat or not figure_path:
            raise ValueError(f"--heat-figure needs LABEL:PATH with a --heat label, got {args.heat_figure!r}")

    write_comparison_figure(rendered, args.out, args.gain)
    print(f"Wrote {args.out}")
    if args.web_dir is not None:
        manifest_path = export_web_assets(rendered, args.web_dir, args.gain, heat)
        print(f"Wrote web assets and {manifest_path}")
    if args.heat_figure:
        write_heat_figure(figure_label, heat[figure_label], Path(figure_path))
        print(f"Wrote {figure_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
