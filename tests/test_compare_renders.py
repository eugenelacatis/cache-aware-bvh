"""Unit tests for tools/compare_renders.py."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from compare_renders import compare_images, read_ppm, run_cli


def write_p6(path: Path, img: np.ndarray) -> None:
    h, w, _ = img.shape
    header = f"P6\n{w} {h}\n255\n".encode("ascii")
    path.write_bytes(header + img.astype(np.uint8).tobytes())


def test_read_ppm_p6_and_p3_roundtrip(tmp_path: Path) -> None:
    img = np.array(
        [
            [[10, 20, 30], [40, 50, 60]],
            [[70, 80, 90], [200, 210, 220]],
        ],
        dtype=np.uint8,
    )
    p6 = tmp_path / "img_p6.ppm"
    write_p6(p6, img)
    assert np.array_equal(read_ppm(p6), img)

    p3 = tmp_path / "img_p3.ppm"
    body = " ".join(str(int(v)) for v in img.flatten())
    p3.write_text(f"P3\n# comment\n2 2\n255\n{body}\n")
    assert np.array_equal(read_ppm(p3), img)


def test_compare_images_exact_match() -> None:
    img = np.full((16, 24, 3), 120, dtype=np.uint8)
    metrics, diff = compare_images("Dragon", img, img.copy())
    assert metrics.mismatched_pixels == 0
    assert metrics.max_abs_error == 0
    assert metrics.mae == 0.0
    assert metrics.psnr_db is None
    assert int(diff.max()) == 0


def test_compare_images_detects_single_pixel_error() -> None:
    stock = np.zeros((10, 10, 3), dtype=np.uint8)
    compact = stock.copy()
    compact[3, 4] = [10, 0, 0]
    metrics, diff = compare_images("Sponza", stock, compact)
    assert metrics.mismatched_pixels == 1
    assert metrics.total_pixels == 100
    assert metrics.max_abs_error == 10
    assert metrics.psnr_db is not None and metrics.psnr_db > 30.0
    assert int(diff[3, 4, 0]) == 10


def test_cli_generates_figure_and_web_assets(tmp_path: Path) -> None:
    img = np.zeros((32, 48, 3), dtype=np.uint8)
    img[:, :, 1] = 140
    stock_p = tmp_path / "dragon_stock.ppm"
    compact_p = tmp_path / "dragon_sibling.ppm"
    write_p6(stock_p, img)
    write_p6(compact_p, img)

    out_png = tmp_path / "plot5.png"
    web_dir = tmp_path / "web"
    rc = run_cli([
        "--pair", f"Dragon:{stock_p}:{compact_p}",
        "--out", str(out_png),
        "--web-dir", str(web_dir),
        "--require-lossless",
    ])
    assert rc == 0
    assert out_png.exists() and out_png.stat().st_size > 1024
    manifest = json.loads((web_dir / "manifest.json").read_text())
    assert len(manifest) == 1
    assert manifest[0]["mismatched_pixels"] == 0
    assert (web_dir / "dragon_stock.png").exists()
    assert (web_dir / "dragon_compact.png").exists()
    assert (web_dir / "dragon_diff10x.png").exists()


def test_cli_require_lossless_fails_on_diff(tmp_path: Path) -> None:
    a = np.zeros((16, 16, 3), dtype=np.uint8)
    b = a.copy()
    b[0, 0, 0] = 5
    pa, pb = tmp_path / "a.ppm", tmp_path / "b.ppm"
    write_p6(pa, a)
    write_p6(pb, b)
    rc = run_cli([
        "--pair", f"Diff:{pa}:{pb}",
        "--out", str(tmp_path / "out.png"),
        "--require-lossless",
    ])
    assert rc == 1
