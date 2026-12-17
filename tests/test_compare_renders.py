"""Unit tests for tools/compare_renders.py."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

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
    assert not (tmp_path / "out.png").exists()


@pytest.mark.parametrize("hits", [(0, 0), (1, 2)])
def test_render_stats_reject_empty_or_inconsistent_views(tmp_path, hits):
    args = []
    for name, count in zip(("stock", "prepared"), hits):
        path = tmp_path / f"{name}.ppm"
        write_p6(path, np.zeros((2, 2, 3), dtype=np.uint8))
        path.with_suffix(".json").write_text(json.dumps({"tree_bytes": 256, "hits": count}))
        args.append(str(path))
    with pytest.raises(ValueError, match="geometry hit counts"):
        run_cli(["--pair", "View:" + ":".join(args), "--render-stats", "--out", str(tmp_path / "out.png")])


@pytest.mark.parametrize("mesh", ["bistro", "bistro_exterior"])
def test_render_script_prepared_layout_and_bistro_selection(tmp_path, mesh):
    root = Path(__file__).resolve().parents[1]
    binaries = Path(os.environ.get("CABVH_BIN", root / "build")).resolve()
    for tool in ("bvhbuild", "bvhrender"):
        if not (binaries / tool).is_file():
            pytest.skip(f"Build {tool} or set CABVH_BIN to run the renderer integration test")
        (tmp_path / tool).symlink_to(binaries / tool)

    # Two gridded walls provide shared vertices and visible geometry from all three cameras.
    lines = []
    for axis in (0, 2):
        for i in range(9):
            for j in range(9):
                point = [i, j]
                point.insert(axis, 8)
                lines.append("v " + " ".join(map(str, point)))
        for i in range(8):
            for j in range(8):
                a = (81 if axis else 0) + 9 * i + j + 1
                lines.append(f"f {a} {a+1} {a+9}")
                if (i + j) % 3:
                    lines.append(f"f {a+1} {a+10} {a+9}")
    for name in ("dragon", "sponza", mesh):
        (tmp_path / f"{name}.obj").write_text("\n".join(lines) + "\n")
    if mesh == "bistro_exterior":
        (tmp_path / "bistro.obj").write_text("# prefer the exterior mesh when both exist")

    web = tmp_path / "web"
    env = dict(os.environ, MESH_DIR=str(tmp_path), WEB_DIR=str(web), OUT_FIG=str(tmp_path / "figure.png"),
               HEAT_FIG=str(tmp_path / "heat.png"), WIDTH="96", HEIGHT="54")
    subprocess.run([root / "scripts/render_visual_comparison.sh", tmp_path], env=env, check=True)
    entries = json.loads((web / "manifest.json").read_text())
    assert [e["slug"] for e in entries] == ["dragon", "sponza", "bistro"]
    assert (tmp_path / "heat.png").is_file()
    for e in entries:
        assert e["hit_pixels"] > 0 and e["stock_bytes"] > e["compact_bytes"] > 0
        assert e["mismatched_pixels"] == 0 and e["psnr_db"] is None
        assert (web / e["stock_image"]).read_bytes() == (web / e["compact_image"]).read_bytes()
        assert 0 < e["compact_sectors_per_pixel"] < e["stock_sectors_per_pixel"]
        assert e["sectors_scale_max"] == (128 if e["slug"] == "dragon" else 256)
        assert (web / e["stock_sectors_image"]).is_file() and (web / e["compact_sectors_image"]).is_file()


def test_bvhrender_places_camera_from_scene_fractions(tmp_path):
    from cabvh import read_rays

    root = Path(__file__).resolve().parents[1]
    binaries = Path(os.environ.get("CABVH_BIN", root / "build")).resolve()
    for tool in ("bvhbuild", "bvhrender"):
        if not (binaries / tool).is_file():
            pytest.skip(f"Build {tool} or set CABVH_BIN to run the renderer camera test")
    obj = tmp_path / "scene.obj"
    obj.write_text("v -1 -1 0\nv 1 -1 0\nv 0 1 0\nv -0.1 -0.1 1\nv 0.1 -0.1 1\nv 0 0.1 1\nf 1 2 3\nf 4 5 6\n")
    tree = tmp_path / "tree.bvh"
    subprocess.run([binaries / "bvhbuild", obj, tree, "--kind", "sah2"], check=True)

    rays, stats = tmp_path / "camera.rays", tmp_path / "stats.json"
    base = [binaries / "bvhrender", tree, tmp_path / "image.ppm", "--width", "5", "--height", "3"]
    subprocess.run(base + ["--export-rays", rays, "--stats", stats,
                           "--eye", "0.5", "0.5", "3", "--target", "0.5", "0.5", "0"], check=True)
    camera = read_rays(rays).rays
    np.testing.assert_allclose(camera["org"][7], [0, 0, 3])
    np.testing.assert_allclose(camera["dir"][7], [0, 0, -1], atol=1e-6)
    assert json.loads(stats.read_text())["hits"] > 0

    for extra, message in [(["--eye", "0", "0", "0"], "must be given together"),
                           (["--eye", "0", "0", "0", "--target", "1", "1", "1", "--orbit", "0", "0"], "choose one of"),
                           (["--eye", "0", "0", "0", "--target", "0", "0", "0"], "must differ"),
                           (["--eye", "0", "x", "0", "--target", "1", "1", "1"], "three finite numbers")]:
        result = subprocess.run(base + extra, capture_output=True, text=True)
        assert result.returncode != 0 and message in result.stderr


def test_heat_pairs_need_web_dir_matching_label_and_hits(tmp_path):
    def image(name, hits, total=100):
        path = tmp_path / f"{name}.ppm"
        write_p6(path, np.zeros((2, 2, 3), dtype=np.uint8))
        path.with_suffix(".json").write_text(
            json.dumps({"tree_bytes": 256, "hits": hits, "total": total, "scale_max": 256}))
        return str(path)

    pair = ["--pair", f"View:{image('s', 4)}:{image('c', 4)}", "--render-stats", "--out", str(tmp_path / "out.png")]
    web = ["--web-dir", str(tmp_path / "web")]
    with pytest.raises(SystemExit):
        run_cli(pair + ["--heat", f"View:{image('hs', 4)}:{image('hc', 4)}"])
    with pytest.raises(ValueError, match="same pixels"):
        run_cli(pair + web + ["--heat", f"View:{image('hs', 4)}:{image('hc', 3)}"])
    with pytest.raises(ValueError, match="no matching --pair"):
        run_cli(pair + web + ["--heat", f"Other:{image('hs', 4)}:{image('hc', 4)}"])
    with pytest.raises(ValueError, match="--heat-figure needs"):
        run_cli(pair + web + ["--heat", f"View:{image('hs', 4)}:{image('hc', 4)}", "--heat-figure", "Other:x.png"])
    figure = tmp_path / "heat.png"
    assert run_cli(pair + web + ["--heat", f"View:{image('hs', 4, 800)}:{image('hc', 4, 400)}",
                                 "--heat-figure", f"View:{figure}"]) == 0
    assert figure.is_file()
    entry = json.loads((tmp_path / "web" / "manifest.json").read_text())[0]
    assert (entry["stock_sectors_per_pixel"], entry["compact_sectors_per_pixel"]) == (200, 100)
    assert (tmp_path / "web" / entry["compact_sectors_image"]).is_file()
