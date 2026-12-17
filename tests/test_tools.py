"""Tests for tools/validate_tree.py, tools/lru_sim.py and tools/plot_results.py.

Everything runs on synthetic .bvh, .trace and CSV fixtures written into tmp_path,
so no GPU, CUDA build or C++ binaries are needed. Run with: pytest tests/test_tools.py
"""

import csv
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import cabvh  # noqa: E402
import lru_sim  # noqa: E402
import plot_results  # noqa: E402
import validate_tree  # noqa: E402


# ---- Synthetic .bvh writer ----------------------------------------------------

def tri(i):
    """Triangle with id i, spread along x so every triangle has its own box."""
    x = 2.0 * i
    return i, np.array([[x, 0, 0], [x + 1, 0, 0], [x, 1, 0]], dtype=np.float32)


def leaf(tris, p):
    return "leaf", tris, p


def inner(children, p):
    return "node", children, p


def sample_spec(ids=(0, 1, 2, 3, 4, 5)):
    """Root -> [node 1 -> [leaf of 1 tri, leaf of 2 tris], leaf of 3 tris], with P values
    chosen so P(child) <= P(parent) everywhere."""
    t = [tri(i) for i in ids]
    return [inner([leaf([t[0]], 0.4), leaf([t[1], t[2]], 0.1)], 0.5),
            leaf([t[3], t[4], t[5]], 0.25)]


@dataclass
class TreeData:
    nodes: np.ndarray
    tri_bytes: bytearray
    tri_sectors: int
    tri_count: int
    scene_box: np.ndarray
    width: int
    root_p: float = 1.0
    tau: float = float("nan")


def _node_box(rec):
    used = rec["child"] != cabvh.EMPTY_REF
    boxes = rec["box"][used]
    return np.stack([boxes[:, 0].min(axis=0), boxes[:, 1].max(axis=0)])


def build_tree(root_children, width=2):
    node_dtype = cabvh.NODE2 if width == 2 else cabvh.NODE4
    records, blocks, state = [], [], {"sector": 0}

    def emit(children):
        idx = len(records)
        rec = np.zeros((), node_dtype)
        rec["child"][:] = cabvh.EMPTY_REF
        records.append(rec)
        for slot, (kind, content, p) in enumerate(children):
            if kind == "leaf":
                k, sector = len(content), state["sector"]
                state["sector"] += (3 * k + 1) // 2
                blocks.append((sector, content))
                rec["child"][slot] = cabvh.LEAF_BIT | (k << 27) | sector
                verts = np.concatenate([v for _, v in content])
                rec["box"][slot] = np.stack([verts.min(axis=0), verts.max(axis=0)])
            else:
                child = emit(content)
                rec["child"][slot] = child
                rec["box"][slot] = _node_box(records[child])
            rec["p"][slot] = p
        return idx

    emit(root_children)
    tri_bytes = bytearray(state["sector"] * cabvh.SECTOR)
    for sector, tris in blocks:
        for j, (tid, v) in enumerate(tris):
            t = np.zeros((), cabvh.TRIANGLE)
            t["v"], t["id"] = v, tid
            off = sector * cabvh.SECTOR + 48 * j
            tri_bytes[off:off + 48] = t.tobytes()
    nodes = np.concatenate([r.reshape(1) for r in records])
    return TreeData(nodes, tri_bytes, state["sector"], sum(len(c) for _, c in blocks),
                    _node_box(nodes[0]), width)


def write_tree(path, d):
    node_bytes = d.nodes.dtype.itemsize
    tri_off = -(-(128 + len(d.nodes) * node_bytes) // 128) * 128
    h = np.zeros((), cabvh.TREE_HEADER)
    h["magic"], h["version"], h["width"], h["nodeBytes"] = b"CABVHTRE", 1, d.width, node_bytes
    h["nodeCount"], h["triCount"], h["triSectorCount"] = len(d.nodes), d.tri_count, d.tri_sectors
    h["nodeOffset"], h["triOffset"] = 128, tri_off
    h["sceneBox"], h["rootP"], h["treeKind"], h["tau"] = d.scene_box, d.root_p, 255, d.tau
    buf = bytearray(tri_off + d.tri_sectors * cabvh.SECTOR)
    buf[:128] = h.tobytes()
    buf[128:128 + len(d.nodes) * node_bytes] = d.nodes.tobytes()
    buf[tri_off:] = d.tri_bytes
    Path(path).write_bytes(bytes(buf))
    return Path(path)


def write_trace(path, events, rays, mode=0, width=2):
    """events: (ray, firstSector, sectorCount, kind) tuples, already sorted by ray."""
    h = np.zeros((), cabvh.TRACE_HEADER)
    h["magic"], h["version"], h["mode"], h["rayCount"] = b"CABVHTRC", 1, mode, rays
    h["width"], h["eventCount"] = width, len(events)
    ev = np.zeros(len(events), cabvh.EVENT)
    for i, (ray, first, count, kind) in enumerate(events):
        ev[i]["ray"], ev[i]["firstSector"], ev[i]["sectorCount"], ev[i]["kind"] = ray, first, count, kind
    Path(path).write_bytes(h.tobytes() + ev.tobytes())
    return Path(path)


@pytest.fixture
def good_tree(tmp_path):
    return write_tree(tmp_path / "good.bvh", build_tree(sample_spec()))


# ---- validate_tree ------------------------------------------------------------

def test_fixture_is_readable_by_cabvh(good_tree):
    tree = cabvh.read_tree(good_tree)
    assert tree.width == 2 and len(tree.nodes) == 2 and tree.header["triCount"] == 6
    assert np.array_equal(np.sort(tree.triangles()["id"]), np.arange(6))


def test_valid_tree_passes(good_tree, capsys):
    assert validate_tree.main([str(good_tree)]) == 0
    assert "PASS" in capsys.readouterr().out


def test_valid_4_wide_tree_passes(tmp_path, capsys):
    t = [tri(i) for i in range(5)]
    spec = [leaf([t[0]], 0.3), inner([leaf([t[1], t[2]], 0.2), leaf([t[3]], 0.1)], 0.4),
            leaf([t[4]], 0.2)]
    path = write_tree(tmp_path / "w4.bvh", build_tree(spec, width=4))
    assert validate_tree.main([str(path)]) == 0


def test_duplicate_triangle_id_fails(tmp_path, capsys):
    path = write_tree(tmp_path / "dup.bvh", build_tree(sample_spec(ids=(0, 1, 2, 2, 4, 5))))
    assert validate_tree.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "FAIL" in out and "triangle id 2 is duplicated" in out
    # Locations of both copies: leaf scan visits node 0 slot 1 first, then node 1 slot 1.
    assert "node 0 slot 1" in out and "node 1 slot 1" in out
    assert "triangle id 3 is missing" in out


def test_triangle_count_mismatch_fails(tmp_path, capsys):
    d = build_tree(sample_spec())
    d.tri_count = 7  # header claims one more triangle than the leaves hold
    path = write_tree(tmp_path / "count.bvh", d)
    assert validate_tree.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "leaves hold 6 triangles, header triCount is 7" in out
    assert "triangle id 6 is missing" in out


def test_broken_parent_box_fails(tmp_path, capsys):
    d = build_tree(sample_spec())
    d.nodes[0]["box"][0] = np.array([[0, 0, 0], [1, 1, 0]], dtype=np.float32)  # too small for node 1's children
    path = write_tree(tmp_path / "box.bvh", d)
    assert validate_tree.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "[boxes]" in out and "node 1 slot 1: box is outside the box of slot 0 of its parent node 0" in out


def test_leaf_box_missing_vertex_fails(tmp_path, capsys):
    d = build_tree(sample_spec())
    lo, hi = d.nodes[1]["box"][1]
    d.nodes[1]["box"][1] = np.stack([lo, hi - np.array([0.5, 0, 0], dtype=np.float32)])  # clips a vertex of leaf C
    path = write_tree(tmp_path / "leafbox.bvh", d)
    assert validate_tree.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "node 1 slot 1: leaf box does not contain the vertices of triangle id 2" in out


def test_scene_box_violation_fails(tmp_path, capsys):
    d = build_tree(sample_spec())
    d.scene_box = d.scene_box * 0.5
    path = write_tree(tmp_path / "scene.bvh", d)
    assert validate_tree.main([str(path)]) == 1
    assert "outside header sceneBox" in capsys.readouterr().out


def test_box_tolerance_is_1e_minus_5(tmp_path):
    d = build_tree(sample_spec())
    d.nodes[0]["box"][1, 1] += np.float32(5e-6)  # leaf A box grows: parent is still fine, leaf still contains
    d.scene_box[0] -= np.float32(0)               # unchanged
    ok = write_tree(tmp_path / "ok.bvh", d)
    assert validate_tree.main([str(ok)]) == 0
    d2 = build_tree(sample_spec())
    d2.scene_box = d2.scene_box.copy()
    d2.scene_box[1] -= np.float32(1e-3)           # shrinks sceneBox well past tolerance
    assert validate_tree.main([str(write_tree(tmp_path / "bad.bvh", d2))]) == 1


def test_t3_violation_at_non_root_node_fails(tmp_path, capsys):
    d = build_tree(sample_spec())
    d.nodes[1]["p"][0] = 0.9  # leaf B: P 0.9 > P(node 1) = 0.5
    path = write_tree(tmp_path / "t3.bvh", d)
    assert validate_tree.main([str(path)]) == 1
    out = capsys.readouterr().out
    assert "[T3]" in out and "node 1 slot 0" in out and "parent p=0.5" in out


def test_t3_violation_under_root_uses_root_p(tmp_path, capsys):
    d = build_tree(sample_spec())
    d.root_p = 0.2  # children of the root now have P above rootP
    path = write_tree(tmp_path / "t3root.bvh", d)
    assert validate_tree.main([str(path)]) == 1
    assert "node 0 slot 0" in capsys.readouterr().out


def test_t3_tolerance(tmp_path):
    d = build_tree(sample_spec())
    d.nodes[1]["p"][0] = np.float32(0.5) + np.float32(5e-7)  # within 1e-6 of parent p
    assert validate_tree.main([str(write_tree(tmp_path / "tol.bvh", d))]) == 0


def test_multiple_files_and_unreadable_file(tmp_path, good_tree, capsys):
    bad = tmp_path / "bad.bvh"
    bad.write_bytes(b"not a tree")
    assert validate_tree.main([str(good_tree), str(bad)]) == 1
    out = capsys.readouterr().out
    assert "PASS" in out and "FAIL" in out and "1/2 files passed" in out
    assert validate_tree.main([str(tmp_path / "missing.bvh")]) == 1


# ---- lru_sim ------------------------------------------------------------------

def arr(xs, dtype=np.uint32):
    return np.array(xs, dtype=dtype)


def test_lru_hand_computed_single_sectors():
    # 1 2 3 1 2 3 4 1 with 3 sectors: three cold misses, 4 evicts 1, then 1 misses again.
    first, count = arr([1, 2, 3, 1, 2, 3, 4, 1]), arr([1] * 8, np.uint16)
    assert lru_sim.lru_misses(first, count, 3) == 5
    assert lru_sim.lru_misses(first, count, 4) == 4   # only the four cold misses
    assert lru_sim.lru_misses(first, count, 1) == 8   # nothing repeats back to back


def test_lru_expands_multi_sector_events():
    # Sectors 10..13 touched three times in a row = 12 accesses.
    first, count = arr([10, 10, 10]), arr([4, 4, 4], np.uint16)
    assert lru_sim.lru_misses(first, count, 4) == 4    # cold misses only
    assert lru_sim.lru_misses(first, count, 3) == 12   # a 4-cycle thrashes a 3-entry LRU


def test_lru_chunking_does_not_change_result():
    rng = np.random.default_rng(1)
    first, count = rng.integers(0, 50, 500).astype(np.uint32), rng.integers(1, 5, 500).astype(np.uint16)
    assert lru_sim.lru_misses(first, count, 8, chunk=7) == lru_sim.lru_misses(first, count, 8)


def test_a0_hand_computed():
    a0 = lru_sim.A0(arr([1, 2, 3, 1, 2, 3, 4, 1]), arr([1] * 8, np.uint16))
    # visits: sector 1 x3, 2 x2, 3 x2, 4 x1
    assert a0.total == 8 and a0.distinct == 4
    assert [a0.misses(c) for c in (0, 1, 2, 3, 4, 99)] == [8, 5, 3, 1, 0, 0]


def test_a0_counts_every_sector_of_multi_sector_events():
    a0 = lru_sim.A0(arr([10, 12]), arr([4, 2], np.uint16))   # 10..13 and 12..13
    assert a0.total == 6 and a0.distinct == 4
    assert a0.misses(2) == 2   # pin the two sectors visited twice (12, 13)


def test_t7_check_boundaries():
    # k = 32, h = 16: ceiling = 32/17 * (F_A0(15) + 15) + 16.
    assert lru_sim.t7_ceiling(36, 32, 16) == pytest.approx(112.0)
    assert lru_sim.t7_holds(99, 36, 32, 16)
    assert lru_sim.t7_holds(112, 36, 32, 16)
    assert not lru_sim.t7_holds(113, 36, 32, 16)   # just past the ceiling
    assert not lru_sim.t7_holds(100, 10, 32, 16)   # ceiling is 63.1


def test_t7_passes_on_three_sector_cycle(tmp_path, good_tree):
    """Regression: the old ceiling, k/(k-h+1) * F_A0(h) + h, wrongly failed this trace.

    Two-sector cache (h = 1), sectors a b c repeated 10 times. LRU misses all 30
    accesses. A0 with one pinned sector misses 20, so the old ceiling was 21.
    """
    trace = write_trace(tmp_path / "cycle.trace", [(i // 3, 1000 + i % 3, 1, 1) for i in range(30)], rays=10)
    out_csv = tmp_path / "out.csv"
    two_sectors = repr(64 / 2**20)
    assert lru_sim.main([str(good_tree), str(trace), "--capacities-mb", two_sectors, "--csv", str(out_csv)]) == 0
    (row,) = list(csv.DictReader(open(out_csv)))
    assert int(row["capacity_sectors"]) == 2 and int(row["half_sectors"]) == 1
    assert int(row["lru_misses"]) == 30 and int(row["a0_misses_h"]) == 20
    assert 30 > 2 / 2 * 20 + 1                     # the old check fails
    assert float(row["t7_bound"]) == pytest.approx(31.0) and row["t7_pass"] == "1"


def test_t7_one_sector_cache_uses_h_of_one(tmp_path, good_tree):
    trace = write_trace(tmp_path / "one.trace", [(0, 1000 + i % 2, 1, 1) for i in range(10)], rays=1)
    _, (row,), _, _ = lru_sim.run(str(good_tree), str(trace), [32 / 2**20])
    assert row["capacity_sectors"] == 1 and row["half_sectors"] == 1
    assert row["lru_misses"] == 10 and row["t7_bound"] == pytest.approx(11.0) and row["t7_pass"]


def thrash_trace(tmp_path):
    """33 distinct sectors, 3 passes, one ray per pass. With 32 sectors LRU always misses."""
    events = [(i // 33, 1000 + i % 33, 1, 1) for i in range(99)]
    return write_trace(tmp_path / "thrash.trace", events, rays=3)


KIB = "0.0009765625"   # 1 KiB = 32 sectors, exactly representable


def test_cli_matches_hand_computed_counts(tmp_path, good_tree, capsys):
    trace, out_csv = thrash_trace(tmp_path), tmp_path / "out.csv"
    rc = lru_sim.main([str(good_tree), str(trace), "--capacities-mb", KIB, "--tau", "0.3", "--csv", str(out_csv)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "T7" in out and "PASS" in out

    (row,) = list(csv.DictReader(open(out_csv)))
    assert int(row["capacity_sectors"]) == 32 and int(row["half_sectors"]) == 16
    assert int(row["lru_misses"]) == 99 and float(row["lru_misses_per_ray"]) == pytest.approx(33.0)
    assert int(row["a0_misses_c"]) == 3        # pin 32 of 33 sectors (3 visits each), miss the last one
    assert int(row["a0_misses_h"]) == 51       # pin 16 sectors, 99 - 48
    # F_A0(15) = 99 - 45 = 54, so the ceiling is 32/17 * (54 + 15) + 16.
    assert float(row["t7_bound"]) == pytest.approx(32 / 17 * 69 + 16) and row["t7_pass"] == "1"
    assert int(row["sector_accesses"]) == 99 and int(row["distinct_sectors"]) == 33


def test_default_capacities_are_4_and_48_mb(tmp_path, good_tree):
    trace, out_csv = thrash_trace(tmp_path), tmp_path / "out.csv"
    assert lru_sim.main([str(good_tree), str(trace), "--csv", str(out_csv)]) == 0
    rows = list(csv.DictReader(open(out_csv)))
    assert [int(r["capacity_sectors"]) for r in rows] == [4 * 2**20 // 32, 48 * 2**20 // 32]
    assert all(int(r["lru_misses"]) == 33 for r in rows)   # everything fits: cold misses only


def test_csv_is_appended_with_one_header(tmp_path, good_tree):
    trace, out_csv = thrash_trace(tmp_path), tmp_path / "out.csv"
    args = [str(good_tree), str(trace), "--capacities-mb", f"{KIB},1", "--csv", str(out_csv)]
    lru_sim.main(args)
    lru_sim.main(args)
    lines = out_csv.read_text().splitlines()
    assert len(lines) == 1 + 4 and sum(l.startswith("tree,") for l in lines) == 1


def test_emem_matches_hand_computation(good_tree):
    tree = cabvh.read_tree(good_tree)
    # Sectors: node 2 each (width 2); leaves ceil(3k/2): 5 (3 tris), 2 (1 tri), 3 (2 tris).
    # P: root 1 (rootP), node 1 0.5, leaf A 0.25, leaf B 0.4, leaf C 0.1.
    # tau 0.3: 2*0.3 + 2*0.3 + 5*0.25 + 2*0.3 + 3*0.1 = 3.35.
    assert lru_sim.emem(tree, 0.3) == pytest.approx(3.35)
    # tau above every P: E_mem is MSAH in sectors = sum s * P.
    assert lru_sim.emem(tree, 10.0) == pytest.approx(2 * 1 + 2 * 0.5 + 5 * 0.25 + 2 * 0.4 + 3 * 0.1)
    # tau 0: nothing is fetched from DRAM-cost point of view.
    assert lru_sim.emem(tree, 0.0) == 0.0


def test_emem_on_4_wide_tree_uses_4_sector_nodes(tmp_path):
    t = [tri(i) for i in range(3)]
    d = build_tree([leaf([t[0]], 0.5), leaf([t[1], t[2]], 0.25)], width=4)
    tree = cabvh.read_tree(write_tree(tmp_path / "w4.bvh", d))
    assert lru_sim.emem(tree, 10.0) == pytest.approx(4 * 1.0 + 2 * 0.5 + 3 * 0.25)


def test_tau_falls_back_to_header_and_is_skipped_when_unknown(tmp_path, good_tree, capsys):
    trace = thrash_trace(tmp_path)
    d = build_tree(sample_spec())
    d.tau = 0.3
    with_tau = write_tree(tmp_path / "tau.bvh", d)
    out_csv = tmp_path / "out.csv"
    assert lru_sim.main([str(with_tau), str(trace), "--capacities-mb", KIB, "--csv", str(out_csv)]) == 0
    assert "E_mem(T, tau=0.3) = 3.350000" in capsys.readouterr().out
    assert float(list(csv.DictReader(open(out_csv)))[0]["emem_sectors"]) == pytest.approx(3.35)

    # Header tau is NaN and no --tau: E_mem is reported as not computed.
    assert lru_sim.main([str(good_tree), str(trace), "--capacities-mb", KIB]) == 0
    assert "E_mem: not computed" in capsys.readouterr().out
    # --tau overrides the header.
    assert lru_sim.main([str(with_tau), str(trace), "--capacities-mb", KIB, "--tau", "10"]) == 0
    assert f"{2 + 1 + 1.25 + 0.8 + 0.3:.6f}" in capsys.readouterr().out


def test_t7_holds_for_lru_on_random_traces(tmp_path, good_tree):
    """The T7 ceiling is a theorem, so a correct simulator never violates it."""
    rng = np.random.default_rng(5)
    for trial in range(5):
        n = 3000
        sectors = rng.zipf(1.4, n) % 400 + 100
        events = [(i // 30, int(s), 1 + int(s) % 4, 0) for i, s in enumerate(sectors)]
        trace = write_trace(tmp_path / f"r{trial}.trace", events, rays=n // 30)
        assert lru_sim.main([str(good_tree), str(trace), "--capacities-mb", "0.001,0.002,0.004"]) == 0


def test_bad_inputs_return_nonzero(tmp_path, good_tree, capsys):
    assert lru_sim.main([str(good_tree), str(tmp_path / "missing.trace")]) == 1
    assert "error:" in capsys.readouterr().err
    trace = thrash_trace(tmp_path)
    assert lru_sim.main([str(good_tree), str(trace), "--capacities-mb", "0.00001"]) == 1   # under one sector


# ---- plot_results -------------------------------------------------------------

TREE_COLS = ("scene,kind,p_source,tau,eval_tau,width,tris,nodes,leaves,tri_sectors,total_sectors,total_bytes,"
             "bytes_per_tri,max_depth,mean_leaf_tris,max_leaf_tris,hist1,hist2,hist3,hist4,t5_eligible,"
             "t5_satisfied,sah_cost,msah_sectors,emem_sectors,uncached_sectors,cached_sectors").split(",")
TIMING_COLS = ("gpu_name,l2_bytes,scene,tree_path,kind,p_source,tau,width,tris,nodes,tree_bytes,ray_kind,mode,"
               "rays,warmup,iters,mean_ms,min_ms,std_ms,mrays_per_s,boxes_per_ray,tris_tested_per_ray,"
               "mismatches").split(",")
NCU_COLS = "scene,tree_tag,ray_kind,mode,metric_name,metric_unit,metric_value".split(",")

NAN, INF = float("nan"), float("inf")
MOCK_TREES = [("sah2", "surface_area", NAN, 60), ("sah4", "surface_area", NAN, 40),
              ("msah4", "surface_area", INF, 38),
              ("mem4", "surface_area", 0.1, 37), ("mem4", "surface_area", 0.01, 33),
              ("mem4", "surface_area", 0.001, 35),
              ("mem4", "measured", 0.01, 31), ("mem4", "measured", 0.001, 34)]
MOCK_SCENES = {"scene_a": 1.0, "scene_b": 3.0}
MOCK_WORKLOADS = [("bounce", "closest"), ("isotropic", "all")]
RAYS = 1_000_000


def write_rows(path, cols, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, 0) for c in cols})


def write_mock_gpu(root, name, l2_bytes, ncu="rows", seed=0):
    """Mock results/<name>/ in which DRAM bytes per ray track emem_sectors * 32 closely."""
    d = Path(root) / name
    d.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    tree_rows, timing_rows, ncu_rows = [], [], []
    for scene, scale in MOCK_SCENES.items():
        for kind, src, tau, emem in MOCK_TREES:
            tag = plot_results.tree_tag(kind, src, tau)
            tree_rows.append({"scene": scene, "kind": kind, "p_source": src, "tau": tau,
                              "emem_sectors": emem * scale})
            for ray_kind, mode in MOCK_WORKLOADS:
                noise = 1 + 0.01 * rng.standard_normal()
                timing_rows.append({
                    "gpu_name": name, "l2_bytes": l2_bytes, "scene": scene, "kind": kind, "p_source": src,
                    "tau": tau, "tree_bytes": 2_000_000 * scale * (1.3 if kind == "sah4" else 1.0),
                    "ray_kind": ray_kind, "mode": mode, "rays": RAYS,
                    "mrays_per_s": 2000 / (emem * scale) * noise})
                per_ray_bytes = emem * scale * 32 * noise
                for metric, unit, value in (
                        ("dram__bytes_read.sum", "Mbyte", per_ray_bytes * RAYS / 1e6),
                        ("dram__sectors_read.sum", "sector", 12345)):
                    ncu_rows.append({"scene": scene, "tree_tag": tag, "ray_kind": ray_kind, "mode": mode,
                                     "metric_name": metric, "metric_unit": unit, "metric_value": value})
    write_rows(d / "tree_metrics.csv", TREE_COLS, tree_rows)
    write_rows(d / "gpu_timing.csv", TIMING_COLS, timing_rows)
    if ncu == "rows":
        write_rows(d / "ncu_metrics.csv", NCU_COLS, ncu_rows)
    elif ncu == "header_only":
        write_rows(d / "ncu_metrics.csv", NCU_COLS, [])
    elif ncu == "zero_bytes":
        (d / "ncu_metrics.csv").write_text("")
    return d


def assert_png(path):
    data = Path(path).read_bytes()
    assert len(data) > 1000 and data.startswith(b"\x89PNG")


def test_plot_end_to_end_on_both_gpus(tmp_path, capsys):
    results, out = tmp_path / "results", tmp_path / "results" / "plots"
    write_mock_gpu(results, "rtx2070s", 4 * 2**20, seed=1)
    write_mock_gpu(results, "rtx5070", 48 * 2**20, seed=2)
    assert plot_results.main(["--results-dir", str(results), "--out-dir", str(out)]) == 0

    pngs = sorted(p.name for p in out.glob("*.png"))
    assert pngs == sorted([
        "tau_sweep_scene_a_bounce_closest.png", "tau_sweep_scene_b_bounce_closest.png",
        "tau_sweep_scene_a_isotropic_all.png", "tau_sweep_scene_b_isotropic_all.png",
        "scaling_bounce_closest.png", "scaling_isotropic_all.png",
        "fidelity_rtx2070s_bounce_closest.png", "fidelity_rtx5070_bounce_closest.png",
        "fidelity_rtx2070s_isotropic_all.png", "fidelity_rtx5070_isotropic_all.png"])
    for p in out.glob("*.png"):
        assert_png(p)

    # The mock DRAM traffic tracks the prediction, so the printed rank correlations are high.
    rhos = [float(l.rsplit(": ", 1)[1]) for l in capsys.readouterr().out.splitlines() if l.startswith("spearman")]
    assert len(rhos) == 2 * 2 * len(MOCK_SCENES) and min(rhos) > 0.9


def test_plot_filters_by_ray_kind_and_mode(tmp_path):
    results, out = tmp_path / "results", tmp_path / "plots"
    write_mock_gpu(results, "rtx2070s", 4 * 2**20)
    assert plot_results.main(["--results-dir", str(results), "--out-dir", str(out),
                              "--ray-kind", "bounce", "--mode", "closest"]) == 0
    # One GPU, two scenes: 2 tau sweeps + 1 scaling + 1 fidelity, all for bounce/closest.
    assert all("bounce_closest" in p.name for p in out.glob("*.png")) and len(list(out.glob("*.png"))) == 4


@pytest.mark.parametrize("ncu", ["header_only", "zero_bytes", "missing"])
def test_plot_with_missing_gpu_folder_and_no_ncu_data(tmp_path, ncu, capsys):
    results, out = tmp_path / "results", tmp_path / "plots"
    write_mock_gpu(results, "rtx5070", 48 * 2**20, ncu=ncu)   # no rtx2070s folder at all
    assert plot_results.main(["--results-dir", str(results), "--out-dir", str(out)]) == 0
    names = {p.name for p in out.glob("*.png")}
    assert "tau_sweep_scene_a_bounce_closest.png" in names and "scaling_bounce_closest.png" in names
    assert not any(n.startswith("fidelity_") for n in names)   # needs measured DRAM bytes
    for p in out.glob("*.png"):
        assert_png(p)
    assert "has no dram__bytes_read.sum rows" in capsys.readouterr().out


def test_plot_with_missing_timing_file_does_not_crash(tmp_path):
    results = tmp_path / "results"
    d = write_mock_gpu(results, "rtx5070", 48 * 2**20)
    (d / "gpu_timing.csv").unlink()
    assert plot_results.main(["--results-dir", str(results), "--out-dir", str(tmp_path / "plots")]) == 0


def test_plot_without_gpu_folders_fails_cleanly(tmp_path, capsys):
    (tmp_path / "empty").mkdir()
    assert plot_results.main(["--results-dir", str(tmp_path / "empty"), "--out-dir", str(tmp_path / "o")]) == 1
    assert plot_results.main(["--results-dir", str(tmp_path / "nope"), "--out-dir", str(tmp_path / "o")]) == 1
    assert "error:" in capsys.readouterr().err


def test_tree_tag_normalization():
    nan = float("nan")
    assert plot_results.tree_tag("sah2", "surface_area", nan) == "sah2"
    assert plot_results.tree_tag("msah4", "surface_area", INF) == "msah4"
    assert plot_results.tree_tag("mem4", "surface_area", 0.01) == "mem4_sa_0.01"
    assert plot_results.tree_tag("mem4", "measured", "0.0003") == "mem4_meas_0.0003"
    assert plot_results.tree_tag("mem4", "measured", 0.1) == "mem4_meas_0.1"
    assert plot_results.parse_tag("mem4_meas_0.001") == ("mem4_meas", 0.001)
    assert plot_results.parse_tag("sah4") == ("sah4", None)


def test_csvs_join_on_tree_tag(tmp_path):
    d = write_mock_gpu(tmp_path, "rtx2070s", 4 * 2**20)
    gpu = plot_results.Gpu(d)
    assert len(gpu.points) == len(MOCK_SCENES) * len(MOCK_TREES) * len(MOCK_WORKLOADS)
    assert {p["tag"] for p in gpu.points} >= {"sah2", "sah4", "msah4", "mem4_sa_0.01", "mem4_meas_0.001"}
    for p in gpu.points:   # every tree found its ncu rows and its emem_sectors
        assert not math.isnan(p["dram_per_ray"]) and not math.isnan(p["pred_bytes"])
    p = next(p for p in gpu.points if p["scene"] == "scene_b" and p["tag"] == "mem4_meas_0.01"
             and p["ray_kind"] == "bounce")
    assert p["pred_bytes"] == pytest.approx(31 * 3.0 * 32)
    assert p["dram_per_ray"] == pytest.approx(31 * 3.0 * 32, rel=0.05)   # Mbyte unit converted, per ray


def test_a0_bytes_per_ray_pins_the_hottest_sectors(tmp_path):
    # sample_spec items by P: root 1.0 x2, node 1 0.5 x2, leaf 0.4 x2, leaf 0.25 x5, leaf 0.1 x3 sectors
    tree = cabvh.read_tree(write_tree(tmp_path / "t.bvh", build_tree(sample_spec())))
    P, sectors = plot_results.sector_items(tree)
    assert sectors.sum() == 14
    a0 = lambda l2: plot_results.a0_bytes_per_ray(P, sectors, l2)  # noqa: E731
    assert a0(0) == pytest.approx(lru_sim.emem(tree, 2.0) * 32)   # nothing cached = E_mem with tau above every P
    assert a0(0) == pytest.approx(5.35 * 32)
    assert a0(4 * 32) == pytest.approx(2.35 * 32)                  # root and node 1 cached
    assert a0(5 * 32) == pytest.approx(1.95 * 32)                  # plus half of the P = 0.4 leaf
    assert a0(14 * 32) == pytest.approx(0.0)                       # whole tree fits


def test_score_at_l2_uses_each_gpus_l2_and_skips_missing_trees(tmp_path):
    trees = tmp_path / "trees"
    trees.mkdir()
    write_tree(trees / "scene_a_sah2.bvh", build_tree(sample_spec()))
    write_tree(trees / "scene_b_mem4_meas_0.01.bvh", build_tree(sample_spec()))
    small = plot_results.Gpu(write_mock_gpu(tmp_path / "r", "small", 4 * 32))
    big = plot_results.Gpu(write_mock_gpu(tmp_path / "r", "big", 14 * 32))
    assert plot_results.score_at_l2([small, big], trees) == len(MOCK_SCENES) * len(MOCK_TREES) - 2

    def pred(gpu, scene, tag):
        return next(p["pred_bytes"] for p in gpu.points
                    if (p["scene"], p["tag"], p["ray_kind"]) == (scene, tag, "bounce"))
    assert pred(small, "scene_a", "sah2") == pytest.approx(2.35 * 32)
    assert pred(small, "scene_b", "mem4_meas_0.01") == pytest.approx(2.35 * 32)
    assert pred(big, "scene_a", "sah2") == pytest.approx(0.0)
    assert math.isnan(pred(small, "scene_a", "msah4"))


def test_score_at_l2_from_trace_counts(tmp_path):
    # 4 rays all read sectors 0-1 and ray 0 also reads sector 10: counts 4, 4, 1 (9 accesses)
    traces = tmp_path / "traces"
    traces.mkdir()
    events = [(0, 0, 2, cabvh.NODE), (0, 10, 1, cabvh.TRI_BLOCK)] + [(r, 0, 2, cabvh.NODE) for r in (1, 2, 3)]
    write_trace(traces / "scene_a_sah2.trace", events, rays=4)
    one = plot_results.Gpu(write_mock_gpu(tmp_path / "r", "one_sector", 32))
    two = plot_results.Gpu(write_mock_gpu(tmp_path / "r", "two_sectors", 64))
    missing = plot_results.score_at_l2([one, two], traces, ".trace", plot_results.trace_model)
    assert missing == len(MOCK_SCENES) * len(MOCK_TREES) - 1

    def pred(gpu):
        return next(p["pred_bytes"] for p in gpu.points
                    if (p["scene"], p["tag"], p["ray_kind"]) == ("scene_a", "sah2", "bounce"))
    assert pred(one) == pytest.approx(5 * 32 / 4)   # one sector pinned: 9 - 4 accesses miss
    assert pred(two) == pytest.approx(1 * 32 / 4)   # sectors 0 and 1 pinned: only sector 10 misses


def test_spearman():
    assert plot_results.spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert plot_results.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1.0)
    assert plot_results.spearman([1, 2, 3, 4], [1, 2, 2, 4]) == pytest.approx(math.sqrt(0.9))   # tied ranks
    assert math.isnan(plot_results.spearman([1, 2], [1, 2]))          # fewer than 3 points
    assert math.isnan(plot_results.spearman([1, 2, 3], [5, 5, 5]))    # constant side
    try:
        from scipy.stats import spearmanr
    except ImportError:
        return
    rng = np.random.default_rng(0)
    x, y = rng.integers(0, 6, 40), rng.integers(0, 6, 40)
    assert plot_results.spearman(x, y) == pytest.approx(spearmanr(x, y).statistic)
