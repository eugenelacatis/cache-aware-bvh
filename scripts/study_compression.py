"""Issue 16. Matched construction, packing and traversal experiments."""
import argparse
import csv
import hashlib
import json
import random
import re
import shutil
import struct
import subprocess
from pathlib import Path

from ncu_metrics import format_metrics, select_metrics

SCENES = {"dragon": [(-25, 14), (65, 8), (155, 30)],
          "sponza": [None, (35, 25), (-90, 35)],
          "bistro": [(270, 32), (0, 45), (180, 20)]}
TREES = ("msah4", "sah4", "mem4")
NODES = ["--compact-nodes"]
GROUPED = NODES + ["--grouped-dense-triangles"]
SHARED = GROUPED + ["--sibling-vertex-reuse", "--sibling-max-leaves", "4", "--sibling-fill-tails"]
PREPARED = SHARED + ["--sibling-prepared-decode"]
DIRECT = PREPARED + ["--sibling-direct-child-order"]
LAYOUTS = {"stock": [], "nodes": NODES, "grouped": GROUPED, "shared": SHARED,
           "prepared": PREPARED, "direct": DIRECT, "direct64": DIRECT + ["--direct-64-registers"],
           "selective": DIRECT + ["--sibling-min-saving", "32"],
           "register": PREPARED + ["--sibling-register-child-order"]}
RAYS = 1_000_000
VIEWS = 3
WIDTH, HEIGHT = 320, 180
SECONDARY = 32768


def run(*cmd):
    result = subprocess.run(cmd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{cmd}\n{result.stdout}")
    return result.stdout


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def prepare(build, work, scene):
    mesh = Path("meshes") / f"{scene}.obj"
    if scene == "bistro" and mesh.with_name("bistro_exterior.obj").exists():
        mesh = mesh.with_name("bistro_exterior.obj")
    base = work / "sah2.bvh"
    run(build / "bvhbuild", mesh, base, "--kind", "sah2")
    for kind in TREES:
        extra = ["--tau", "0.1"] if kind == "mem4" else []
        run(build / "bvhbuild", base, work / f"{kind}.bvh", "--kind", kind, "--max-leaf", "8", *extra)
    run(build / "raygen", base, work / "bounce.rays", str(RAYS), "104789", "--kind", "bounce")
    run(build / "raygen", base, work / "secondary.rays", str(SECONDARY), "104790", "--kind", "bounce")
    views = []
    for i, angles in enumerate(SCENES[scene]):
        camera = ["--interior"] if angles is None else ["--orbit", *map(str, angles)]
        rays = work / f"view{i}.rays"
        for layout in ("stock", "prepared"):
            extra = ["--export-rays", rays] if layout == "stock" else []
            run(build / "bvhrender", work / "msah4.bvh", work / f"{layout}.ppm",
                "--layout", layout, "--width", str(WIDTH), "--height", str(HEIGHT),
                "--stats", work / f"{layout}.json", *extra, *camera)
        hits = [json.loads((work / f"{name}.json").read_text())["hits"] for name in ("stock", "prepared")]
        if not 0 < hits[0] == hits[1] or digest(work / "stock.ppm") != digest(work / "prepared.ppm"):
            raise ValueError(f"unmatched or empty view {scene}/{i}")
        views.append(dict(scene=scene, camera=" ".join(camera), hits=hits[0],
                          pixels=WIDTH * HEIGHT, ppm_sha256=digest(work / "stock.ppm")))
    # This mixed file is for correctness only. Never time it as a bounce workload.
    with (work / "check.rays").open("wb") as out:
        out.write(struct.pack("<8sIIIIQ", b"CABVHRAY", 1, WIDTH * HEIGHT * VIEWS + SECONDARY, 0, 0, 104790))
        for name in ["secondary", "view0", "view1", "view2"]:
            out.write((work / f"{name}.rays").read_bytes()[32:])
    return views


def write_rows(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def schedule(scene, repeat):
    combos = [(t, l) for t in TREES for l in LAYOUTS if t == "msah4" or l in ("stock", "grouped", "prepared", "direct")]
    random.Random(f"16-{scene}-{repeat}").shuffle(combos)
    return combos


def study(args):
    build = args.build
    if args.profile:
        ncu = shutil.which("ncu")
        if not ncu:
            raise ValueError("Nsight Compute is required for profiling")
        profiler = ["sudo", "--", ncu] if args.sudo_ncu else [ncu]
        metrics = select_metrics(run(*profiler, "--query-metrics", "--query-metrics-mode", "all").splitlines())
    for scene in args.scenes:
        output = args.output / scene
        work = output / scene
        rows = []
        if args.profile:
            with (output / "timings.csv").open() as f:
                captures = list(csv.DictReader(f))
            expected = {(r["tree"], r["layout"]): r for r in captures if r["repeat"] == "0"}
            if len(captures) != args.repeats * len(schedule(scene, 0)):
                raise ValueError(f"Complete the timing run before profiling {scene}")
        else:
            work.mkdir(parents=True, exist_ok=True)
            print("Building", scene, flush=True)
            write_rows(output / "views.csv", prepare(build, work, scene))
        hashes = {p: digest(p) for p in work.glob("*.bvh")}
        rays = work / "bounce.rays"
        ray_hash = digest(rays)
        for repeat in range(1 if args.profile else args.repeats):
            for order, (tree, layout) in enumerate(schedule(scene, repeat)):
                path = work / f"{tree}.bvh"
                trace = [build / "bvhtrace", path]
                flags = ["--lazy-stack", *LAYOUTS[layout]]
                row = dict(scene=scene, tree=tree, layout=layout, repeat=repeat, order=order,
                           tree_sha256=hashes[path], rays_sha256=ray_hash)
                if args.profile:
                    timing = expected[tree, layout]
                    if timing["tree_sha256"] != hashes[path] or timing["rays_sha256"] != ray_hash:
                        raise ValueError(f"Inputs changed since timing {scene}/{tree}/{layout}")
                    print("Profiling", scene, tree, layout, flush=True)
                    profile = run(*profiler, "--cache-control", "none", "--clock-control", "base",
                                  "-k", "regex:bvhTraceKernel", "--launch-skip", "1", "--launch-count", "1",
                                  "--csv", "--print-metric-name", "name", "--print-units", "base",
                                  "--metrics", ",".join(metrics), *trace, rays, "--warmup", "1", "--iters", "1", *flags)
                    for key, unit, value in format_metrics(profile.splitlines(), (), metrics):
                        if key == "dram__bytes_read.sum" and (unit != "byte" or float(value) <= 0):
                            raise ValueError("Expected positive DRAM reads in base bytes")
                        row[key] = value
                    row["dram_B_per_ray"] = float(row["dram__bytes_read.sum"]) / RAYS
                    rows.append(row)
                    write_rows(output / "profile.csv", rows)
                    continue
                if repeat == 0:
                    check = run(*trace, work / "check.rays", "--warmup", "0", "--iters", "1", "--verify-ids", *flags)
                    result = re.search(r"verified_rays=(\d+) id_ties=(\d+) near_ties=(\d+) mismatches=(\d+)", check)
                    if not result or int(result[1]) != WIDTH * HEIGHT * VIEWS + SECONDARY or int(result[4]):
                        raise ValueError(check)
                    row.update(verified_rays=result[1], ties=result[2], near_ties=result[3], mismatches=result[4])
                raw = work / "measurement.csv"
                raw.write_text("")
                log = run(*trace, rays, "--warmup", "5", "--iters", "20", "--stats", "--csv", raw, *flags)
                with raw.open() as f:
                    data, = csv.DictReader(f)
                if int(data["rays"]) != RAYS or data["ray_kind"] != "bounce" or data["kind"] != tree:
                    raise ValueError(data)
                for key in ("gpu_name", "l2_bytes", "tree_bytes", "rays", "mean_ms", "std_ms",
                            "boxes_per_ray", "tris_tested_per_ray"):
                    row[key] = data[key]
                for key in ("sibling_pairs", "sibling_groups", "filled_tails"):
                    match = re.search(key + r"=(\d+)", log)
                    row[key] = match[1] if match else ""
                print(scene, repeat, tree, layout, row["mean_ms"], flush=True)
                rows.append(row)
                write_rows(output / "timings.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, default=Path("build-rtx5070"))
    parser.add_argument("--output", type=Path, default=Path("results/study16"))
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--profile", action="store_true", help="Collect separate Nsight measurements")
    parser.add_argument("--scenes", nargs="+", choices=SCENES, default=list(SCENES))
    parser.add_argument("--sudo-ncu", action="store_true", help="Run only Nsight via sudo if required")
    args = parser.parse_args()
    if args.repeats < 1 or (args.sudo_ncu and not args.profile):
        parser.error("Use positive repeats and specify --profile when requesting --sudo-ncu")
    study(args)
