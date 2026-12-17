"""Build and profile matched 4-wide MSAH and cache-aware BVHs."""

import argparse
import csv
import hashlib
import json
import mmap
import random
import struct
import subprocess
import time
from contextlib import contextmanager
from dataclasses import dataclass, replace
from shutil import copyfile
from pathlib import Path

from ncu_metrics import ALIASES, DRAM_METRICS, OTHER_METRICS, format_metrics, select_metrics


TAUS = ("0.1", "0.03", "0.01", "0.003", "0.001", "0.0003")
TRAINING_RAY_COUNT = 32768
REFINE_RANKING_SEED = 104741
REFINE_SELECTION_SEED = 104743
LEAF_GROUP_WINDOW = 64
MAX_LEAF_ORDER_TILE = 4096
REUSE_SAMPLE_FIELDS = ("reuse_seed", "reuse_ray_count", "reuse_rays_sha256", "reuse_trace_sha256")
FIELDS = (
    "scene", "round", "variant", "objective", "p_source", "leaf_cap", "tau",
    "seed", "rays", "dram_read_bytes", "mean_ms", "boxes_per_ray", "tris_tested_per_ray", "tree_bytes",
)
DIAGNOSTIC_METRICS = (*OTHER_METRICS,
                      "l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum",
                      "l1tex__t_sectors_pipe_lsu_mem_local_op_st.sum",
                      "sm__warps_active.avg.pct_of_peak_sustained_active")
VALIDATOR = Path(__file__).resolve().parents[1] / "tools" / "validate_bvh4_study.py"
REORDER = VALIDATOR.with_name("reorder_bvh4.py")
GROUP_LEAVES = VALIDATOR.with_name("group_bvh4_leaves.py")
GROUP_LEAF_SECTORS = VALIDATOR.with_name("group_bvh4_leaf_sectors.py")
LEAF_SECTOR_ALGORITHM = VALIDATOR.with_name("leaf_sector_order.py")
ARCHIVED_LEAF_ORDER_TOOL_SHA = "52ec3807438dc7d7731bc362f2ee41676f093ba275adba9d3e821543500d9587"


@dataclass(frozen=True)
class Variant:
    name: str
    objective: str
    source: str
    cap: int
    tau: str = ""
    reuse_mib: int = 0
    reuse_ray_group: int = 0
    triangle_cost: float = 0.0
    compact_cost: bool = False
    compact_gpu: bool = False
    refine_mib: int | None = None
    box_cost: float = 0.0
    node_reuse_only: bool = False
    packed_gpu: bool = False
    packed_triangle_cost: bool = False
    dense_gpu: bool = False
    grouped_dense_gpu: bool = False
    breadth_first: bool = False
    lazy_stack: bool = False
    compact_refine: bool = False
    batch_edits: int = 1
    reuse_weight: float = 1.0
    grouped_refine: bool = False
    subtree_merge_limit: int = 0
    refine_leaf_cap: int | None = None
    spill_aware: bool = False
    leaf_order: str = "spatial"
    leaf_order_tile: int = LEAF_GROUP_WINDOW
    treelet_regroup: bool = False

    def traversal_flags(self):
        return [flag for enabled, flag in ((self.compact_gpu, "--compact-nodes"),
                                            (self.packed_gpu, "--packed-triangles"),
                                            (self.dense_gpu, "--dense-triangles"),
                                            (self.grouped_dense_gpu, "--grouped-dense-triangles"),
                                            (self.lazy_stack, "--lazy-stack")) if enabled]

    def build_settings(self):
        return replace(self, name="", compact_gpu=False, packed_gpu=False, dense_gpu=False,
                       grouped_dense_gpu=False, lazy_stack=False)

    def uses_sa_reuse(self):
        return self.source == "sa" and (self.reuse_mib > 0 or self.reuse_ray_group > 0)

    def refinement_start_settings(self):
        return replace(self.build_settings(), refine_mib=None, compact_refine=False,
                       grouped_refine=False, batch_edits=1, subtree_merge_limit=0,
                       refine_leaf_cap=None, spill_aware=False, treelet_regroup=False)


def run(*command):
    result = subprocess.run(command, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    if result.returncode or "==ERROR==" in result.stdout:
        raise RuntimeError(f"{command[0]} failed ({result.returncode})\n{result.stdout}")
    return result.stdout


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def traversal_digest(path):
    """Hash traversal data, skipping the build objective, threshold, and node probabilities."""
    import numpy as np

    fingerprint = hashlib.sha256(b"BVH traversal data\0")
    with path.open("rb") as handle, mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ) as data:
        if len(data) < 128 or data[:8] != b"CABVHTRE":
            raise ValueError(f"invalid BVH header: {path}")
        width, node_bytes, node_count = struct.unpack_from("<III", data, 12)
        node_offset, tri_offset = struct.unpack_from("<QQ", data, 32)
        if (width not in (2, 4) or node_bytes != width * 32 or
                node_offset + node_count * node_bytes > tri_offset or tri_offset > len(data)):
            raise ValueError(f"invalid BVH node or triangle section: {path}")
        fingerprint.update(data[12:72])  # Structure sizes, section offsets, and scene bounds.
        for first in range(0, node_count, 16384):
            count = min(16384, node_count - first)
            bounds_and_refs = np.ndarray((count, width * 28), dtype=np.uint8, buffer=data,
                                         offset=node_offset + first * node_bytes, strides=(node_bytes, 1))
            fingerprint.update(bounds_and_refs.tobytes())
            del bounds_and_refs
        with memoryview(data)[tri_offset:] as triangles:
            fingerprint.update(triangles)
    return fingerprint.hexdigest()


@contextmanager
def sample_clocks(report, enabled):
    if not enabled:
        yield
        return
    with (report / "clocks.csv").open("w") as output:
        command = ("nvidia-smi", "--id=0", "--format=csv", "--loop-ms=250",
                   "--query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,utilization.gpu")
        process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def variants(caps, taus, compact):
    for cap in caps:
        for source in ("sa", "measured"):
            yield Variant(f"msah4_{source}_{cap}", "msah4", source, cap,
                          compact_cost=compact, compact_gpu=compact)
            for tau in taus:
                yield Variant(f"mem4_{source}_{cap}_{tau}", "mem4", source, cap, tau,
                              compact_cost=compact, compact_gpu=compact)


def configured_variants(path, payload=None):
    if payload is None:
        payload = json.loads(path.read_text())
    if isinstance(payload, list):
        return [Variant(**entry) for entry in payload]

    parents = {}
    if "base_manifest" in payload:
        previous = json.loads((path.parent / payload["base_manifest"]).read_text())
        settings = previous["variants"] if isinstance(previous, dict) else previous
        parents = {entry["name"]: entry for entry in settings}
    result = []
    for entry in payload["variants"]:
        options = dict(entry)
        parent = options.pop("from", None)
        if parent is not None:
            if parent not in parents:
                raise ValueError(f"unknown baseline {parent!r} in {path}")
            options = {**parents[parent], **options}
        result.append(Variant(**options))
    return result


def grouped_refine_sample_settings(args):
    return {role: {"seed": seed, "ray_count": args.refine_ray_count}
            for role, seed in (("ranking", REFINE_RANKING_SEED), ("selection", REFINE_SELECTION_SEED))}


def leaf_order_tool(order):
    if order != "sector":
        return GROUP_LEAVES, {"tool_sha256": digest(GROUP_LEAVES)}
    components = {p.name: digest(p) for p in (GROUP_LEAF_SECTORS, LEAF_SECTOR_ALGORITHM, GROUP_LEAVES)}
    composite = hashlib.sha256(json.dumps(components, sort_keys=True).encode()).hexdigest()
    return GROUP_LEAF_SECTORS, {"tool_sha256": composite, "tool_component_sha256": components}


def verify_saved_leaf_input(path, sha, checked):
    path = path.resolve()
    if path not in checked:
        checked[path] = digest(path)
    if checked[path] != sha:
        raise ValueError(f"saved leaf-order input checksum changed: {path}")


def verify_saved_regroup(args, variant, name, source_work, manifest, inputs, work):
    if manifest.get("bvhrefine_sha256") != digest(args.bin / "bvhrefine"):
        raise ValueError(f"saved treelet regrouping was built by a different bvhrefine: {name}")
    start = inputs["grouped_refine_starts"][name]
    if digest(Path(start["path"])) != start["sha256"]:
        raise ValueError(f"saved treelet starting tree checksum changed: {start['path']}")
    paths = inputs["grouped_refine_sample_paths"]
    for role, settings in inputs["grouped_refine_samples"].items():
        if digest(Path(paths[role])) != settings["sha256"]:
            raise ValueError(f"saved treelet {role} ray checksum changed: {paths[role]}")
    copyfile(source_work / f"{name}.refine.log", work / f"{variant.name}.refine.log")
    return paths


def prepare_leaf_order_trace(args, base, work, anchor_name, anchor, anchor_sha, archived, checked):
    provenance = {
        "anchor_path": str(anchor.resolve()),
        "anchor_sha256": anchor_sha,
        "ranking_seed": REFINE_RANKING_SEED,
        "ranking_ray_count": args.refine_ray_count,
        "tracedump_sha256": digest(args.bin / "tracedump"),
    }
    matching = ("anchor_sha256", "ranking_seed", "ranking_ray_count", "tracedump_sha256")
    for saved in archived.values():
        if any(saved.get(key) != provenance[key] for key in matching):
            continue
        if not all(saved.get(key) for key in ("ranking_rays_path", "trace_path", "ranking_rays_sha256", "trace_sha256")):
            continue
        rays = Path(saved["ranking_rays_path"])
        trace = Path(saved["trace_path"])
        if not rays.is_file() or not trace.is_file():
            continue
        verify_saved_leaf_input(rays, saved["ranking_rays_sha256"], checked)
        verify_saved_leaf_input(trace, saved["trace_sha256"], checked)
        return trace, {**provenance,
                       "ranking_rays_path": str(rays.resolve()),
                       "ranking_rays_sha256": saved["ranking_rays_sha256"],
                       "trace_path": str(trace.resolve()), "trace_sha256": saved["trace_sha256"],
                       "ranking_trace_reused": True}
    rays = work / "leaf-order-ranking.rays"
    if not rays.is_file():
        run(args.bin / "raygen", base, rays, str(args.refine_ray_count), str(REFINE_RANKING_SEED),
            "--kind", "bounce")
    trace = work / f"{anchor_name}.leaf-order.trace"
    run(args.bin / "tracedump", anchor, rays, trace, "closest")
    return trace, {**provenance,
        "ranking_rays_path": str(rays.resolve()),
        "ranking_rays_sha256": digest(rays),
        "trace_path": str(trace.resolve()),
        "trace_sha256": digest(trace),
        "ranking_trace_reused": False,
    }


def prepare_leaf_order_selection(args, base, work, anchor_name, anchor):
    rays = work / f"{anchor_name}.leaf-order-selection.rays"
    trace = work / f"{anchor_name}.leaf-order-selection.trace"
    run(args.bin / "raygen", base, rays, str(args.refine_ray_count), str(REFINE_SELECTION_SEED),
        "--kind", "bounce")
    run(args.bin / "tracedump", anchor, rays, trace, "closest")
    return trace, {
        "selection_seed": REFINE_SELECTION_SEED,
        "selection_ray_count": args.refine_ray_count,
        "selection_rays_path": str(rays.resolve()), "selection_rays_sha256": digest(rays),
        "selection_trace_path": str(trace.resolve()), "selection_trace_sha256": digest(trace),
    }


def reuse_trees(args, base, base_sha, work, report):
    manifest = json.loads((args.reuse_trees / "run.json").read_text())
    previous = [Variant(**item) for item in manifest["variants"]]
    source_report = args.reuse_trees / work.name
    inputs = json.loads((source_report / "inputs.json").read_text())
    if base_sha != inputs["base_sha256"] or args.training_seed != inputs["training_seed"]:
        raise ValueError(f"scene {work.name} differs from the saved base tree or training seed")
    source_work = Path(manifest["work_dir"]) / work.name
    training_inputs = {"training_rays_sha256": inputs["training_rays_sha256"]}
    training_trace = inputs.get("training_trace_sha256")
    if training_trace is None and (source_work / "train.trace").is_file():
        training_trace = digest(source_work / "train.trace")
    if training_trace is not None:
        training_inputs["training_trace_sha256"] = training_trace
    saved_reuse = {key: inputs[key] for key in REUSE_SAMPLE_FIELDS if key in inputs}
    if not saved_reuse and training_trace is not None:
        # Older SA reuse runs used the ordinary training trace.
        saved_reuse = dict(reuse_seed=args.training_seed, reuse_ray_count=TRAINING_RAY_COUNT,
                           reuse_rays_sha256=inputs["training_rays_sha256"], reuse_trace_sha256=training_trace)
    reuse_seed, reuse_count = reuse_sample_settings(args)
    matching_reuse = (len(saved_reuse) == len(REUSE_SAMPLE_FIELDS) and
                      (saved_reuse["reuse_seed"], saved_reuse["reuse_ray_count"]) == (reuse_seed, reuse_count))
    refine_samples = inputs.get("grouped_refine_samples", {})
    refine_starts = inputs.get("grouped_refine_starts", {})
    archived_leaf_orders = inputs.get("leaf_order_inputs", {})
    matching_refine = all(refine_samples.get(role, {}).get(key) == value
                          for role, settings in grouped_refine_sample_settings(args).items()
                          for key, value in settings.items())
    sources = {}
    for variant in previous:
        sources.setdefault(variant.build_settings(), variant.name)
    reused = {}
    build_time = {}
    missing = []
    shared_starts = {}
    saved_starts = {}
    leaf_order_inputs = {}
    leaf_order_traces = {}
    leaf_selection_traces = {}
    stats = {}
    verified = set()
    checked_leaf_inputs = {}
    with (source_report / "trees.csv").open(newline="") as handle:
        reader = csv.reader(handle)
        header = next(reader)
        rows = dict(zip((variant.name for variant in previous), reader, strict=True))
    for variant in args.variants:
        settings = variant.build_settings()
        name = sources.get(settings)
        requested_leaf_order = variant.leaf_order != "spatial"
        derive_leaf_order = False
        if requested_leaf_order:
            anchor = sources.get(replace(settings, leaf_order="spatial", leaf_order_tile=LEAF_GROUP_WINDOW))
            if anchor is None:
                raise ValueError(f"no exact saved spatial source for {variant.name}")
            anchor_path = source_work / f"{anchor}.bvh"
            anchor_sha = inputs["trees_sha256"][anchor]
            verify_saved_leaf_input(anchor_path, anchor_sha, checked_leaf_inputs)
            verified.add(anchor)
            saved_layout = archived_leaf_orders.get(name, {})
            tool, tool_info = leaf_order_tool(variant.leaf_order)
            allowed_tools = {tool_info["tool_sha256"]}
            if variant.leaf_order in ("frequency", "phase"):
                allowed_tools.add(ARCHIVED_LEAF_ORDER_TOOL_SHA)
            saved_files = ("ranking_rays", "trace")
            if variant.leaf_order == "sector":
                saved_files += ("selection_rays", "selection_trace")
            derive_leaf_order = not (
                name is not None and saved_layout.get("anchor_sha256") == anchor_sha and
                saved_layout.get("ranking_seed") == REFINE_RANKING_SEED and
                saved_layout.get("ranking_ray_count") == args.refine_ray_count and
                saved_layout.get("tile_leaves", LEAF_GROUP_WINDOW) == variant.leaf_order_tile and
                all(saved_layout.get(f"{key}_path") and saved_layout.get(f"{key}_sha256") for key in saved_files) and
                saved_layout.get("tracedump_sha256") == digest(args.bin / "tracedump") and
                saved_layout.get("tool_sha256") in allowed_tools and
                (variant.leaf_order != "sector" or
                 (saved_layout.get("selection_seed") == REFINE_SELECTION_SEED and
                  saved_layout.get("selection_ray_count") == args.refine_ray_count and
                  saved_layout.get("tool_component_sha256") == tool_info["tool_component_sha256"]))
            )
            if derive_leaf_order:
                if not args.build_missing_trees:
                    raise ValueError(f"deriving {variant.name} from its saved spatial source requires --build-missing-trees")
                name = anchor
            else:
                for key in saved_files:
                    verify_saved_leaf_input(Path(saved_layout[f"{key}_path"]), saved_layout[f"{key}_sha256"],
                                            checked_leaf_inputs)
        reorder = name is None and settings.breadth_first
        if reorder:
            name = sources.get(replace(settings, breadth_first=False))
        if name is not None and variant.uses_sa_reuse() and not matching_reuse:
            if not args.build_missing_trees:
                raise ValueError(f"saved reuse inputs differ for {variant.name}")
            name = None
        if name is not None and variant.grouped_refine and (not matching_refine or name not in refine_starts):
            if not args.build_missing_trees:
                raise ValueError(f"saved grouped refinement inputs differ for {variant.name}")
            name = None
        if name is None:
            if not args.build_missing_trees:
                raise ValueError(f"no saved tree matches the build settings for {variant.name}")
            missing.append(variant)
            if variant.grouped_refine:
                anchor = sources.get(variant.refinement_start_settings())
                if anchor is not None:
                    tree = source_work / f"{anchor}.bvh"
                    if anchor not in verified and digest(tree) != inputs["trees_sha256"][anchor]:
                        raise ValueError(f"saved refinement starting tree checksum changed: {tree}")
                    verified.add(anchor)
                    shared_starts[variant.name] = tree.resolve()
                    stats[variant.name] = rows[anchor]
            continue
        tree = source_work / f"{name}.bvh"
        if name not in verified and digest(tree) != inputs["trees_sha256"][name]:
            raise ValueError(f"saved tree checksum changed: {tree}")
        verified.add(name)
        destination = work / f"{variant.name}.bvh"
        build_time[variant.name] = 0.0
        if derive_leaf_order:
            if name not in leaf_order_traces:
                leaf_order_traces[name] = prepare_leaf_order_trace(args, base, work, name, tree,
                                                                 inputs["trees_sha256"][name], archived_leaf_orders,
                                                                 checked_leaf_inputs)
            trace, provenance = leaf_order_traces[name]
            order_flags = ["--order", variant.leaf_order]
            selection = {}
            if variant.leaf_order == "sector":
                if name not in leaf_selection_traces:
                    leaf_selection_traces[name] = prepare_leaf_order_selection(args, base, work, name, tree)
                selection_trace, selection = leaf_selection_traces[name]
                order_flags = ["--selection-trace", selection_trace]
            started = time.perf_counter()
            score = run("python3", tool, tree, trace, destination, *order_flags,
                        "--tile-leaves", str(variant.leaf_order_tile))
            build_time[variant.name] = time.perf_counter() - started
            leaf_order_inputs[variant.name] = {**provenance, **tool_info, **selection,
                                               "tile_leaves": variant.leaf_order_tile}
            if variant.leaf_order == "sector":
                (report / f"{variant.name}.leaf-order.json").write_text(json.dumps(json.loads(score), indent=2) + "\n")
        elif reorder:
            started = time.perf_counter()
            run("python3", REORDER, tree, destination)
            build_time[variant.name] = time.perf_counter() - started
        else:
            destination.symlink_to(tree.resolve())
        if not derive_leaf_order:
            reused[variant.name] = str(tree.resolve())
            if requested_leaf_order:
                leaf_order_inputs[variant.name] = {"tile_leaves": LEAF_GROUP_WINDOW, **saved_layout}
                saved_score = source_report / f"{name}.leaf-order.json"
                if saved_score.is_file():
                    copyfile(saved_score, report / f"{variant.name}.leaf-order.json")
        stats[variant.name] = rows[name]
        if variant.uses_sa_reuse():
            training_inputs.update(saved_reuse)
        if variant.grouped_refine:
            training_inputs["grouped_refine_samples"] = refine_samples
            saved_starts[variant.name] = refine_starts[name]
        if variant.treelet_regroup:
            training_inputs["grouped_refine_sample_paths"] = verify_saved_regroup(
                args, variant, name, source_work, manifest, inputs, work)
    if missing:
        if (matching_reuse and all(key in inputs for key in REUSE_SAMPLE_FIELDS) and
                any(variant.uses_sa_reuse() for variant in missing)):
            training_inputs.update(saved_reuse)
        if matching_refine and any(variant.grouped_refine for variant in missing):
            training_inputs["grouped_refine_samples"] = refine_samples
        new_times, new_inputs = build_trees(args, base, work, missing, pinned_inputs=training_inputs,
                                           shared_starts=shared_starts)
        build_time.update(new_times)
        saved_starts.update(new_inputs.pop("grouped_refine_starts", {}))
        training_inputs.update(new_inputs)
        built = [variant.name for variant in missing if variant.name not in shared_starts]
        if built:
            with (work / "trees.csv").open(newline="") as handle:
                reader = csv.reader(handle)
                if next(reader) != header:
                    raise ValueError(f"scene {work.name} uses different tree statistics columns from the saved run")
                stats.update(zip(built, reader, strict=True))
    if saved_starts:
        training_inputs["grouped_refine_starts"] = saved_starts
    if leaf_order_inputs:
        trace_hashes = {}
        for provenance in leaf_order_inputs.values():
            pair = (provenance["ranking_rays_sha256"], provenance["trace_sha256"])
            original = trace_hashes.setdefault(provenance["anchor_sha256"], pair)
            if original != pair:
                raise ValueError("leaf-order variants on the same source must share one ranking trace")
        training_inputs["leaf_order_inputs"] = leaf_order_inputs
    with (report / "trees.csv").open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(stats[variant.name] for variant in args.variants)
    return build_time, {**training_inputs, "reused_trees": reused}


def reuse_sample_settings(args):
    if args.reuse_ray_count is None:
        return args.training_seed, TRAINING_RAY_COUNT
    return args.reuse_seed, args.reuse_ray_count


def build_trees(args, base, work, variants, pinned_inputs=None, shared_starts=None):
    pinned_inputs = pinned_inputs or {}
    shared_starts = shared_starts or {}
    train = work / "train.rays"
    trace = work / "train.trace"
    run(args.bin / "raygen", base, train, str(TRAINING_RAY_COUNT), str(args.training_seed), "--kind", "bounce")
    training_sha = digest(train)
    if training_sha != pinned_inputs.get("training_rays_sha256", training_sha):
        raise ValueError(f"scene {work.name} training ray checksum differs from the saved run")
    run(args.bin / "tracedump", base, train, trace, "closest")
    training_trace_sha = digest(trace)
    training_inputs = {"training_rays_sha256": training_sha, "training_trace_sha256": training_trace_sha}
    if any(variant.uses_sa_reuse() for variant in variants):
        reuse_seed, reuse_count = reuse_sample_settings(args)
        reuse_rays, reuse_trace = train, trace
        reuse_rays_sha, reuse_trace_sha = training_sha, training_trace_sha
        if args.reuse_ray_count is not None:
            reuse_rays, reuse_trace = work / "reuse.rays", work / "reuse.trace"
            run(args.bin / "raygen", base, reuse_rays, str(reuse_count), str(reuse_seed), "--kind", "bounce")
            run(args.bin / "tracedump", base, reuse_rays, reuse_trace, "closest")
            reuse_rays_sha, reuse_trace_sha = digest(reuse_rays), digest(reuse_trace)
        with reuse_rays.open("rb") as handle:
            count, seed = struct.unpack("<12xI8xQ", handle.read(32))
        if (count, seed) != (reuse_count, reuse_seed):
            raise ValueError(f"scene {work.name} generated unexpected cache reuse ray inputs")
        training_inputs.update(reuse_seed=seed, reuse_ray_count=count,
                               reuse_rays_sha256=reuse_rays_sha, reuse_trace_sha256=reuse_trace_sha)
    grouped_rays = {}
    grouped_starts = {}
    if any(variant.grouped_refine for variant in variants):
        samples = grouped_refine_sample_settings(args)
        for role, settings in samples.items():
            ray_file = work / f"refine-{role}.rays"
            run(args.bin / "raygen", base, ray_file, str(settings["ray_count"]), str(settings["seed"]),
                "--kind", "bounce")
            settings["sha256"] = digest(ray_file)
            grouped_rays[role] = ray_file
        training_inputs["grouped_refine_samples"] = samples
        if any(variant.treelet_regroup for variant in variants):
            training_inputs["grouped_refine_sample_paths"] = {role: str(path.resolve())
                                                             for role, path in grouped_rays.items()}
    for key, value in training_inputs.items():
        if value != pinned_inputs.get(key, value):
            raise ValueError(f"scene {work.name} {key} differs from the saved run")
    replay = work / "replay.rays"
    if any(variant.refine_mib is not None and not variant.grouped_refine for variant in variants):
        run(args.bin / "raygen", base, replay, str(TRAINING_RAY_COUNT), str(REFINE_SELECTION_SEED), "--kind", "bounce")
    build_time = {}
    for variant in variants:
        started = time.perf_counter()
        flags = ["--p-trace", trace] if variant.source == "measured" else []
        if variant.tau:
            flags.extend(("--tau", variant.tau))
        if variant.reuse_mib:
            flags.extend(("--reuse-cache-mib", str(variant.reuse_mib)))
        if variant.reuse_ray_group:
            flags.extend(("--reuse-ray-group", str(variant.reuse_ray_group)))
        if variant.uses_sa_reuse():
            flags.extend(("--reuse-trace", reuse_trace))
        if variant.reuse_weight != 1.0:
            flags.extend(("--reuse-weight", str(variant.reuse_weight)))
        if variant.triangle_cost:
            flags.extend(("--triangle-test-cost", str(variant.triangle_cost)))
        if variant.box_cost:
            flags.extend(("--box-test-cost", str(variant.box_cost)))
        if variant.node_reuse_only:
            flags.append("--node-reuse-only")
        if variant.compact_cost:
            flags.append("--compact-node-cost")
        if variant.packed_triangle_cost:
            flags.append("--packed-triangle-cost")
        tree = work / f"{variant.name}.bvh"
        reorder = variant.breadth_first and not variant.treelet_regroup
        ordered_input = work / f"{variant.name}.unordered.bvh" if reorder else tree
        start = ordered_input if variant.refine_mib is None else work / f"{variant.name}.start.bvh"
        if variant.name in shared_starts:
            start = shared_starts[variant.name]
        else:
            collapse = work / f"{variant.name}.start.unordered.bvh" if variant.grouped_refine else start
            run(args.bin / "bvhbuild", base, collapse, "--kind", variant.objective,
                "--max-leaf", str(variant.cap), "--scene", work.name, "--stats-csv", work / "trees.csv", *flags)
            if variant.grouped_refine:
                run("python3", REORDER, collapse, start)
        if variant.refine_mib is not None:
            ranking_rays, selection_rays = train, replay
            replay_flags = ["--compact-replay"] if variant.compact_refine else []
            if variant.grouped_refine:
                replay_flags.append("--grouped-replay")
                ranking_rays, selection_rays = grouped_rays["ranking"], grouped_rays["selection"]
                grouped_starts[variant.name] = {"path": str(start.resolve()), "sha256": digest(start)}
            if variant.batch_edits != 1:
                replay_flags.extend(("--batch-edits", str(variant.batch_edits)))
            if variant.subtree_merge_limit:
                replay_flags.extend(("--subtree-merge-limit", str(variant.subtree_merge_limit)))
            if variant.spill_aware:
                replay_flags.append("--spill-aware")
            if variant.treelet_regroup:
                replay_flags.append("--treelet-regroup")
            refine_cap = variant.cap if variant.refine_leaf_cap is None else variant.refine_leaf_cap
            output = run(args.bin / "bvhrefine", start, ranking_rays, selection_rays, ordered_input,
                         str(variant.refine_mib), str(refine_cap), *replay_flags)
            if variant.grouped_refine:
                (work / f"{variant.name}.refine.log").write_text(output)
        if reorder:
            run("python3", REORDER, ordered_input, tree)
        build_time[variant.name] = time.perf_counter() - started
    if grouped_starts:
        training_inputs["grouped_refine_starts"] = grouped_starts
    return build_time, training_inputs


def prepare(args, source, work, report):
    work.mkdir()
    base = source
    preparation_start = time.perf_counter()
    if source.suffix == ".obj":
        base = work / "sah2.bvh"
        run(args.bin / "bvhbuild", source, base, "--kind", "sah2")
    rays = work / "calibration.rays"
    camera = ["--interior"] if work.name in args.camera_interior else []
    run(args.bin / "raygen", base, rays, str(args.rays), str(args.seed), "--kind", args.ray_kind, *camera)
    base_sha = digest(base)
    if args.reuse_trees:
        build_time, training_inputs = reuse_trees(args, base, base_sha, work, report)
    else:
        build_time, training_inputs = build_trees(args, base, work, args.variants)
        copyfile(work / "trees.csv", report / "trees.csv")
    refinement_logs = [(variant.name, work / f"{variant.name}.refine.log") for variant in args.variants]
    refinement_logs = [(name, path) for name, path in refinement_logs if path.is_file()]
    if refinement_logs:
        with (report / "refinement.log").open("w") as log:
            for name, path in refinement_logs:
                log.write(f"\nvariant={name}\n{path.read_text()}")
    preparation_time = time.perf_counter() - preparation_start - sum(build_time.values())
    tree_hashes = {variant.name: digest(work / f"{variant.name}.bvh") for variant in args.variants}
    for variant in args.variants:
        if variant.treelet_regroup:
            reference = args.regroup_starts[variant.name]
            if training_inputs["grouped_refine_starts"][variant.name]["sha256"] != tree_hashes[reference]:
                raise ValueError(f"{work.name}: {variant.name} must start from the unedited {reference} tree")
    inputs = {
        "base_tree": str(base.resolve()), "base_sha256": base_sha,
        "input_sha256": base_sha if source == base else digest(source),
        "profile_rays_sha256": digest(rays),
        "training_seed": args.training_seed, "profile_seed": args.seed,
        "profile_ray_kind": args.ray_kind,
        "preparation_seconds": preparation_time, "build_seconds": build_time,
        "trees_sha256": tree_hashes,
        "traversal_sha256": {variant.name: traversal_digest(work / f"{variant.name}.bvh") for variant in args.variants},
        **training_inputs,
    }
    if args.verify:
        verify_rays = work / "verify.rays"
        run(args.bin / "raygen", base, verify_rays, "32768", str(args.seed + 1), "--kind", args.ray_kind, *camera)
        contents = verify_rays.read_bytes()
        records = sorted((contents[i:i + 32] for i in range(32, len(contents), 32)),
                         key=lambda record: struct.unpack_from("<fff", record))
        count = 256
        header = bytearray(contents[:32])
        struct.pack_into("<I", header, 12, count)
        sample = (records[(2 * i + 1) * len(records) // (2 * count)] for i in range(count))
        brute_rays = work / "bruteforce.rays"
        brute_rays.write_bytes(header + b"".join(sample))
        inputs.update(verification_seed=args.seed + 1, verification_ray_count=32768,
                      verification_rays_sha256=digest(verify_rays), brute_force_ray_count=count,
                      brute_force_rays_sha256=digest(brute_rays))
    (report / "inputs.json").write_text(json.dumps(inputs, indent=2) + "\n")
    return rays


def profile(args, work, report, rays, metrics, measurements):
    rng = random.Random(args.seed)
    timing_csv = report / "timing.csv"
    eligible = list(args.variants)
    if args.verify:
        eligible.clear()
        with (report / "verification.log").open("w") as handle:
            for variant in args.variants:
                tree = work / f"{variant.name}.bvh"
                encoding = variant.traversal_flags()
                handle.write(f"\nvariant={variant.name}\n")
                try:
                    handle.write(run(args.bin / "bvhtrace", tree, work / "verify.rays", "--verify", *encoding))
                    handle.write(run(args.bin / "bruteforce", tree, work / "bruteforce.rays"))
                except RuntimeError as error:
                    handle.write(str(error) + "\n")
                    print(f"{work.name}: excluded {variant.name}; see verification.log", flush=True)
                else:
                    eligible.append(variant)
        if not eligible:
            raise RuntimeError(f"no verified variants for {work.name}")
        if any(variant.name == "finalist" for variant in args.variants) and len(eligible) != len(args.variants):
            raise RuntimeError(f"frozen confirmation failed verification for {work.name}; see verification.log")
    for round_index in range(1, args.rounds + 1):
        timing_order = rng.sample(eligible, len(eligible))
        timings = {}
        for variant in timing_order:
            tree = work / f"{variant.name}.bvh"
            encoding = variant.traversal_flags()
            started = time.time_ns()
            run(args.bin / "bvhtrace", tree, rays, "--mode", "closest",
                "--warmup", "5", "--iters", "20", "--stats", "--scene", work.name,
                "--csv", timing_csv, *encoding)
            record_phase(report, args.record_clocks, round_index, variant.name, "timing", started)
        with timing_csv.open(newline="") as handle:
            for row in csv.DictReader(handle):
                timings[Path(row["tree_path"]).stem] = row
        for variant in rng.sample(eligible, len(eligible)):
            tree = work / f"{variant.name}.bvh"
            dram_bytes = ""
            if round_index <= args.profile_rounds:
                started = time.time_ns()
                output = capture(args, variant, tree, rays, metrics[:1])
                record_phase(report, args.record_clocks, round_index, variant.name, "profile", started)
                with (report / "nsight.csv.log").open("a") as handle:
                    handle.write(f"\nround={round_index} variant={variant.name}\n{output}")
                rows = format_metrics(output.splitlines(), (), metrics[:1])
                canonical, _, value = rows[0]
                dram_bytes = int(float(value)) * (32 if canonical == DRAM_METRICS[1] else 1)
            timing = timings[variant.name]
            measurements.writerow((work.name, round_index, variant.name, variant.objective, variant.source,
                                   variant.cap, variant.tau,
                                   args.seed, args.rays, dram_bytes, timing["mean_ms"],
                                   timing["boxes_per_ray"], timing["tris_tested_per_ray"],
                                   timing["tree_bytes"]))
        print(f"{work.name}: completed round {round_index}/{args.rounds}", flush=True)
    if len(metrics) > 1:
        with (report / "diagnostics.csv").open("w", newline="") as health, (report / "diagnostics.log").open("w") as log:
            writer = csv.writer(health)
            writer.writerow(("variant", "metric", "unit", "value"))
            for variant in eligible:
                log.write(f"\nvariant={variant.name}\n")
                try:
                    tree = work / f"{variant.name}.bvh"
                    capture_text = capture(args, variant, tree, rays, metrics[1:])
                    log.write(capture_text)
                    rows = format_metrics(capture_text.splitlines(), (), metrics[1:])
                    writer.writerows((variant.name, *row) for row in rows)
                except (RuntimeError, ValueError) as error:
                    log.write(f"diagnostic capture failed: {error}\n")


def capture(args, variant, tree, rays, metrics):
    return run("ncu", "--cache-control", "none", "--clock-control", "base",
               "-k", "regex:bvhTraceKernel", "--launch-skip", "1", "--launch-count", "1",
               "--csv", "--print-metric-name", "name", "--print-units", "base",
               "--metrics", ",".join(metrics), args.bin / "bvhtrace", tree, rays, "--mode", "closest",
               "--warmup", "1", "--iters", "1", *variant.traversal_flags())


def record_phase(report, enabled, round_index, variant, phase, started):
    if enabled:
        path = report / "phase_times.csv"
        new_file = not path.exists()
        with path.open("a", newline="") as handle:
            writer = csv.writer(handle)
            if new_file:
                writer.writerow(("round", "variant", "phase", "start_unix_ns", "end_unix_ns"))
            writer.writerow((round_index, variant, phase, started, time.time_ns()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, default=Path("build"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, help="directory for generated BVHs, rays, and traces")
    parser.add_argument("--scene", action="append", required=True, metavar="NAME=SAH2_OR_OBJ")
    parser.add_argument("--leaf-cap", nargs="+", type=int, choices=(4, 8), default=(4, 8))
    parser.add_argument("--tau", nargs="+", choices=TAUS, default=TAUS)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--profile-rounds", type=int, help="Set to 0 for CUDA timings without Nsight")
    parser.add_argument("--rays", type=int, default=1_000_000)
    parser.add_argument("--training-seed", type=int, default=104729)
    parser.add_argument("--reuse-ray-count", type=int,
                        help="generate this many separate bounce rays for surface-area reuse builds")
    parser.add_argument("--reuse-seed", type=int, default=104747,
                        help="seed for separate surface-area reuse rays (default: 104747)")
    parser.add_argument("--refine-ray-count", type=int, default=TRAINING_RAY_COUNT,
                        help="ray count for each independent grouped refinement or leaf-order sample")
    parser.add_argument("--seed", type=int, default=104759)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--compact", action="store_true", help="rebuild and profile for 64-byte GPU nodes")
    parser.add_argument("--verify", action="store_true", help="check each variant on 32,768 rays before timing")
    parser.add_argument("--diagnostics", action="store_true", help="capture supported cache, stall, and local-memory metrics")
    parser.add_argument("--record-clocks", action="store_true", help="sample GPU clocks during the measured passes")
    parser.add_argument("--ray-kind", choices=("bounce", "camera"), default="bounce")
    parser.add_argument("--camera-interior", action="append", default=[], metavar="SCENE",
                        help="place this scene's camera inside its bounds")
    parser.add_argument("--configurations", type=Path, help="JSON variant list, saved manifest, or baseline recipe")
    parser.add_argument("--reuse-trees", type=Path, help="use checksum-verified BVHs from a completed run directory")
    parser.add_argument("--build-missing-trees", action="store_true",
                        help="with --reuse-trees, build variants without a matching saved BVH")
    args = parser.parse_args()
    if args.build_missing_trees and not args.reuse_trees:
        parser.error("--build-missing-trees requires --reuse-trees")
    if args.rounds < 1 or args.rays < 1 or args.seed == args.training_seed:
        parser.error("use positive rounds and ray count, and different training and profiling seeds")
    if args.reuse_ray_count is not None and (not 0 < args.reuse_ray_count < 2**32 or
                                            not 0 <= args.reuse_seed < 2**64 or args.reuse_seed == args.seed):
        parser.error("use a positive reuse ray count, a valid reuse seed, and different reuse and profiling seeds")
    if not 0 < args.refine_ray_count < 2**32:
        parser.error("use a positive refinement ray count")
    if args.profile_rounds is None:
        args.profile_rounds = args.rounds
    if not 0 <= args.profile_rounds <= args.rounds:
        parser.error("profile rounds must be between zero and the number of timing rounds")
    args.variants = list(variants(args.leaf_cap, args.tau, args.compact))
    args.regroup_starts = {}
    frozen_regroup = False
    if args.configurations:
        configuration = json.loads(args.configurations.read_text())
        args.variants = configured_variants(args.configurations, configuration)
        frozen_regroup = isinstance(configuration, dict) and configuration.get("study") == "treelet_regroup"
        if frozen_regroup:
            if (not configuration.get("calibration_passed") or args.seed not in configuration["confirmation_seeds"] or
                    (args.rays, args.refine_ray_count, args.profile_rounds, args.rounds, args.ray_kind) !=
                    (1_000_000, 131072, 7, 9, "bounce")):
                parser.error("frozen treelet confirmation requires its held-out seeds, ray counts, and paired rounds")
            if any(digest(args.bin / binary) != configuration[f"{binary}_sha256"]
                   for binary in ("bvhtrace", "bvhbuild", "bvhrefine")):
                parser.error("frozen treelet confirmation requires the calibrated binaries")
        names = {variant.name for variant in args.variants}
        if not names or len(names) != len(args.variants) or any(not name or Path(name).name != name for name in names):
            parser.error("configuration names must be unique, nonempty file stems")
        for variant in args.variants:
            if type(variant.reuse_ray_group) is not int or not 0 <= variant.reuse_ray_group < 2**32:
                parser.error(f"{variant.name}: reuse_ray_group must be an integer between 0 and {2**32 - 1}")
            if variant.reuse_ray_group and (variant.reuse_mib or variant.objective != "mem4" or
                                            variant.source != "sa" or not variant.node_reuse_only):
                parser.error(f"{variant.name}: reuse_ray_group requires mem4, surface-area probabilities, and "
                             "node_reuse_only, and is exclusive with reuse_mib")
            if not isinstance(variant.reuse_weight, (int, float)) or not 0 <= variant.reuse_weight <= 1:
                parser.error(f"{variant.name}: reuse_weight must be a number between 0 and 1")
            if variant.reuse_weight != 1.0 and (not (variant.reuse_mib > 0 or variant.reuse_ray_group) or
                                                 not variant.node_reuse_only):
                parser.error(f"{variant.name}: changing reuse_weight requires a reuse model and node_reuse_only")
            triangle_layouts = (variant.packed_gpu, variant.dense_gpu, variant.grouped_dense_gpu)
            if sum(triangle_layouts) > 1:
                parser.error("choose at most one packed triangle layout")
            if variant.packed_triangle_cost and not (variant.packed_gpu or variant.grouped_dense_gpu):
                parser.error("packed leaf cost requires aligned packed or grouped dense GPU triangles")
            if variant.refine_mib is None and (variant.compact_refine or variant.grouped_refine or
                                               variant.batch_edits != 1):
                parser.error("replay options require a refinement capacity")
            if variant.compact_refine and (not variant.compact_gpu or any(triangle_layouts)):
                parser.error("compact replay requires compact GPU nodes with the original triangle layout")
            if variant.grouped_refine and not (variant.compact_gpu and variant.grouped_dense_gpu and
                                               variant.breadth_first and variant.lazy_stack):
                parser.error("grouped replay requires compact nodes, grouped triangles, breadth-first order, and a lazy stack")
            if type(variant.subtree_merge_limit) is not int or not 0 <= variant.subtree_merge_limit <= 131072:
                parser.error(f"{variant.name}: subtree_merge_limit must be an integer between 0 and 131072")
            if variant.refine_leaf_cap is not None and (type(variant.refine_leaf_cap) is not int or
                                                       not 1 <= variant.refine_leaf_cap <= 15):
                parser.error(f"{variant.name}: refine_leaf_cap must be an integer between 1 and 15")
            if (variant.subtree_merge_limit or variant.refine_leaf_cap is not None) and not variant.grouped_refine:
                parser.error(f"{variant.name}: subtree_merge_limit and refine_leaf_cap require grouped replay")
            if type(variant.spill_aware) is not bool:
                parser.error(f"{variant.name}: spill_aware must be a boolean")
            if variant.spill_aware and not (variant.grouped_refine and variant.subtree_merge_limit):
                parser.error(f"{variant.name}: spill-aware ranking requires grouped subtree merging")
            if type(variant.treelet_regroup) is not bool:
                parser.error(f"{variant.name}: treelet_regroup must be a boolean")
            if variant.treelet_regroup:
                if (not variant.grouped_refine or variant.objective != "msah4" or variant.compact_refine or
                        variant.batch_edits != 1 or variant.subtree_merge_limit or variant.refine_leaf_cap is not None):
                    parser.error(f"{variant.name}: treelet regrouping requires grouped MSAH replay and fixed search options")
                references = [other.name for other in args.variants
                              if other.build_settings() == variant.refinement_start_settings() and
                              other.traversal_flags() == variant.traversal_flags()]
                if not references:
                    parser.error(f"{variant.name}: include its unedited MSAH tree with the same traversal settings")
                args.regroup_starts[variant.name] = references[0]
            if variant.refine_mib is not None and variant.compact_cost and not (variant.compact_refine or
                                                                               variant.grouped_refine):
                parser.error("FP32 replay requires a full-precision starting build")
            if variant.leaf_order not in ("spatial", "frequency", "phase", "sector"):
                parser.error(f"{variant.name}: unknown leaf order {variant.leaf_order!r}")
            tile = variant.leaf_order_tile
            if type(tile) is not int or not LEAF_GROUP_WINDOW <= tile <= MAX_LEAF_ORDER_TILE or tile % LEAF_GROUP_WINDOW:
                parser.error(f"{variant.name}: leaf_order_tile must be a multiple of {LEAF_GROUP_WINDOW} "
                             f"between {LEAF_GROUP_WINDOW} and {MAX_LEAF_ORDER_TILE}")
            if variant.leaf_order == "spatial" and tile != LEAF_GROUP_WINDOW:
                parser.error(f"{variant.name}: spatial leaf order requires the default {LEAF_GROUP_WINDOW}-leaf tile")
            if variant.leaf_order != "spatial" and not (args.reuse_trees and variant.compact_gpu and
                                                        variant.grouped_dense_gpu and variant.breadth_first and
                                                        variant.lazy_stack):
                parser.error(f"{variant.name}: leaf ordering requires a saved compact, grouped, BFS, lazy-stack tree")
    treelet_run = bool(args.regroup_starts)
    args.verify = args.verify or treelet_run
    offline_seeds = set()
    if any(variant.grouped_refine for variant in args.variants):
        offline_seeds.update((REFINE_RANKING_SEED, REFINE_SELECTION_SEED))
    if any(variant.leaf_order != "spatial" for variant in args.variants):
        offline_seeds.add(REFINE_RANKING_SEED)
    if any(variant.leaf_order == "sector" for variant in args.variants):
        offline_seeds.add(REFINE_SELECTION_SEED)
    if args.seed in offline_seeds or (args.verify and args.seed + 1 in offline_seeds):
        parser.error("grouped refinement and leaf ordering require samples independent of profiling and verification rays")
    confirmation_run = any(variant.name == "finalist" for variant in args.variants)
    args.record_clocks = args.record_clocks or confirmation_run or frozen_regroup
    scenes = {}
    for entry in args.scene:
        name, separator, path = entry.partition("=")
        if not separator or not name or Path(name).name != name or name in (".", "..") or name in scenes:
            parser.error(f"expected a unique NAME=SAH2_OR_OBJ: {entry}")
        scenes[name] = Path(path)
    if args.camera_interior and (args.ray_kind != "camera" or any(name not in scenes for name in args.camera_interior)):
        parser.error("interior cameras require --ray-kind camera and a matching --scene name")
    work_dir = args.work_dir or args.bin / "matched-work" / args.output.name
    args.output.mkdir(parents=True)
    work_dir.mkdir(parents=True)
    if args.prepare_only:
        for name, source in scenes.items():
            report = args.output / name
            report.mkdir()
            prepare(args, source, work_dir / name, report)
        return
    gpu = run("nvidia-smi", "--query-gpu=name,driver_version,clocks.sm,clocks.mem", "--format=csv")
    if "RTX 5070," not in gpu:
        parser.error(f"expected an RTX 5070, got {gpu.strip()}")
    metric, metrics = None, ()
    if args.diagnostics and not args.profile_rounds:
        parser.error("--diagnostics requires profiling rounds")
    if args.profile_rounds:
        available = run("ncu", "--query-metrics", "--devices", "0", "--query-metrics-mode", "all")
        available_lines = available.splitlines()
        metric = select_metrics(available_lines)[0]
        supported = {parts[0] for line in available_lines if (parts := line.split())}
        metrics = (metric, *(item for item in DIAGNOSTIC_METRICS if args.diagnostics and item in supported))
    (args.output / "run.json").write_text(json.dumps({
        "gpu": gpu.strip(), "metric": metric, "normalized_metric": ALIASES.get(metric, metric),
        "profiling_metrics": metrics, "ray_kind": args.ray_kind, "record_clocks": args.record_clocks,
        "seed": args.seed, "rays": args.rays, "profile_rounds": args.profile_rounds, "timing_rounds": args.rounds,
        "verify": args.verify,
        "revision": run("git", "rev-parse", "HEAD").strip(),
        "bvhtrace_sha256": digest(args.bin / "bvhtrace"),
        "bvhbuild_sha256": digest(args.bin / "bvhbuild"),
        "variants": [vars(variant) for variant in args.variants],
        "binary_dir": str(args.bin.resolve()), "work_dir": str(work_dir.resolve()),
        "bvhrefine_sha256": digest(args.bin / "bvhrefine") if any(
            variant.refine_mib is not None for variant in args.variants) else None,
    }, indent=2) + "\n")
    with (args.output / "matched.csv").open("w", newline="", buffering=1) as handle:
        measurements = csv.writer(handle)
        measurements.writerow(FIELDS)
        for name, source in scenes.items():
            work = work_dir / name
            report = args.output / name
            report.mkdir()
            rays = prepare(args, source, work, report)
            print(f"{name}: prepared {len(args.variants)} builds", flush=True)
            if confirmation_run or treelet_run:
                base = work / "sah2.bvh" if source.suffix == ".obj" else source
                trees = [work / f"{variant.name}.bvh" for variant in args.variants]
                (report / "geometry-validation.log").write_text(run("python3", VALIDATOR, base, *trees))
            with sample_clocks(report, args.record_clocks):
                profile(args, work, report, rays, metrics, measurements)


if __name__ == "__main__":
    main()
