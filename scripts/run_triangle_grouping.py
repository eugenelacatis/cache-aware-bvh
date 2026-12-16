"""Run one matched RTX 5070 triangle-grouping experiment on archived rays."""

import argparse
import csv
import json
import random
import statistics
import sys
from pathlib import Path

from ncu_metrics import format_metrics
from run_matched_bvh4 import digest, run


ROOT = Path(__file__).resolve().parents[1]
SCENES = {
    "bistro_exterior": ("rtx5070-bvh4-treelet-regroup-calibration", "bistro_exterior.obj", ()),
    "dragon": ("rtx5070-bvh4-grouped-tau-confirm-105269", "dragon.obj", ()),
    "sponza_2x2x1": ("rtx5070-bvh4-grouped-tau-confirm-105269", "sponza.obj", ("--grid", "2,2,1")),
}
TRAVERSAL = ("--compact-nodes", "--grouped-dense-triangles", "--lazy-stack")
TIMING_FIELDS = ("mean_ms", "tree_bytes", "boxes_per_ray", "tris_tested_per_ray")
BRANCH_SAMPLES = (("ranking", 104741), ("selection", 104743))


def archive_inputs(archive, scene):
    manifest = json.loads((archive / scene / "inputs.json").read_text())
    work = Path(json.loads((archive / "run.json").read_text())["work_dir"]) / scene
    inputs = {
        Path(manifest["base_tree"]): manifest["base_sha256"],
        work / "tuned_msah4.bvh": manifest["trees_sha256"]["tuned_msah4"],
        work / "calibration.rays": manifest["profile_rays_sha256"],
    }
    for label, filename in (("verification_rays_sha256", "verify.rays"),
                            ("brute_force_rays_sha256", "bruteforce.rays")):
        if label in manifest:
            inputs[work / filename] = manifest[label]
    for path, expected in inputs.items():
        if digest(path) != expected:
            raise ValueError(f"Archive checksum differs for {path}")
    return work, Path(manifest["base_tree"]), manifest["profile_seed"]


def prepare(args, scene, work, base, output):
    start = work / "tuned_msah4.bvh"
    arms = {"baseline": (start, TRAVERSAL)}
    if args.experiment == "shared":
        arms["baseline"] = (start, (*TRAVERSAL, "--vertex-reuse"))
        arms["shared_vertices"] = (start, (*TRAVERSAL, "--sibling-vertex-reuse"))
        if args.include_selective_siblings:
            arms["shared_indexed_only"] = (start, (*TRAVERSAL, "--sibling-vertex-reuse", "--sibling-indexed-only"))
    elif args.experiment == "shared-next":
        sibling = (*TRAVERSAL, "--sibling-vertex-reuse")
        arms["baseline"] = (start, sibling)
        for change in args.shared_change or ():
            if change == "persist":
                window = ("--persist-leaf-kib", str(args.persist_kib))
                arms["shared_persist"] = (start, (*sibling, *window))
                arms["indexed_persist"] = (start, (*TRAVERSAL, "--vertex-reuse", *window))
            elif change == "larger-groups":
                arms["larger_groups"] = (start, (*sibling, "--sibling-max-leaves", "4"))
            elif change == "decoder":
                arms["fast_decoder"] = (start, (*sibling, "--sibling-fast-decode"))
            elif change == "tails":
                arms["filled_tails"] = (start, (*sibling, "--sibling-fill-tails"))
            elif change in ("combined-layout", "combined-decoder", "combined-persist"):
                layout = (*sibling, "--sibling-max-leaves", "4", "--sibling-fill-tails")
                if change == "combined-decoder":
                    layout = (*layout, "--sibling-fast-decode")
                if change == "combined-persist":
                    layout = (*layout, "--persist-leaf-kib", str(args.persist_kib))
                arms[change.replace("-", "_")] = (start, layout)
        for label, layout, budgets in (
            ("decoder_l2", (), args.decoder_window_kib),
            ("packed_decoder_l2", ("--sibling-max-leaves", "4", "--sibling-fill-tails"),
             args.packed_decoder_window_kib),
        ):
            for kib in budgets:
                arm = (*sibling, *layout, "--sibling-fast-decode", "--persist-leaf-kib", str(kib))
                arms[f"{label}_{kib}"] = (start, arm)
        layout = (*sibling, "--sibling-max-leaves", "4", "--sibling-fill-tails")
        for threads, slots, kib in args.packed_decoder_launch:
            arm = (*layout, "--sibling-fast-decode", "--persist-leaf-kib", str(kib),
                   "--sibling-block-threads", str(threads), "--sibling-stack-slots", str(slots))
            arms[f"packed_decoder_{threads}t_{slots}s_l2_{kib}"] = (start, arm)
        for label, ordering, budgets in (
            ("packed_prepared", (), args.packed_prepared_window_kib),
            ("packed_ordered", ("--sibling-register-child-order",), args.packed_ordered_window_kib),
            ("packed_direct", ("--sibling-direct-child-order",), args.packed_direct_window_kib),
        ):
            for kib in budgets:
                arm = (*layout, "--sibling-prepared-decode", *ordering, "--persist-leaf-kib", str(kib))
                arms[f"{label}_l2_{kib}"] = (start, arm)
    elif args.experiment == "overlap":
        _, mesh, grid = SCENES[scene]
        modified_base = output / "overlap_sah2.bvh"
        build = args.bin / "bvhbuild"
        log = [run(build, ROOT / "meshes" / mesh, modified_base, "--kind", "sah2", *grid,
                   "--split-overlap-weight", str(args.overlap_weight))]
        for arm, kind, flags in (
            ("overlap_msah4", "msah4", ()),
            ("overlap_mem4", "mem4", ("--tau", "0.1", "--node-reuse-only")),
        ):
            raw, tree = output / f"{arm}-unordered.bvh", output / f"{arm}.bvh"
            log.append(run(build, modified_base, raw, "--kind", kind, "--max-leaf", "8",
                           "--compact-node-cost", "--packed-triangle-cost", "--box-test-cost", "0.25",
                           *flags))
            run(sys.executable, ROOT / "tools/reorder_bvh4.py", raw, tree)
            arms[arm] = (tree, TRAVERSAL)
        (output / "build.log").write_text("".join(log))
    else:
        samples = []
        for label, seed in BRANCH_SAMPLES:
            rays = output / f"{label}.rays"
            run(args.bin / "raygen", base, rays, str(args.train_rays), str(seed), "--kind", "bounce")
            samples.append(rays)
        for arm, capacity in (("rebuild_cold", "0"), ("rebuild_cache24", "24")):
            tree = output / f"{arm}.bvh"
            log = run(args.bin / "bvhrefine", start, *samples, tree, capacity, "8", "--rebuild-branches")
            (output / f"{arm}-build.log").write_text(log)
            arms[arm] = (tree, TRAVERSAL)
    log = run(sys.executable, ROOT / "tools/validate_bvh4_study.py", base,
              *dict.fromkeys(tree for tree, _ in arms.values()))
    (output / "geometry-validation.log").write_text(log)
    return arms


def benchmark(args, scene, seed, work, output, arms):
    tracer = args.bin / "bvhtrace"
    rays = work / "calibration.rays"
    verify = []
    signatures = {}
    manifest = {}
    for arm, (tree, flags) in arms.items():
        checksum = digest(tree)
        profile_as = signatures.setdefault((checksum, flags), arm)
        manifest[arm] = {"tree": str(tree), "sha256": checksum, "flags": flags, "profile_as": profile_as}
    profiled = {arm: arms[arm] for arm in signatures.values()}
    (output / "inputs.json").write_text(json.dumps({
        "seed": seed, "rays": str(rays), "ray_sha256": digest(rays),
        "verify_ray_sha256": digest(work / "verify.rays"),
        "brute_force_ray_sha256": digest(work / "bruteforce.rays"),
        "arms": manifest,
    }, indent=2) + "\n")
    for arm, (tree, flags) in profiled.items():
        verify.append(f"{arm}\n")
        verify.append(run(tracer, tree, work / "verify.rays", *flags, "--verify", "--warmup", "0",
                          "--iters", "1"))
    for tree in dict.fromkeys(tree for tree, _ in profiled.values()):
        verify.append(run(args.bin / "bruteforce", tree, work / "bruteforce.rays"))
    (output / "verification.log").write_text("".join(verify))

    rng = random.Random(seed)
    timing_flags = ("--queue-timing",) if args.queue_timing else ()
    timing_sequence, profiling_sequence = list(profiled), list(profiled)
    if args.balanced_order:
        rng.shuffle(timing_sequence)
        rng.shuffle(profiling_sequence)
    with (output / "paired.csv").open("w", newline="") as handle:
        fields = ("round", "arm", "dram_bytes_per_ray", *TIMING_FIELDS, "timing_order", "profile_order")
        writer = csv.DictWriter(handle, fields)
        writer.writeheader()
        if len(profiled) == 1:
            print(f"{scene}: all arms have identical trees and tracer options", flush=True)
            return
        for round_index in range(1, args.rounds + 1):
            if args.balanced_order:
                shift = (round_index - 1) % len(profiled)
                order = timing_sequence[shift:] + timing_sequence[:shift]
            else:
                order = list(profiled)
                rng.shuffle(order)
            timing_order = {arm: index for index, arm in enumerate(order, 1)}
            times = {}
            for arm in order:
                tree, flags = arms[arm]
                timing = output / f"{arm}-{round_index}-timing.csv"
                run(tracer, tree, rays, *flags, *timing_flags, "--warmup", str(args.warmup), "--iters", str(args.launches),
                    "--stats", "--scene", scene, "--csv", timing)
                with timing.open() as report:
                    times[arm] = next(csv.DictReader(report))
            if args.balanced_order:
                order = profiling_sequence[shift:] + profiling_sequence[:shift]
            else:
                rng.shuffle(order)
            for profile_order, arm in enumerate(order, 1):
                tree, flags = arms[arm]
                if args.timing_only:
                    writer.writerow({"round": round_index, "arm": arm, "timing_order": timing_order[arm],
                                     **{field: times[arm][field] for field in TIMING_FIELDS}})
                    continue
                raw = run(args.ncu, "--cache-control", "none", "--clock-control", "base", "--csv",
                          "--print-metric-name", "name", "--print-units", "base", "--metrics", args.metric,
                          "--replay-mode", "app-range", "--launch-count", "1", tracer, tree, rays, *flags,
                          "--warmup", str(args.warmup), "--profile-range", str(args.launches), "--iters", "1")
                (output / f"{arm}-{round_index}-ncu.log").write_text(raw)
                _, _, _, _, _, unit, count = format_metrics(
                    raw.splitlines(), (scene, arm, "bounce", "closest"), (args.metric,)
                )[0]
                row = times[arm]
                if unit != "byte" or float(count) <= 0:
                    raise ValueError(f"Unexpected DRAM counter for {scene}/{arm}: {count} {unit}")
                writer.writerow({"round": round_index, "arm": arm,
                                 "dram_bytes_per_ray": float(count) / (args.launches * int(row["rays"])),
                                 **{field: row[field] for field in TIMING_FIELDS},
                                 "timing_order": timing_order[arm], "profile_order": profile_order})
                handle.flush()
            print(f"{scene} paired round {round_index}/{args.rounds}", flush=True)


def summarize(output, scenes):
    rows = []
    for scene in scenes:
        with (output / scene / "paired.csv").open() as handle:
            lookup = {(row["arm"], row["round"]): row for row in csv.DictReader(handle)}
        manifest = json.loads((output / scene / "inputs.json").read_text())["arms"]
        for arm in sorted(set(manifest) - {"baseline"}):
            for control in ("baseline", {"rebuild_cache24": "rebuild_cold",
                                           "overlap_mem4": "overlap_msah4",
                                           "shared_persist": "indexed_persist"}.get(arm)):
                if control is None:
                    continue
                profile = manifest[arm]["profile_as"]
                reference = manifest[control]["profile_as"]
                identical = profile == reference
                deltas = {
                    field: [0.0] if identical else
                    [100 * (float(row[field]) / float(lookup[reference, index][field]) - 1)
                     for (name, index), row in lookup.items() if name == profile]
                    for field in ("dram_bytes_per_ray", "mean_ms", "tree_bytes")
                }
                dram = deltas["dram_bytes_per_ray"]
                times = deltas["mean_ms"]
                row = {"scene": scene, "arm": arm, "control": control,
                       "identical_inputs": identical, "rounds": 0 if identical else len(dram),
                       **{f"{field}_pct": statistics.median(values) for field, values in deltas.items()},
                       "dram_min_pct": min(dram), "dram_max_pct": max(dram),
                       "time_min_pct": min(times), "time_max_pct": max(times),
                       "rounds_within_time_limit": sum(value <= 1 for value in times) if not identical else 0,
                       "rounds_over_one_pct": sum(value < -1 for value in dram)}
                rows.append(row)
                print(f"{scene} {arm} vs {control}  DRAM {row['dram_bytes_per_ray_pct']:+.2f}%"
                      f"  time {row['mean_ms_pct']:+.2f}%  worst {row['time_max_pct']:+.2f}%"
                      f"  within +1% {row['rounds_within_time_limit']}/{row['rounds']}", flush=True)
    with (output / "summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", choices=("branches", "shared", "shared-next", "overlap"))
    parser.add_argument("--bin", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--output", type=lambda value: Path(value).resolve(), required=True)
    parser.add_argument("--scene", action="append", choices=SCENES)
    parser.add_argument("--reference", action="append", default=[], metavar="SCENE=RESULT_DIRECTORY")
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--warmup", type=int, default=48)
    parser.add_argument("--launches", type=int, default=64)
    parser.add_argument("--queue-timing", action="store_true",
                        help="queue all timed launches in each batch before waiting on their CUDA events")
    parser.add_argument("--balanced-order", action="store_true",
                        help="rotate fixed randomized arm orders to balance positions across rounds")
    parser.add_argument("--train-rays", type=int, default=131072)
    parser.add_argument("--overlap-weight", type=float, default=0.5)
    parser.add_argument("--include-selective-siblings", action="store_true",
                        help="also test sharing between leaves that already use the indexed decoder")
    parser.add_argument("--shared-change", action="append",
                        choices=("persist", "larger-groups", "decoder", "tails", "combined-layout",
                                 "combined-decoder", "combined-persist"),
                        help="compare the selected change with the existing sibling packing")
    parser.add_argument("--persist-kib", type=int, default=9216,
                        help="leaf cache budget used by the matched persistence arms")
    parser.add_argument("--decoder-window-kib", action="append", type=int, default=[], metavar="KIB",
                        help="test the fast decoder with this leaf cache budget, repeatable")
    parser.add_argument("--packed-decoder-window-kib", action="append", type=int, default=[], metavar="KIB",
                        help="test larger tables, filled padding, and the fast decoder with this budget")
    parser.add_argument("--packed-decoder-launch", action="append", type=int, nargs=3, default=[],
                        metavar=("THREADS", "SLOTS", "KIB"), help="test a fast decoder launch configuration")
    parser.add_argument("--packed-prepared-window-kib", action="append", type=int, default=[], metavar="KIB",
                        help="test the prepared decoder with this leaf cache budget")
    parser.add_argument("--packed-ordered-window-kib", action="append", type=int, default=[], metavar="KIB",
                        help="test register child sorting with the prepared decoder and this leaf cache budget")
    parser.add_argument("--packed-direct-window-kib", action="append", type=int, default=[], metavar="KIB",
                        help="test direct child descent with the prepared decoder and this leaf cache budget")
    parser.add_argument("--timing-only", action="store_true", help="Skip Nsight and leave DRAM fields blank")
    parser.add_argument("--ncu", default="ncu")
    parser.add_argument("--metric", default="dram__bytes_op_read.sum")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--prepare-only", action="store_true", help="build and validate trees without GPU access")
    stage.add_argument("--profile-only", action="store_true", help="profile trees from --prepare-only in this output")
    args = parser.parse_args()
    if min(args.rounds, args.launches, args.train_rays) < 1 or args.warmup < 0:
        parser.error("rounds, launches and training rays must be positive, and warmup nonnegative")
    if args.include_selective_siblings and args.experiment != "shared":
        parser.error("--include-selective-siblings requires the shared experiment")
    scenes = args.scene or list(SCENES)
    try:
        overrides = dict(item.split("=", 1) for item in args.reference)
    except ValueError:
        parser.error("--reference expects SCENE=RESULT_DIRECTORY")
    if overrides.keys() - set(scenes) or any(not path for path in overrides.values()):
        parser.error("--reference must name a selected scene and an archive path")
    origins = {}
    for scene in scenes:
        reference = SCENES[scene][0]
        local = ROOT / "results" / reference
        origins[scene] = local if local.is_dir() else args.bin / "calibration" / reference
    if args.profile_only:
        previous = json.loads((args.output / "preparation.json").read_text())
        if previous["settings"]["experiment"] != args.experiment or previous["scenes"] != scenes:
            parser.error("the experiment and scenes must match the prepared output")
        origins.update(previous.get("references", dict(item.split("=", 1)
                                                      for item in previous["settings"]["reference"])))
        args.overlap_weight = previous["settings"]["overlap_weight"]
        args.train_rays = previous["settings"]["train_rays"]
        args.include_selective_siblings = previous["settings"].get("include_selective_siblings", False)
        args.shared_change = previous["settings"].get("shared_change")
        args.persist_kib = previous["settings"].get("persist_kib", 9216)
        args.decoder_window_kib = previous["settings"].get("decoder_window_kib", [])
        args.packed_decoder_window_kib = previous["settings"].get("packed_decoder_window_kib", [])
        args.packed_decoder_launch = previous["settings"].get("packed_decoder_launch", [])
        args.packed_prepared_window_kib = previous["settings"].get("packed_prepared_window_kib", [])
        args.packed_ordered_window_kib = previous["settings"].get("packed_ordered_window_kib", [])
        args.packed_direct_window_kib = previous["settings"].get("packed_direct_window_kib", [])
    windows = (*args.decoder_window_kib, *args.packed_decoder_window_kib, *args.packed_prepared_window_kib,
               *args.packed_ordered_window_kib, *args.packed_direct_window_kib,
               *(kib for _, _, kib in args.packed_decoder_launch))
    if args.experiment == "shared-next":
        if not (args.shared_change or windows) or any(kib < 1 for kib in (args.persist_kib, *windows)):
            parser.error("shared-next requires at least one change and positive cache budgets")
        if any(min(threads, slots) < 1 for threads, slots, _ in args.packed_decoder_launch):
            parser.error("block size and stack slots must be positive")
    elif args.shared_change or windows:
        parser.error("shared layout and decoder changes require the shared-next experiment")
    references = {scene: Path(overrides.get(scene, origins[scene])).resolve() for scene in scenes}
    metadata = {"settings": vars(args), "scenes": scenes, "references": references,
                "revision": run("git", "-C", ROOT, "rev-parse", "HEAD").strip(),
                "runner_sha256": digest(Path(__file__))}
    if args.profile_only:
        metadata["preparation_sha256"] = digest(args.output / "preparation.json")
    else:
        builder_tools = {"overlap": ("bvhbuild",), "shared": (), "shared-next": (),
                         "branches": ("raygen", "bvhrefine")}
        metadata["preparation_tools"] = {name: digest(args.bin / name)
                                         for name in builder_tools[args.experiment]}
        args.output.mkdir(parents=True)
        (args.output / "preparation.json").write_text(json.dumps(metadata, default=str, indent=2) + "\n")
    if not args.prepare_only:
        metadata.update(tracer_sha256=digest(args.bin / "bvhtrace"),
                        gpu=run("nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader").strip())
        with (args.output / "run.json").open("x") as handle:
            json.dump(metadata, handle, default=str, indent=2)
            handle.write("\n")
    for scene in scenes:
        archive = references[scene]
        work, base, seed = archive_inputs(archive, scene)
        if args.experiment == "branches" and seed in {sample_seed for _, sample_seed in BRANCH_SAMPLES}:
            raise ValueError(f"{archive} reuses a branch ranking or selection seed")
        output = args.output / scene
        prepared = output / "prepared.json"
        if args.profile_only:
            original = Path(origins[scene]).resolve()
            if archive != original:
                old_input = json.loads((original / scene / "inputs.json").read_text())
                new_input = json.loads((archive / scene / "inputs.json").read_text())
                if old_input["base_sha256"] != new_input["base_sha256"]:
                    raise ValueError(f"{archive} uses a different binary input for {scene}")
            arms = {}
            for name, record in json.loads(prepared.read_text()).items():
                tree = Path(record["tree"])
                if digest(tree) != record["sha256"]:
                    raise ValueError(f"Prepared tree has changed: {tree}")
                arms[name] = (tree, tuple(record["flags"]))
        else:
            output.mkdir()
            print(f"Preparing {scene}", flush=True)
            arms = prepare(args, scene, work, base, output)
            prepared.write_text(json.dumps({name: {"tree": str(tree), "flags": flags, "sha256": digest(tree)}
                                            for name, (tree, flags) in arms.items()}, indent=2) + "\n")
        if not args.prepare_only:
            benchmark(args, scene, seed, work, output, arms)
    if not args.prepare_only and not args.timing_only:
        summarize(args.output, scenes)


if __name__ == "__main__":
    main()
