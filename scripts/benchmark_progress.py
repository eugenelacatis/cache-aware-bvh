#!/usr/bin/env python3
"""Show RTX 5070 progress from the same logs used to archive the run."""
import argparse
import fcntl
import os
from pathlib import Path
import re
import subprocess
import time

RESULTS = Path(__file__).resolve().parents[1] / "results"
INTERVAL = 2
HEARTBEAT = 15


def lines(path):
    """Ignore a partial final record while a benchmark is appending."""
    try:
        content = path.read_text(errors="replace")
    except FileNotFoundError:
        return []
    return content.rpartition("\n")[0].splitlines()


def progress(root, suite):
    log = lines(root / f"{suite}.log")
    prefix = [suite]
    if suite == "track1":
        folder = root / "track1"
        count = len(lines(folder / "gpu_timing.csv")[1:])
        # The profile launcher restores all eight scenes. Partial timing-only
        # runs can omit Dragon and Sponza, so only show the full denominator here.
        if root.name.startswith("rtx5070-profiled-"):
            total = 8 * 12 * 4  # scenes × tree configurations × ray workloads
            prefix.append(f"{count}/{total} timed ({count/total:.1%})")
        else:
            prefix.append(f"{count} timings")
        if any(line.startswith("Nsight Compute counters:") for line in log):
            captures = sum(",dram__bytes_read.sum," in line for line in lines(folder / "ncu_metrics.csv"))
            prefix.append(f"{captures} Nsight captures")
    # Extract the latest useful detail rather than printing entire tool reports.
    scene = detail = stage = ""
    warnings = 0
    for line in log:
        line = line.strip()
        if line.startswith(("warning:", "error:", "==ERROR==")):
            warnings += 1
        if line.startswith("=== RTX 5070 study,"):
            stage = line.split(", ", 1)[1].rstrip(" =")
            scene = detail = ""
        elif line.startswith("=== Scene: "):
            scene = line.removeprefix("=== Scene: ").rstrip(" =")
            detail = "preparing inputs"
        elif line.startswith(("Output  ", "Tree  ")):
            detail = Path(line.split(maxsplit=1)[1]).name
        elif line.startswith("Workload  "):
            detail += " · " + line.split(maxsplit=1)[1]
        elif line.startswith("Timing  "):
            detail += " · " + line.split(" mean")[0].split(maxsplit=1)[1]
        elif scene and line.startswith(f"[{scene}] "):
            detail = line.split("] ", 1)[1].rstrip(".")
        elif line.startswith(("GPU ", "Building ", "Preparing ", "Profiling ", "Nsight Compute counters:",
                              "warning:", "error:", "==ERROR==", "Traceback", "Done.", "Finished ")):
            detail = line
        elif "round " in line or ": prepared " in line or ": all arms " in line or ": excluded " in line:
            detail = line
        elif suite == "compression" and re.match(r"^\w+ \d+ \w+ \w+ [\d.]+$", line):
            name, repeat, tree, layout, ms = line.split()
            detail = f"{name} · pass {int(repeat)+1} · {tree} {layout} · {ms} ms"
    if warnings:
        prefix.append(f"{warnings} warning/error lines in {suite}.log")
    return " | ".join(filter(None, [*prefix, stage, scene, detail]))


class Display:
    def __init__(self):
        self.previous = None
        self.last_print = 0
        self.changed = 0

    def update(self, message):
        now = time.monotonic()
        if message != self.previous:
            self.previous = message
            self.changed = now
        elif now - self.last_print < HEARTBEAT:
            return
        else:
            message += f" | no new progress for {int(now - self.changed)}s"
        print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)
        self.last_print = now


def run(root, suite, command):
    display = Display()
    mode = "a" if suite == "track1" and "--resume" in command else "w"
    with (root / f"{suite}.log").open(mode) as log:
        with subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                              env={**os.environ, "PYTHONUNBUFFERED": "1"}) as child:
            while True:
                try:
                    code = child.wait(timeout=INTERVAL)
                except subprocess.TimeoutExpired:
                    display.update(progress(root, suite))
                else:
                    display.update(progress(root, suite))
                    return code


def launcher_stopped(root):
    """A timestamped profile holds an exclusive lock throughout the sweep."""
    if root.parent.resolve() != RESULTS or not root.name.startswith("rtx5070-profiled-"):
        return False
    with Path(__file__).with_name("profile_5070.sh").open() as launcher:
        try:
            fcntl.flock(launcher, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return False
        return True


def watch(root, once=False):
    print(f"Following {root.name}", flush=True)
    display = Display()
    while True:
        status = lines(root / "status")
        if status:
            event, suite = status[-1].split(maxsplit=1)
            if event == "Starting":
                display.update(progress(root, suite))
                if launcher_stopped(root):
                    print(f"Stopped during {suite}. No profile launcher is running. Saved results: {root}")
                    if suite == "track1":
                        print(f"Resume with ./scripts/profile_5070.sh --resume {root.name}")
                    return 1
            else:
                display.update(status[-1])
                if event == "Passed" and suite == "track1" and (root / "track1-only.complete").exists():
                    return 0
                if suite == "overlap":
                    # A successful resume supersedes the original Track 1 failure.
                    latest = {name: state for state, name in (line.split(maxsplit=1) for line in status)}
                    return int(any(state != "Passed" for state in latest.values()))
                if launcher_stopped(root):
                    print(f"Profile launcher stopped after {status[-1]}. Saved results: {root}")
                    return 1
        if once:
            return 0
        time.sleep(INTERVAL)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="Default: latest profiled run")
    parser.add_argument("--once", action="store_true", help="Show one snapshot and exit")
    parser.add_argument("--run", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.run:
        return run(args.directory, args.run[0], args.run[1:])
    root = args.directory
    if root is None:
        candidates = sorted(RESULTS.glob("rtx5070-profiled-*/status"))
        if not candidates:
            parser.error("No profiled runs with a status file found")
        root = candidates[-1].parent
    if not (root / "status").is_file():
        parser.error(f"Missing {root}/status")
    try:
        return watch(root, args.once)
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    raise SystemExit(main())
