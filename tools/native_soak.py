"""Run a serial 50-plane replay in one Windows process through the Native DLL."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import psutil

from native_benchmark import FROZEN_RC, latency
from pollen_edf.dataset import load_dataset
from pollen_edf.experiments import ensure_separate_output, machine_information
from pollen_edf.images import png_info, sha256
from pollen_edf.native_abi import NativeFailure, NativeLibrary
from pollen_edf.native_engine import NativeOptions
from pollen_edf.records import timestamp, write_json


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--views", type=int, default=121)
    parser.add_argument("--threads", type=int, default=NativeOptions.threads)
    parser.add_argument("--tile-size", type=int, default=NativeOptions.tile_size)
    parser.add_argument("--memory-mib", type=int, default=0)
    args = parser.parse_args()
    if args.views < 1:
        parser.error("--views must be positive.")
    datasets = [load_dataset(path.resolve(strict=True)) for path in args.index]
    root = args.output.resolve()
    for dataset in datasets:
        ensure_separate_output(root, dataset)
    all_views = [stack for dataset in datasets for stack in dataset.stacks]
    stacks = [stack for stack in all_views if len(stack.frames) == 50 and stack.metadata.get("source_size") == [4096, 3000]]
    if not stacks or len({stack.id for stack in stacks}) != len(stacks):
        parser.error("Use distinct indexed 4096 x 3000 x 50 views.")
    if any(not frame.expected_sha256 for stack in stacks for frame in stack.frames):
        parser.error("Every frame must have a frozen SHA-256.")
    if args.views < len(stacks):
        stacks = stacks[:args.views]
    options = NativeOptions(threads=args.threads, tile_size=args.tile_size, memory_mib=args.memory_mib)
    options.validate(50)
    dll = NativeLibrary()
    proc = psutil.Process()

    def resources():
        info = proc.memory_info()
        return {"rss_bytes": info.rss, "private_bytes": info.private, "handles": proc.num_handles(),
                "threads": proc.num_threads()}

    root.mkdir(parents=True, exist_ok=False)
    started = timestamp()
    write_json(root / "run.json", {
        "started": started, "pid": proc.pid, "machine": machine_information(), "engine": dll.capabilities.record(),
        "indices": {str(path.resolve()): sha256(path) for path in args.index}, "frozen_rc_sha256": sha256(FROZEN_RC),
        "unique_views": len(stacks), "requested_trials": args.views, "options": asdict(options),
        "initial_resources": resources(), "provenance": "Replays indexed real acquisitions; OS cache unmanaged.",
    })
    rows = []
    for i in range(args.views):
        stack = stacks[i % len(stacks)]
        paths = [frame.path for frame in stack.frames]
        hashes = [frame.expected_sha256 for frame in stack.frames]
        work = root / f"{i+1:03d}-{stack.id}"
        work.mkdir()
        result = work / "fused.png"
        start = perf_counter()
        try:
            stats = dll.fuse(paths, work, options, hashes=hashes)
            info = png_info(result)
            if [info["width"], info["height"]] != [4096, 3000]:
                raise ValueError("Native result size differs from the standard field.")
            status, diagnostic = "success", ""
        except (NativeFailure, OSError, ValueError) as error:
            stats, info = {}, {}
            status, diagnostic = "failed", str(error)
        wall = perf_counter() - start
        row = {"view": stack.id, "frames": 50, "repeat": 1 + i // len(stacks), "options": asdict(options),
               "status": status, "diagnostic": diagnostic, "input_sha256": hashes, "end_to_end_s": wall,
               "output": str(result) if info else None, "run_dir": work.name, "stages": stats,
               "files": {"fused.png": info} if info else {}, "post_verify_resources": resources()}
        write_json(work / "run.json", row)
        rows.append(row)
        write_json(root / "trials.json", rows)
        print(f"{i+1:03d}/{args.views} {stack.id} {status} {wall:.3f}s", flush=True)
        if status != "success":
            break
    times = [row["end_to_end_s"] for row in rows if row["status"] == "success"]
    write_json(root / "summary.json", {
        "started": started, "completed": timestamp(), "unique_views": len(stacks), "requested": args.views,
        "success": len(times), "first_s": times[0] if times else None, "all": latency(times),
        "after_first": latency(times[1:]),
        "total_measured_s": sum(times), "final_resources": resources(),
    })
    return int(len(times) != args.views)


if __name__ == "__main__":
    raise SystemExit(main())
