"""Run serial, verified, full-resolution RC07 and Native trials."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from threading import Event
from time import perf_counter

import numpy as np

from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import ensure_separate_output, machine_information
from pollen_edf.images import sha256
from pollen_edf.pollen_algorithm import PollenEDFOptions
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.rc_engine import load_rc_config
from pollen_edf.records import read_json, timestamp, write_json

REPO = Path(__file__).resolve().parents[1]
FROZEN_RC = REPO / "docs/reports/2026-12-01-production-rc/assets/frozen-rc.yaml"
REPRESENTATIVE = (
    "20250423_000246_v004", "20250423_000246_v008", "20250423_000907_v009",
    "20250423_004157_v005", "20250423_004157_v014",
)


def latency(values: list[float]) -> dict:
    if not values:
        return {"n": 0}
    return {"n": len(values), **{
        f"p{p}_s": float(np.percentile(values, p)) for p in (50, 90, 95, 99)
    }, "max_s": max(values)}


def read_trials(root: Path) -> list[dict]:
    path = root / "trials.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or any(not isinstance(row, dict) for row in rows):
        raise ValueError(f"Expected an ordered run list at {path}")
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--engine", choices=("rc07", "native"), required=True)
    parser.add_argument("--view", action="append")
    parser.add_argument("--all", action="store_true", help="Use all indexed views in index order.")
    parser.add_argument("--exclude-view", action="append", default=[])
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--threads", type=int, action="append")
    parser.add_argument("--tile-size", type=int)
    parser.add_argument("--memory-mib", type=int, default=0)
    parser.add_argument("--helicon-fallback", type=Path, help="Run Helicon B 8/4 after a verified failure.")
    parser.add_argument("--timeout", type=float, default=900)
    args = parser.parse_args()
    if args.repeat < 1 or (args.all and args.view):
        parser.error("Use a positive repeat count and choose either --all or --view.")
    datasets = [load_dataset(path.resolve(strict=True)) for path in args.index]
    root = args.output.resolve()
    for dataset in datasets:
        ensure_separate_output(root, dataset)
    stacks = {stack.id: stack for dataset in datasets for stack in dataset.stacks}
    if len(stacks) != sum(len(dataset.stacks) for dataset in datasets):
        parser.error("View IDs must be unique across indices.")
    selected = list(stacks) if args.all else args.view or list(REPRESENTATIVE)
    if unknown := (set(selected) | set(args.exclude_view)) - stacks.keys():
        parser.error(f"Unknown view IDs: {', '.join(sorted(unknown))}")
    selected = [name for name in selected if name not in args.exclude_view]
    if not selected:
        parser.error("Select at least one view.")
    views = [stacks[name] for name in selected]
    if any(not frame.expected_sha256 for view in views for frame in view.frames):
        parser.error("Use indices with SHA-256 for every frame.")
    if args.engine == "rc07":
        if args.tile_size or args.memory_mib:
            parser.error("--tile-size and --memory-mib are Native options.")
        backend = PollenEDFEngine()
        threads = args.threads or [4]
        frozen = load_rc_config(FROZEN_RC)

        def options(n):
            return PollenEDFOptions(rc=frozen, depth=False, threads=n)
    else:
        from pollen_edf.native_engine import NativeEngine, NativeOptions

        backend = NativeEngine()
        threads = args.threads or [NativeOptions.threads]

        def options(n):
            return NativeOptions(threads=n, tile_size=args.tile_size or NativeOptions.tile_size,
                                 memory_mib=args.memory_mib)

    caps = backend.validate_environment()
    root.mkdir(parents=True, exist_ok=False)
    started = timestamp()
    write_json(root / "run.json", {
        "engine": caps.record(), "machine": machine_information(), "started": started,
        "indices": {str(path.resolve()): sha256(path) for path in args.index},
        "frozen_rc_sha256": sha256(FROZEN_RC), "views": selected, "repeat": args.repeat,
        "threads": threads, "cache_control": "OS cache unmanaged; first invocation recorded separately",
        "provenance": [{"name": dataset.name, "provenance": dataset.provenance} for dataset in datasets],
    })
    rows = []
    for n in threads:
        for repeat in range(args.repeat):
            for view in views:
                hashes = tuple(frame.expected_sha256 for frame in view.frames)
                paths = tuple(frame.path for frame in view.frames)
                trial = root / f"{len(rows) + 1:03d}-t{n}-{view.id}"
                settings = options(n)
                begin = perf_counter()
                run = backend.fuse(FusionRequest(paths, trial, settings, args.timeout, Event(), None, hashes))
                wall = perf_counter() - begin
                row = {
                    **asdict(run), "options": asdict(settings), "view": view.id, "frames": len(paths),
                    "input_sha256": list(hashes), "threads": n, "repeat": repeat + 1,
                    "run_dir": trial.name, "end_to_end_s": wall,
                    "output": str(run.output) if run.output else None,
                    "depth": str(run.depth) if run.depth else None, "log": str(run.log),
                    "stages": read_json(trial / "stages.json") if run.status == "success" else {},
                }
                if args.helicon_fallback and run.status in ("failed", "timed_out"):
                    from v02_benchmark import helicon_run

                    fallback = trial / "helicon-fallback"
                    try:
                        helicon_run(args.helicon_fallback.resolve(strict=True), view, fallback, Event())
                        record = read_json(fallback / "run.json")
                        row["fallback"] = {"engine": "helicon", "status": record["status"],
                                           "record": str(fallback / "run.json")}
                    except (OSError, ValueError, RuntimeError) as error:
                        row["fallback"] = {"engine": "helicon", "status": "failed", "diagnostic": str(error),
                                           "record": str(fallback / "run.json")}
                write_json(trial / "run.json", row)
                rows.append(row)
                write_json(root / "trials.json", rows)
                print(f"{args.engine} t={n} {view.id} {len(paths)} planes {run.status} {wall:.3f}s", flush=True)
    groups = []
    for n in dict.fromkeys(threads):
        trials = [row for row in rows if row["threads"] == n]
        clean = [row for row in trials if row["status"] == "success"]
        standard = [row for row in clean if row["frames"] == 50
                    and [row["files"]["fused.png"][k] for k in ("width", "height")] == [4096, 3000]]
        groups.append({"threads": n, "attempted": len(trials), "failures": len(trials) - len(clean),
                       "first_s": trials[0]["end_to_end_s"], "all": latency([r["end_to_end_s"] for r in clean]),
                       "standard": latency([r["end_to_end_s"] for r in standard]),
                       "standard_steady": latency([r["end_to_end_s"] for r in standard if r is not trials[0]])})
    write_json(root / "summary.json", {"started": started, "completed": timestamp(), "groups": groups})
    return int(any(row["status"] != "success" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
