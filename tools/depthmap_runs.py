"""Serial real JPEG trials, with a separate file for each attempt and configuration."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import perf_counter

from native_benchmark import REPRESENTATIVE
from pollen_edf.dataset import load_dataset
from pollen_edf.depthmap_engine import SCORERS, DepthMapEngine, DepthMapOptions
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import ensure_separate_output, machine_information
from pollen_edf.images import sha256
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json


def variants(stage, root):
    base = DepthMapOptions(method="DM05")
    hard = replace(base, method="DM01", scorer="sml", window=7, axial=1, top_k=1, refinement="none")
    if stage == "pilot":
        return {"DM01-pilot": hard}
    if stage == "operators":
        return {
            op: replace(hard, scorer=op, window=1 if op == "ml" else 13, axial=3, compute_repeats=3)
            for op in SCORERS
        }
    if stage in ("dev", "locked-panel"):
        choices = {
            m: replace(base, method=m)
            for m in ("DM01", "DM02", "DM03", "DM04", "DM05", "DM06", "DH01", "DH02")
        }
        choices["DM01"] = replace(choices["DM01"], top_k=1, refinement="none")
        if stage == "locked-panel":
            choices["DM01-pilot"] = hard
        return choices
    if stage == "ablate":
        return {
            **{
                f"refine-{r}": replace(base, method="DM02", refinement=r)
                for r in ("none", "median", "confidence", "edge", "candidate")
            },
            **{f"k-{k}": replace(base, top_k=k) for k in (1, 2, 5)},
            **{f"risk-{r}": replace(base, method="DH02", risk_percent=r) for r in (45, 80)},
        }
    lock = read_json(root / "freeze.json")
    choices = {name: DepthMapOptions(**value) for name, value in lock["parameters"].items()}
    if stage == "parity":
        return {name: replace(opt, threads=8, tile_size=320) for name, opt in choices.items()}
    if stage == "tune":
        opt = choices["native"]
        return {
            f"t{t}-tile{tile}": replace(opt, threads=t, tile_size=tile, compute_repeats=3)
            for t, tile in ((1, 192), (8, 192), (12, 192), (12, 320), (16, 256))
        }
    return {key: replace(option, intermediate=(stage == "diagnose")) for key, option in choices.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage",
        choices=(
            "pilot",
            "dev",
            "ablate",
            "regress",
            "repeat",
            "diagnose",
            "tune",
            "locked-panel",
            "parity",
            "operators",
            "rebuilt",
        ),
    )
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--helicon-fallback", type=Path)
    parser.add_argument("--executable", type=Path, help="Explicit binary for an independent source rebuild.")
    args = parser.parse_args()
    root, history = args.output.resolve(), args.history.resolve()
    stage = args.stage
    if stage == "rebuilt" and not args.executable:
        parser.error("Specify the independently rebuilt release with --executable")
    datasets = {
        split: load_dataset(history / "inputs" / f"{split}.json") for split in ("dev", "holdout", "coverage")
    }
    expected_indices = read_json(
        Path(__file__).resolve().parents[1] / "docs/reports/2026-12-01-production-rc/assets/raw-audit.json"
    )["input_indices_sha256"]
    if any(sha256(history / "inputs" / f"{split}.json") != expected_indices[split] for split in datasets):
        raise ValueError("Frozen RC1 source index or development split differs")
    stacks = {s.id: (split, s) for split, dataset in datasets.items() for s in dataset.stacks}
    if len(stacks) != sum(len(d.stacks) for d in datasets.values()):
        raise ValueError("Overlapping frozen split")
    for d in datasets.values():
        ensure_separate_output(root, d)
    root.mkdir(parents=True, exist_ok=True)
    with experiment_lock(root):
        run_stage(args, root, history, datasets, stacks)


def run_stage(args, root, history, datasets, stacks):
    stage = args.stage
    backend = DepthMapEngine(args.executable)
    caps = backend.validate_environment()
    if (
        stage in ("regress", "repeat", "diagnose", "tune", "locked-panel", "parity")
        and read_json(root / "freeze.json")["engine"] != caps.identity_sha256
    ):
        raise ValueError("The frozen executable hash differs")
    configs = variants(stage, root)
    development = [s.id for s in datasets["dev"].stacks]
    if stage == "dev":
        ids = development
    elif stage == "locked-panel":
        ids = [*REPRESENTATIVE[-2:], "20250423_004157_v003"]
    elif stage in ("regress", "rebuilt"):
        ids = list(stacks)
    elif stage in ("pilot", "ablate", "parity"):
        ids = list(REPRESENTATIVE[:2])
    elif stage in ("tune", "operators"):
        ids = [REPRESENTATIVE[0]]
    elif stage == "diagnose":
        ids = list(
            dict.fromkeys(
                [
                    *REPRESENTATIVE,
                    "20250423_004157_v003",
                    *development,
                    *(s.id for s in datasets["holdout"].stacks),
                ]
            )
        )
    else:
        ids = list(REPRESENTATIVE)
    directory = root / stage
    directory.mkdir(parents=True, exist_ok=True)
    meta = directory / "environment.json"
    lock = {
        "engine": caps.record(),
        "options": {k: asdict(v) for k, v in configs.items()},
        "indices": {s: sha256(history / "inputs" / f"{s}.json") for s in datasets},
    }
    if meta.exists():
        old = read_json(meta)
        if any(old[k] != v for k, v in lock.items()):
            raise ValueError("Stage configuration changed. Use another study directory.")
    else:
        write_json(
            meta,
            {
                **lock,
                "machine": machine_information(),
                "started": timestamp(),
                "cache": "fresh worker per trial; OS page cache unmanaged",
                "alignment": "none",
            },
        )
    for j in range(3 if stage == "repeat" else 1):
        for view in ids:
            split, stack = stacks[view]
            hashes = tuple(f.expected_sha256 for f in stack.frames)
            if not all(hashes) or stack.frames[0].path.suffix.lower() not in (".jpg", ".jpeg"):
                raise ValueError("Require real JPEG index with all SHA-256 values")
            for name, opt in configs.items():
                parent = directory / view / name / f"rep-{j + 1}"
                path = parent / "run.json"
                if path.exists() and (old := read_json(path))["status"] == "success":
                    if old["input_sha256"] != list(hashes) or old["sha256"] != sha256(Path(old["output"])):
                        raise ValueError(f"Existing result differs: {path}")
                    continue
                parent.mkdir(parents=True, exist_ok=True)
                dest = parent / f"attempt-{len(list(parent.glob('attempt-*'))) + 1:03d}"
                start = perf_counter()
                result = backend.fuse(
                    FusionRequest(tuple(f.path for f in stack.frames), dest, opt, 240, Event(), None, hashes)
                )
                elapsed = perf_counter() - start
                record = dict(
                    view=view,
                    split=split,
                    stage=stage,
                    name=name,
                    repeat=j + 1,
                    frames=len(hashes),
                    options=asdict(opt),
                    input_sha256=list(hashes),
                    engine=caps.identity_sha256,
                    end_to_end_s=elapsed,
                    status=result.status,
                    error=result.diagnostic,
                    peak_tree_rss=result.peak_rss_bytes,
                    log=str(result.log),
                    output=str(result.output),
                    sha256=result.files.get("fused.png", {}).get("sha256"),
                    files=result.files,
                    stages=read_json(dest / "stages.json") if result.output else {},
                    finished=timestamp(),
                )
                if args.helicon_fallback and result.status in ("failed", "timed_out"):
                    from v02_benchmark import helicon_run

                    fallback = dest / "helicon-fallback"
                    helicon_run(args.helicon_fallback.resolve(strict=True), stack, fallback, Event())
                    record["fallback"] = str(fallback / "run.json")
                if stage == "rebuilt":
                    ref = read_json(root / "regress" / view / name / "rep-1/run.json")
                    record["frozen_match"] = (
                        ref["input_sha256"] == list(hashes) and ref["sha256"] == record["sha256"]
                    )
                    if not record["frozen_match"]:
                        record.update(
                            status="failed", error="Full-field SHA-256 differs from the frozen build"
                        )
                write_json(dest / "run.json", record)
                write_json(path, record)
                print(stage, view, name, result.status, round(elapsed, 3), flush=True)
                if record["status"] != "success":
                    raise RuntimeError(record["error"])


if __name__ == "__main__":
    main()
