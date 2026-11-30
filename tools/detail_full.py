"""Validate tile seams and run frozen DetailPreserve through the normal backend."""
from __future__ import annotations

import argparse
import signal
import sys
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import load_dataset
from pollen_edf.detail_preserve import DetailOptions, assemble_tile, fuse_tiled, responses
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_execution import fuse_parallel
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ExperimentRunner, Trial, ensure_separate_output, trials_for
from pollen_edf.images import canonical_path, sha256
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.records import experiment_lock, read_json, write_json
from deconvolution_benchmark import read_source
from detail_oracle import BASE, jobs, results
from v02_benchmark import FRAME, helicon_run, show_progress
from v02_measure import png


DETAIL = "PollenEDF-DetailPreserve"


def checked_lock(root: Path) -> dict:
    refined = root / "detail-lock-refined.json"
    lock = read_json(refined if refined.is_file() else root / "detail-lock.json")
    package = Path(sys.modules["pollen_edf.detail_preserve"].__file__).parent
    for name, expected in lock["source_sha256"].items():
        path = package / name if (package / name).is_file() else Path(__file__).with_name(name)
        if sha256(path) != expected:
            raise ValueError(f"Frozen candidate implementation differs: {name}")
    return lock


def tile_probe(request: Path) -> None:
    spec = read_json(request)
    root = Path(spec["root"])
    cv2.setNumThreads(spec["threads"])
    cv2.ocl.setUseOpenCL(False)
    dataset = load_dataset(root / "inputs" / "dev.json")
    stack, = (item for item in dataset.stacks if item.id == spec["view"])
    camera = ROI(*spec["tile_check"]["camera"])
    count = len(stack.frames)
    roi_stack = np.empty((count, camera.height, camera.width, 3), np.uint8)
    for i, frame in enumerate(stack.frames):
        roi_stack[i] = camera.crop(read_source(frame))
    opts = DetailOptions(**spec["lock"]["params"])
    roi_size = camera.width, camera.height
    prior = LegacyPrior.build(roi_stack.__getitem__, roi_size, count, lambda _: None) if opts.legacy_prior else None
    master = responses(roi_stack, opts, optical=True)
    begin = perf_counter()
    direct, diagnostics, _ = assemble_tile(roi_stack, master, opts, diagnostics=True,
                                          prior=prior.at(ROI(0, 0, *roi_size)) if prior else None)
    direct_s = perf_counter() - begin
    del master
    png(request.parent / "untiled.png", direct)
    comparison = {}
    for side in spec["tile_check"]["sides"]:
        tile_opts = replace(opts, tile_size=side)

        def load(area):
            return roi_stack[:, area.y:area.y+area.height, area.x:area.x+area.width]

        arguments = (load, (camera.width, camera.height), np.dtype(np.uint8), tile_opts, lambda _: None)
        if spec.get("scheduler"):
            out, maps, timing = fuse_parallel(*arguments, diagnostics=True, legacy=prior, workers=4)
        else:
            out, maps, timing = fuse_tiled(*arguments, diagnostics=True, legacy=prior)
        diff = np.max(np.abs(out.astype(np.int16) - direct), axis=2)
        seam = np.zeros(diff.shape, bool)
        seam_x = np.arange(diff.shape[1]) % side
        seam_y = np.arange(diff.shape[0]) % side
        seam[:] = ((seam_x < 3) | (seam_x >= side - 3))[None] | ((seam_y < 3) | (seam_y >= side - 3))[:, None]
        row = {**timing, "difference_max_lsb": int(diff.max()), "different_pixels": int(np.count_nonzero(diff)),
               "different_gt1": int(np.count_nonzero(diff > 1)),
               "seam_rms_lsb": float(np.sqrt(np.mean(diff[seam].astype(np.float32)**2))),
               "interior_rms_lsb": float(np.sqrt(np.mean(diff[~seam].astype(np.float32)**2))),
               "focus_index_difference_pixels": int(np.count_nonzero(maps["focus-index.png"]
                                                                    != diagnostics["focus-index.png"]))}
        png(request.parent / f"{side}-error.png", np.uint8(np.minimum(255, diff * 32)))
        comparison[str(side)] = row
        if row["different_gt1"] or (spec.get("scheduler") and row["different_pixels"]):
            raise ValueError(f"Tiling changes the source-domain reconstruction at tile size {side}: {row}")
    write_json(request.parent / "result.json", {"view": stack.id, "camera": asdict(camera), "frames": count,
                                                "untiled_assembly_seconds": direct_s, "comparison": comparison})


def run_engine(root: Path, split: str, names: list[str], labels: list[str], engine: PollenEDFEngine,
               config: dict, cancel: Event, *, force_root: Path | None = None) -> Path:
    dataset = load_dataset(root / "inputs" / f"{split}.json")
    ensure_separate_output(root, dataset)
    target = force_root or root / "full-resolution" / split
    pointer = target / "engine-run.json"
    runner = ExperimentRunner(engine, target)
    locked = checked_lock(root)
    if pointer.is_file():
        prior = read_json(pointer)
        run = Path(prior["path"])
        existing = read_json(run / "manifest.json")
        requested = {(view, name) for view in labels for name in names}
        recorded = {(task["xy"], task["preset"]) for task in existing["tasks"]}
        if recorded != requested or any(task["preset"] == DETAIL and task["options"].get("detail") != locked["params"]
                                       for task in existing["tasks"]):
            raise ValueError("The existing whole-field experiment has a different input or parameter set.")
        if existing["status"] != "completed":
            run = runner.resume(run, cancel, show_progress)
    else:
        presets = []
        for name in names:
            base = trials_for([name], overrides={"threads": config["threads"], "intermediate": True})[0]
            if name == DETAIL:
                base = Trial(DETAIL, replace(base.options, detail=locked["params"]))
            presets.append(base)
        run = runner.run(dataset, labels, presets, config["timeout_s"], cancel, show_progress)
        write_json(pointer, {"path": str(run), "status": read_json(run / "manifest.json")["status"]})
    if read_json(run / "manifest.json")["status"] != "completed":
        raise RuntimeError(f"Study engine run did not complete. See {run / 'manifest.json'}.")
    write_json(pointer, {"path": str(run), "status": "completed"})
    return run


def independent_index(root: Path, config: dict) -> Path | None:
    source = Path(config["archive"])
    if not source.is_dir():
        write_json(root / "independent-status.json", {"status": "archive unavailable"})
        return None
    rows, views = [], {}
    forbidden = set()
    former = Path(read_json(root / "manifest.json")["history"]).parent
    indices = [*(root / "inputs").glob("*.json"), *(former / "v02-real-20261127" / "inputs").glob("*.json"),
               *(former / "real_helicon_20261126" / "inputs").glob("dataset.json")]
    for file in indices:
        if file.name != "independent.json":
            for entry in read_json(file)["frames"]:
                digest = entry.get("sha256")
                if not digest:
                    path = Path(entry["path"])
                    digest = sha256(path) if path.is_file() else None
                if digest:
                    forbidden.add(digest)
    for record in config["views"]:
        date, capture, number = (record[key] for key in ("date", "capture", "position"))
        directory, = (source / date / f"Images_{capture}").glob(f"{number}_(*)")
        frames = []
        for path in directory.glob("*.jpg"):
            match = FRAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Unexpected source filename {path}.")
            frames.append((*map(int, match.groups()), path))
        frames.sort()
        if len(frames) < 2 or [item[0] for item in frames] != list(range(1, len(frames) + 1)):
            raise ValueError(f"Unexpected focus sequence in {directory}.")
        if any(a[1] >= b[1] for a, b in zip(frames, frames[1:])):
            raise ValueError(f"Non-monotonic original Z in {directory}.")
        view = f"{date.replace('-', '')}_{capture}_v{number:03d}"
        views[view] = {"date": date, "capture": capture, "source_size": list(frames[0][2:4]),
                       "source_view": directory.name, "scene": "separate archive acquisition",
                       "first_z": 1, "last_z": len(frames)}
        for sn, z, w, h, path in frames:
            if [w, h] != views[view]["source_size"]:
                raise ValueError(f"Mixed source sizes in {directory}.")
            digest = sha256(path)
            if digest in forbidden:
                raise ValueError(f"Independent image repeats a previously indexed image: {path}")
            forbidden.add(digest)
            rows.append({"xy": view, "z": sn, "path": str(path), "sha256": digest, "metadata": {"archive_z": z}})
    index = root / "inputs" / "independent.json"
    data = {"name": "DetailPreserve · independent acquisitions", "frames": rows, "views": views,
            "metadata": {"provenance": "real_microscopy_capture", "archive": str(canonical_path(source)),
                         "split": "independent", "unit": "SN; no physical Z calibration"}}
    if index.is_file() and read_json(index) != data:
        raise ValueError("Independent input index changed.")
    write_json(index, data)
    write_json(root / "independent-status.json", {"status": "indexed after freezing V0.4", "views": list(views),
                                                  "frames": len(rows), "index_sha256": sha256(index),
                                                  "scope": "distinct documented acquisitions and no indexed input SHA overlap"})
    return index


def independent(root: Path, config: dict, engine: PollenEDFEngine, cancel: Event) -> None:
    settings = config["independent"]
    index = independent_index(root, settings)
    if index is None:
        return
    dataset = load_dataset(index)
    labels = [stack.id for stack in dataset.stacks]
    helicon = Path(settings["helicon"])
    if not helicon.is_file():
        raise ValueError("The configured Helicon executable for the independent comparison is missing.")
    for stack in dataset.stacks:
        helicon_run(helicon, stack, root / "independent-helicon" / stack.id, cancel)
    base = run_engine(root, "independent", [BASE], labels, engine, config, cancel,
                      force_root=root / "independent-pollen-fallback")
    write_json(root / "independent-pollen-fallback.json", {"path": str(base), "status": "completed"})
    run_engine(root, "independent", [DETAIL], labels, engine, config, cancel)
    from lighting_measure import compare, inspect_raw

    compare(root, "independent", inspect_raw(root, "independent"))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("tile", "scheduler", "full", "independent"))
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/detail-preserve.yaml"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        tile_probe(args.worker)
        return
    if args.root is None or args.phase is None:
        parser.error("Pass a phase and the output of the completed development study.")
    root = args.root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    cancel = Event()
    signal.signal(signal.SIGINT, lambda *_: cancel.set())
    with experiment_lock(root):
        lock = checked_lock(root)
        if args.phase in {"tile", "scheduler"}:
            check = config["tile_check"]
            phase = "scheduler-check" if args.phase == "scheduler" else "tile-check"
            job = {"root": str(root), "tile_check": check, "threads": config["threads"], "lock": lock}
            if args.phase == "scheduler":
                job["scheduler"] = True
            jobs(root, phase, {check["view"]: {}}, Path(__file__).resolve(), job, config["timeout_s"])
            data = results(root, phase)[check["view"]][1]
            write_json(root / ("scheduler-consistency.json" if job.get("scheduler") else "tile-consistency.json"), data)
            return
        if not (root / "tile-consistency.json").is_file():
            raise ValueError("Complete the measured real-ROI tile consistency check first.")
        engine = PollenEDFEngine()
        if args.phase == "independent":
            independent(root, config, engine, cancel)
            return
        for split in ("dev", "holdout"):
            ds = load_dataset(root / "inputs" / f"{split}.json")
            labels = [item.id for item in ds.stacks if item.id in config["full_views"]]
            if labels:
                run_engine(root, split, [DETAIL], labels, engine, config, cancel)


if __name__ == "__main__":
    main()
