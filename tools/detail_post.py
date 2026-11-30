"""Measure actual contribution-masked Wiener work and commercial controls."""
from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event, Lock
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import load_dataset
from pollen_edf.deconvolution import restore
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_execution import fuse_parallel
from pollen_edf.detail_preserve import DetailOptions
from pollen_edf.evaluation import ROI
from pollen_edf.focus_native import gaussian
from pollen_edf.images import read_image, sha256
from pollen_edf.records import experiment_lock, read_json, write_json
from deconvolution_benchmark import psf_options, read_source, shifted, unit, write_csv
from detail_benchmark import window_data
from detail_full import checked_lock
from detail_measure import gray, measurement, rim_profile
from detail_oracle import expanded, jobs, position, results
from detail_validate import engine_outputs, roi_inputs
from v02_benchmark import helicon_run
from v02_measure import png


def local_worker(request: Path) -> None:
    spec = read_json(request)
    root, out = Path(spec["root"]), request.parent
    cfg, view = spec["config"], spec["view"]
    options = DetailOptions(**spec["lock"]["params"])
    study = read_json(root / "manifest.json")
    former = Path(study["restoration"])
    psf, restoration = psf_options(read_json(former / "study.json")["config"], "E04",
                                    read_json(former / "development-lock.json")["parameters"]["E04"])
    ds = load_dataset(root / "inputs" / f"{spec['split']}.json")
    stack, = (item for item in ds.stacks if item.id == view)
    w, h = stack.metadata["source_size"]
    count = len(stack.frames)
    cv2.setNumThreads(cfg["threads"])
    cv2.ocl.setUseOpenCL(False)
    settings = cfg["restoration"]
    total = {"frames": count, "solved_pixel_visits": 0, "active_pixel_visits": 0, "candidate_tiles": 0,
             "restore_seconds": 0.0, "unmasked_full_plane_pixels": w * h * count}
    counters = Lock()
    with TemporaryDirectory(prefix="layer-cache-", dir=out) as tmp:
        storage = Path(tmp) / "stack.npy"
        start = perf_counter()
        staged = np.lib.format.open_memmap(storage, mode="w+", dtype=np.uint8, shape=(count, h, w, 3))
        for i, frame in enumerate(stack.frames):
            staged[i] = read_source(frame)
        staged.flush()
        total["decode_stage_seconds"] = perf_counter() - start
        total["temporary_bytes"] = storage.stat().st_size
        prior = LegacyPrior.build(staged.__getitem__, (w, h), count, lambda _: None) if options.legacy_prior else None

        def load(roi):
            return staged[:, roi.y:roi.y+roi.height, roi.x:roi.x+roi.width].copy()

        def transformer(outer):
            def restore_contributor(index, frame, weights, confidence):
                qualify = np.clip((weights - settings["minimum_high_weight"]) / .24, 0, 1)
                qualify *= np.clip((confidence - settings["minimum_confidence"]) / .30, 0, 1)
                occupied = cv2.findNonZero(np.uint8(qualify > .04))
                if occupied is None:
                    return frame
                x, y, width, height = cv2.boundingRect(occupied)
                box = expanded(ROI(x, y, width, height), frame.shape[1::-1], 40, grid=1)
                color = box.crop(frame)
                alpha = box.crop(gaussian(qualify, 1.6))
                began = perf_counter()
                patch = restore(color * (1 / 255), psf, restoration, origin=(outer.x+box.x, outer.y+box.y))
                color += alpha[..., None] * (patch * 255 - color)
                elapsed = perf_counter() - began
                active = int(np.count_nonzero(alpha >= .04))
                with counters:
                    total["restore_seconds"] += elapsed
                    total["solved_pixel_visits"] += box.width * box.height
                    total["active_pixel_visits"] += active
                    total["candidate_tiles"] += 1
                return frame

            return restore_contributor

        color, _, stages = fuse_parallel(load, (w, h), np.dtype(np.uint8), options,
                                         lambda line: print(line, flush=True), diagnostics=False,
                                         transformer=transformer, legacy=prior, workers=min(cfg["threads"], 4))
        del staged
    path = out / "D06.png"
    png(path, color)
    cases, anchors = roi_inputs(root, Path(study["history"]), spec["split"], stack, cfg)
    reference = read_image(Path(spec["engine"]["path"]))
    delta = np.max(np.abs(color.astype(np.int16) - reference), axis=2)
    grid_mask = ((np.arange(h) % options.tile_size < 3) | (np.arange(h) % options.tile_size >= options.tile_size - 3))[:, None]
    seam = grid_mask | ((np.arange(w) % options.tile_size < 3) | (np.arange(w) % options.tile_size >= options.tile_size - 3))
    total["seam_delta_mean_lsb"] = float(delta[seam].mean())
    total["interior_delta_mean_lsb"] = float(delta[~seam].mean())
    rows = {}
    for name, case in cases.items():
        if name not in anchors:
            continue
        roi = ROI(**case["camera"])
        data = window_data(anchors[name], case)
        evidence = measurement(data, case)
        records = {}
        for key, image in (("D04", reference), ("D06", color)):
            cut = roi.crop(image)
            file = out / name / f"{key}.png"
            png(file, cut)
            row = evidence.evaluate(cut)
            if name == "rim":
                row["edge"] = rim_profile(cut, case["camera"])
            records[key] = {**row, "file": file.name, "sha256": sha256(file)}
        rows[name] = {"camera": case["camera"], "region": case["region"], "tags": case["tags"], "methods": records}
    write_json(out / "result.json", {"view": view, "split": spec["split"], "image": str(path), "sha256": sha256(path),
                                    "stages": stages, "actual_work": total, "wiener": spec["wiener"], "cases": rows})


def match(reference: np.ndarray, candidate: np.ndarray, expected: ROI) -> tuple[ROI, float | None]:
    size = candidate.shape[1], candidate.shape[0]
    domain = expanded(expected, size, 35, grid=1)
    if domain.width < expected.width or domain.height < expected.height or gray(reference).std() < 1:
        return expected, None
    result = cv2.matchTemplate(gaussian(gray(domain.crop(candidate)), 1.5), gaussian(gray(reference), 1.5),
                               cv2.TM_CCOEFF_NORMED)
    _, score, _, (x, y) = cv2.minMaxLoc(result)
    return ROI(domain.x+x, domain.y+y, expected.width, expected.height), float(score)


def commercial(root: Path, cfg: dict) -> None:
    tool = Path(cfg["independent"]["helicon"])
    if not tool.is_file():
        raise ValueError("Pass the installed Helicon Focus 8 executable.")
    ds = load_dataset(root / "inputs" / "dev.json")
    optics = results(root, "oracle")
    measures, choices = [], []
    for stack in ds.stacks:
        if stack.id not in cfg["restoration"]["commercial_views"]:
            continue
        case_path, record = optics[stack.id]
        for trial in cfg["restoration"]["commercial_trials"]:
            task = {key: value for key, value in trial.items() if key != "name"}
            path = root / "commercial" / stack.id / trial["name"]
            helicon_run(tool, stack, path, Event(), **task)
            fused = read_image(path / "fused.png")
            result = {}
            for name, case in record["cases"].items():
                source = read_image(case_path / name / "O00.png")
                camera = ROI(**case["camera"])
                expected = shifted(camera, case["helicon_offset"])
                tile, ncc = match(source, fused, expected)
                if not tile.fits(*fused.shape[1::-1]):
                    continue
                crop = tile.crop(fused)
                png(path / f"{name}.png", crop)
                evidence = measurement(window_data(case_path / name, case), case)
                metrics = evidence.evaluate(crop) if ncc is not None and ncc >= .62 else {}
                result[name] = {"ncc": ncc, "position": [tile.x, tile.y], "metrics": metrics}
                measures.append({"view": stack.id, "roi": name, "trial": trial["name"], **task,
                                 "ncc": ncc, **{k: v for k, v in metrics.items() if isinstance(v, (int, float))}})
            write_json(path / "comparison.json", result)
            choices.append({"view": stack.id, "trial": trial, "evidence": result})
    write_csv(root / "commercial" / "metrics.csv", measures)
    trial_names = {row["name"] for row in cfg["restoration"]["commercial_trials"]}
    paired_windows = {}
    for row in measures:
        if row["roi"] != "quiet" and row.get("aligned") is not None and row.get("transfer_error") is not None:
            paired_windows.setdefault((row["view"], row["roi"]), {})[row["trial"]] = row
    common = [values for values in paired_windows.values() if values.keys() == trial_names]
    rank = {name: float(np.median([group[name]["aligned"] - 0.4 * group[name]["transfer_error"]
                                  for group in common])) for name in sorted(trial_names)} if common else {}
    write_json(root / "commercial" / "comparison.json", {"tested": choices, "common_windows": len(common),
               "development_scores": rank, "selected": max(rank, key=rank.get) if rank else None,
               "selection": "median aligned correlation minus 0.4 times transfer error on jointly matched development ROIs"})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("local", "commercial"), nargs="?")
    parser.add_argument("root", type=Path, nargs="?")
    parser.add_argument("--config", type=Path, default=Path("configs/detail-preserve.yaml"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        local_worker(args.worker)
        return
    if args.root is None or args.phase is None:
        parser.error("Pass the frozen and full-field study path.")
    root = args.root.resolve()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    locked = checked_lock(root)
    if not locked["development_pass"]:
        raise ValueError("The standalone fusion gate did not pass. Leave the restoration arm experimental.")
    with experiment_lock(root):
        if args.phase == "commercial":
            commercial(root, cfg)
        else:
            view = cfg["restoration"]["local_view"]
            guide = engine_outputs(root, "dev")[view]
            old = Path(read_json(root / "manifest.json")["restoration"])
            wiener = read_json(old / "development-lock.json")["parameters"]["E04"]
            jobs(root, "local-restoration", {view: {"split": "dev", "engine": guide}}, Path(__file__).resolve(),
                 {"root": str(root), "config": cfg, "lock": locked, "wiener": wiener}, cfg["timeout_s"])


if __name__ == "__main__":
    main()
