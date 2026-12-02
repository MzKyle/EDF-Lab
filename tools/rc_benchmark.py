"""Run the staged RC study on the indexed new-lighting camera captures."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FusionRequest
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output, machine_information
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_algorithm import PollenEDFOptions
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.pollen_worker import _load
from pollen_edf.process_runner import run_process
from pollen_edf.rc_engine import rc_options, restore_color, staged_stack
from pollen_edf.rc_focus import Prior, local_focus, padded, region_between, slices
from pollen_edf.rc_fusion import refine
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json
from detail_oracle import results
from rc_baselines import Baselines
from rc_feature_dataset import FeatureMeasurement, features_for_view, freeze_features
from v02_benchmark import helicon_run
from v02_measure import png


REPO = Path(__file__).resolve().parents[1]
ABLATED = {
    "RC00": {"mode": "base"},
    "RC01-p2": {"mode": "power", "power": 2, "adaptive_power": False},
    "RC01-p4": {"mode": "power", "power": 4, "adaptive_power": False},
    "RC01-p8": {"mode": "power", "power": 8, "adaptive_power": False},
    "RC01": {"mode": "power", "power": 4, "adaptive_power": True},
    "RC02-8": {"mode": "patch", "patch_size": 8},
    "RC02-16": {"mode": "patch", "patch_size": 16},
    "RC02-32": {"mode": "patch", "patch_size": 32},
    "RC03": {"mode": "inject"},
    "RC04": {"mode": "labels"},
}


def prepared(path: Path, data: dict) -> None:
    if path.is_file():
        if read_json(path) != data:
            raise ValueError(f"Frozen study record differs: {path}")
    else:
        write_json(path, data)


def prepare(spec: dict) -> dict:
    root, archive = Path(spec["root"]), Path(spec["archive"])
    detail, history = Path(spec["detail"]), Path(spec["history"])
    views, indices, files, hashes = {}, {}, set(), set()
    for split in ("dev", "holdout", "coverage"):
        source = detail / "inputs" / f"{split}.json"
        dataset = load_dataset(source)
        ensure_separate_output(root, dataset)
        index = root / "inputs" / source.name
        index.parent.mkdir(exist_ok=True)
        digest = sha256(source)
        if not index.is_file():
            shutil.copyfile(source, index)
        if digest != sha256(index):
            raise ValueError(f"Historical index differs: {index}")
        indices[split] = digest
        for stack in dataset.stacks:
            for frame in stack.frames:
                location = frame.path.resolve()
                if not location.is_relative_to(archive):
                    raise ValueError(f"Indexed input outside accepted archive: {location}")
                seen = sha256(location)
                if seen != frame.expected_sha256 or location in files or seen in hashes:
                    raise ValueError(f"Raw input order/digest audit failed: {location}")
                files.add(location)
                hashes.add(seen)
            if split == "coverage":
                continue
            cases = features_for_view(detail, history, split, stack, REPO / "configs/detail-preserve.yaml")
            views[stack.id] = {"split": split, "cases": cases, "frames": len(stack.frames),
                               "source_dimensions": stack.metadata["source_size"],
                               "xy_group": "_".join(map(str, stack.metadata["xy_tokens"])),
                               "capture": stack.metadata["capture"], "date": stack.metadata["date"],
                               "exposure": None, "optical_identity": "archive new lighting; final optical configuration unverified"}
    if files != {file.resolve() for file in archive.rglob("SN_*.jpg")}:
        raise ValueError("Archive has unindexed or missing focal-plane JPEGs.")
    freeze_features(root / "feature-dataset" / "index.json", views)
    audit = {"source_type": "real_camera_images", "views": len(views), "indexed_views": 40,
             "frames_verified": len(files), "archive": str(archive), "input_indices_sha256": indices}
    prepared(root / "inputs" / "audit.json", audit)
    prepared(root / "feature-dataset" / "views.json", views)
    if not (root / "machine.json").is_file():
        write_json(root / "machine.json", machine_information())
    print(f"Source audit: {len(files)} JPEGs, {len(views)} development and historical regression views", flush=True)
    return views


def checkpoint(message: str) -> None:
    print(message, flush=True)


def _png_record(path: Path, image: np.ndarray) -> dict:
    png(path, image)
    return {"file": path.name, "sha256": sha256(path)}


def _full_run(folder: Path, stack, spec: dict) -> dict:
    engine, cancel = PollenEDFEngine(), Event()
    outputs = {}
    for name, values in spec["methods"].items():
        options = PollenEDFOptions(rc=values, threads=spec["config"]["threads"],
                                   depth=False, intermediate=spec["full_diagnostics"])
        fingerprints = tuple(frame.expected_sha256 for frame in stack.frames)
        inputs = tuple(frame.path for frame in stack.frames)
        target = folder / name
        cached = target / "rc-run.json"
        if cached.is_file():
            record = read_json(cached)
            if record["params"] == asdict(rc_options(values)) and record["input_sha256"] == list(fingerprints):
                if record["status"] == "success" and all(
                    sha256(target / file) == meta["sha256"] for file, meta in record["files"].items()
                ):
                    outputs[name] = record
                    continue
        start = perf_counter()
        run = engine.fuse(FusionRequest(inputs, target, options, spec["config"]["timeout_s"], cancel,
                                        None, fingerprints))
        record = {**asdict(run), "params": asdict(rc_options(values)), "end_to_end_s": perf_counter() - start,
                  "input_sha256": list(fingerprints), "engine": engine.get_capabilities().record(),
                  "stage": read_json(target / "stages.json") if (target / "stages.json").is_file() else {},
                  "output": str(run.output) if run.output is not None else None,
                  "depth": str(run.depth) if run.depth is not None else None, "log": str(run.log),
                  "result_engine": "pollen-edf" if run.status == "success" else None}
        write_json(cached, record)
        if spec["fallback"] and run.status in {"failed", "timed_out"}:
            for frame in stack.frames:
                if sha256(frame.path) != frame.expected_sha256:
                    raise ValueError(f"Fallback source differs: {frame.path}")
            destination = folder / f"{name}-helicon-fallback"
            helicon_run(Path(spec["config"]["helicon"]), stack, destination, cancel,
                        radius=spec["helicon_radius"])
            record["fallback"] = {"engine": "helicon", "record": str(destination / "run.json"),
                                  "output": str(destination / "fused.png")}
            record["result_engine"] = "helicon"
            write_json(cached, record)
        outputs[name] = record
        checkpoint(f"{stack.id} | {name} {record['status']} {record['end_to_end_s']:.2f}s")
    return outputs


def _optical_audit(image: np.ndarray, parent: np.ndarray, maps: dict) -> dict:
    active = np.logical_or.reduce([maps[f"reversal-{name}"] > 0 for name in ("high", "mid", "low")])
    delta = np.max(np.abs(image.astype(np.int16) - parent.astype(np.int16)), axis=2)
    return {"support_pixels": int(active.sum()), "changed_pixels": int(np.count_nonzero(delta)),
            "changed_outside": int(np.count_nonzero(delta[~active])), "max_outside": int(delta[~active].max(initial=0))}


def worker(request: Path) -> None:
    spec = read_json(request)
    folder, root = request.parent, Path(spec["root"])
    view = spec["view"]
    stack, = [row for row in load_dataset(root / "inputs" / f"{spec['split']}.json").stacks if row.id == view]
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(spec["config"]["threads"])
    full = _full_run(folder, stack, spec) if spec["phase"] in {"full-resolution", "performance-repeat"} else {}
    if spec.get("profile_only"):
        write_json(folder / "result.json", {"view": view, "full": full, "split": spec["split"], "cases": {},
                                           "input_sha256": [frame.expected_sha256 for frame in stack.frames]})
        return
    checkpoint(f"{view} | {spec['phase']} | {len(stack.frames)} source layers")
    baselines = Baselines(spec, stack, folder, Event())
    options = {name: rc_options(values) for name, values in spec["methods"].items()}
    count = len(stack.frames)

    def decode(i):
        frame = stack.frames[i]
        return _load(frame.path, frame.expected_sha256)

    full_images = {name: read_image(Path(row["output"])) for name, row in full.items() if row["status"] == "success"}
    rows = {}
    identity = PollenEDFEngine().validate_environment().record()
    with TemporaryDirectory(prefix="rc-view-", dir=folder) as temporary:
        with staged_stack(Path(temporary), decode, count, lambda _: None) as (images, size, stage):
            load = images.__getitem__
            refine_rois = spec["phase"] != "full-resolution"
            scan = Prior.build(load, size, count, lambda _: None, analyze=True) if refine_rois else None
            for name, case in spec["cases"].items():
                camera = ROI(**case["camera"])
                parent = padded(camera, size, 96, 32)
                inner = region_between(camera, parent)
                area = slices(parent)
                frames = np.asarray(images[:, *area])
                measure = FeatureMeasurement(load, stack, case, parent, frames)
                path = folder / "rois" / name
                path.mkdir(parents=True, exist_ok=True)
                source = (measure.write_sources(path, frames) if spec["phase"] in {"texture-ablation", "regression"}
                          else _png_record(path / "source.png", measure.source))
                crops = baselines.for_case(name, case, load, size, count)
                records = {}
                for key, (image, ref) in crops.items():
                    if image is None:
                        records[key] = {"provenance": ref, "metrics": {}, "reason": "matching crop unavailable"}
                        continue
                    info = _png_record(path / f"{key}.png", image)
                    records[key] = {**info, "provenance": ref, "metrics": measure.evaluate(image) if ref.get("usable") else {}}
                if refine_rois:
                    _roi_methods(path, records, measure, options, scan, load, baselines.full["B02"],
                                 parent, inner, count, spec)
                else:
                    for key, image in full_images.items():
                        crop = camera.crop(image)
                        records[key] = {**_png_record(path / f"{key}.png", crop), "scope": "full_field",
                                        "metrics": measure.evaluate(crop)}
                rows[name] = {"camera": case["camera"], "region": case["region"], "tags": case["tags"],
                              "probes": case["probes"], "source": source, "methods": records}
    write_json(folder / "result.json", {"view": view, "split": spec["split"], "xy_group": spec["xy_group"],
                                       "source_dimensions": list(size), "input_sha256": [f.expected_sha256 for f in stack.frames],
                                       "phase": spec["phase"], "cases": rows, "baselines": baselines.record, "full": full,
                                       "engine": identity,
                                       "stages": {**stage, "prior_seconds": scan.seconds if scan else None}})


def _roi_methods(path, records, measure, options, prior, load, base, parent, inner, count, spec):
    cache = {}
    renders = {}
    fusion_cache = {}
    cases = spec["phase"]
    core = slices(inner)
    for key, opts in options.items():
        group = opts.texture_floor, opts.focus_radius, opts.noise, opts.competition_floor, opts.near_white
        if opts.mode != "base" and group not in cache:
            started = perf_counter()
            focus = local_focus(load, prior, prior.at(parent), parent, count, opts)
            cache[group] = focus, perf_counter() - started
        local, elapsed = cache.get(group, (None, 0.0))
        expanded = opts.wiener or cases in {"reversal-correction", "reversal-feather"}
        domain = ROI(0, 0, parent.width, parent.height) if expanded else inner
        changes = asdict(opts)
        changes["wiener"] = False
        fusion_key = tuple(changes.items()), expanded
        if fusion_key not in fusion_cache:
            fusion_cache[fusion_key] = refine(load, prior, base[slices(parent)], parent, domain, count, opts,
                                             diagnostics=True, local=local)
        render = fusion_cache[fusion_key]
        image = render.color[core] if expanded else render.color
        maps = {name: plane[core] if expanded else plane for name, plane in render.maps.items()}
        stages = {**render.stage, "cached_local_analysis_seconds": elapsed}
        if opts.wiener:
            start = perf_counter()
            image = restore_color(render.color, opts, origin=(parent.x, parent.y))[core]
            stages["wiener_seconds"] = perf_counter() - start
        stages.update(scope="matched_padded_roi")
        renders[key] = image
        record = {**_png_record(path / f"{key}.png", image), "params": asdict(opts), "scope": "matched_padded_roi",
                  "metrics": measure.evaluate(image), "stages": stages}
        for point, roi, *_ in measure.points:
            feature = record["metrics"]["features"][point["id"]]
            feature["native_support_fraction"] = float(np.mean(roi.crop(maps["native-support"]) > 0))
            feature["detail_modified_fraction"] = float(np.mean(roi.crop(maps["detail-weight"]) > 0))
        if key in ("RC01", "RC02-16", "RC03", "RC04", "RC05", "RC05-HM", "RC05-F6", "RC05-F10", "RC06", "RC07"):
            record["maps"] = {name: _png_record(path / f"{key}-{name}.png", value) for name, value in maps.items()}
        if opts.reversal and not opts.wiener:
            old = renders.get(spec["detail_parent"])
            if old is not None:
                record["optical_audit"] = _optical_audit(image, old, maps)
        records[key] = record


def run_views(root, phase, views, spec, methods, *, detail_parent="", profile_only=False):
    subfolder = root / phase
    subfolder.mkdir(exist_ok=True)
    cancel = Event()
    failures = []
    for view, item in views.items():
        label = phase
        folder = subfolder / view
        slots = sorted(folder.glob("attempt-*"))
        request = {**spec, **item, "phase": phase, "view": view, "methods": {**methods, **item.get("extras", {})},
                   "detail_parent": detail_parent, "profile_only": profile_only}
        if slots and (slots[-1] / "run.json").is_file():
            previous = read_json(slots[-1] / "run.json")
            if previous["status"] == "success":
                if (previous["result_sha256"] != sha256(slots[-1] / "result.json")
                        or read_json(slots[-1] / "request.json") != request):
                    raise ValueError(f"Completed run differs from this configuration: {slots[-1]}")
                continue
        attempt = folder / f"attempt-{len(slots) + 1:03d}"
        attempt.mkdir(parents=True)
        path = attempt / "request.json"
        write_json(path, request)
        command = [sys.executable, "-B", "-X", "utf8", str(Path(__file__).resolve()), "--worker", str(path)]
        start = timestamp()
        limit = spec["config"]["timeout_s"]
        if phase in {"full-resolution", "performance-repeat"}:
            limit = limit * (1 + len(request["methods"])) + 180
        run = run_process(command, cwd=attempt, log=attempt / "execution.log", timeout_s=limit,
                          cancel=cancel, progress=checkpoint)
        record = {**asdict(run), "command": command, "started_at": start, "completed_at": timestamp()}
        if run.status == "success" and (attempt / "result.json").is_file():
            record["result_sha256"] = sha256(attempt / "result.json")
        else:
            if run.status == "success":
                record["status"] = "failed"
            failures.append({"view": view, "status": record["status"], "log": str(attempt / "execution.log")})
        write_json(attempt / "run.json", record)
        print(f"{label} | {view} {record['status']} {record['elapsed_s']:.2f}s", flush=True)
    if failures or (subfolder / "failures.json").is_file():
        write_json(subfolder / "failures.json", {"failures": failures})
    return results(root, phase), failures


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", default="all",
                        choices=("all", "prepare", "ablate", "full", "profile", "report"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--input-root", type=Path)
    parser.add_argument("--config", type=Path, default=REPO / "configs/production-rc.yaml")
    parser.add_argument("--helicon-fallback", action="store_true")
    parser.add_argument("--intermediate", action="store_true", help="Export real full-resolution RC diagnostic maps.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.output is None or args.input_root is None:
        parser.error("Pass --output and --input-root.")
    root = args.output.resolve()
    archive = args.input_root.resolve(strict=True)
    prior_roots = [REPO / "artifacts" / name for name in
                   ("new-light-20261127", "detail-preserve-20261130", "deconvolution-20261128")]
    if root.is_relative_to(archive) or any(root.is_relative_to(old) for old in prior_roots):
        parser.error("Choose a study directory outside the source and historical experiments.")
    root.mkdir(parents=True, exist_ok=True)
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    spec = {"root": str(root), "archive": str(archive), "config": config,
            "history": str(REPO / "artifacts/new-light-20261127"),
            "detail": str(REPO / "artifacts/detail-preserve-20261130"),
            "restoration": str(REPO / "artifacts/deconvolution-20261128"),
            "fallback": args.helicon_fallback, "helicon_radius": 8,
            "full_diagnostics": args.intermediate}
    with experiment_lock(root):
        views = prepare(spec)
        if args.stage in {"all", "ablate"}:
            development = {view: item for view, item in views.items() if item["split"] == "dev"}
            variants = {name: {**options, **config["wiener"]} for name, options in ABLATED.items()}
            run_views(root, "texture-ablation", development, spec, variants)
        if args.stage in {"all", "full", "report"}:
            from rc_report import finish_study

            finish_study(root, views, spec, run_views, report_only=args.stage == "report")
        if args.stage == "profile":
            frozen = read_json(root / "freeze.json")
            view = config["full_views"][0]
            method = f"{frozen['selected_for_full']}-repeat"
            run_views(root, "performance-repeat", {view: views[view]}, spec,
                      {method: frozen["parameters"]}, profile_only=True)


if __name__ == "__main__":
    main()
