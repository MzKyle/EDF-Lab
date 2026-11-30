"""Run the E00–E10 restoration study on the new-lighting archive."""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import signal
import sys
from dataclasses import asdict, replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import Stack, load_dataset
from pollen_edf.deconvolution import RestorationOptions, luma, restore
from pollen_edf.depth_reconstruction import LocalOptions, reconstruct_local
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output, trials_for
from pollen_edf.images import absolute_path, decode, read_image, sha256
from pollen_edf.model_based import AlternatingOptions
from pollen_edf.pollen_algorithm import diagnostic_images, render_fusion, select_focus
from pollen_edf.process_runner import run_process
from pollen_edf.psf import PSFSpec
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json, write_text
from deconvolution_measure import paired_quality, source_evidence
from v02_measure import ROI_SIZE, collect, png


METHODS = {
    "E00": "Helicon Focus B", "E01": "PollenEDF Brightfield Context",
    "E02": "Helicon + Wiener", "E03": "Helicon + Richardson–Lucy",
    "E04": "PollenEDF + Wiener", "E05": "PollenEDF + Richardson–Lucy",
    "E06": "PollenEDF + 正则化 RL", "E07": "逐层复原后选焦与融合",
    "E08": "原始图选焦、复原图融合", "E09": "邻焦层联合 Wiener", "E10": "2.5D 交替重建",
    "E01R": "PollenEDF + 同组平移配准", "N00": "focus-stack 1.5 默认",
    "N01": "focus-stack 1.5 调参", "A01": "PollenEDF Adaptive",
}
POST = {"E02": ("E00", "wiener"), "E03": ("E00", "rl"), "E04": ("E01", "wiener"),
        "E05": ("E01", "rl"), "E06": ("E01", "regularized_rl")}
STACK_METHODS = {"E07", "E08", "E09", "E10"}
REFERENCES = {"Helicon-B": "E00", "PollenEDF-Brightfield-Context": "E01", "FS_Default": "N00",
              "FS_Tuned": "N01", "PollenEDF-Adaptive": "A01"}


def bgr(image: np.ndarray) -> np.ndarray:
    if image.dtype not in (np.uint8, np.uint16):
        raise ValueError("Expected 8- or 16-bit source data.")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def unit(image: np.ndarray) -> np.ndarray:
    maximum = 65535 if image.dtype == np.uint16 else 255
    return image.astype(np.float32) * (1 / maximum)


def quantize(image: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)


def code_values(image: np.ndarray) -> np.ndarray:
    return unit(image) * 255 if image.dtype == np.uint16 else image


def read_source(frame) -> np.ndarray:
    path = absolute_path(frame.path)
    data = path.read_bytes()
    if not frame.expected_sha256 or hashlib.sha256(data).hexdigest() != frame.expected_sha256:
        raise ValueError(f"Current source differs from the hash-locked index: {path}")
    return bgr(decode(data, path, engine_input=True, preserve_depth=True))


def study_references(history: Path, split: str, stack: Stack) -> dict:
    references = {}
    hashes = [frame.expected_sha256 for frame in stack.frames]
    for name, path, run, stage, camera in collect(history, split, stack.id):
        key = REFERENCES.get(name)
        if not key or (key == "A01" and stage != "pollen-locked"):
            continue
        info = run["png"] if key == "E00" else run["files"]["fused.png"]
        if (run["status"] != "success" or hashes != [item["sha256"] for item in run["inputs"]]
                or info["sha256"] != sha256(path)):
            raise ValueError(f"Historical result does not match this stack: {path}")
        record = path.parent / "run.json" if key == "E00" else next(
            parent / "manifest.json" for parent in path.parents if (parent / "manifest.json").is_file())
        references[key] = {"path": str(path), "camera": camera, "size": [info["width"], info["height"]],
                           "sha256": info["sha256"], "record": str(record),
                           "log": str(path.parent / "execution.log"),
                           "elapsed_s": run["elapsed_s"], "peak_rss_bytes": run["peak_rss_bytes"],
                           "version": run.get("version", run.get("engine_version")),
                           "settings": run.get("settings"), "command": run["command"]}
    if not {"E00", "E01"} <= references.keys():
        raise ValueError(f"Matched Helicon and PollenEDF runs are required for {stack.id}.")
    return references


def geometry(region: dict, side: int, context: int, size: tuple[int, int],
             references: dict, historical: dict, name: str) -> tuple[ROI, ROI, dict]:
    shifts = {}
    left, top, right, bottom = 0, 0, *size
    for method, ref in references.items():
        if ref["camera"]:
            shift, valid = (0, 0), True
        else:
            match_name = {"E00": "Helicon-B", "N00": "FS_Default", "N01": "FS_Tuned"}[method]
            match = historical.get(match_name, {}).get("regions", {}).get(name, {})
            shift = tuple(int(x - y) for x, y in zip(match["output_xy"], region["xy"])) if match else (
                (ref["size"][0] - size[0]) // 2, (ref["size"][1] - size[1]) // 2)
            valid = match.get("usable", False)
        shifts[method] = {"offset": list(shift), "usable": valid}
        left, top = max(left, -shift[0]), max(top, -shift[1])
        right, bottom = min(right, ref["size"][0] - shift[0]), min(bottom, ref["size"][1] - shift[1])
    if min(right - left, bottom - top) < side:
        raise ValueError("The source and reference do not share a sufficiently large pixel region.")
    x = max(left, min(region["xy"][0] + (ROI_SIZE[0] - side) // 2, right - side))
    y = max(top, min(region["xy"][1] + (ROI_SIZE[1] - side) // 2, bottom - side))
    x0, y0 = max(left, x - context), max(top, y - context)
    x1, y1 = min(right, x + side + context), min(bottom, y + side + context)
    return ROI(x0, y0, x1 - x0, y1 - y0), ROI(x - x0, y - y0, side, side), shifts


def shifted(roi: ROI, offset: tuple[int, int] | list[int]) -> ROI:
    return replace(roi, x=roi.x + offset[0], y=roi.y + offset[1])


def validate_index(history: Path, root: Path, split: str):
    path = root / "inputs" / f"{split}.json"
    if sha256(path) != sha256(history / "inputs" / f"{split}.json"):
        raise ValueError(f"Fresh {split} indices differ from the reference input, including paths and hashes.")
    dataset = load_dataset(path)
    ensure_separate_output(root, dataset)
    if root.is_relative_to(Path(dataset.metadata["archive"]).resolve()):
        raise ValueError("Choose an output outside the original archive.")
    return dataset


def registered(image: np.ndarray, shift: list[float]) -> np.ndarray:
    values = code_values(image).astype(np.float32, copy=False)
    dx, dy = shift
    if dx == dy == 0:
        return values
    transform = np.float32([[1, 0, -dx], [0, 1, -dy]])
    return cv2.warpAffine(values, transform, image.shape[1::-1], flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def thumbnail(image: np.ndarray) -> np.ndarray:
    width, height = image.shape[1::-1]
    small = cv2.resize(luma(image), (max(3, width // 4), max(3, height // 4)), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)
    return cv2.GaussianBlur(small, (0, 0), 0.9) - cv2.GaussianBlur(small, (0, 0), 4.0)


def stage_stack(stack: Stack, areas: dict[str, ROI], sources: Path, config: dict,
                register: bool) -> tuple[dict[str, list[Path]], list[dict], float]:
    started = perf_counter()
    size = tuple(stack.metadata["source_size"])
    folders = {name: sources / name for name in areas}
    for folder in folders.values():
        folder.mkdir()
    grouped = {name: [] for name in areas}
    alignment = []
    if register:
        target = thumbnail(read_source(stack.frames[len(stack.frames) // 2]))
        window = cv2.createHanningWindow(target.shape[1::-1], cv2.CV_32F)
        target *= window
        settings = config["registration"]
    for index, frame in enumerate(stack.frames):
        image = read_source(frame)
        if image.shape[1::-1] != size:
            raise ValueError(f"Unexpected decoded size {image.shape[1::-1]} in {frame.path}.")
        for name, area in areas.items():
            path = folders[name] / f"{index:04}.npy"
            np.save(path, area.crop(image), allow_pickle=False)
            grouped[name].append(path)
        if register:
            (dx, dy), response = cv2.phaseCorrelate(target, thumbnail(image) * window)
            dx, dy = dx * size[0] / target.shape[1], dy * size[1] / target.shape[0]
            finite = np.isfinite([dx, dy, response]).all()
            accepted = bool(finite and response >= settings["minimum_response"]
                            and np.hypot(dx, dy) <= settings["max_shift_px"])
            alignment.append({"sn": frame.z, "observed": [dx, dy] if finite else None,
                              "response": float(response) if finite else None, "applied": [dx, dy] if accepted else [0, 0]})
        del image
    return grouped, alignment, perf_counter() - started


def planes(stack: Stack) -> tuple[np.ndarray, str]:
    calibrated = [frame.z_um for frame in stack.frames]
    if all(value is not None for value in calibrated) and (np.diff(calibrated) > 0).all():
        return np.asarray(calibrated, np.float64), "micrometer"
    return np.asarray([frame.z for frame in stack.frames], np.float64), "SN step"


def psf_options(config: dict, method: str, overrides: dict | None = None,
                *, axial: bool = False) -> tuple[PSFSpec, RestorationOptions]:
    psf = PSFSpec(**config["optics"])
    key = POST.get(method, ("", "wiener"))[1]
    values = {**config["single_image"], "method": key}
    if key == "regularized_rl":
        values["tv_weight"] = config["regularized_rl_tv"]
    overrides = dict(overrides or {})
    if "sigma_px" in overrides:
        psf = replace(psf, sigma_px=overrides.pop("sigma_px"))
    if not axial:
        psf = replace(psf, axial_slope=0)
    if axial:
        values["channels"] = "luma"
    return psf, RestorationOptions(**(values | overrides))


def search_grid(config: dict, method: str):
    _, key = POST[method]
    field = "regularization" if key == "wiener" else "iterations"
    config_key = "wiener_regularization" if key == "wiener" else "rl_iterations"
    widths = config["search"]["gaussian_sigma_px"] if config["optics"]["kind"] in {"gaussian", "anisotropic"} else [None]
    for sigma in widths:
        for value in config["search"][config_key]:
            name = f"{method}_{sigma if sigma is not None else 'fixed'}_{value}"
            yield name, ({field: value} if sigma is None else {"sigma_px": sigma, field: value})


def save_diagnostics(folder: Path, core: ROI, maps: dict) -> None:
    for name, image in maps.items():
        png(folder / name, core.crop(image))


def focus_and_render(load, size, count, options, *, depth=False):
    def quiet(_):
        pass

    selection = select_focus(load, size, count, options, quiet, subplane=depth)
    result = render_fusion(load, size, count, selection, options, quiet, quantize=False)
    return selection, result * (1 / 255)


def reconstruct_stack(load, baseline, selection, size, stack, config, origin, method, settings):
    model, options = psf_options(config, method, settings, axial=True)
    positions, axis_units = planes(stack)
    depth = cv2.resize(selection.subplane, size, interpolation=cv2.INTER_NEAREST)
    confidence = cv2.resize(selection.confidence, size)

    def load_luma(index, ys, xs):
        return luma(unit(load(index)[ys, xs]))

    alternating = AlternatingOptions(**config["alternating"]) if method == "E10" else None
    result = reconstruct_local(load_luma, baseline, depth, confidence, positions, model, options,
                               LocalOptions(**config["local"]), alternating, origin=origin)
    denominator = max(1, len(stack.frames) - 1)
    images = {
        "depth-continuous.png": np.rint(np.clip(result.depth / denominator, 0, 1) * 65535).astype(np.uint16),
        "support.png": np.rint(np.clip(result.support, 0, 1) * 255).astype(np.uint8),
        "residual-initial.png": np.rint(np.clip(result.residual_before * (255 / 40), 0, 1) * 255).astype(np.uint8),
        "residual-final.png": np.rint(np.clip(result.residual_after * (255 / 40), 0, 1) * 255).astype(np.uint8),
    }
    return result.image, images, {**result.statistics, "z_unit": axis_units,
                                  "optics": asdict(model), "restoration": asdict(options)}


def prefuse(load, size, stack, options, alignment, config, origin, methods, settings, work: Path):
    """Use the same registered inputs and cached float32 restoration for both ablating cases."""
    def aligned(i):
        return registered(load(i), alignment[i]["applied"])

    count = len(stack.frames)
    started = perf_counter()
    selection, baseline = focus_and_render(aligned, size, count, options)
    models = {"E01R": (baseline, {}, {"elapsed_s": perf_counter() - started})}
    model, restore_opts = psf_options(config, "E04", settings.get("E04"))
    started = perf_counter()
    work.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        recovered = restore(aligned(i) * (1 / 255), model, restore_opts, origin=origin)
        np.save(work / f"{i:04}.npy", recovered * 255, allow_pickle=False)
    restoration_time = perf_counter() - started

    def reconstructed(i):
        return np.load(work / f"{i:04}.npy", mmap_mode="r", allow_pickle=False)

    for method in methods:
        started = perf_counter()
        chosen = select_focus(reconstructed, size, count, options, lambda _: None) if method == "E07" else selection
        color = render_fusion(reconstructed, size, count, chosen, options, lambda _: None, quantize=False) * (1 / 255)
        models[method] = (color, diagnostic_images(chosen, size, count, options),
                          {"elapsed_s": perf_counter() - started, "shared_layer_restore_s": restoration_time,
                           "optics": asdict(model), "restoration": asdict(restore_opts)})
    return models


def case_results(folder: Path, case: dict, files: list[Path], raw: dict, history: Path, stack: Stack,
                 references: dict, config: dict, stage: str, locked: dict, alignment: list[dict],
                 work: Path, methods: set[str]) -> dict:
    area, core, shifts = case["geometry"]
    size = area.width, area.height
    origin = area.x, area.y
    camera = shifted(core, origin)
    count = len(stack.frames)
    region = raw["regions"][case["region"]]
    quiet = read_image(history / region["folder"] / "quiet-mask.png") != 0

    def load(index: int) -> np.ndarray:
        return np.load(files[index], mmap_mode="r", allow_pickle=False)

    def focus_input(index: int) -> np.ndarray:
        return code_values(load(index))

    evidence = source_evidence(focus_input, count, core, camera, region, quiet)
    png(folder / "source.png", np.rint(evidence.source).astype(np.uint8))
    png(folder / "quiet-mask.png", evidence.quiet.astype(np.uint8) * 255)
    source_hash = stack.frames[region["best"]["sn"] - 1].expected_sha256
    values = {"region": case["region"], "size": core.width, "camera": asdict(camera), "context": asdict(area),
              "source": {**region["best"], "sha256": source_hash},
              "focus_plot": str(history / region["folder"] / "focus.png"), "methods": {}, "search": {}}
    base_patches = {}

    def record(key, patch, metadata=None):
        if metadata is None:
            metadata = {}
        quantized = patch if patch.dtype == np.uint8 else quantize(unit(patch) if patch.dtype == np.uint16 else patch)
        usable = metadata.get("usable", True)
        file = folder / f"{key}.png"
        png(file, quantized)
        values["methods"][key] = {**metadata, "metrics": evidence.measure(quantized) if usable else {},
                                  "file": file.name, "sha256": sha256(file)}

    for key, (image, data) in references.items():
        if stage == "search" and key != "E00":
            continue
        shift = shifts[key]
        input_patch = shifted(area, shift["offset"]).crop(image)
        label = "E01full" if key == "E01" else key
        record(label, core.crop(input_patch), shift)
        if key == "E00":
            base_patches[key] = unit(input_patch)
    options = trials_for([config["pollen_preset"]], overrides={"threads": config["threads"]})[0].options
    started = perf_counter()
    selection, baseline = focus_and_render(focus_input, size, count, options, depth=bool({"E09", "E10"} & methods))
    record("E01", core.crop(baseline), {"elapsed_s": perf_counter() - started, "focus_stages": selection.stages})
    if stage != "search":
        save_diagnostics(folder / "E01", core, diagnostic_images(selection, size, count, options))
    base_patches["E01"] = baseline
    for method, (source, _) in POST.items():
        if method not in methods:
            continue
        usable = source != "E00" or shifts["E00"]["usable"]
        settings = search_grid(config, method) if stage == "search" else [(method, locked[method])]
        for key, parameters in settings:
            psf, opts = psf_options(config, method, parameters)
            started = perf_counter()
            result = core.crop(restore(base_patches[source], psf, opts, origin=origin))
            elapsed = perf_counter() - started
            if stage == "search":
                values["search"][key] = {"method": method, "source": source, "parameters": parameters,
                                          "metrics": evidence.measure(quantize(result)) if usable else {},
                                          "elapsed_s": elapsed}
            else:
                record(method, result, {"elapsed_s": elapsed, "source": source, "usable": usable,
                                        "optics": asdict(psf), "restoration": asdict(opts)})
    pre = sorted(methods & {"E07", "E08"})
    if pre:
        for method, (image, maps, meta) in prefuse(load, size, stack, options, alignment, config, origin,
                                                  pre, locked, work / "restored").items():
            record(method, core.crop(image), meta)
            save_diagnostics(folder / method, core, maps)
    for method in sorted(methods & {"E09", "E10"}):
        started = perf_counter()
        output, maps, meta = reconstruct_stack(load, baseline, selection, size, stack, config, origin, method, {})
        record(method, core.crop(output), {**meta, "elapsed_s": perf_counter() - started})
        save_diagnostics(folder / method, core, maps)
    if stage != "search":
        for method in sorted(methods - {"E00", "E01"}):
            ref = POST.get(method, ("E01R" if method in {"E07", "E08"} else "E01", ""))[0]
            if method not in values["methods"]:
                continue
            a = read_image(folder / f"{ref}.png").astype(np.float32)
            b = read_image(folder / f"{method}.png").astype(np.float32)
            delta = luma(b - a)
            png(folder / f"{method}-difference.png", np.uint8(np.clip(np.rint(128 + delta * 8), 0, 255)))
    return values


def build_cases(stage: str, raw: dict, size: tuple[int, int], refs: dict, recent: dict,
                config: dict, view: str) -> dict:
    settings = config["rois"]
    side = settings["search_side"] if stage == "search" else settings["matrix_side"]
    names = [(name, side) for name in raw["regions"]]
    if stage == "matrix" and view in settings["large_views"]:
        names.append(("wall", settings["large_side"]))
    return {f"{name}-{extent}": {"region": name,
                                 "geometry": geometry(raw["regions"][name], extent, settings["context_px"],
                                                      size, refs, recent, name)}
            for name, extent in names}


def full_results(folder: Path, stack: Stack, references: dict, settings: dict,
                 config: dict, methods: set[str], alignment: list[dict], files: list[Path], work: Path) -> dict:
    values = {}

    def record(method, path, meta):
        image = read_image(path)
        width = min(960, image.shape[1])
        preview = cv2.resize(image, (width, round(width * image.shape[0] / image.shape[1])),
                             interpolation=cv2.INTER_AREA)
        png(folder / f"{method}-field.png", preview)
        values[method] = {**meta, "path": str(path), "size": list(image.shape[1::-1]),
                          "sha256": sha256(path), "preview": f"{method}-field.png"}

    for key, ref in references.items():
        record(key, Path(ref["path"]), {"elapsed_s": ref["elapsed_s"], "baseline_record": ref["record"]})
    for method in sorted(methods & POST.keys()):
        key = POST[method][0]
        started = perf_counter()
        psf, options = psf_options(config, method, settings[method])
        result = restore(unit(bgr(read_image(Path(references[key]["path"])))), psf, options)
        dest = folder / f"{method}.png"
        png(dest, quantize(result))
        record(method, dest, {"elapsed_s": perf_counter() - started,
                              "optics": asdict(psf), "restoration": asdict(options)})
    if methods & STACK_METHODS:
        def load(index):
            return np.load(files[index], mmap_mode="r", allow_pickle=False)

        size = tuple(stack.metadata["source_size"])
        options = trials_for([config["pollen_preset"]], overrides={"threads": config["threads"]})[0].options
        pre = sorted(methods & {"E07", "E08"})
        if pre:
            for method, (image, maps, meta) in prefuse(load, size, stack, options, alignment, config, (0, 0),
                                                      pre, settings, work / "restored").items():
                dest = folder / f"{method}.png"
                png(dest, quantize(image))
                record(method, dest, meta)
                save_diagnostics(folder / method, ROI(0, 0, *size), maps)
        if methods & {"E09", "E10"}:
            selection = select_focus(lambda i: code_values(load(i)), size, len(stack.frames),
                                     options, lambda _: None, subplane=True)
            baseline = unit(bgr(read_image(Path(references["E01"]["path"]))))
            for method in sorted(methods & {"E09", "E10"}):
                started = perf_counter()
                image, maps, meta = reconstruct_stack(load, baseline, selection, size, stack, config, (0, 0), method, {})
                dest = folder / f"{method}.png"
                png(dest, quantize(image))
                record(method, dest, {**meta, "elapsed_s": perf_counter() - started})
                save_diagnostics(folder / method, ROI(0, 0, *size), maps)
    return values


def full_comparisons(folder: Path, cases: dict, files: dict, raw: dict, history: Path, stack: Stack,
                     full: dict) -> dict:
    results = {}
    prepared = {}
    for name, case in cases.items():
        area, core, shifts = case["geometry"]
        camera = shifted(core, (area.x, area.y))
        region = raw["regions"][case["region"]]
        quiet = read_image(history / region["folder"] / "quiet-mask.png") != 0

        def load(i):
            return code_values(np.load(files[name][i], mmap_mode="r", allow_pickle=False))

        prepared[name] = source_evidence(load, len(stack.frames), core, camera, region, quiet)
        png(folder / name / "source.png", np.rint(prepared[name].source).astype(np.uint8))
        results[name] = {"region": case["region"], "size": core.width, "camera": asdict(camera), "methods": {},
                         "source": region["best"], "focus_plot": str(history / region["folder"] / "focus.png")}
    for method, record in full.items():
        image = bgr(read_image(Path(record["path"])))
        match = POST.get(method, ("E01", ""))[0]
        for name, case in cases.items():
            _, core, shifts = case["geometry"]
            spec = shifts.get(method, shifts[match])
            patch = shifted(ROI(**results[name]["camera"]), spec["offset"]).crop(image)
            patch = patch if patch.dtype == np.uint8 else quantize(unit(patch))
            path = folder / name / f"{method}.png"
            png(path, patch)
            results[name]["methods"][method] = {**spec, "file": path.name, "sha256": sha256(path),
                                                "metrics": prepared[name].measure(patch) if spec["usable"] else {}}
            if method not in shifts and (folder / name / f"{match}.png").is_file():
                delta = luma(patch.astype(np.float32) - read_image(folder / name / f"{match}.png"))
                png(folder / name / f"{method}-difference.png", np.uint8(np.clip(np.rint(128 + delta * 8), 0, 255)))
    return results


def worker(spec_path: Path) -> None:
    spec = read_json(spec_path)
    config, stage, split, view = (spec[key] for key in ("config", "stage", "split", "view"))
    root, history = Path(spec["root"]), Path(spec["history"])
    dataset = validate_index(history, root, split)
    stack, = [stack for stack in dataset.stacks if stack.id == view]
    raw = read_json(history / f"{split}-lighting-rois.json")[view]
    if [frame.expected_sha256 for frame in stack.frames] != raw["hashes"]:
        raise ValueError(f"ROI metadata and current source differ in {view}.")
    recent = read_json(history / f"{split}-lighting-metrics.json")[view]
    refs = study_references(history, split, stack)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(config["threads"])
    print(f"{view} · {stage} · OpenCV {cv2.__version__} · {len(stack.frames)} frames", flush=True)
    folder = spec_path.parent
    methods = set(spec["methods"])
    cases = build_cases(stage, raw, tuple(stack.metadata["source_size"]), refs, recent, config, view)
    areas = {name: case["geometry"][0] for name, case in cases.items()}
    if stage == "full" and methods & STACK_METHODS:
        areas["full"] = ROI(0, 0, *stack.metadata["source_size"])
    with TemporaryDirectory(prefix="staged-", dir=folder) as temporary:
        work = Path(temporary)
        grouped, alignment, seconds = stage_stack(stack, areas, work, config, bool({"E07", "E08"} & methods))
        settings = spec["settings"]
        metadata = {"stage": stage, "split": split, "view": view, "references": refs, "alignment": alignment,
                    "source_size": stack.metadata["source_size"], "staging_seconds": seconds, "frames": len(stack.frames)}
        if stage == "full":
            metadata["full"] = full_results(folder, stack, refs, settings, config, methods, alignment,
                                            grouped.get("full", []), work)
            metadata["cases"] = full_comparisons(folder, cases, grouped, raw, history, stack, metadata["full"])
        else:
            images = {name: (bgr(read_image(Path(ref["path"]))), ref) for name, ref in refs.items()}
            metadata["cases"] = {}
            for name, case in cases.items():
                print(f"{view} · {name}", flush=True)
                metadata["cases"][name] = case_results(folder / name, case, grouped[name], raw, history, stack,
                                                       images, config, stage, settings, alignment, work / name, methods)
        write_json(folder / "result.json", metadata)
    print(f"{view} · {stage} completed", flush=True)


def write_csv(path: Path, rows: list[dict]) -> None:
    if rows:
        out = io.StringIO(newline="")
        fields = list(dict.fromkeys(key for row in rows for key in row))
        writer = csv.DictWriter(out, fields)
        writer.writeheader()
        writer.writerows(rows)
        write_text(path, out.getvalue(), encoding="utf-8-sig")


def collect_stage(root: Path, stage: str) -> list[tuple[Path, dict]]:
    all_views = []
    for view in sorted((root / stage).iterdir()):
        attempts = sorted(view.glob("attempt-*/run.json"))
        run = read_json(attempts[-1]) if attempts else {}
        if run.get("status") == "success":
            path = attempts[-1].with_name("result.json")
            if run["result_sha256"] != sha256(path):
                raise ValueError(f"Changed result after a completed run: {path}")
            all_views.append((path, read_json(path)))
    return all_views


def run_stage(root: Path, history: Path, config: dict, stage: str, cancel: Event, locked: dict | None = None) -> None:
    folder = root / stage
    folder.mkdir(exist_ok=True)
    split_methods = {"search": set(POST), "matrix": set(POST) | STACK_METHODS,
                     "validate": set(config["validation_methods"]), "full": {"E04"}}
    methods = split_methods[stage]
    if stage in {"validate", "full"} and locked["finalist"]:
        methods.add(locked["finalist"])
        if stage == "full" and locked["finalist"] != "E04":
            methods.discard("E04")
    settings = {} if stage == "search" else locked["parameters"]
    for split in (("dev", "holdout") if stage == "full" else ("holdout",) if stage == "validate" else ("dev",)):
        dataset = validate_index(history, root, split)
        for stack in dataset.stacks:
            if stage == "full" and stack.id not in config["full_views"]:
                continue
            if cancel.is_set():
                raise SystemExit(130)
            view = folder / stack.id
            spec = {"root": str(root), "history": str(history), "config": config, "stage": stage, "split": split,
                    "view": stack.id, "methods": sorted(methods), "settings": settings}
            attempts = sorted(view.glob("attempt-*"))
            if attempts and (attempts[-1] / "run.json").is_file():
                previous = read_json(attempts[-1] / "run.json")
                if previous["status"] == "success":
                    if (read_json(attempts[-1] / "request.json") != spec
                            or previous["result_sha256"] != sha256(attempts[-1] / "result.json")):
                        raise ValueError(f"Completed run differs from this request: {attempts[-1]}.")
                    continue
            attempt = view / f"attempt-{len(attempts) + 1:03d}"
            attempt.mkdir(parents=True)
            request = attempt / "request.json"
            write_json(request, spec)
            command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker", str(request)]
            started = timestamp()
            result = run_process(command, cwd=attempt, log=attempt / "process.log", timeout_s=config["timeout_s"],
                                 cancel=cancel, progress=lambda message: print(message, flush=True))
            record = {**asdict(result), "command": command, "started_at": started, "finished_at": timestamp()}
            if result.status == "success":
                record["result_sha256"] = sha256(attempt / "result.json")
            write_json(attempt / "run.json", record)
            if result.status != "success":
                raise RuntimeError(f"{stack.id} {stage}: {result.status}. See {attempt / 'process.log'}.")


def lock_search(root: Path, config: dict) -> dict:
    groups, parameters, details = {}, {}, []
    for _, view in collect_stage(root, "search"):
        for name, case in view["cases"].items():
            for candidate, entry in case["search"].items():
                groups.setdefault(candidate, []).append((case["methods"][entry["source"]]["metrics"],
                                                         entry["metrics"], case["region"]))
                parameters[candidate] = (entry["method"], entry["parameters"])
                details.append({"view": view["view"], "roi": name, "candidate": candidate, "method": entry["method"],
                                **entry["parameters"], "elapsed_s": entry["elapsed_s"],
                                **{key: value for key, value in entry["metrics"].items() if key != "mean_bgr"}})
    summaries = {key: {"method": parameters[key][0], "parameters": parameters[key][1],
                       **paired_quality(pairs, config["gate"])} for key, pairs in groups.items()}
    chosen = {}
    for method in POST:
        eligible = [key for key, row in summaries.items() if row["method"] == method]
        chosen[method] = max(eligible, key=lambda key: (summaries[key]["passed"], summaries[key]["score"],
                                                       -summaries[key]["parameters"].get("sigma_px", 0)))
    lock = {"parameters": {name: summaries[key]["parameters"] for name, key in chosen.items()},
            "choices": {name: {"id": key, **summaries[key]} for name, key in chosen.items()},
            "candidate_count": len(summaries)}
    write_csv(root / "search-observations.csv", details)
    write_csv(root / "search-summary.csv", [{"candidate": name, **row} for name, row in summaries.items()])
    write_json(root / "search-lock.json", lock)
    return lock


def stage_quality(root: Path, config: dict, stage: str) -> dict:
    paired = {}
    for _, view in collect_stage(root, stage):
        for case in view["cases"].values():
            if case["size"] != config["rois"]["matrix_side"]:
                continue
            methods = case["methods"]
            for method in sorted((set(POST) | STACK_METHODS) & methods.keys()):
                base = POST.get(method, ("E01R" if method in {"E07", "E08"} else "E01", ""))[0]
                paired.setdefault(method, []).append((methods[base]["metrics"], methods[method]["metrics"], case["region"]))
    return {key: paired_quality(pairs, config["gate"]) for key, pairs in paired.items()}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", nargs="?", choices=("search", "matrix", "validate", "full", "all"))
    parser.add_argument("--config", type=Path, default=Path("configs/deconvolution-new-light.yaml"))
    parser.add_argument("--history", type=Path, default=Path("artifacts/new-light-20261127"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.output is None or args.stage is None:
        parser.error("Pass --output and the stage to run. See the design document for input preparation.")
    history, root = args.history.resolve(), args.output.resolve()
    if root.is_relative_to(history):
        parser.error("Choose an output outside the historical evidence directories.")
    config = yaml.safe_load(args.config.read_text(encoding="utf-8-sig"))
    measured = config["optics"].get("measured_path")
    if measured:
        path = (args.config.resolve().parent / measured).resolve()
        config["optics"]["measured_path"] = str(path)
        config["measured_psf_sha256"] = sha256(path)
    for split in ("dev", "holdout", "coverage"):
        validate_index(history, root, split)
    cancel = Event()
    signal.signal(signal.SIGINT, lambda *_: cancel.set())
    with experiment_lock(root):
        inputs = {split: sha256(root / "inputs" / f"{split}.json") for split in ("dev", "holdout", "coverage")}
        source = Path(sys.modules[PSFSpec.__module__].__file__).parent
        modules = ("pollen_algorithm.py", "pollen_brightfield.py", "pollen_weights.py", "psf.py",
                   "deconvolution.py", "depth_reconstruction.py", "model_based.py")
        own = Path(__file__).resolve()
        hashes = {path.name: sha256(path) for path in [*(source / name for name in modules), own,
                                                       own.with_name("deconvolution_measure.py")]}
        review_inputs = {f"{split}-{name}": sha256(history / f"{split}-lighting-{name}.json")
                         for split in ("dev", "holdout") for name in ("rois", "metrics")}
        manifest = {"config": config, "inputs": inputs, "review_inputs": review_inputs,
                    "source_hashes": hashes, "python": sys.version.split()[0],
                    "opencv": cv2.__version__, "numpy": np.__version__, "historical_root": str(history)}
        recorded = root / "study.json"
        if recorded.exists() and read_json(recorded) != manifest:
            raise ValueError("Configuration or implementation changed. Prepare a new study output before rerunning.")
        write_json(recorded, manifest)
        phases = ("search", "matrix", "validate", "full") if args.stage == "all" else (args.stage,)
        for stage in phases:
            lock = read_json(root / ("search-lock.json" if stage == "matrix" else "development-lock.json")
                             ) if stage != "search" else None
            run_stage(root, history, config, stage, cancel, lock)
            if stage == "search":
                lock_search(root, config)
            elif stage == "matrix":
                quality = stage_quality(root, config, stage)
                passed = [key for key, row in quality.items() if key not in {"E02", "E03"} and row["passed"]]
                finalist = max(passed, key=lambda key: quality[key]["score"]) if passed else None
                write_json(root / "development-lock.json", {**lock, "finalist": finalist, "quality": quality})
            elif stage == "validate":
                write_json(root / "holdout-quality.json", stage_quality(root, config, stage))


if __name__ == "__main__":
    main()
