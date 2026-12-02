"""Shared RC execution, configuration and bounded input staging."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass, fields
from math import isfinite
from pathlib import Path
import shutil
from time import perf_counter, process_time

import numpy as np
import cv2
import psutil
import yaml

from .deconvolution import RestorationOptions, restore
from .detail_preserve import tile_regions
from .pollen_algorithm import diagnostic_images, render_fusion
from .psf import PSFSpec
from .rc_focus import BRIGHTFIELD, Prior, region_between, slices
from .rc_fusion import refine


RC_PRESET = "PollenEDF-RC"
RC_MAPS = ("focus-index", "focus-confidence", "detail-source", "detail-weight", "native-support",
           "reversal-evidence", "reversal-high", "reversal-mid", "reversal-low")


@dataclass(frozen=True)
class RCOptions:
    mode: str = "power"
    power: float = 4.0
    adaptive_power: bool = True
    patch_size: int = 16
    inject_alpha: float = 0.65
    inject_limit: float = 10.2
    depth_sweeps: int = 2
    depth_penalty: float = 0.23
    texture_floor: int = 5
    focus_radius: int = 3
    noise: float = 0.42
    competition_floor: float = 0.35
    minimum_trust: float = 0.18
    endpoint_guard: int = 0
    near_white: int = 249
    reversal: bool = False
    reversal_low: bool = True
    reversal_dark: int = 190
    reversal_contrast: float = 6.0
    reversal_threshold: float = 0.055
    reversal_edge: float = 9.0
    reversal_mix: float = 2.2
    reversal_feather: float = 2.0
    tile_size: int = 384
    tile_workers: int = 1
    compact_fixed_weights: bool = False
    wiener: bool = False
    wiener_sigma: float = 1.2
    wiener_regularization: float = 0.035
    wiener_strength: float = 0.8
    wiener_noise: float = 0.005
    wiener_max_delta: float = 0.04

    def __post_init__(self):
        if self.mode not in ("base", "power", "patch", "inject", "labels"):
            raise ValueError("RC mode must be base, power, patch, inject or labels.")
        if type(self.patch_size) is not int or self.patch_size not in (8, 16, 32, 64):
            raise ValueError("RC patch size must be 8, 16, 32 or 64 pixels.")
        if type(self.tile_size) is not int or not 64 <= self.tile_size <= 768 or self.tile_size % 32:
            raise ValueError("RC tile size must be a multiple of 32 from 64 to 768.")
        for name in ("adaptive_power", "reversal", "reversal_low", "compact_fixed_weights", "wiener"):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f"RC {name} must be a boolean.")
        for name, low, high in (("focus_radius", 1, 6), ("depth_sweeps", 1, 4), ("texture_floor", 1, 24),
                                ("tile_workers", 1, 4), ("endpoint_guard", 0, 8),
                                ("near_white", 240, 255), ("reversal_dark", 40, 238)):
            value = getattr(self, name)
            if type(value) is not int or not low <= value <= high:
                raise ValueError(f"RC {name} must be an integer in [{low}, {high}].")
        for name, low, high in (
            ("power", 1, 8), ("inject_alpha", 0, 1), ("inject_limit", 0, 32), ("depth_penalty", 0, 1),
            ("noise", 0.01, 8), ("competition_floor", 0, 1), ("minimum_trust", 0.01, 1),
            ("reversal_contrast", 3, 24), ("reversal_threshold", 0.005, 0.9), ("reversal_edge", 0.5, 64),
            ("reversal_mix", 0, 2.5), ("reversal_feather", 2, 16),
            ("wiener_sigma", 0.4, 4), ("wiener_regularization", 1e-5, 2),
            ("wiener_strength", 0, 1), ("wiener_noise", 0, 0.25), ("wiener_max_delta", 0, 1),
        ):
            value = getattr(self, name)
            if type(value) not in (int, float) or not isfinite(value) or not low <= value <= high:
                raise ValueError(f"RC {name} must be finite and in [{low}, {high}].")

    @property
    def local(self) -> bool:
        return self.reversal or (self.mode != "base" and (self.mode != "power" or self.power > 1))

    @property
    def halo(self) -> int:
        return max(48, self.patch_size if self.mode == "patch" else 0, 64 if self.reversal else 0)


def rc_options(values: dict) -> RCOptions:
    if not isinstance(values, dict) or values.keys() - {item.name for item in fields(RCOptions)}:
        raise ValueError("RC 配置需要只包含受支持参数的 YAML 映射。")
    return RCOptions(**values)


def load_rc_config(path: Path) -> dict:
    try:
        values = yaml.safe_load(path.read_text(encoding="utf-8-sig"))
    except yaml.YAMLError as error:
        raise ValueError(f"RC YAML 配置无法读取 ({error})。") from error
    rc_options(values)
    return values


@contextmanager
def staged_stack(folder: Path, load, count: int, checkpoint):
    """Keep one compressed input and one decoded image resident during ingestion."""
    start = perf_counter()
    checkpoint(f"decode 1/{count}")
    first = load(0)
    size = first.shape[1], first.shape[0]
    required = count * first.nbytes
    if shutil.disk_usage(folder).free < required + first.nbytes * 4:
        raise ValueError("RC 焦栈暂存空间不足。")
    file = folder / "rc-stack.npy"
    stack = np.lib.format.open_memmap(file, mode="w+", dtype=first.dtype, shape=(count, *first.shape))
    try:
        stack[0] = first
        del first
        for i in range(1, count):
            checkpoint(f"decode {i + 1}/{count}")
            plane = load(i)
            if plane.shape != stack.shape[1:] or plane.dtype != stack.dtype:
                raise ValueError("所有 RC 源层必须有相同尺寸和类型。")
            stack[i] = plane
            del plane
        stack.flush()
        yield stack, size, {"decoded_frames": count, "decode_and_stage_seconds": perf_counter() - start,
                            "temporary_stack_bytes": file.stat().st_size}
    finally:
        stack._mmap.close()
        file.unlink()


def restore_color(image: np.ndarray, options: RCOptions, *, origin=(0, 0)) -> np.ndarray:
    optics = PSFSpec(kind="gaussian", sigma_px=options.wiener_sigma)
    settings = RestorationOptions(method="wiener", regularization=options.wiener_regularization,
                                  noise=options.wiener_noise, strength=options.wiener_strength,
                                  max_delta=options.wiener_max_delta, channels="luma")
    value = restore(image.astype(np.float32) * (1 / 255), optics, settings, origin=origin)
    return np.uint8(np.rint(np.clip(value * 255, 0, 255)))


def local_render(load, prior: Prior, base: np.ndarray, count: int, options: RCOptions, checkpoint,
                 *, intermediate: bool) -> tuple[np.ndarray, dict, dict]:
    started = perf_counter()
    stages = {"local_analysis_seconds": 0.0, "weight_seconds": 0.0, "local_fusion_seconds": 0.0,
              "reversal_seconds": 0.0, "eligible_native_pixels": 0, "modified_detail_pixels": 0,
              "native_scored_pixel_planes": 0, "reversal_scored_pixel_planes": 0}
    maps = {}
    workers = 1
    if options.local or intermediate:
        color = np.empty_like(base)
        estimate = (options.tile_size + 2 * options.halo)**2 * count * 48
        workers = min(options.tile_workers, max(1, psutil.virtual_memory().available // (3 * estimate)))

        def render(core, outer):
            return core, refine(load, prior, base[slices(outer)], outer, region_between(core, outer),
                                count, options, diagnostics=intermediate)

        def collect(result):
            core, sample = result
            at = slices(core)
            color[at] = sample.color
            for key, value in sample.maps.items():
                if key not in maps:
                    maps[key] = np.empty(base.shape[:2], value.dtype)
                maps[key][at] = value
            for key, value in sample.stage.items():
                stages[key] += value
            if options.local:
                checkpoint(f"RC tile x={core.x} y={core.y}")

        regions = tile_regions(prior.size, options.tile_size, options.halo, 32)
        if workers == 1:
            for core, outer in regions:
                collect(render(core, outer))
        else:
            threads = cv2.getNumThreads()
            cv2.setNumThreads(1)
            try:
                with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="rc-tile") as pool:
                    queue = deque()
                    for core, outer in regions:
                        if len(queue) == workers:
                            collect(queue.popleft().result())
                        queue.append(pool.submit(render, core, outer))
                    while queue:
                        collect(queue.popleft().result())
            finally:
                cv2.setNumThreads(threads)
    else:
        color = base
    pixels = prior.size[0] * prior.size[1]
    stages["native_eligible_fraction"] = stages["eligible_native_pixels"] / pixels
    stages["detail_modified_fraction"] = stages["modified_detail_pixels"] / pixels
    stages["native_scored_pixel_plane_fraction"] = stages["native_scored_pixel_planes"] / (pixels * count)
    stages["tile_workers"] = workers
    stages["local_wall_seconds"] = perf_counter() - started
    return color, {f"{name}.png": value for name, value in maps.items()}, stages


def fuse_rc(folder: Path, load, count: int, runner_options, checkpoint, write_png, write_json):
    options = rc_options(runner_options.rc)
    started, cpu = perf_counter(), process_time()
    with staged_stack(folder, load, count, checkpoint) as (stack, size, stages):
        read = stack.__getitem__
        prior = Prior.build(read, size, count, checkpoint, analyze=options.local)
        structure_seconds = prior.scan.seconds if prior.scan else 0.0
        start = perf_counter()
        image = render_fusion(read, size, count, prior.selection, BRIGHTFIELD, checkpoint)
        base_seconds = perf_counter() - start
        result, maps, details = local_render(read, prior, image, count, options, checkpoint,
                                            intermediate=runner_options.intermediate)
        stages.update(details)
        if runner_options.depth:
            maps.update(diagnostic_images(prior.selection, size, count, BRIGHTFIELD))
        start = perf_counter()
        if options.wiener:
            checkpoint("RC Wiener")
            result = restore_color(result, options)
        wiener_seconds = perf_counter() - start
    start = perf_counter()
    write_png(folder / "fused.png", result)
    for name, value in maps.items():
        write_png(folder / name, value)
    encode_seconds = perf_counter() - start
    seconds = perf_counter() - started
    cpu_seconds = process_time() - cpu
    write_json(folder / "stages.json", {**stages, "source_size": list(size), "score_grid": prior.selection.stages["score_grid"],
                                       "score_seconds": prior.seconds - structure_seconds,
                                       "structure_scan_seconds": structure_seconds, "base_fusion_seconds": base_seconds,
                                       "wiener_seconds": wiener_seconds, "output_encode_seconds": encode_seconds,
                                       "worker_seconds": seconds, "cpu_seconds": cpu_seconds,
                                       "mean_cpu_cores": cpu_seconds / max(seconds, 1e-6),
                                       "opencv_threads": runner_options.threads,
                                       "tile_size": options.tile_size, "halo_px": options.halo, "opencl": False})
    checkpoint("saved PollenEDF-RC result")
