"""Native-grid focus selection and frequency-specific fusion on padded camera tiles."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite
from time import perf_counter
from typing import Callable

import cv2
import numpy as np

from .evaluation import ROI
from .detail_hybrid import HybridWeights, LegacyPrior, LegacyWindow
from .focus_native import (CONTEXTS, OPERATORS, Peaks, focus_peaks, gaussian, independent_fine_score,
                           score_stack, spatial_context)
from .pollen_algorithm import _gaussian_pyramid, _pyramid_merge
from .pollen_brightfield import smooth_in_focus_order


AXIAL = ("legacy", "narrow", "width", "top3", "peaks", "conservative")
RELIABILITY = ("none", "clip", "reversal")
DIAGNOSTICS = ("focus-index.png", "focus-confidence.png", "focus-peak-width.png", "competing-peak.png",
               "focus-entropy.png", "effective-layer-count.png", "high-frequency-layer.png",
               "mid-frequency-layer.png", "low-frequency-layer.png", "halo-risk.png",
               "saturation-risk.png", "valid-region.png")


@dataclass(frozen=True)
class DetailOptions:
    operator: str = "dog"
    scale: float = 1.0
    noise: float = 0.24
    context: str = "none"
    context_sigma: float = 8.0
    context_weight: float = 0.0
    axial: str = "legacy"
    fusion: str = "pyramid"
    high_power: float = 2.0
    mid_power: float = 1.0
    adaptive_bands: bool = False
    independent_fine: bool = False
    reliability: str = "none"
    near_white: int = 249
    glare_contrast: float = 6.0
    legacy_prior: bool = False
    detail_mix: float = 0.75
    detail_confidence_span: float = 0.45
    native_mix: float = 0.0
    glare_mix: float = 1.5
    tile_size: int = 512
    levels: int = 3

    def __post_init__(self) -> None:
        if self.operator not in OPERATORS or self.context not in CONTEXTS:
            raise ValueError("Unsupported detail focus operator or spatial context.")
        if self.axial not in AXIAL or self.reliability not in RELIABILITY:
            raise ValueError("Unsupported detail axial or reliability setting.")
        if self.fusion not in {"hard", "direct", "pyramid", "multiband"}:
            raise ValueError("Unsupported detail fusion mode.")
        for name, low, high in (("scale", 0.5, 3), ("context_weight", 0, 0.9), ("context_sigma", 1, 40),
                                ("noise", 0.001, 8), ("high_power", 1, 8), ("mid_power", 1, 2),
                                ("glare_contrast", 3, 24), ("detail_mix", 0, 1), ("native_mix", 0, 0.4),
                                ("detail_confidence_span", 0.14, 0.8),
                                ("glare_mix", 0, 2.5)):
            value = getattr(self, name)
            if not isfinite(value) or not low <= value <= high:
                raise ValueError(f"Invalid detail option {name!r}.")
        if type(self.levels) is not int or not 3 <= self.levels <= 4:
            raise ValueError("Detail fusion requires three or four pyramid levels.")
        if type(self.tile_size) is not int or not 64 <= self.tile_size <= 1024 or self.tile_size % 2**self.levels:
            raise ValueError("Detail tile side must be 64–1024 and aligned to the pyramid grid.")
        if type(self.near_white) is not int or not 240 <= self.near_white <= 255:
            raise ValueError("Invalid near-white threshold.")
        if any(type(value) is not bool for value in (self.adaptive_bands, self.independent_fine, self.legacy_prior)):
            raise ValueError("Detail band switches must be boolean.")

    def halo(self) -> int:
        score = ceil(3 * 2.45 * self.scale) + ceil(3 * 1.5 * self.scale) + 2
        context = ceil(4.5 * self.context_sigma) if self.context != "none" and self.context_weight else 0
        reliability = 42 if self.reliability == "reversal" or self.legacy_prior else 8
        pyramid = 4 * (2**self.levels - 1)
        return ceil((score + context + reliability + pyramid) / 2**self.levels) * 2**self.levels


@dataclass(frozen=True)
class Responses:
    score: np.ndarray
    fine: np.ndarray | None
    near_white: np.ndarray | None
    contrast: np.ndarray | None
    reversal: np.ndarray


def responses(images: np.ndarray, options: DetailOptions, *, fine: bool = False,
              optical: bool = False) -> Responses:
    gray, volume = score_stack(images, options.operator, options.scale)
    spatial_context(volume, gray, options.context, options.context_sigma, options.context_weight,
                    options.noise, in_place=True)
    need_fine = fine or options.independent_fine
    independent = np.empty_like(volume) if need_fine else None
    optical = optical or options.reliability != "none"
    clipped = np.empty(volume.shape, np.float16) if optical else None
    contrast = np.empty(volume.shape, np.float16) if optical else None
    reversal = np.zeros(gray.shape[1:], np.float32)
    if need_fine or optical:
        positive = np.zeros_like(reversal)
        for i, plane in enumerate(gray):
            if need_fine:
                independent[i] = independent_fine_score(plane, options.scale)
            if optical:
                image = images[i]
                saturated = ((image[..., 0] >= options.near_white) & (image[..., 1] >= options.near_white)
                             & (image[..., 2] >= options.near_white))
                mass = gaussian(saturated.astype(np.float32), 2.6)
                signed = gaussian(plane, 1.8) - gaussian(plane, 8)
                clipped[i] = mass
                contrast[i] = signed
                support = np.clip((signed - options.glare_contrast * 0.5) / options.glare_contrast, 0, 1)
                np.maximum(positive, support * np.clip(mass * 5, 0, 1), out=positive)
        if need_fine:
            smooth_in_focus_order(independent)
        if optical:
            consecutive = np.zeros_like(reversal)
            for i in range(1, len(gray) - 1):
                dark = -np.maximum(np.maximum(contrast[i-1], contrast[i]), contrast[i+1]).astype(np.float32)
                np.maximum(consecutive, dark, out=consecutive)
            valid_dark = np.clip((consecutive - options.glare_contrast * 0.7) / options.glare_contrast, 0, 1)
            reversal = gaussian(gaussian(positive, 3.5) * valid_dark, 1.25)
    return Responses(volume, independent, clipped, contrast, reversal)


def supported_scores(data: Responses, options: DetailOptions, *, fine: bool = False) -> np.ndarray:
    source = data.fine if fine else data.score
    if options.reliability == "none":
        return source
    volume = np.empty_like(source)
    max_score = source.max(axis=0) if options.reliability == "reversal" else None
    for i, row in enumerate(source):
        clipped = data.near_white[i].astype(np.float32)
        score = row * (1 - 0.78 * clipped)
        if options.reliability == "reversal":
            signed = data.contrast[i].astype(np.float32)
            dark = np.clip((-signed - options.glare_contrast * 0.25) / options.glare_contrast, 0, 1)
            score = score * (1 - 0.98 * data.reversal * (1 - dark))
            score += 0.40 * max_score * data.reversal * dark
        volume[i] = score
    return volume


def _third_score(volume: np.ndarray) -> np.ndarray:
    a, b, c = (np.zeros(volume.shape[1:], np.float32) for _ in range(3))
    for row in volume:
        np.maximum(c, np.minimum(b, row), out=c)
        np.maximum(b, np.minimum(a, row), out=b)
        np.maximum(a, row, out=a)
    return c


@dataclass
class WeightBands:
    primary: np.ndarray
    fine: np.ndarray | None
    focus: Peaks
    details: Peaks | None
    options: DetailOptions
    third: np.ndarray | None = None

    def _base(self, plane: np.ndarray, i: int, peak: Peaks) -> np.ndarray:
        max_score = peak.strongest
        relative = np.maximum(plane - 0.58 * max_score, 0) / (0.42 * max_score + 0.015)
        distance = i - peak.index.astype(np.float32)
        mode = self.options.axial
        if mode == "legacy":
            axial = 0.24 + 0.76 * np.exp(-0.5 * (distance / 4)**2)
        else:
            sigma = 1.6 if mode == "narrow" else 1 + 0.34 * peak.width.astype(np.float32)
            axial = 0.035 + 0.965 * np.exp(-0.5 * (distance / sigma)**2)
            if mode == "peaks":
                other = i - peak.competitor.astype(np.float32)
                credible = np.clip((peak.competitor_ratio - 0.65) / 0.35, 0, 1)
                axial = np.maximum(axial, 0.65 * credible * np.exp(-0.5 * (other / sigma)**2))
            elif mode == "top3" and peak is self.focus:
                axial *= np.where((plane < self.third) & (peak.confidence > 0.48), 0.04, 1)
            elif mode == "conservative":
                mix = np.clip(peak.confidence / 0.60, 0, 1)
                axial = (1 - mix) + mix * axial
        return relative**2 * axial + 0.0003

    def at(self, i: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        base = self._base(self.primary[i], i, self.focus)
        if self.options.fusion != "multiband":
            return base, base, base
        source = self._base(self.fine[i], i, self.details) if self.fine is not None else base
        hi, mid = self.options.high_power, self.options.mid_power
        if self.options.adaptive_bands:
            trust = np.clip((self.focus.confidence - 0.18) / 0.5, 0, 1)
            hi = 1 + trust * (hi - 1)
            mid = 1 + trust * (mid - 1)
        return np.power(source, hi), np.power(base, mid), base


def weight_bands(data: Responses, options: DetailOptions) -> WeightBands:
    primary = supported_scores(data, options)
    fine = supported_scores(data, options, fine=True) if options.independent_fine else None
    return WeightBands(primary, fine, focus_peaks(primary, options.noise),
                       focus_peaks(fine, options.noise) if fine is not None else None, options,
                       _third_score(primary) if options.axial == "top3" else None)


def _pyramid_plane(image: np.ndarray, level: int) -> np.ndarray:
    for _ in range(level):
        image = cv2.pyrDown(image)
    return image


def _repeat(image: np.ndarray, k: int, shape: tuple[int, int]) -> np.ndarray:
    if not k:
        return image
    spacing = 2**k
    return image.repeat(spacing, axis=0).repeat(spacing, axis=1)[:shape[0], :shape[1]]


def _band_region(roi: ROI, level: int) -> tuple[slice, slice]:
    grid = 2**level
    return (slice(roi.y // grid, (roi.y + roi.height - 1) // grid + 1),
            slice(roi.x // grid, (roi.x + roi.width - 1) // grid + 1))


def assemble_tile(images: np.ndarray, data: Responses, options: DetailOptions, *,
                  diagnostics: bool = False, probes: dict[str, ROI] | None = None,
                  transform: Callable | None = None, prior: LegacyWindow | None = None) -> tuple[np.ndarray, dict, dict]:
    """Render source Laplacian bands using partitions of unity at each frequency."""
    if min(images.shape[1:3]) < 3:
        raise ValueError("An EDF window must be at least 3 × 3.")
    weights = weight_bands(data, options)
    p = weights.focus
    if options.legacy_prior != (prior is not None):
        raise ValueError("The configured brightfield prior must match the supplied weights.")
    hybrid = HybridWeights(prior, data, p, options) if prior is not None else None
    shape = images.shape[1:3]
    count = len(images)
    high_precision = images.dtype == np.uint16
    # Analysis is in camera code points on 0–255. Rendering uses raw code points.
    upper = 65535 if high_precision else 255
    trace = {name: [] for name in (probes or {})}
    if options.fusion == "hard":
        selected = np.take_along_axis(images, p.index[None, ..., None], axis=0)[0].copy()
        return selected, {}, trace
    totals = [np.zeros(shape, np.float32) for _ in range(3)]
    for i in range(count):
        for total, plane in zip(totals, weights.at(i)):
            total += plane
    for total in totals:
        np.maximum(total, np.finfo(np.float32).tiny, out=total)
    levels = min(options.levels, max(0, min(shape).bit_length() - 2)) if options.fusion != "direct" else 0
    bands = _gaussian_pyramid(np.zeros(images.shape[1:], np.float32), levels)
    group = [0 if k < 2 and k < levels else 1 if k < levels else 2 for k in range(levels + 1)]
    taps = (0, max(0, levels - 1), levels)
    if diagnostics:
        highs = [np.full(bands[k].shape[:2], -1, np.float32) for k in taps]
        indices = [np.zeros(bands[k].shape[:2], np.uint16) for k in taps]
        entropy, sumsq = np.zeros_like(highs[2]), np.zeros_like(highs[2])
        near = np.zeros(shape, np.float32)
    for i, image in enumerate(images):
        normalized = [plane / total for plane, total in zip(weights.at(i), totals)]
        if hybrid is not None:
            normalized = hybrid.at(i, normalized)
        spatial = [_pyramid_plane(normalized[g], k) for k, g in enumerate(group)]
        original = image.astype(np.float32)
        if transform is not None:
            original = transform(i, original, normalized[0], p.confidence)
        gaussian_images = _gaussian_pyramid(original, levels)
        for k, (layer, factor) in enumerate(zip(gaussian_images, spatial)):
            if k < levels:
                layer -= cv2.pyrUp(gaussian_images[k+1], dstsize=layer.shape[1::-1])
            bands[k] += layer * factor[..., None]
        if diagnostics:
            for target, strength, k in zip(indices, highs, taps):
                mask = spatial[k] > strength
                strength[mask] = spatial[k][mask]
                target[mask] = i
            low = spatial[-1]
            entropy -= low * np.log(np.maximum(low, 1e-20))
            sumsq += low**2
            if data.near_white is not None:
                np.maximum(near, data.near_white[i], out=near)
            else:
                near = np.maximum(near, (image.min(axis=2) >= options.near_white * upper / 255))
        for name, roi in (probes or {}).items():
            trace[name].append([float(factor[_band_region(roi, k)].mean()) for k, factor in enumerate(spatial)])
    merged = _pyramid_merge(bands)
    value = np.clip(np.rint(merged), 0, upper).astype(images.dtype)
    maps: dict[str, np.ndarray] = {}
    if diagnostics:
        band_layers = [_repeat(index, k, shape) + 1 for index, k in zip(indices, taps)]
        confidence = np.uint8(np.rint(np.clip(p.confidence, 0, 1) * 255))
        depth = np.uint8(np.rint(p.index.astype(np.float32) * (255 / (count - 1))))
        disagreement = np.abs(band_layers[0].astype(np.float32) - band_layers[-1])
        risks = np.clip((disagreement - 2) / 9, 0, 1) * np.clip(p.competitor_ratio, 0, 1)
        maps = {"depth.png": depth, "depth-index.png": p.index + 1, "confidence.png": confidence,
                "focus-index.png": p.index + 1, "focus-confidence.png": confidence,
                "focus-peak-width.png": p.width, "competing-peak.png": p.competitor + 1,
                "focus-entropy.png": np.uint8(np.clip(np.rint(_repeat(entropy, levels, shape) * (255 / np.log(count))), 0, 255)),
                "effective-layer-count.png": np.uint16(np.clip(np.rint(_repeat(1 / np.maximum(sumsq, 1e-12), levels,
                                                                               shape) * 256), 0, 65535)),
                "high-frequency-layer.png": band_layers[0], "mid-frequency-layer.png": band_layers[1],
                "low-frequency-layer.png": band_layers[2], "halo-risk.png": np.uint8(np.rint(risks * 255)),
                "saturation-risk.png": np.uint8(np.rint(np.maximum(near, data.reversal) * 255)),
                "valid-region.png": np.full(shape, 255, np.uint8)}
    return value, maps, trace


def tile_regions(size: tuple[int, int], extent: int, halo: int, grid: int):
    w, h = size
    for y in range(0, h, extent):
        for x in range(0, w, extent):
            right, bottom = min(w, x + extent), min(h, y + extent)
            left, top = max(0, (x - halo) // grid * grid), max(0, (y - halo) // grid * grid)
            outer_right = min(w, ceil((right + halo) / grid) * grid)
            outer_bottom = min(h, ceil((bottom + halo) / grid) * grid)
            yield (ROI(x, y, right - x, bottom - y),
                   ROI(left, top, outer_right - left, outer_bottom - top))


def fuse_tiled(load: Callable[[ROI], np.ndarray], size: tuple[int, int], dtype: np.dtype,
               options: DetailOptions, checkpoint: Callable[[str], None], *, diagnostics: bool,
               transformer: Callable | None = None, legacy: LegacyPrior | None = None) -> tuple[np.ndarray, dict, dict]:
    start = perf_counter()
    h, w = size[1], size[0]
    fused = np.empty((h, w, 3), dtype)
    maps = {}
    halo, grid = options.halo(), 2**options.levels
    stages = {"tile_size": options.tile_size, "halo_px": halo, "grid_px": grid,
              "tiles": 0, "tile_read_seconds": 0.0, "tile_bytes_read": 0, "score_scale": 1}
    if legacy is not None:
        stages["brightfield_prior_score_scale"] = legacy.score_scale
    for core, outer in tile_regions(size, options.tile_size, halo, grid):
        stages["tiles"] += 1
        checkpoint(f"native tile x={core.x} y={core.y} ({core.width}x{core.height})")
        before = perf_counter()
        images = load(outer)
        stages["tile_read_seconds"] += perf_counter() - before
        stages["tile_bytes_read"] += images.nbytes
        analysis = images if images.dtype == np.uint8 else images.astype(np.float32) * (255 / 65535)
        data = responses(analysis, options, optical=diagnostics)
        transform = transformer(outer) if transformer else None
        image, rendered, _ = assemble_tile(images, data, options, diagnostics=diagnostics, transform=transform,
                                            prior=legacy.at(outer) if legacy is not None else None)
        local = np.s_[core.y-outer.y:core.y-outer.y+core.height, core.x-outer.x:core.x-outer.x+core.width]
        target = np.s_[core.y:core.y+core.height, core.x:core.x+core.width]
        fused[target] = image[local]
        for name, plane in rendered.items():
            if name not in maps:
                maps[name] = np.empty((h, w), plane.dtype)
            maps[name][target] = plane[local]
        del images, analysis, data, image, rendered
    stages["compute_seconds"] = perf_counter() - start
    return fused, maps, stages
