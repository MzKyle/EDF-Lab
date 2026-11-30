"""Overlapped joint restoration of locally supported focus neighborhoods."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Callable

import cv2
import numpy as np

from .deconvolution import RestorationOptions, apply_luma_delta, guarded_delta, luma, multi_wiener
from .model_based import AlternatingOptions, DepthVaryingBlur, alternating_reconstruction
from .psf import PointSpreadFunction


@dataclass(frozen=True)
class LocalOptions:
    tile_size: int = 96
    overlap: int = 32
    context: int = 20
    neighbors: int = 2
    minimum_confidence: float = 0.25
    depth_band: float = 1.35
    prior_weight: float = 0.08
    minimum_support: float = 0.06

    def __post_init__(self) -> None:
        if (any(type(value) is not int for value in (self.tile_size, self.overlap, self.context, self.neighbors))
                or not 32 <= self.tile_size <= 512 or not 0 < self.overlap < self.tile_size
                or not 2 <= self.context <= 256 or not 1 <= self.neighbors <= 6):
            raise ValueError("Invalid reconstruction tile, overlap, context or neighbor count.")
        for name, low, high in (("minimum_confidence", 0, 0.99), ("depth_band", 0.5, 3),
                                ("prior_weight", 0, 1), ("minimum_support", 0.01, 1)):
            value = getattr(self, name)
            if not isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")


@dataclass(frozen=True)
class Reconstruction:
    image: np.ndarray
    depth: np.ndarray
    support: np.ndarray
    residual_before: np.ndarray
    residual_after: np.ndarray
    statistics: dict


def _starts(length: int, size: int, step: int) -> list[int]:
    last = max(0, length - size)
    return [*range(0, last, step), last]


def _window(length: int, taper: int) -> np.ndarray:
    i = np.arange(length, dtype=np.float32)
    fraction = np.minimum(1, np.minimum(i + 1, length - i) / (taper + 1))
    return np.sin(fraction * (np.pi / 2))**2


def _residual(texture: np.ndarray, depth: np.ndarray, observations: list[np.ndarray],
              models: list[DepthVaryingBlur], weights: np.ndarray) -> np.ndarray:
    return sum(weight * (model.forward(texture, depth)[0] - data)**2
               for model, data, weight in zip(models, observations, weights))


def reconstruct_local(load_luma: Callable[[int, slice, slice], np.ndarray], baseline: np.ndarray,
                      depth: np.ndarray, confidence: np.ndarray, z_positions: np.ndarray,
                      psf: PointSpreadFunction, restoration: RestorationOptions, local: LocalOptions,
                      alternating: AlternatingOptions | None = None, *, origin: tuple[int, int] = (0, 0)
                      ) -> Reconstruction:
    """Use fractional frame indices for depth and the supplied Z units for PSF offsets."""
    z_positions = np.asarray(z_positions, np.float64)
    count = len(z_positions)
    if (baseline.shape[:2] != depth.shape or confidence.shape != depth.shape or count < 2
            or z_positions.ndim != 1 or not np.isfinite(z_positions).all() or (np.diff(z_positions) <= 0).any()
            or not np.isfinite(depth).all() or depth.min() < 0 or depth.max() > count - 1
            or not np.isfinite(confidence).all() or confidence.min() < 0 or confidence.max() > 1):
        raise ValueError("Joint reconstruction requires matching maps and an ordered Z stack.")
    height, width = depth.shape
    reference = luma(baseline)
    window = np.ones((5, 5), np.uint8)
    span = cv2.dilate(depth, window) - cv2.erode(depth, window)
    trust = np.clip((confidence - local.minimum_confidence) / 0.25, 0, 1)
    trust *= np.clip((2.75 - span) / 1.75, 0, 1)
    trust[(reference >= 250 / 255) | (reference <= 3 / 255)] = 0
    correction = np.zeros_like(reference)
    depth_correction = np.zeros_like(depth)
    normalization = np.zeros_like(reference)
    support_mass = np.zeros_like(reference)
    residual_before = np.zeros_like(reference)
    residual_after = np.zeros_like(reference)
    step = local.tile_size - local.overlap
    ordinal = np.arange(count, dtype=np.float32)
    stats = {"tiles": 0, "insufficient_support": 0, "residual_rejected": 0, "accepted_tiles": 0,
             "optimization_trace": [], "observations_per_accepted_tile": []}
    for y in _starts(height, local.tile_size, step):
        for x in _starts(width, local.tile_size, step):
            stats["tiles"] += 1
            y1, x1 = min(height, y + local.tile_size), min(width, x + local.tile_size)
            area = np.s_[y:y1, x:x1]
            taper = _window(y1 - y, local.overlap)[:, None] * _window(x1 - x, local.overlap)
            normalization[area] += taper
            block_depth, block_trust = depth[area], trust[area]
            labels = np.rint(block_depth).astype(np.int32)
            modes = np.bincount(labels.ravel(), weights=block_trust.ravel(), minlength=count)
            plane = int(modes.argmax())
            if modes[plane] == 0:
                stats["insufficient_support"] += 1
                continue
            centre = float(np.median(block_depth[(labels == plane) & (block_trust > 0)]))
            support = block_trust * np.clip((local.depth_band - np.abs(block_depth - centre)) / 0.6, 0, 1)
            if np.count_nonzero(support > 0.05) < local.minimum_support * support.size:
                stats["insufficient_support"] += 1
                continue
            indices = range(max(0, plane - local.neighbors), min(count, plane + local.neighbors + 1))
            weights = np.exp(-0.5 * ((np.array(list(indices), dtype=np.float32) - centre) / 1.2)**2)
            weights /= weights.sum()
            position = origin[0] + (x + x1 - 1) / 2, origin[1] + (y + y1 - 1) / 2
            # Constant local depth for the Wiener route, interpolated depth bins for 2.5D.
            grid = np.linspace(centre - local.depth_band - 0.9, centre + local.depth_band + 0.9, 5)
            if alternating is None:
                grid = np.array([centre, centre + 0.1])
            grid_z = np.interp(grid, ordinal, z_positions)
            models = [DepthVaryingBlur(float(grid[0]), float(grid[1] - grid[0]),
                                       tuple(psf.kernel(float(z_positions[i] - z), position=position) for z in grid_z))
                      for i in indices]
            context = max(local.context, max(max(k.shape) // 2 for model in models for k in model.kernels))
            y0, x0 = max(y - context, 0), max(x - context, 0)
            ys, xs = slice(y0, min(height, y1 + context)), slice(x0, min(width, x1 + context))
            core = np.s_[y-y0:y1-y0, x-x0:x1-x0]
            texture = reference[ys, xs]
            tile_depth = (depth[ys, xs] if alternating is not None else np.full_like(texture, centre))
            observations = [load_luma(i, ys, xs) for i in indices]
            # Edge margins lack known context at the true image boundary.
            valid = np.zeros_like(texture)
            valid[core] = support
            if y0 == 0:
                valid[:context] = 0
            if x0 == 0:
                valid[:, :context] = 0
            if ys.stop == height:
                valid[-context:] = 0
            if xs.stop == width:
                valid[:, -context:] = 0
            mass = float(valid.sum())
            if mass < 1:
                stats["insufficient_support"] += 1
                continue
            before = _residual(texture, tile_depth, observations, models, weights)
            difference = None
            if alternating is None:
                reg = restoration.regularization * (1 + float(np.mean(1 - block_trust)))
                estimate = multi_wiener(observations, [model.kernels[0] for model in models], weights, reg,
                                        prior=texture, prior_weight=local.prior_weight)
            else:
                estimate, estimated_depth, trace = alternating_reconstruction(
                    observations, models, weights, valid, texture, tile_depth, alternating)
                stats["optimization_trace"].append(trace)
                difference = estimated_depth - tile_depth
            delta = guarded_delta(texture, estimate, restoration) * valid
            corrected = luma(apply_luma_delta(baseline[ys, xs], delta))
            corrected_depth = tile_depth if difference is None else tile_depth + valid * difference
            after = _residual(corrected, corrected_depth, observations, models, weights)
            if float(np.sum(valid * after)) >= float(np.sum(valid * before)) * 0.9995:
                stats["residual_rejected"] += 1
                after = before
            else:
                stats["accepted_tiles"] += 1
                stats["observations_per_accepted_tile"].append(len(observations))
                correction[area] += taper * delta[core]
                if difference is not None:
                    depth_correction[area] += taper * (valid * difference)[core]
            weighted_support = taper * valid[core]
            support_mass[area] += weighted_support
            residual_before[area] += weighted_support * before[core]
            residual_after[area] += weighted_support * after[core]
    output = apply_luma_delta(baseline, correction / normalization)
    mass = float(support_mass.sum())
    stats.update(support_fraction=float(np.mean(support_mass > 0)),
                 changed_luma_fraction=float(np.mean(np.abs(luma(output) - reference) >= 0.5 / 255)),
                 depth_change_p95_planes=float(np.percentile(np.abs(depth_correction / normalization), 95)),
                 residual_before_levels=float(255 * np.sqrt(residual_before.sum() / mass)) if mass else None,
                 residual_after_levels=float(255 * np.sqrt(residual_after.sum() / mass)) if mass else None)
    return Reconstruction(output, depth + depth_correction / normalization, support_mass / normalization,
                          np.sqrt(residual_before / np.maximum(support_mass, 1e-8)),
                          np.sqrt(residual_after / np.maximum(support_mass, 1e-8)), stats)
