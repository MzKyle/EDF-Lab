"""Source-supported ROI measurements for the restoration study."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median
from typing import Callable

import cv2
import numpy as np

from pollen_edf.evaluation import ROI
from pollen_edf.deconvolution import luma
from v02_measure import ROI_SIZE


def band(luminance: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(luminance, (0, 0), 0.85) - cv2.GaussianBlur(luminance, (0, 0), 2.5)


@dataclass(frozen=True)
class Anchor:
    roi: ROI
    structure: np.ndarray
    energy: float
    low: np.ndarray
    high: np.ndarray


@dataclass(frozen=True)
class Evidence:
    anchors: tuple[Anchor, ...]
    quiet: np.ndarray
    source: np.ndarray

    def measure(self, image: np.ndarray) -> dict:
        intensity = luma(image.astype(np.float32))
        structure = band(intensity)
        correlation, transfer, outside = [], [], []
        for anchor in self.anchors:
            sample = anchor.roi.crop(structure).ravel()
            sample = sample - sample.mean()
            projected = float(np.dot(anchor.structure, sample))
            correlation.append(projected / max(1e-6, np.sqrt(anchor.energy * float(np.dot(sample, sample)))))
            transfer.append(projected / max(1e-6, anchor.energy))
            observed = anchor.roi.crop(intensity)
            excess = np.maximum.reduce([observed - anchor.high, anchor.low - observed, np.zeros_like(observed)])
            outside.append(float(np.percentile(excess, 95)))
        residual = intensity - cv2.GaussianBlur(intensity, (0, 0), 1.15)
        quiet = self.quiet.sum()
        color = image.astype(np.float32)
        return {
            "anchors": len(self.anchors),
            "correlation": median(correlation) if correlation else None,
            "transfer": median(transfer) if transfer else None,
            "transfer_error": median(abs(value - 1) for value in transfer) if transfer else None,
            "source_excursion_p95": median(outside) if outside else None,
            "quiet_pixels": int(quiet),
            "quiet_rms": float(np.sqrt(np.mean(residual[self.quiet]**2))) if quiet >= 64 else None,
            "mean_luma": float(intensity.mean()),
            "near_white": float(np.mean(color.min(axis=2) >= 250)),
            "mean_bgr": color.mean(axis=(0, 1)).tolist(),
        }


def source_evidence(load: Callable[[int], np.ndarray], count: int, core: ROI,
                    camera: ROI, region: dict, quiet_mask: np.ndarray) -> Evidence:
    """Keep anchor focus choices and the quiet mask fixed across all methods."""
    base_x, base_y = region["xy"]
    source = core.crop(load(region["best"]["sn"] - 1)).copy()
    quiet = np.zeros((core.height, core.width), bool)
    x0, y0 = max(base_x, camera.x), max(base_y, camera.y)
    x1, y1 = min(base_x + ROI_SIZE[0], camera.x + core.width), min(base_y + ROI_SIZE[1], camera.y + core.height)
    if x1 > x0 and y1 > y0:
        quiet[y0-camera.y:y1-camera.y, x0-camera.x:x1-camera.x] = quiet_mask[y0-base_y:y1-base_y, x0-base_x:x1-base_x]
    # Ignore the comparison window's border in filter-based measurements.
    quiet[:4] = quiet[-4:] = False
    quiet[:, :4] = quiet[:, -4:] = False
    anchors = []
    for anchor in region["anchors"]:
        x, y = anchor["centre"]
        x, y = base_x + x - camera.x, base_y + y - camera.y
        check = ROI(x - 24, y - 24, 48, 48)
        if not check.fits(core.width, core.height):
            continue
        plane = anchor["plane"]
        local = luma(check.crop(core.crop(load(plane))).astype(np.float32))
        template = band(local)[8:-8, 8:-8].ravel()
        template -= template.mean()
        energy = float(np.dot(template, template))
        vicinity = [luma(check.crop(core.crop(load(i))).astype(np.float32))
                    for i in range(max(0, plane - 1), min(count, plane + 2))]
        kernel = np.ones((5, 5), np.uint8)
        low = cv2.erode(np.minimum.reduce(vicinity), kernel)[8:-8, 8:-8]
        high = cv2.dilate(np.maximum.reduce(vicinity), kernel)[8:-8, 8:-8]
        if energy > 1e-4:
            anchors.append(Anchor(ROI(x - 16, y - 16, 32, 32), template, energy, low, high))
    return Evidence(tuple(anchors), quiet, source)


def paired_quality(pairs: list[tuple[dict, dict, str]], gate: dict) -> dict:
    """Score source fidelity after recording paired structure and artifact changes."""
    def differences(key: str, regions: set[str]) -> list[float]:
        return [candidate[key] - base[key] for base, candidate, label in pairs
                if label in regions and base.get(key) is not None and candidate.get(key) is not None]

    def middle(values: list[float]) -> float | None:
        return float(median(values)) if values else None

    structure = {"wall", "small"}
    transfer = differences("transfer_error", structure)
    correlation = differences("correlation", structure)
    background = differences("quiet_rms", {"quiet"})
    excursion = differences("source_excursion_p95", structure)
    clipped = differences("near_white", {"wall", "small", "quiet"})
    contrast_gain = -middle(transfer) if transfer else None
    corr_delta = middle(correlation)
    quiet_delta, excursion_delta, clipping_delta = middle(background), middle(excursion), middle(clipped)
    reasons = []
    if len(transfer) < gate["minimum_pairs"]:
        reasons.append("源结构锚点不足")
    if contrast_gain is None or contrast_gain < gate["minimum_transfer_gain"]:
        reasons.append("源细节幅度收益不足")
    if corr_delta is None or corr_delta < -gate["maximum_correlation_loss"]:
        reasons.append("源结构相关下降")
    if quiet_delta is None or quiet_delta > gate["maximum_quiet_increase"]:
        reasons.append("背景证据不足或残差升高")
    if excursion and float(np.percentile(excursion, 90)) > gate["maximum_excursion_increase"]:
        reasons.append("局部亮度超出源焦层范围")
    if clipped and max(clipped) > gate["maximum_clipping_increase"]:
        reasons.append("近白像素增加")
    score = ((contrast_gain or 0) + 2 * (corr_delta or 0)
             - 0.10 * max(0, quiet_delta or 0) - 0.05 * max(0, excursion_delta or 0))
    return {"paired_structure": len(transfer), "paired_quiet": len(background),
            "contrast_gain": contrast_gain, "correlation_delta": corr_delta, "quiet_delta": quiet_delta,
            "excursion_delta": excursion_delta, "near_white_delta": clipping_delta,
            "score": score, "passed": not reasons, "reasons": reasons}
