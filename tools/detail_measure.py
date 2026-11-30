"""Keep source structures, comparison coordinates and artifact samples paired."""
from __future__ import annotations

from dataclasses import dataclass
from statistics import median

import cv2
import numpy as np

from pollen_edf.evaluation import ROI
from pollen_edf.focus_native import gaussian
from deconvolution_measure import band
from detail_oracle import position


def gray(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image.astype(np.float32), cv2.COLOR_BGR2GRAY)


def correlation(source: np.ndarray, rendered: np.ndarray) -> tuple[float, float]:
    a, b = source.ravel(), rendered.ravel()
    a, b = a - a.mean(), b - b.mean()
    e = float(np.dot(a, a))
    projected = float(np.dot(a, b))
    return projected / max(1e-8, np.sqrt(e * float(np.dot(b, b)))), projected / max(1e-8, e)


@dataclass(frozen=True)
class PatchEvidence:
    name: str
    window: ROI
    source: np.ndarray
    low: np.ndarray
    high: np.ndarray
    target: bool

    def measure(self, luminance: np.ndarray, structure: np.ndarray) -> dict:
        observed = self.window.crop(luminance)
        signal = self.window.crop(structure)
        truth = band(self.source)
        margin = 8 if min(observed.shape) >= 40 and not self.target else 3
        inner = np.s_[margin:-margin, margin:-margin]
        target = truth[inner]
        fixed, fixed_transfer = correlation(target, signal[inner])
        dx = dy = 0
        if not self.target:
            guide = gaussian(self.source, 1.5)[inner]
            if guide.std() >= 1:
                match = cv2.matchTemplate(gaussian(observed, 1.5), guide, cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(match)
                if score >= 0.66:
                    dx, dy = x - margin, y - margin
        t = signal[margin+dy:margin+dy+target.shape[0], margin+dx:margin+dx+target.shape[1]]
        aligned, transfer = correlation(target, t)
        excess = np.maximum.reduce([observed - self.high, self.low - observed, np.zeros_like(observed)])
        morphology = None
        if np.ptp(np.percentile(self.source, (15, 85))) >= 12:
            threshold = float(np.median(self.source))
            raw_mask, result_mask = self.source <= threshold, observed <= threshold
            morphology = {"dark_area_ratio": float(result_mask.sum() / max(1, raw_mask.sum())),
                          "dark_threshold_iou": float(np.count_nonzero(raw_mask & result_mask)
                                                      / max(1, np.count_nonzero(raw_mask | result_mask)))}
        return {"probe": self.name, "fixed": float(fixed), "fixed_transfer": float(fixed_transfer),
                "aligned": float(aligned), "transfer": float(transfer),
                "transfer_error": float(abs(transfer - 1)), "shift_px": float(np.hypot(dx, dy)),
                "source_excursion_p95": float(np.percentile(excess, 95)), "luma": float(observed.mean()),
                "source_luma": float(self.source.mean()), "source_texture_rms": float(target.std()),
                "appearance": morphology}


@dataclass(frozen=True)
class Measurement:
    anchors: tuple[PatchEvidence, ...]
    quiet: np.ndarray
    permanent_white: float
    camera: ROI

    def evaluate(self, image: np.ndarray) -> dict:
        luminance = gray(image)
        structure = band(luminance)
        patches = [p.measure(luminance, structure) for p in self.anchors]
        supported = [item for item in patches if item["source_texture_rms"] > 0.18]
        quiet_n = int(self.quiet.sum())
        residual = luminance - gaussian(luminance, 1.15)
        results = {k: median(a[k] for a in supported) if supported else None
                   for k in ("aligned", "fixed", "transfer", "transfer_error", "source_excursion_p95")}
        target = next((p for p in patches if p["probe"] == "target"), None)
        area = [p["appearance"] for p in supported if p["appearance"]]
        return {**results, "anchors": len(supported), "patches": patches, "target": target,
                "quiet_pixels": quiet_n, "quiet_rms": float(np.sqrt(np.mean(residual[self.quiet]**2))) if quiet_n >= 64 else None,
                "near_white": float(np.mean(image.min(axis=2) >= 250)), "permanent_white": self.permanent_white,
                "mean_luma": float(luminance.mean()),
                "local_dark_area_ratio": median(p["dark_area_ratio"] for p in area) if area else None,
                "local_dark_threshold_iou": median(p["dark_threshold_iou"] for p in area) if area else None}


def measurement(stack: np.ndarray, case: dict) -> Measurement:
    camera, parent = ROI(**case["camera"]), ROI(**case["parent"])
    core = position(camera, parent)
    visible = np.zeros((camera.height, camera.width), np.float32)
    no_white = np.ones(visible.shape, bool)
    always_white = no_white.copy()
    footprint = np.ones((5, 5), np.uint8)
    for image in stack:
        sample = core.crop(image)
        np.maximum(visible, np.abs(band(gray(sample))), out=visible)
        no_white &= sample.max(axis=2) < 251
        always_white &= sample.min(axis=2) >= 250
    flat = no_white & (visible <= np.percentile(visible, 40))
    flat[:4] = flat[-4:] = False
    flat[:, :4] = flat[:, -4:] = False
    anchors = []
    for probe in case["probes"]:
        p = ROI(**probe["camera"])
        sample, location = position(p, parent), position(p, camera)
        i = probe["source_sn"] - 1
        source = gray(sample.crop(stack[i]))
        family = [gray(sample.crop(stack[j])) for j in range(max(0, i - 2), min(len(stack), i + 3))]
        low = cv2.erode(np.minimum.reduce(family), footprint)
        high = cv2.dilate(np.maximum.reduce(family), footprint)
        anchors.append(PatchEvidence(probe["id"], location, source, low, high, probe["target"]))
    return Measurement(tuple(anchors), flat, float(np.mean(always_white)), camera)


def rim_profile(image: np.ndarray, camera: dict) -> dict:
    first, last = 309, 433
    x, y = first-camera["x"], 1089-camera["y"]
    signal = gray(image)[y:y+7, x:x+last-first].mean(axis=0)
    smoothed = gaussian(signal[None, :], 1.25).ravel()
    start, end = 355 - first, 410 - first
    main = start + int(np.argmin(smoothed[start:end]))
    valleys = []
    for i in range(start, end):
        left, right = smoothed[i-6:i], smoothed[i+1:i+7]
        if smoothed[i] <= smoothed[i-1] and smoothed[i] < smoothed[i+1]:
            prominence = float(min(left.max(), right.max()) - smoothed[i])
            if prominence >= 1.8:
                valleys.append({"camera_x": i + first, "prominence": prominence})
    low, high = float(smoothed[main]), float(np.median(smoothed[main+10:main+24]))
    width = None
    if high - low > 5:
        crossing = []
        for fraction in (0.1, 0.9):
            threshold = low + fraction * (high - low)
            hits = np.flatnonzero(smoothed[main+1:] >= threshold)
            if len(hits):
                j = main + 1 + int(hits[0])
                crossing.append(j - 1 + float((threshold - smoothed[j-1]) / (smoothed[j] - smoothed[j-1])))
        if len(crossing) == 2:
            width = crossing[1] - crossing[0]
    return {"x_first": first, "samples": signal.tolist(), "valley_camera_x": main + first,
            "rise_10_90_px": width, "distinct_valleys": valleys, "minimum_luma": low}


def distribution(values: list[float]) -> dict:
    sequence = np.asarray(values, np.float64)
    if not len(sequence):
        return {"n": 0}
    return {"n": len(values), "median": float(np.median(sequence)), "p10": float(np.percentile(sequence, 10)),
            "p90": float(np.percentile(sequence, 90))}


def paired(rows: list[dict], candidate: str, baseline: str, region: str, key: str, higher: bool) -> dict:
    grouped = {}
    for row in rows:
        if row["region"] == region and row["method"] in {candidate, baseline} and row.get(key) is not None:
            grouped.setdefault((row["view"], row["roi"]), {})[row["method"]] = row[key]
    observed = [(name, values[candidate], values[baseline]) for name, values in grouped.items() if len(values) == 2]
    sign = 1 if higher else -1
    deltas = [sign * (a - b) for _, a, b in observed]
    numerical = distribution(deltas)
    if not deltas:
        return numerical
    floor = min(range(len(deltas)), key=deltas.__getitem__)
    severe = {"aligned": 0.04, "fixed": 0.04, "transfer": 0.15, "transfer_error": 0.15,
              "quiet_rms": 0.15, "near_white": 0.025, "local_dark_threshold_iou": 0.05}.get(key, 0.10)
    return {**numerical, "candidate": distribution([a for _, a, _ in observed]),
            "reference": distribution([b for _, _, b in observed]),
            "better": int(np.count_nonzero(np.asarray(deltas) > 0.001)),
            "worse": int(np.count_nonzero(np.asarray(deltas) < -0.001)),
            "severe_worse": int(np.count_nonzero(np.asarray(deltas) < -severe)), "severe_threshold": severe,
            "worst": list(observed[floor][0]),
            "worst_delta": deltas[floor]}
