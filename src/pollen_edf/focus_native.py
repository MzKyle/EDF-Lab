"""Finite-support focus operators with scale specified in source pixels."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import cv2
import numpy as np

from .pollen_brightfield import smooth_in_focus_order


OPERATORS = ("sml", "tenengrad", "dog", "laplacian", "brightfield", "noise_high")
CONTEXTS = ("none", "fixed", "multiple", "edge", "adaptive")
PEAK_THRESHOLD = 0.78
REMOTE_DISTANCE = 3


def gaussian(image: np.ndarray, sigma: float) -> np.ndarray:
    # Explicit support makes the tiled and untiled camera domains equivalent.
    radius = ceil(3 * sigma)
    if sigma <= 0.15:
        return image
    return cv2.GaussianBlur(image, (2 * radius + 1,) * 2, sigma, borderType=cv2.BORDER_REFLECT_101)


def _contrast_rms(image: np.ndarray, sigma: float) -> np.ndarray:
    return cv2.sqrt(np.maximum(gaussian(image * image, sigma), 0))


def native_score(gray: np.ndarray, operator: str, scale: float = 1, sampling: int = 1) -> np.ndarray:
    """Measure one focus response, using the same intended support at each sampling."""
    s = scale / sampling
    fine = gaussian(gray, 0.58 * s)
    if operator == "sml":
        diff = np.float32([[1, -2, 1]]) / sampling**2
        dx = cv2.filter2D(fine, cv2.CV_32F, diff)
        dy = cv2.filter2D(fine, cv2.CV_32F, diff.T)
        return gaussian(np.abs(dx) + np.abs(dy), 1.5 * s)
    if operator == "tenengrad":
        dx = cv2.Sobel(fine, cv2.CV_32F, 1, 0, scale=0.125 / sampling)
        dy = cv2.Sobel(fine, cv2.CV_32F, 0, 1, scale=0.125 / sampling)
        return cv2.sqrt(np.maximum(gaussian(dx**2 + dy**2, 1.5 * s), 0))
    if operator == "laplacian":
        broad = cv2.Laplacian(gaussian(gray, 1.45 * s), cv2.CV_32F)
        sharp = cv2.Laplacian(fine, cv2.CV_32F)
        return (0.55 * _contrast_rms(sharp, 1.5 * s) + 0.45 * _contrast_rms(broad, 1.5 * s)) / sampling**2
    medium = gaussian(gray, 1.15 * s)
    coarse = gaussian(gray, 2.45 * s)
    detail = _contrast_rms(fine - medium, 1.25 * s)
    middle = _contrast_rms(medium - coarse, 1.4 * s)
    if operator == "brightfield":
        return np.maximum(detail - 0.16 * middle, 0)
    if operator == "noise_high":
        noise = 0.48 * _contrast_rms(gray - fine, 1.25 * s)
        return np.maximum(0.8 * detail + 0.20 * middle - noise, 0)
    if operator != "dog":
        raise ValueError(f"Unknown focus operator {operator!r}.")
    return 0.75 * detail + 0.25 * middle


def independent_fine_score(gray: np.ndarray, scale: float) -> np.ndarray:
    fine = gaussian(gray, 0.58 * scale) - gaussian(gray, 1.38 * scale)
    return _contrast_rms(fine, 1.32 * scale)


@dataclass(frozen=True)
class Peaks:
    index: np.ndarray
    strongest: np.ndarray
    confidence: np.ndarray
    width: np.ndarray
    competitor: np.ndarray
    competitor_ratio: np.ndarray


def focus_peaks(scores: np.ndarray, noise: float, *, width: bool = True) -> Peaks:
    """Rank local peaks, separating real adjacent support from distant alternatives."""
    n, h, w = scores.shape
    best = scores.argmax(axis=0)
    strongest = np.take_along_axis(scores, best[None], axis=0)[0]
    best[strongest <= 1e-6] = n // 2
    remote = best.copy()
    distant = np.zeros((h, w), np.float32)
    for i, plane in enumerate(scores):
        put = (np.abs(best - i) > REMOTE_DISTANCE) & (plane > distant)
        distant[put] = plane[put]
        remote[put] = i
    ratio = distant / np.maximum(strongest, 1e-6)
    strength = strongest / (strongest + 2 * noise)
    confidence = (strength * (0.26 + 0.74 * np.clip(1 - ratio, 0, 1))).astype(np.float32)
    confidence[(best == 0) | (best == n - 1)] *= 0.80
    breadth = np.ones((h, w), np.uint8)
    if width:
        gate = strongest * PEAK_THRESHOLD
        for direction in (-1, 1):
            extends = np.ones((h, w), bool)
            for offset in range(1, 6):
                previous = best + direction * offset
                inside = (previous >= 0) & (previous < n)
                response = np.take_along_axis(scores, np.clip(previous, 0, n - 1)[None], axis=0)[0]
                extends &= inside & (response > gate)
                breadth += extends
    return Peaks(best.astype(np.uint16), strongest, confidence, breadth, remote.astype(np.uint16), ratio)


def score_stack(images: np.ndarray, operator: str, scale: float, sampling: int = 1) -> tuple[np.ndarray, np.ndarray]:
    n, h, w = images.shape[:3]
    size = ceil(w / sampling), ceil(h / sampling)
    gray = np.empty((n, size[1], size[0]), np.float32)
    response = np.empty_like(gray)
    for i, image in enumerate(images):
        plane = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if sampling != 1:
            plane = cv2.resize(plane.astype(np.float32), size, interpolation=cv2.INTER_AREA)
        gray[i] = plane
        response[i] = native_score(gray[i], operator, scale, sampling)
    smooth_in_focus_order(response)
    return gray, response


def guided_score(score: np.ndarray, gray: np.ndarray, sigma: float) -> np.ndarray:
    radius = max(1, ceil(sigma))
    size = (2 * radius + 1,) * 2

    def mean(image):
        return cv2.boxFilter(image, cv2.CV_32F, size, borderType=cv2.BORDER_REFLECT_101)

    g, p = mean(gray), mean(score)
    a = (mean(gray * score) - g * p) / (np.maximum(mean(gray * gray) - g * g, 0) + 64)
    return np.maximum(mean(a) * gray + mean(p - a * g), 0)


def spatial_context(scores: np.ndarray, luminance: np.ndarray, mode: str, sigma: float, weight: float, noise: float,
                    *, in_place: bool = False) -> np.ndarray:
    if mode not in CONTEXTS:
        raise ValueError(f"Unknown context {mode!r}.")
    if mode == "none" or not weight:
        return scores
    output = scores if in_place else np.empty_like(scores)
    gate = weight
    if mode == "adaptive":
        local = focus_peaks(scores, noise, width=False)
        gate = weight * np.clip((0.65 - local.confidence) / 0.55, 0, 1)
    for i, plane in enumerate(scores):
        if mode in {"edge", "adaptive"}:
            neighborhood = guided_score(plane, luminance[i], sigma)
        elif mode == "multiple":
            neighborhood = 0.70 * gaussian(plane, sigma * 0.5) + 0.30 * gaussian(plane, sigma * 1.5)
        else:
            neighborhood = gaussian(plane, sigma)
        output[i] = plane + gate * (neighborhood - plane)
    return output


def coarse_candidates(scores: np.ndarray, coarse: Peaks, half_width: int) -> np.ndarray:
    size = scores.shape[2], scores.shape[1]
    primary = cv2.resize(coarse.index, size, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    remote = cv2.resize(coarse.competitor, size, interpolation=cv2.INTER_NEAREST).astype(np.int32)
    plausible = cv2.resize(coarse.competitor_ratio, size, interpolation=cv2.INTER_NEAREST) >= 0.70
    result = np.empty_like(scores)
    for i, plane in enumerate(scores):
        allowed = (np.abs(primary - i) <= half_width) | (plausible & (np.abs(remote - i) <= half_width))
        result[i] = np.where(allowed, plane, -1)
    return result
