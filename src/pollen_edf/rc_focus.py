"""Source evidence for PollenEDF-RC, in the camera pixel grid."""
from __future__ import annotations

from dataclasses import dataclass
from math import ceil
from time import perf_counter

import cv2
import numpy as np

from .evaluation import ROI
from .focus_native import gaussian, native_score
from .pollen_algorithm import PollenEDFOptions, select_focus


BRIGHTFIELD = PollenEDFOptions(brightfield=True, background=False, defects=False,
                             focus_context_px=24, pyramid_levels=3)


def slices(roi: ROI) -> tuple[slice, slice]:
    return np.s_[roi.y:roi.y + roi.height, roi.x:roi.x + roi.width]


def region_between(inner: ROI, outer: ROI) -> ROI:
    return ROI(inner.x - outer.x, inner.y - outer.y, inner.width, inner.height)


def padded(roi: ROI, size: tuple[int, int], radius: int, grid: int = 8) -> ROI:
    left = max(0, (roi.x - radius) // grid * grid)
    top = max(0, (roi.y - radius) // grid * grid)
    right = min(size[0], ceil((roi.x + roi.width + radius) / grid) * grid)
    bottom = min(size[1], ceil((roi.y + roi.height + radius) / grid) * grid)
    return ROI(left, top, right - left, bottom - top)


class StructureScan:
    """Retain an independent native texture cue at one sample per 2×2 cell."""

    def __init__(self, size: tuple[int, int]):
        shape = (ceil(size[1] / 2), ceil(size[0] / 2))
        self.response = np.zeros(shape, np.uint8)
        self.layer = np.zeros(shape, np.uint16)
        self.white = np.zeros(shape, np.uint8)
        self.dark = np.full(shape, 255, np.uint8)
        self.seconds = 0.0

    def add(self, i: int, image: np.ndarray) -> None:
        start = perf_counter()
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        if gray.shape[0] % 2 or gray.shape[1] % 2:
            gray = cv2.copyMakeBorder(gray, 0, gray.shape[0] % 2, 0, gray.shape[1] % 2,
                                      cv2.BORDER_REPLICATE)
        a, b, c, d = (gray[y::2, x::2] for y, x in ((0, 0), (0, 1), (1, 0), (1, 1)))
        low = cv2.min(cv2.min(a, b), cv2.min(c, d))
        high = cv2.max(cv2.max(a, b), cv2.max(c, d))
        response = cv2.subtract(high, low)
        update = response > self.response
        self.response[update] = response[update]
        self.layer[update] = i
        cv2.max(self.white, high, dst=self.white)
        cv2.min(self.dark, low, dst=self.dark)
        self.seconds += perf_counter() - start

    def at(self, field: np.ndarray, roi: ROI) -> np.ndarray:
        x = np.arange(roi.x, roi.x + roi.width) // 2
        y = np.arange(roi.y, roi.y + roi.height) // 2
        return field[y[:, None], x]


@dataclass
class Prior:
    size: tuple[int, int]
    selection: object
    scan: StructureScan | None
    competitor: np.ndarray | None
    competition: np.ndarray | None
    seconds: float

    @classmethod
    def build(cls, load, size, count: int, checkpoint, *, analyze: bool) -> Prior:
        start = perf_counter()
        scan = StructureScan(size) if analyze else None

        def observe(i):
            image = load(i)
            if scan is not None:
                scan.add(i, image)
            return image

        selection = select_focus(observe, size, count, BRIGHTFIELD, checkpoint)
        remote = ratio = None
        if scan is not None:
            primary = selection.layer.astype(np.int32)
            pool = selection.focal_weights
            best = np.take_along_axis(pool.layers, primary[None], axis=0)[0].astype(np.float32)
            strength = np.zeros_like(best)
            remote = selection.layer.copy()
            for i, plane in enumerate(pool.layers):
                use = (np.abs(primary - i) > 3) & (plane > strength)
                strength[use] = plane[use]
                remote[use] = i
            ratio = strength / np.maximum(best, 1e-6)
        return cls(size, selection, scan, remote, ratio, perf_counter() - start)

    def at(self, roi: ROI) -> Window:
        return Window(self, roi)


class Window:
    """Sample the coarse weights in the same camera coordinates as Brightfield."""

    def __init__(self, prior: Prior, roi: ROI):
        self.prior = prior
        self.pool = prior.selection.focal_weights
        gh, gw = self.pool.total.shape
        self.cols, self.dx, ix = self._axis(roi.x, roi.width, gw, prior.size[0])
        self.rows, self.dy, iy = self._axis(roi.y, roi.height, gh, prior.size[1])
        self.domain = np.s_[self.rows[0]:min(self.rows[-1] + 2, gh),
                            self.cols[0]:min(self.cols[-1] + 2, gw)]
        self.fields = iy[:, None], ix
        self.label = prior.selection.layer[self.fields]
        self.confidence = self.sample(prior.selection.confidence[self.domain])

    @staticmethod
    def _axis(origin, length, reduced, full):
        positions = np.arange(origin, origin + length, dtype=np.float64)
        x = np.clip((positions + 0.5) * (reduced / full) - 0.5, 0, reduced - 1)
        whole = x.astype(np.int32)
        return whole, (x - whole).astype(np.float32), (positions * (reduced / full)).astype(np.int32)

    def sample(self, data: np.ndarray) -> np.ndarray:
        x = self.cols - self.cols[0]
        y = self.rows - self.rows[0]
        x1 = np.minimum(x + 1, data.shape[1] - 1)
        y1 = np.minimum(y + 1, data.shape[0] - 1)
        top = data[y[:, None], x] * (1 - self.dx) + data[y[:, None], x1] * self.dx
        bottom = data[y1[:, None], x] * (1 - self.dx) + data[y1[:, None], x1] * self.dx
        return top * (1 - self.dy[:, None]) + bottom * self.dy[:, None]

    def weight(self, i: int) -> np.ndarray:
        return self.sample(self.pool.layers[i][self.domain].astype(np.float32) / self.pool.total[self.domain])


@dataclass
class LocalFocus:
    scores: np.ndarray
    winner: np.ndarray
    peak: np.ndarray
    reliability: np.ndarray
    active: np.ndarray
    pixel_planes: int


def local_focus(load, prior: Prior, window: Window, roi: ROI, count: int, options) -> LocalFocus | None:
    scan = prior.scan
    cue = scan.at(scan.response, roi)
    active = cue >= options.texture_floor
    if not active.any():
        return None
    primary = window.label.astype(np.int32)
    texture_layer = scan.at(scan.layer, roi).astype(np.int32)
    remote = prior.competitor[window.fields].astype(np.int32)
    credible = prior.competition[window.fields] >= options.competition_floor
    scores = np.zeros((count, roi.height, roi.width), np.float32)
    pixels = 0
    for i in range(count):
        allow = active & ((np.abs(i - primary) <= options.focus_radius)
                          | (np.abs(i - texture_layer) <= 1)
                          | (credible & (np.abs(i - remote) <= 1)))
        if not allow.any():
            continue
        x, y, w, h = cv2.boundingRect(allow.astype(np.uint8))
        box = padded(ROI(x, y, w, h), (roi.width, roi.height), 12, grid=1)
        at = slices(box)
        image = load(i)[slices(roi)][at]
        luma = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
        value = native_score(luma, "sml", 1.0)
        value *= allow[at] & (image.min(axis=2) < options.near_white)
        scores[i][at] = value
        pixels += box.width * box.height
    # Apply persistence only where there is support in the candidate layer itself.
    previous = scores[0].copy()
    for i, row in enumerate(scores):
        current = row.copy()
        following = scores[min(i + 1, count - 1)]
        row[:] = np.where(current > 0, 0.20 * previous + 0.60 * current + 0.20 * following, 0)
        previous = current
    winner = scores.argmax(axis=0).astype(np.int32)
    peak = scores.max(axis=0)
    far = np.zeros_like(peak)
    width = np.ones_like(peak)
    for i, row in enumerate(scores):
        step = np.abs(winner - i)
        np.maximum(far, np.where(step > 2, row, 0), out=far)
        width += (step > 0) & (step <= 2) & (row >= 0.78 * peak)
    signal = np.clip((peak - options.noise) / (3 * options.noise), 0, 1)
    margin = np.clip(1 - far / np.maximum(peak, 1e-6), 0, 1)
    reliability = signal * (0.35 + 0.65 * margin) * (1 - 0.10 * (width - 1))
    reliability *= np.where((winner == 0) | (winner == count - 1), 0.65, 1)
    return LocalFocus(scores, winner, peak, reliability, active, pixels)
