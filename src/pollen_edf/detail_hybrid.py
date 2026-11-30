"""Blend native-scale evidence into the established brightfield frequency weights."""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .evaluation import ROI
from .focus_native import gaussian
from .pollen_algorithm import PollenEDFOptions, select_focus
from .pollen_brightfield import FocalWeights


@dataclass
class LegacyWindow:
    pool: FocalWeights
    total_squares: np.ndarray
    sample: tuple[slice, slice]
    rows: np.ndarray
    next_rows: np.ndarray
    dy: np.ndarray
    cols: np.ndarray
    next_cols: np.ndarray
    dx: np.ndarray
    label: np.ndarray

    def _sample(self, image: np.ndarray) -> np.ndarray:
        top = image[self.rows[:, None], self.cols] * (1 - self.dx)
        top += image[self.rows[:, None], self.next_cols] * self.dx
        bottom = image[self.next_rows[:, None], self.cols] * (1 - self.dx)
        bottom += image[self.next_rows[:, None], self.next_cols] * self.dx
        return top * (1 - self.dy[:, None]) + bottom * self.dy[:, None]

    def pair(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        w = self.pool.layers[i][self.sample].astype(np.float32) / self.pool.total[self.sample]
        return self._sample(w), self._sample(w * w / self.total_squares[self.sample])


@dataclass
class LegacyPrior:
    size: tuple[int, int]
    pool: FocalWeights
    selected: np.ndarray
    total_squares: np.ndarray
    score_scale: int

    @classmethod
    def build(cls, load, size: tuple[int, int], count: int, checkpoint) -> LegacyPrior:
        old = PollenEDFOptions(brightfield=True, background=False, defects=False, focus_context_px=24, pyramid_levels=3)
        choice = select_focus(load, size, count, old, checkpoint)
        squared = np.zeros_like(choice.focal_weights.total)
        for index in range(count):
            w = choice.focal_weights.weight(index)
            squared += w * w
        return cls(size, choice.focal_weights, choice.layer, squared, choice.stages["effective_scale"])

    def at(self, roi: ROI) -> LegacyWindow:
        w, h = self.size
        gh, gw = self.pool.total.shape

        def axis(origin, count, old, new):
            full = np.arange(origin, origin + count, dtype=np.float64)
            coordinate = np.clip((full + 0.5) * (old / new) - 0.5, 0, old - 1)
            f = coordinate.astype(np.int32)
            return f, np.minimum(f + 1, old - 1), (coordinate - f).astype(np.float32), (full * old / new).astype(np.int32)

        rows, next_rows, dy, iy = axis(roi.y, roi.height, gh, h)
        cols, next_cols, dx, ix = axis(roi.x, roi.width, gw, w)
        y, x = int(rows[0]), int(cols[0])
        domain = np.s_[y:next_rows[-1]+1, x:next_cols[-1]+1]
        return LegacyWindow(self.pool, self.total_squares, domain, rows-y, next_rows-y, dy, cols-x, next_cols-x,
                            dx, self.selected[iy[:, None], ix])


class HybridWeights:
    def __init__(self, legacy: LegacyWindow, data, peaks, options):
        self.legacy = legacy
        self.dark_weights = self.dark_sum = None
        shape = peaks.index.shape
        self.glare = np.zeros(shape, np.float32)
        if options.reliability == "reversal":
            # A dark compact shape must persist next to the recorded bright clipping phase.
            # Distribute weights over those observations using structure and focus responses.
            def strength(i):
                return np.clip((-data.contrast[i].astype(np.float32) - options.glare_contrast * .36) / 16, 0, 1)

            n = len(data.score)
            support = np.empty_like(data.score)
            peak_score = np.maximum(data.score.max(axis=0), 1e-5)
            for i, plane in enumerate(data.score):
                left, right = strength(max(0, i-1)), strength(min(n-1, i+1))
                neighbor = right if i == 0 else left if i == n - 1 else np.maximum(left, right)
                persistent = np.minimum(strength(i), neighbor)
                support[i] = persistent**3 * (0.32 + 0.68 * plane / peak_score)
            self.dark_weights = support
            self.dark_sum = support.sum(axis=0, dtype=np.float32)
            self.glare = np.clip(data.reversal * options.glare_mix, 0, 1)
            self.glare *= np.clip(self.dark_sum / 0.06, 0, 1)
        step = np.abs(legacy.label.astype(np.int32) - peaks.index.astype(np.int32))
        agreement = np.clip((4.0 - step) / 3.0, 0, 1)
        signal = np.clip((peaks.strongest - 1.7 * options.noise) / (4 * options.noise), 0, 1)
        trust = np.clip((peaks.confidence - 0.12) / options.detail_confidence_span, 0, 1)
        contrast_guard = 1 - np.clip((data.reversal + 0.05) * 1.8, 0, 1)
        self.detail = gaussian(agreement * signal * trust * contrast_guard, 1.20) * options.detail_mix
        self.native = options.native_mix * self.detail

    def at(self, i: int, native: list[np.ndarray]) -> list[np.ndarray]:
        base, narrowed = self.legacy.pair(i)
        finest = base + self.detail * (narrowed - base)
        finest += self.native * (native[0] - finest)
        if self.dark_weights is None:
            return [finest, base, base]
        dark = np.divide(self.dark_weights[i], self.dark_sum, out=base.copy(), where=self.dark_sum > 1e-8)
        middle = base + self.glare * (dark - base)
        high = finest + self.glare * (dark - finest)
        return [high, middle, middle]
