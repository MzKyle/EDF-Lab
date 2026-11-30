"""A local single-surface, space-variant 2.5D reconstruction prototype."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np


@dataclass(frozen=True)
class AlternatingOptions:
    iterations: int = 3
    texture_prior: float = 0.08
    depth_prior: float = 0.00012
    depth_smoothness: float = 0.00008
    robust_scale: float = 0.035
    depth_limit: float = 0.85
    relative_tolerance: float = 0.0005

    def __post_init__(self) -> None:
        if type(self.iterations) is not int or not 1 <= self.iterations <= 25:
            raise ValueError("Alternating iterations must be an integer from 1 to 25.")
        for key in ("texture_prior", "depth_prior", "depth_smoothness", "depth_limit", "relative_tolerance"):
            value = getattr(self, key)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{key} must be nonnegative and finite.")
        if not isfinite(self.robust_scale) or self.robust_scale <= 0:
            raise ValueError("robust_scale must be positive and finite.")


@dataclass(frozen=True)
class DepthVaryingBlur:
    """Interpolate the convolved images at each receiving pixel's depth."""

    first: float
    spacing: float
    kernels: tuple[np.ndarray, ...]

    def _bins(self, depth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        slot = np.clip((depth - self.first) / self.spacing, 0, len(self.kernels) - 1)
        lower = np.minimum(slot.astype(np.int32), len(self.kernels) - 2)
        return lower, slot - lower.astype(np.float32)

    def forward(self, texture: np.ndarray, depth: np.ndarray, *, derivative: bool = False
                ) -> tuple[np.ndarray, np.ndarray | None]:
        lower, fraction = self._bins(depth)
        predicted = np.zeros_like(texture)
        slope = np.zeros_like(texture) if derivative else None
        for index, kernel in enumerate(self.kernels):
            left, right = lower == index, lower + 1 == index
            blurred = cv2.filter2D(texture, cv2.CV_32F, kernel[::-1, ::-1], borderType=cv2.BORDER_CONSTANT)
            predicted += (left * (1 - fraction) + right * fraction) * blurred
            if slope is not None:
                slope += (right.astype(np.float32) - left) * (blurred / self.spacing)
        if slope is not None:
            slope[(depth < self.first) | (depth > self.first + self.spacing * (len(self.kernels) - 1))] = 0
        return predicted, slope

    def adjoint(self, residual: np.ndarray, depth: np.ndarray) -> np.ndarray:
        lower, fraction = self._bins(depth)
        result = np.zeros_like(residual)
        for index, kernel in enumerate(self.kernels):
            weight = (lower == index) * (1 - fraction) + (lower + 1 == index) * fraction
            result += cv2.filter2D(weight * residual, cv2.CV_32F, kernel, borderType=cv2.BORDER_CONSTANT)
        return result


def alternating_reconstruction(observations: list[np.ndarray], models: list[DepthVaryingBlur], weights: np.ndarray,
                               support: np.ndarray, texture: np.ndarray, depth: np.ndarray,
                               options: AlternatingOptions) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """Alternate accepted descent steps on texture and continuous sample index."""
    if (len(observations) != len(models) or len(models) != len(weights) or not observations
            or depth.shape != texture.shape or support.shape != texture.shape or support.sum() <= 0):
        raise ValueError("Observations, model and nonempty spatial support must agree.")
    initial_texture, initial_depth = texture.copy(), depth.copy()
    first, spacing = models[0].first, models[0].spacing
    last = first + spacing * (len(models[0].kernels) - 1)
    d_min = np.clip(initial_depth - options.depth_limit, first, last)
    d_max = np.clip(initial_depth + options.depth_limit, first, last)
    depth = np.clip(depth, first, last)
    edge_x = np.exp(-np.abs(np.diff(initial_texture, axis=1)) / 0.055)
    edge_y = np.exp(-np.abs(np.diff(initial_texture, axis=0)) / 0.055)
    edge_x *= np.minimum(support[:, 1:], support[:, :-1])
    edge_y *= np.minimum(support[1:], support[:-1])
    mass = float(support.sum())

    def evaluate(t: np.ndarray, d: np.ndarray, derivative: str = "") -> tuple[float, np.ndarray | None]:
        gradient = np.zeros_like(t) if derivative else None
        value = 0.0
        for measured, model, weight in zip(observations, models, weights):
            predicted, slope = model.forward(t, d, derivative=derivative == "depth")
            residual = predicted - measured
            scale = np.sqrt(1 + (residual / options.robust_scale)**2)
            # Pseudo-Huber cost in a form that avoids subtracting near-equals.
            value += float(weight * np.sum(support * residual**2 / (scale + 1), dtype=np.float64))
            if derivative:
                robust_residual = weight * support * residual / scale
                gradient += model.adjoint(robust_residual, d) if derivative == "texture" else robust_residual * slope
        dt, dd = t - initial_texture, d - initial_depth
        dx, dy = np.diff(d, axis=1), np.diff(d, axis=0)
        value += 0.5 * (options.texture_prior * np.sum(support * dt**2, dtype=np.float64)
                        + options.depth_prior * np.sum(support * dd**2, dtype=np.float64)
                        + options.depth_smoothness * (np.sum(edge_x * dx**2, dtype=np.float64)
                                                      + np.sum(edge_y * dy**2, dtype=np.float64)))
        if derivative == "texture":
            gradient += options.texture_prior * support * dt
        elif derivative == "depth":
            gradient += options.depth_prior * support * dd
            dx *= edge_x * options.depth_smoothness
            dy *= edge_y * options.depth_smoothness
            gradient[:, 1:] += dx
            gradient[:, :-1] -= dx
            gradient[1:] += dy
            gradient[:-1] -= dy
        return float(value / mass), gradient

    value, _ = evaluate(texture, depth)
    history = [value]
    for _ in range(options.iterations):
        start = value
        for variable, step in (("texture", 1.0), ("depth", 16.0)):
            value, gradient = evaluate(texture, depth, variable)
            for _ in range(5):
                candidate_t = np.clip(texture - step * gradient, 0, 1) if variable == "texture" else texture
                candidate_d = np.clip(depth - step * gradient, d_min, d_max) if variable == "depth" else depth
                candidate, _ = evaluate(candidate_t, candidate_d)
                if candidate < value:
                    texture, depth, value = candidate_t, candidate_d, candidate
                    break
                step *= 0.5
        history.append(value)
        if start - value <= options.relative_tolerance * max(start, 1e-10):
            break
    return texture, depth, history
