"""Regularized restoration in a fixed [0, 1] intensity domain."""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite

import cv2
import numpy as np

from .psf import PointSpreadFunction


@dataclass(frozen=True)
class RestorationOptions:
    method: str = "wiener"
    regularization: float = 0.06
    iterations: int = 6
    noise: float = 0.006
    tv_weight: float = 0.0
    strength: float = 0.8
    max_delta: float = 0.04
    channels: str = "luma"

    def __post_init__(self) -> None:
        if self.method not in {"wiener", "rl", "regularized_rl"} or self.channels not in {"luma", "rgb"}:
            raise ValueError("Unknown restoration method or color mode.")
        if type(self.iterations) is not int or not 1 <= self.iterations <= 40:
            raise ValueError("RL iterations must be an integer from 1 to 40.")
        for name, low, high in (("regularization", 1e-5, 2), ("noise", 0, 0.25), ("tv_weight", 0, 0.2),
                                ("strength", 0, 1), ("max_delta", 0, 1)):
            value = getattr(self, name)
            if not isfinite(value) or not low <= value <= high:
                raise ValueError(f"{name} must be between {low} and {high}.")
        if self.tv_weight and self.method != "regularized_rl":
            raise ValueError("TV regularization is available with regularized_rl.")


def optical_transfer(kernel: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Convert a centered PSF into the circular convolution operator."""
    h, w = kernel.shape
    if h > shape[0] or w > shape[1]:
        raise ValueError("The PSF cannot be larger than the padded observation.")
    canvas = np.zeros(shape, np.float32)
    canvas[:h, :w] = kernel
    canvas = np.roll(canvas, (-(h // 2), -(w // 2)), axis=(0, 1))
    return np.fft.rfft2(canvas)


def _gradient_penalty(shape: tuple[int, int]) -> np.ndarray:
    fy = np.fft.fftfreq(shape[0])[:, None]
    fx = np.fft.rfftfreq(shape[1])[None, :]
    return (0.5 * (np.sin(np.pi * fy)**2 + np.sin(np.pi * fx)**2)).astype(np.float32)


def _inverse(spectrum: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return np.fft.irfft2(spectrum, s=shape, axes=(0, 1))


def multi_wiener(observations: list[np.ndarray], kernels: list[np.ndarray], weights: np.ndarray,
                 regularization: float, *, prior: np.ndarray | None = None, prior_weight: float = 0.0) -> np.ndarray:
    """Solve a weighted least-squares inverse with a first-difference penalty."""
    if not observations or len(observations) != len(kernels) or len(kernels) != len(weights):
        raise ValueError("Provide one PSF and weight per observation.")
    weights = np.asarray(weights, np.float32)
    if (not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0
            or not isfinite(regularization) or regularization <= 0
            or not isfinite(prior_weight) or prior_weight < 0 or (prior_weight and prior is None)):
        raise ValueError("Invalid observation or regularization weights.")
    pad = max(12, max(max(kernel.shape) for kernel in kernels) * 2)
    shape = tuple(side + 2 * pad for side in observations[0].shape)
    denominator = regularization * _gradient_penalty(shape) + prior_weight
    numerator = np.zeros(denominator.shape, dtype=np.complex64)
    for image, kernel, weight in zip(observations, kernels, weights / weights.sum()):
        if image.shape != observations[0].shape:
            raise ValueError("Observations must have matching dimensions.")
        transfer = optical_transfer(kernel, shape)
        observed = np.fft.rfft2(np.pad(image, pad, mode="reflect"))
        numerator += weight * transfer.conj() * observed
        denominator += weight * (transfer.real**2 + transfer.imag**2)
    if prior_weight:
        if prior.shape != observations[0].shape:
            raise ValueError("The prior must match the observation dimensions.")
        numerator += prior_weight * np.fft.rfft2(np.pad(prior, pad, mode="reflect"))
    return _inverse(numerator / np.maximum(denominator, 1e-7), shape)[pad:-pad, pad:-pad].copy()


def _tv_gradient(image: np.ndarray, epsilon: float) -> np.ndarray:
    dx = np.roll(image, -1, axis=1) - image
    dy = np.roll(image, -1, axis=0) - image
    norm = np.sqrt(dx**2 + dy**2 + epsilon**2)
    dx /= norm
    dy /= norm
    return np.roll(dx, 1, axis=1) - dx + np.roll(dy, 1, axis=0) - dy


def _rl(observed: np.ndarray, kernel: np.ndarray, options: RestorationOptions) -> np.ndarray:
    pad = max(12, max(kernel.shape) * 2)
    data = np.pad(observed, pad, mode="reflect")
    estimate = np.maximum(data, 1e-6)
    transfer = optical_transfer(kernel, data.shape)
    adjoint = transfer.conj()
    for _ in range(options.iterations):
        predicted = np.maximum(_inverse(transfer * np.fft.rfft2(estimate), data.shape), 1e-6)
        difference = data - predicted
        if options.method == "regularized_rl" and options.noise:
            difference *= difference**2 / (difference**2 + options.noise**2)
        factor = np.maximum(_inverse(adjoint * np.fft.rfft2(1 + difference / predicted), data.shape), 0)
        if options.tv_weight:
            factor /= np.maximum(1 + options.tv_weight * _tv_gradient(estimate, max(options.noise, 1e-4)), 0.25)
        estimate *= factor
        np.clip(estimate, 1e-6, 2, out=estimate)
    return estimate[pad:-pad, pad:-pad].copy()


def luma(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image


def guarded_delta(observed: np.ndarray, restored: np.ndarray, options: RestorationOptions) -> np.ndarray:
    """Limit correction near flat, clipped and locally unsupported extrema."""
    high = observed - cv2.GaussianBlur(observed, (0, 0), 1.1)
    activity = np.sqrt(np.maximum(cv2.GaussianBlur(high**2, (0, 0), 2), 0))
    floor = options.noise
    gain = options.strength * np.clip((activity - floor) / max(2 * floor, 0.005), 0, 1)
    gain[(observed <= 1 / 255) | (observed >= 254 / 255)] = 0
    footprint = np.ones((5, 5), np.uint8)
    low = cv2.erode(observed, footprint) - floor
    high = cv2.dilate(observed, footprint) + floor
    delta = gain * (restored - observed)
    return np.clip(delta, np.maximum(low - observed, -options.max_delta),
                   np.minimum(high - observed, options.max_delta))


def apply_luma_delta(image: np.ndarray, delta: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return np.clip(image + delta, 0, 1)
    allowed = np.clip(delta, -image.min(axis=2), 1 - image.max(axis=2))
    return image + allowed[..., None]


def restore(image: np.ndarray, psf: PointSpreadFunction, options: RestorationOptions, *,
            origin: tuple[int, int] = (0, 0), tile_size: int = 768) -> np.ndarray:
    """Restore image tiles with source context. Input and output are float32 [0, 1]."""
    image = np.asarray(image, dtype=np.float32)
    if (image.ndim not in (2, 3) or (image.ndim == 3 and image.shape[2] != 3)
            or min(image.shape[:2]) == 0 or tile_size < 1 or not np.isfinite(image).all()
            or image.min() < 0 or image.max() > 1):
        raise ValueError("Restoration requires finite grayscale or BGR data in [0, 1] and a positive tile size.")
    channels = "BGR" if image.ndim == 3 and options.channels == "rgb" else "Y"
    output = np.empty_like(image)
    h, w = image.shape[:2]
    for y in range(0, h, tile_size):
        for x in range(0, w, tile_size):
            y1, x1 = min(h, y + tile_size), min(w, x + tile_size)
            position = origin[0] + (x + x1 - 1) / 2, origin[1] + (y + y1 - 1) / 2
            kernels = [psf.kernel(position=position, channel=channel) for channel in channels]
            radius = max(max(kernel.shape) // 2 for kernel in kernels)
            context = max(24, radius * (4 if options.method == "wiener" else options.iterations * 2))
            y0, x0 = max(0, y - context), max(0, x - context)
            patch = image[y0:min(h, y1 + context), x0:min(w, x1 + context)]
            planes = [luma(patch)] if channels == "Y" else cv2.split(patch)
            deltas = []
            for plane, kernel in zip(planes, kernels):
                if options.method == "wiener":
                    estimate = multi_wiener([plane], [kernel], np.ones(1, np.float32), options.regularization)
                else:
                    estimate = _rl(plane, kernel, options)
                deltas.append(guarded_delta(plane, estimate, options))
            corrected = apply_luma_delta(patch, deltas[0]) if channels == "Y" else np.clip(patch + cv2.merge(deltas), 0, 1)
            output[y:y1, x:x1] = corrected[y-y0:y1-y0, x-x0:x1-x0]
    return output
