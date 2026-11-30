"""Pixel-domain point-spread functions for the restoration experiments."""
from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from math import ceil, hypot, isfinite
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from .images import read_image


class PointSpreadFunction(Protocol):
    def kernel(self, offset: float = 0.0, *, position: tuple[float, float] | None = None,
               channel: str = "Y") -> np.ndarray:
        """Return a centered, unit-sum PSF for an axial offset and field position."""
        ...


def normalize_kernel(values: np.ndarray) -> np.ndarray:
    kernel = np.asarray(values, dtype=np.float32)
    if (kernel.ndim != 2 or any(side < 1 or side > 129 or side % 2 != 1 for side in kernel.shape)
            or not np.isfinite(kernel).all() or (kernel < 0).any()):
        raise ValueError("PSF must be a finite, nonnegative 2-D kernel with odd sides up to 129 px.")
    total = kernel.sum(dtype=np.float64)
    if total <= 0:
        raise ValueError("PSF must have positive energy.")
    return (kernel.astype(np.float64) / total).astype(np.float32)


@dataclass(frozen=True)
class PSFSpec:
    kind: str = "gaussian"
    sigma_px: float = 0.8
    sigma_y_px: float | None = None
    radius_px: float | None = None
    size: int | None = None
    axial_slope: float = 0.0
    measured_path: str | None = None
    wavelength_nm: float | dict[str, float] | None = None
    numerical_aperture: float | None = None
    magnification: float | None = None
    pixel_pitch_um: float | None = None

    def __post_init__(self) -> None:
        if self.kind not in {"gaussian", "anisotropic", "airy", "defocus", "measured"}:
            raise ValueError(f"Unknown PSF kind {self.kind!r}.")
        for value in (self.sigma_px, self.sigma_y_px, self.radius_px):
            if value is not None and (not isfinite(value) or value <= 0):
                raise ValueError("PSF widths must be positive and finite.")
        if self.kind == "anisotropic" and self.sigma_y_px is None:
            raise ValueError("An anisotropic PSF needs sigma_y_px.")
        if self.size is not None and (type(self.size) is not int or not 1 <= self.size <= 129 or self.size % 2 == 0):
            raise ValueError("PSF size must be an odd integer from 1 to 129.")
        if not isfinite(self.axial_slope) or self.axial_slope < 0:
            raise ValueError("Axial slope must be nonnegative and finite.")
        if self.kind == "measured" and (not self.measured_path or self.axial_slope or self.size is not None):
            raise ValueError("A measured PSF uses the kernel file's dimensions and a fixed axial response.")
        optics = (self.wavelength_nm, self.numerical_aperture, self.magnification, self.pixel_pitch_um)
        if any(value is not None for value in optics):
            if self.kind != "airy" or any(value is None for value in optics) or self.radius_px is not None:
                raise ValueError("An optical Airy PSF needs wavelength, NA, magnification and pixel pitch together.")
            wavelengths = self.wavelength_nm
            if isinstance(wavelengths, dict):
                if "G" not in wavelengths or any(key not in {"B", "G", "R", "Y"} for key in wavelengths):
                    raise ValueError("Channel wavelengths must include G, with optional B, R and Y.")
                wavelengths = tuple(wavelengths.values())
            else:
                wavelengths = (wavelengths,)
            if any(not isfinite(value) or value <= 0 for value in (*wavelengths, *optics[1:])):
                raise ValueError("Optical parameters must be positive and finite.")
        if self.kind in {"airy", "defocus"} and self.radius_px is None and self.wavelength_nm is None:
            raise ValueError(f"A {self.kind} PSF needs radius_px or, for Airy, optical parameters.")

    @property
    def provenance(self) -> str:
        if self.kind == "measured":
            return "measured kernel supplied by operator"
        if self.kind == "airy" and self.wavelength_nm is not None:
            return "ideal diffraction model" if not self.axial_slope else "ideal in-focus model, empirical axial width"
        return "empirical approximation"

    @cached_property
    def _measured(self) -> np.ndarray:
        path = Path(self.measured_path)
        values = np.load(path, allow_pickle=False) if path.suffix.lower() == ".npy" else read_image(path)
        kernel = normalize_kernel(values)
        kernel.flags.writeable = False
        return kernel

    def kernel(self, offset: float = 0.0, *, position: tuple[float, float] | None = None,
               channel: str = "Y") -> np.ndarray:
        if not isfinite(offset) or channel not in {"B", "G", "R", "Y"}:
            raise ValueError("PSF needs a finite axial offset and a valid color channel.")
        if self.kind == "measured":
            return self._measured
        axial = self.axial_slope * offset
        if self.kind in {"gaussian", "anisotropic"}:
            sx = hypot(self.sigma_px, axial)
            sy = hypot(self.sigma_y_px or self.sigma_px, axial)
            side = self._support(4 * max(sx, sy))
            return normalize_kernel(cv2.getGaussianKernel(side, sy, cv2.CV_32F)
                                    @ cv2.getGaussianKernel(side, sx, cv2.CV_32F).T)
        radius = self.radius_px
        if radius is None:
            wavelength = self.wavelength_nm
            if isinstance(wavelength, dict):
                wavelength = wavelength.get(channel, wavelength["G"])
            radius = 0.61 * (wavelength / 1000) / self.numerical_aperture * self.magnification / self.pixel_pitch_um
        radius = hypot(radius, axial)
        side = self._support(radius + 1 if self.kind == "defocus" else 4 * radius)
        coords = np.arange(side, dtype=np.float32) - side // 2
        x, y = np.meshgrid(coords, coords)
        if self.kind == "defocus":
            # Integrate the disk over each pixel on a small subpixel grid.
            samples = (-0.375, -0.125, 0.125, 0.375)
            values = sum(((x + dx)**2 + (y + dy)**2 <= radius**2).astype(np.float32)
                         for dx in samples for dy in samples)
            if not values.any():
                values[side // 2, side // 2] = 1
        else:
            argument = (3.831705970 / radius) * np.hypot(x, y)
            # Quadrature of the Fourier transform of a unit disk yields 2 J1(t) / t.
            # For very small radii the remaining energy outside the central pixel is negligible.
            argument = argument.astype(np.float64)
            nodes = max(32, min(256, ceil(float(argument.max()) / 2) + 16))
            angles = np.arange(1, nodes + 1) * (np.pi / (nodes + 1))
            amplitude = np.zeros_like(argument)
            for node, weight in zip(np.cos(angles), 2 * np.sin(angles)**2 / (nodes + 1)):
                amplitude += weight * np.cos(node * np.minimum(argument, 480))
            values = np.where(argument <= 480, amplitude**2, 0)
        return normalize_kernel(values)

    def _support(self, radius: float) -> int:
        if self.size is not None:
            return self.size
        if not isfinite(radius) or radius > 64:
            raise ValueError("Automatic PSF support exceeds 129 px. Configure an explicit kernel size.")
        return 2 * max(1, ceil(radius)) + 1
