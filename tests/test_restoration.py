from dataclasses import replace

import cv2
import numpy as np
import pytest

from pollen_edf.deconvolution import RestorationOptions, multi_wiener, optical_transfer, restore
from pollen_edf.depth_reconstruction import LocalOptions, reconstruct_local
from pollen_edf.model_based import AlternatingOptions, DepthVaryingBlur, alternating_reconstruction
from pollen_edf.pollen_algorithm import _subplane_peak
from pollen_edf.psf import PSFSpec


def test_psf_models_and_external_kernel(tmp_path):
    optics = dict(wavelength_nm={"B": 460, "G": 540, "R": 620}, numerical_aperture=0.42,
                  magnification=20, pixel_pitch_um=3.45)
    airy = PSFSpec(kind="airy", size=41, **optics)
    assert airy.kernel(channel="B")[20, 20] > airy.kernel(channel="R")[20, 20]
    assert airy.provenance == "ideal diffraction model"
    gaussian = PSFSpec(kind="anisotropic", sigma_px=0.8, sigma_y_px=1.4, axial_slope=0.7, size=21)
    assert gaussian.kernel(2)[10, 10] < gaussian.kernel()[10, 10]
    assert gaussian.kernel()[9, 10] > gaussian.kernel()[10, 9]
    disk = PSFSpec(kind="defocus", radius_px=2, axial_slope=0.5)
    for kernel in [airy.kernel(), gaussian.kernel(), disk.kernel(3)]:
        assert kernel.sum() == pytest.approx(1, abs=1e-6)
        assert kernel.min() >= 0
    path = tmp_path / "external.npy"
    np.save(path, [[0, 0, 0], [0, 3, 1], [0, 0, 0]])
    measured = PSFSpec(kind="measured", measured_path=str(path)).kernel()
    impulse = np.zeros((13, 15), np.float32)
    impulse[5, 6] = 1
    blurred = np.fft.irfft2(np.fft.rfft2(impulse) * optical_transfer(measured, impulse.shape),
                           s=impulse.shape, axes=(0, 1))
    np.testing.assert_allclose(blurred[4:7, 5:8], measured, atol=2e-7)
    np.save(path, [[0, -1, 0]])
    with pytest.raises(ValueError, match="nonnegative"):
        PSFSpec(kind="measured", measured_path=str(path)).kernel()


@pytest.mark.parametrize("method", ["wiener", "rl", "regularized_rl"])
def test_guard_preserves_flat_areas_and_color_differences(method):
    model = PSFSpec(sigma_px=1.1)
    opts = RestorationOptions(method=method, iterations=5, tv_weight=0.001 if method == "regularized_rl" else 0)
    flat = np.full((25, 33, 3), [0.2, 0.6, 0.5], np.float32)
    np.testing.assert_array_equal(restore(flat, model, opts, tile_size=16), flat)
    image = flat.copy()
    image[10:18, 8:23] += 0.15
    restored = restore(image, model, opts, tile_size=64)
    np.testing.assert_allclose(np.diff(restored, axis=2), np.diff(image, axis=2), atol=8e-8)
    assert np.abs(restored - image).max() <= opts.max_delta + 1e-6
    rgb = restore(image, model, replace(opts, channels="rgb"))
    assert np.isfinite(rgb).all() and rgb.min() >= 0 and rgb.max() <= 1


def test_joint_wiener_recovers_known_texture():
    y, x = np.mgrid[:99, :113].astype(np.float32)
    truth = 0.5 + 0.07 * np.cos(x * 0.85) * np.sin(y * 0.6) + 0.1 * np.sin(x * 0.25)
    kernels = [PSFSpec(sigma_px=width).kernel() for width in (1.1, 1.5, 2.0)]
    rng = np.random.default_rng(31)
    blurred = [cv2.filter2D(truth, -1, kernel) + rng.normal(0, 0.004, truth.shape).astype(np.float32)
               for kernel in kernels]
    estimated = multi_wiener(blurred, kernels, np.array([1.0, 0.6, 0.25]), 0.06)
    interior = np.s_[10:-10, 10:-10]
    assert estimated.dtype == np.float32
    assert np.mean((estimated[interior] - truth[interior])**2) < 0.25 * np.mean(
        (blurred[0][interior] - truth[interior])**2)


def test_model_adjoint_depth_derivative_and_descent():
    rng = np.random.default_rng(99)
    shape = (29, 35)
    image = rng.uniform(0.2, 0.8, shape).astype(np.float32)
    depth = rng.uniform(0.1, 0.8, shape).astype(np.float32)
    kernel = np.float32([[0, 0, 0], [0.25, 0.5, 0], [0.25, 0, 0]])
    model = DepthVaryingBlur(0.0, 1.0, (kernel, PSFSpec(sigma_px=1.2).kernel()))
    value, slope = model.forward(image, depth, derivative=True)
    probe = rng.normal(0, 1, shape).astype(np.float32)
    assert float(np.sum(value * probe)) == pytest.approx(float(np.sum(image * model.adjoint(probe, depth))), abs=2e-5)
    beyond, _ = model.forward(image, depth + 0.02)
    before, _ = model.forward(image, depth - 0.02)
    np.testing.assert_allclose((beyond - before) / 0.04, slope, atol=5e-6)
    observed, _ = model.forward(image, depth + 0.1)
    t, d, trace = alternating_reconstruction([observed], [model], np.ones(1, np.float32), np.ones(shape, np.float32),
                                             np.full(shape, 0.5, np.float32), depth, AlternatingOptions())
    assert trace == sorted(trace, reverse=True)
    assert trace[-1] < trace[0] and not np.array_equal(d, depth)
    assert np.isfinite(t).all() and np.isfinite(d).all()


def test_low_confidence_reconstruction_falls_back_across_tiles():
    baseline = np.random.default_rng(17).uniform(0.2, 0.9, (121, 197, 3)).astype(np.float32)
    depth = np.full(baseline.shape[:2], 1.4, np.float32)

    def must_not_decode(*args):
        pytest.fail("Low-confidence tiles should fall back before loading observations.")

    result = reconstruct_local(must_not_decode, baseline, depth, np.zeros_like(depth), np.array([0, 1, 2.3]),
                               PSFSpec(), RestorationOptions(), LocalOptions())
    np.testing.assert_array_equal(result.image, baseline)
    np.testing.assert_array_equal(result.depth, depth)
    assert result.statistics["accepted_tiles"] == 0
    assert result.statistics["residual_before_levels"] is None


def test_fractional_depth_estimates_only_supported_peaks():
    volume = np.array([[[3, 6, 1]], [[6, 4, 3]], [[5, 2, 5]]], np.float16)
    result = _subplane_peak(volume, np.uint16([[1, 0, 1]]))
    np.testing.assert_allclose(result, [[1.25, 0, 1]])
