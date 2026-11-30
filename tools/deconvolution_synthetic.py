"""Generate labelled ground-truth controls for the restoration study."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from pollen_edf.deconvolution import RestorationOptions, luma, restore
from pollen_edf.depth_reconstruction import LocalOptions, reconstruct_local
from pollen_edf.model_based import AlternatingOptions
from pollen_edf.psf import PSFSpec
from pollen_edf.records import write_json
from v02_measure import png


def signal() -> tuple[np.ndarray, np.ndarray]:
    y, x = np.mgrid[:224, :256].astype(np.float32)
    r = np.hypot((x - 132) / 83, (y - 112) / 73)
    theta = np.arctan2(y - 112, x - 132)
    profile = r - 0.05 * np.cos(theta * 19)
    inside = 1 / (1 + np.exp(np.clip((profile - 1) * 120, -35, 35)))
    omega = 0.60 * x + 0.009 * y**2
    texture = 0.73 - inside * (0.22 + 0.09 * np.sin(omega)
                              * np.cos(0.52 * y + 0.003 * x**2) + 0.06 * np.cos(0.72 * omega))
    texture -= 0.11 * np.exp(-((profile - 0.96) / 0.043)**2)
    depth = 4.2 + 0.65 * np.sin(x / 46) + 0.6 * np.cos(y / 37)
    return texture.astype(np.float32), depth.astype(np.float32)


def run(output: Path) -> None:
    output.mkdir(parents=True, exist_ok=True)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(4)
    seed = 813258
    rng = np.random.default_rng(seed)
    truth, depth = signal()
    interior = np.s_[22:-22, 22:-22]
    noise = 0.004
    model = PSFSpec(sigma_px=1.05)
    options = RestorationOptions(noise=noise, max_delta=0.10)

    def draw(name, image):
        png(output / f"{name}.png", np.uint8(np.rint(np.clip(image, 0, 1) * 255)))

    def error(image):
        return float(255 * np.sqrt(np.mean((luma(image)[interior] - truth[interior])**2)))

    def noisy(image):
        return np.clip(image + rng.normal(0, noise, truth.shape).astype(np.float32), 0, 1)

    draw("truth", truth)
    observed = noisy(cv2.GaussianBlur(truth, (0, 0), 1.15, sigmaY=1.02))
    images = {"blurred": {"rmse_levels": error(observed), "file": "blurred.png"}}
    draw("blurred", observed)
    for method in ("wiener", "rl", "regularized_rl"):
        restored_options = RestorationOptions(noise=noise, max_delta=0.10, method=method,
                                              tv_weight=0.0008 if method == "regularized_rl" else 0.0)
        started = perf_counter()
        result = restore(observed, model, restored_options)
        draw(method, result)
        images[method] = {"rmse_levels": error(result), "file": f"{method}.png",
                          "elapsed_s": perf_counter() - started, "options": asdict(restored_options)}

    # Finer depth samples, anisotropy and different axial slope introduce model mismatch.
    positions = np.arange(9, dtype=np.float32)
    bins = np.linspace(2.5, 6.0, 19, dtype=np.float32)
    weight = [np.maximum(1 - np.abs(depth - z) / (bins[1] - bins[0]), 0) for z in bins]
    stack = [noisy(sum(w * cv2.GaussianBlur(truth, (0, 0), np.hypot(1.15, 0.56 * (sn - z)),
                                          sigmaY=np.hypot(1.02, 0.56 * (sn - z)))
                       for w, z in zip(weight, bins))) for sn in positions]
    # A deliberately biased, known initialization isolates the inverse problem.
    initial = depth + np.float32(0.24)
    ordinal = np.rint(initial).astype(np.int32)
    baseline = np.take_along_axis(np.asarray(stack), ordinal[None, ...], axis=0)[0]
    confidence = np.full(initial.shape, 0.9, np.float32)
    reconstruct_psf = PSFSpec(sigma_px=1.05, axial_slope=0.52)
    local = LocalOptions()
    draw("stack-baseline", baseline)
    joint = {"stack-baseline": {"rmse_levels": error(baseline), "depth_rmse_planes": 0.24,
                                "file": "stack-baseline.png"}}
    for method in ("E09", "E10"):
        alternate = AlternatingOptions(iterations=5) if method == "E10" else None
        started = perf_counter()
        result = reconstruct_local(lambda i, ys, xs: stack[i][ys, xs], baseline, initial, confidence,
                                   positions, reconstruct_psf, options, local, alternate)
        draw(method, result.image)
        joint[method] = {"rmse_levels": error(result.image), "file": f"{method}.png",
                         "depth_rmse_planes": float(np.sqrt(np.mean((result.depth[interior] - depth[interior])**2))),
                         "elapsed_s": perf_counter() - started, "fit": result.statistics}
    write_json(output / "result.json", {"provenance": "SYNTHETIC, analytic texture and depth",
                                      "seed": seed, "noise_std_code_fraction": noise,
                                      "error_border_px": 22, "single_true_sigma_px_xy": [1.15, 1.02],
                                      "stack_true_axial_slope_px_per_plane": 0.56, "single_psf": asdict(model),
                                      "stack_psf": asdict(reconstruct_psf), "stack_initial_depth_bias_planes": 0.24,
                                      "single_image": images, "stack": joint})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    run(parser.parse_args().output)
