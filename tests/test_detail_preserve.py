from dataclasses import replace
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_execution import fuse_parallel
from pollen_edf.detail_preserve import DIAGNOSTICS, DetailOptions, assemble_tile, fuse_tiled, responses
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import trials_for
from pollen_edf.engine import FusionRequest
from pollen_edf.images import sha256
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.records import read_json


def scene(size=(157, 181), count=6):
    h, w = size
    rng = np.random.default_rng(12)
    base = np.clip(rng.normal(145, 25, (h, w, 3)), 0, 255).astype(np.uint8)
    cv2.circle(base, (w // 2, h // 2), min(h, w) // 4, (92, 132, 102), 2)
    return np.stack([cv2.GaussianBlur(base, (0, 0), .55 + abs(i - 2) * .42) for i in range(count)])


def test_real_pixel_sampling_matches_legacy_reference_on_odd_dimensions():
    stack = scene()
    size = stack.shape[2], stack.shape[1]
    prior = LegacyPrior.build(stack.__getitem__, size, len(stack), lambda _: None)
    box = ROI(9, 7, 111, 132)
    patch = prior.at(box)
    native, squared = patch.pair(2)
    w = prior.pool.weight(2)
    expected = box.crop(cv2.resize(w, size))
    expected_square = box.crop(cv2.resize(w * w / prior.total_squares, size))
    np.testing.assert_allclose(native, expected, atol=8e-7)
    np.testing.assert_allclose(squared, expected_square, atol=8e-7)


def test_hybrid_tiles_keep_odd_shape_and_native_boundaries():
    images = scene((177, 199))
    h, w = images.shape[1:3]
    opts = DetailOptions(legacy_prior=True, independent_fine=True, fusion="multiband",
                         native_mix=.25, reliability="reversal", tile_size=64)
    prior = LegacyPrior.build(images.__getitem__, (w, h), len(images), lambda _: None)
    direct, maps, _ = assemble_tile(images, responses(images, opts, optical=True), opts, diagnostics=True,
                                    prior=prior.at(ROI(0, 0, w, h)))

    def load(roi):
        return images[:, roi.y:roi.y+roi.height, roi.x:roi.x+roi.width]

    tiled, metrics, stages = fuse_tiled(load, (w, h), images.dtype, opts, lambda _: None,
                                       diagnostics=True, legacy=prior)
    assert 1 <= stages["brightfield_prior_score_scale"] < 4
    assert stages["score_scale"] == 1 and stages["tiles"] > 1
    assert np.max(np.abs(direct.astype(np.int16) - tiled)) <= 1
    np.testing.assert_array_equal(maps["valid-region.png"], metrics["valid-region.png"])
    assert np.mean(maps["focus-index.png"] != metrics["focus-index.png"]) <= 0.001
    scheduled, scheduled_maps, runtime = fuse_parallel(load, (w, h), images.dtype, opts, lambda _: None,
                                                       diagnostics=True, legacy=prior, workers=2)
    np.testing.assert_array_equal(scheduled, tiled)
    assert runtime["tile_workers"] == 2
    for name, a in metrics.items():
        np.testing.assert_array_equal(a, scheduled_maps[name])


@pytest.mark.parametrize("tone", [77, 244, 255])
def test_band_weights_preserve_constant_camera_color(tone):
    stack = np.full((5, 69, 84, 3), tone, np.uint8)
    opts = DetailOptions(fusion="multiband", high_power=8, mid_power=2, reliability="reversal")
    data = responses(stack, opts)
    assert not np.any(data.reversal)
    out, _, _ = assemble_tile(stack, data, opts)
    np.testing.assert_array_equal(out, stack[0])


def test_reversal_detection_needs_clipping_and_persistent_opposite_shape():
    a = np.full((7, 68, 72, 3), 170, np.uint8)
    cv2.circle(a[0], (34, 31), 6, (255, 255, 255), -1)
    for plane in a[3:6]:
        cv2.circle(plane, (34, 31), 6, (96, 96, 96), -1)
    opts = DetailOptions(reliability="reversal")
    optical = responses(a, opts)
    assert optical.reversal[31, 34] > .3
    a[0:3] = a[2]
    assert not np.any(responses(a, opts).reversal)


def test_detail_preset_uses_existing_worker_and_outputs(tmp_path):
    images = scene((81, 93), 4)
    inputs: list[Path] = []
    for i, image in enumerate(images):
        p = tmp_path / f"SN_{i+1}.png"
        ok, data = cv2.imencode(".png", image)
        assert ok
        p.write_bytes(data.tobytes())
        inputs.append(p)
    preset = trials_for(["PollenEDF-DetailPreserve"])[0].options
    actual = replace(preset, threads=2, detail={**preset.detail, "tile_size": 64})
    output = tmp_path / "out"
    run = PollenEDFEngine().fuse(FusionRequest(tuple(inputs), output, actual, 35, Event(),
                                              input_hashes=tuple(sha256(p) for p in inputs)))
    assert run.status == "success", run.diagnostic
    assert set(DIAGNOSTICS) <= run.files.keys()
    assert run.files["fused.png"]["width"] == 93
    record = read_json(output / "stages.json")
    assert record["decoded_frames"] == 4 and record["score_scale"] == 1
