from dataclasses import replace
from pathlib import Path
from threading import Event

import cv2
import numpy as np
import pytest

from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import ExperimentRunner, trials_for
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_algorithm import render_fusion
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.rc_engine import RCOptions, local_render, rc_options
from pollen_edf.rc_focus import BRIGHTFIELD, Prior
from pollen_edf.records import read_json
from pollen_edf.dataset import manual_dataset


def synthetic_stack():
    """Odd camera dimensions and a persistent bright/dark phase at one position."""
    frames = np.full((7, 107, 135, 3), 171, np.uint8)
    cv2.circle(frames[0], (65, 59), 7, (255, 255, 255), -1)
    for image in frames[3:6]:
        cv2.circle(image, (65, 59), 7, (98, 98, 98), -1)
    for index, frame in enumerate(frames):
        cv2.rectangle(frame, (88, 19), (105, 34), (130 - index * 5,) * 3, -1)
    return frames


def prepare(frames):
    cv2.ocl.setUseOpenCL(False)
    load = frames.__getitem__
    size = frames.shape[2], frames.shape[1]
    noop = lambda _: None
    prior = Prior.build(load, size, len(frames), noop, analyze=True)
    image = render_fusion(load, size, len(frames), prior.selection, BRIGHTFIELD, noop)
    return prior, image


def test_rc_base_identity_and_local_reversal_boundary():
    frames = synthetic_stack()
    prior, original = prepare(frames)
    load = frames.__getitem__
    settings = RCOptions(mode="power", power=1, tile_size=64)
    base, maps, stages = local_render(load, prior, original, len(frames), settings, lambda _: None, intermediate=True)
    assert np.array_equal(base, original)
    assert stages["native_scored_pixel_planes"] == 0
    assert not maps["detail-weight.png"].any()

    options = replace(settings, mode="base", reversal=True)
    output, maps, stage = local_render(load, prior, original, len(frames), options, lambda _: None, intermediate=True)
    support = np.logical_or.reduce([maps[f"reversal-{band}.png"] > 0 for band in ("high", "mid", "low")])
    assert stage["reversal_scored_pixel_planes"] > 0 and support[59, 65]
    assert output[59, 65].mean() < original[59, 65].mean()
    assert np.array_equal(original[~support], output[~support])


@pytest.mark.parametrize("mode", ["power", "patch", "inject", "labels"])
def test_rc_output_and_maps_are_deterministic_between_tile_workers(mode):
    frames = synthetic_stack()
    prior, original = prepare(frames)

    def run(workers):
        settings = RCOptions(mode=mode, tile_size=64, tile_workers=workers)
        return local_render(frames.__getitem__, prior, original, len(frames), settings, lambda _: None,
                            intermediate=True)

    a, maps, stages = run(1)
    b, other, parallel = run(2)
    assert a.shape == frames.shape[1:]
    assert np.array_equal(a, b)
    assert all(np.array_equal(maps[key], other[key]) for key in maps)
    for key in ("eligible_native_pixels", "modified_detail_pixels", "native_scored_pixel_planes"):
        assert stages[key] == parallel[key]
    assert np.array_equal(a[:10, :36], original[:10, :36])


def test_rc_config_validation():
    with pytest.raises(ValueError):
        rc_options({"tile_workers": 0})
    with pytest.raises(ValueError):
        rc_options({"mode": "arbitrary"})
    with pytest.raises(ValueError):
        rc_options({"unknown_key": True})


def test_compact_fixed_power_preserves_pixels():
    frames = synthetic_stack()
    prior, original = prepare(frames)
    options = RCOptions(mode="power", power=4, adaptive_power=False, endpoint_guard=2, tile_size=64)
    plain = local_render(frames.__getitem__, prior, original, len(frames), options, lambda _: None,
                         intermediate=False)[0]
    compact = local_render(frames.__getitem__, prior, original, len(frames),
                           replace(options, compact_fixed_weights=True), lambda _: None, intermediate=False)[0]
    assert np.array_equal(plain, compact)


def test_rc_uses_shared_runner_and_preserves_failed_input(tmp_path):
    data = tmp_path / "SYNTHETIC RC"
    data.mkdir()
    inputs = []
    for layer, image in enumerate(synthetic_stack(), 1):
        path = data / f"Z_{layer}.png"
        ok, encoded = cv2.imencode(".png", image)
        assert ok
        path.write_bytes(encoded.tobytes())
        inputs.append(path)
    dataset = manual_dataset(inputs, explicit_order=True)
    engine = PollenEDFEngine()
    runner = ExperimentRunner(engine, tmp_path / "experiments")
    selected = trials_for(["PollenEDF-RC"], overrides={"rc": {"mode": "base"}, "intermediate": True})
    output = runner.run(dataset, [dataset.stacks[0].id], selected, 40, Event())
    manifest = read_json(output / "manifest.json")
    attempt = manifest["tasks"][0]["attempts"][0]
    assert attempt["status"] == "success", attempt.get("diagnostic")
    assert manifest["validation"][dataset.stacks[0].id]["decoded_in_worker"]
    stage = read_json(output / attempt["dir"] / "stages.json")
    assert stage["decoded_frames"] == len(inputs) and stage["source_size"] == [135, 107]
    runner.resume(output, Event())
    assert len(read_json(output / "manifest.json")["tasks"][0]["attempts"]) == 1
    old = [sha256(path) for path in inputs]
    assert old == [item["sha256"] for item in attempt["inputs"]]
    inputs[0].write_bytes(inputs[0].read_bytes()[:20])
    hashes = tuple(sha256(path) for path in inputs)
    failure = engine.fuse(FusionRequest(tuple(inputs), tmp_path / "failing", selected[0].options, 40, Event(),
                                         input_hashes=hashes))
    assert failure.status == "failed" and failure.output is None
    assert hashes == tuple(sha256(path) for path in inputs)


def test_real_reversal_source_crop_preserves_camera_shape():
    archive = Path("artifacts/detail-preserve-20261130/oracle/20250423_000246_v004/attempt-001")
    if not (archive / "result.json").is_file():
        pytest.skip("local read-only new-lighting reference is absent")
    record = read_json(archive / "result.json")["cases"]["reversal"]
    sequence = sorted((archive / "reversal").glob("layer-*.png"))
    if not sequence:
        from pollen_edf.dataset import load_dataset

        index = archive.parents[2] / "inputs" / "dev.json"
        if not index.is_file():
            pytest.skip("local real capture index is absent")
        stack = next(stack for stack in load_dataset(index).stacks if stack.id == "20250423_000246_v004")
        # Use the unchanged source focus sequence at the documented centre.
        x, y, w, h = (record["camera"][key] for key in ("x", "y", "width", "height"))
        sequence = [frame.path for frame in stack.frames]
        if not sequence[0].is_file():
            pytest.skip("the indexed real captures are not attached")
        images = np.stack([read_image(path)[y:y+h, x:x+w].copy() for path in sequence])
    else:
        images = np.stack([read_image(path) for path in sequence])
    prior, base = prepare(images)
    output, _, _ = local_render(images.__getitem__, prior, base, len(images),
                                RCOptions(mode="base", reversal=True), lambda _: None, intermediate=False)
    assert output.shape == images.shape[1:]
