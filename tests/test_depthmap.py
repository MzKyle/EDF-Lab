from dataclasses import replace
from threading import Event

import cv2
import numpy as np
import pytest

from pollen_edf.cli import make_parser
from pollen_edf.depthmap_engine import (
    DEPTH_BACKEND,
    DEPTH_HYBRID,
    DEPTH_NATIVE,
    DepthMapEngine,
    DepthMapOptions,
    depth_config,
)
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import trials_for
from pollen_edf.images import read_image, sha256
from pollen_edf.records import read_json


def test_depthmap_config_and_preset(tmp_path):
    config = tmp_path / "frozen.yaml"
    config.write_text("method: DH02\ntop_k: 5\nwindow: 13\n", encoding="utf-8")
    (trial,) = trials_for([DEPTH_HYBRID], overrides=depth_config(config))
    assert trial.backend == DEPTH_BACKEND and trial.options.top_k == 5
    with pytest.raises(ValueError):
        trials_for([DEPTH_NATIVE], overrides=depth_config(config))
    with pytest.raises(ValueError):
        replace(trial.options, window=2).validate(50)
    assert make_parser().parse_args(["doctor", "--backend", DEPTH_BACKEND]).backend == DEPTH_BACKEND


@pytest.fixture
def depth_worker(tmp_path):
    engine = DepthMapEngine()
    if not engine.executable.is_file():
        pytest.skip("Build the Windows x64 DepthMap CLI for this integration test")
    rng = np.random.default_rng(404)
    base = rng.integers(15, 240, (147, 301, 3), np.uint8)
    blurred = cv2.GaussianBlur(base, (7, 7), 2)
    paths = []
    for z in range(6):
        img = blurred.copy()
        img[:, z * 42 : (z + 1) * 42] = base[:, z * 42 : (z + 1) * 42]
        path = tmp_path / f"SYNTHETIC 中文 {z}.png"
        path.write_bytes(cv2.imencode(".png", img)[1].tobytes())
        paths.append(path)
    return engine, FusionRequest(
        tuple(paths),
        tmp_path / "product",
        DepthMapOptions(),
        30,
        Event(),
        None,
        tuple(sha256(p) for p in paths),
    )


@pytest.mark.native_v11
@pytest.mark.parametrize("method", ["DM01", "DM02", "DM03", "DM04", "DM05", "DM06", "DH01", "DH02"])
def test_sparse_reconstruction_and_tile_invariance(depth_worker, method):
    engine, request = depth_worker
    options = DepthMapOptions(method=method, tile_size=128, threads=1, axial=5, intermediate=True)
    first = engine.fuse(replace(request, options=options))
    assert first.status == "success", first.diagnostic
    assert first.files.keys() == set(options.output_names())
    second = engine.fuse(
        replace(
            request,
            options=replace(options, threads=3, tile_size=256, intermediate=False),
            output_dir=request.output_dir.parent / "parallel",
        )
    )
    assert second.status == "success", second.diagnostic
    diff = cv2.absdiff(read_image(first.output), read_image(second.output))
    assert diff.max() <= 1
    stage = read_json(first.log.parent / "stages.json")
    assert sum(stage[k] for k in ("direct_pixels", "sparse_pixels", "complex_pixels")) == 147 * 301

    def map16(name):
        return cv2.imdecode(
            np.frombuffer((first.log.parent / name).read_bytes(), np.uint8), cv2.IMREAD_UNCHANGED
        )

    mass = sum(map16(name).astype(np.int32) for name in first.files if name.startswith("weight-"))
    assert np.max(np.abs(mass - 65535)) <= 2
    if method == "DM01":
        src = np.stack([read_image(p) for p in request.inputs])
        labels = map16("depth-index.png").astype(int) - 1
        y, x = np.indices(labels.shape)
        assert np.array_equal(read_image(first.output), src[labels, y, x])
        assert np.mean(labels[:, 11:31] == 0) > 0.98
        assert np.mean(labels[:, 220:240] == 5) > 0.98


@pytest.mark.native_v11
def test_depthmap_rejects_changed_hash_and_cancel(depth_worker):
    engine, request = depth_worker
    failed = engine.fuse(replace(request, input_hashes=("0" * 64, *request.input_hashes[1:])))
    assert failed.status == "failed" and "SHA-256 mismatch" in failed.diagnostic
    assert not failed.files and not (request.output_dir / "fused.png").exists()
    expired = engine.fuse(replace(request, output_dir=request.output_dir.parent / "timeout", timeout_s=1e-6))
    assert expired.status == "timed_out" and not expired.files
    request.cancel.set()
    stopped = engine.fuse(replace(request, output_dir=request.output_dir.parent / "cancel"))
    assert stopped.status == "cancelled" and not stopped.files


@pytest.mark.native_v11
def test_helicon_fallback_rechecks_inputs_before_start(depth_worker, monkeypatch):
    from pollen_edf import helicon

    engine, request = depth_worker
    engine.helicon_fallback = engine.executable
    monkeypatch.setattr(helicon, "run_process", lambda *a, **kw: pytest.fail("Unexpected Helicon launch"))
    failed = engine.fuse(replace(request, input_hashes=("0" * 64, *request.input_hashes[1:])))
    assert failed.status == "failed" and failed.fallback["status"] == "failed"
    assert not failed.files and not (request.output_dir / "helicon-fallback/fused.png").exists()
