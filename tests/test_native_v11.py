from dataclasses import replace
import os
import struct
from threading import Event

import cv2
import numpy as np
import pytest

from pollen_edf.cli import main
from pollen_edf.config import RESOURCES
from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import ExperimentRunner, trials_for
from pollen_edf.images import read_image, sha256
from pollen_edf.native_abi import NativeFailure, NativeLibrary
from pollen_edf.native_engine import NATIVE_BACKEND, NATIVE_PRESET, NativeEngine, NativeOptions
from pollen_edf.pollen_algorithm import PollenEDFOptions
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.rc_engine import load_rc_config
from pollen_edf.records import read_json
from pollen_edf.synthetic import generate


@pytest.fixture
def native():
    engine = NativeEngine()
    if os.name != "nt" or not engine.executable.is_file():
        pytest.skip("Build PollenEDF-Native Windows x64 Release to run this integration test.")
    engine.validate_environment()
    return engine


@pytest.fixture
def dataset(tmp_path):
    inputs = generate(tmp_path / "SYNTHETIC 原片 with spaces", width=193, height=131, views=1, layers=13)
    return load_dataset(inputs / "dataset.json")


def test_native_options_and_experiment_preset():
    trial, = trials_for([NATIVE_PRESET], overrides={"threads": 2, "tile_size": 128, "intermediate": True})
    assert trial.backend == NATIVE_BACKEND
    trial.options.validate(29)
    assert "native-support.png" in trial.options.output_names()
    assert NativeOptions().output_names() == ("fused.png", "stages.json")
    for options in (NativeOptions(threads=0), NativeOptions(tile_size=129), NativeOptions(intermediate=1),
                    NativeOptions(memory_mib=128)):
        with pytest.raises(ValueError):
            options.validate(50)


@pytest.mark.native_v11
def test_windows_release_matches_rc07_and_is_thread_deterministic(native, dataset, tmp_path):
    stack = dataset.stacks[0]
    paths = tuple(frame.path for frame in stack.frames)
    hashes = tuple(sha256(path) for path in paths)
    options = NativeOptions(threads=1, tile_size=128)
    request = FusionRequest(paths, tmp_path / "native", options, 40, Event(), None, hashes)
    native_run = native.fuse(request)
    assert native_run.status == "success", native_run.diagnostic
    assert set(native_run.files) == set(options.output_names())
    assert read_json(request.output_dir / "stages.json")["source_size"] == [193, 131]
    parallel = native.fuse(replace(request, output_dir=tmp_path / "native-parallel",
                                   options=replace(options, threads=4, intermediate=True)))
    assert parallel.status == "success", parallel.diagnostic
    assert parallel.files["fused.png"] == native_run.files["fused.png"]
    assert set(parallel.files) == set(replace(options, intermediate=True).output_names())
    rc = PollenEDFOptions(rc=load_rc_config(RESOURCES / "production_rc.yaml"), threads=4, depth=False)
    reference = PollenEDFEngine().fuse(replace(request, output_dir=tmp_path / "rc07", options=rc))
    assert reference.status == "success", reference.diagnostic
    first, second = read_image(reference.output), read_image(native_run.output)
    assert first.shape == second.shape == (131, 193, 3)
    assert cv2.absdiff(first, second).max() <= 1
    assert tuple(sha256(path) for path in paths) == hashes


@pytest.mark.native_v11
def test_invalid_hash_timeout_and_corrupt_input_leave_no_result(native, dataset, tmp_path):
    paths = tuple(frame.path for frame in dataset.stacks[0].frames)
    hashes = tuple(sha256(path) for path in paths)
    base = FusionRequest(paths, tmp_path / "hash-fail", NativeOptions(threads=2), 30,
                         Event(), None, (*hashes[:-1], "0" * 64))
    run = native.fuse(base)
    assert run.status == "failed" and "SHA-256 mismatch" in run.diagnostic
    timeout = native.fuse(replace(base, output_dir=tmp_path / "timeout", timeout_s=1e-6, input_hashes=hashes))
    assert timeout.status == "timed_out"
    truncated = tmp_path / "SYNTHETIC truncated.jpeg"
    truncated.write_bytes(b"\xff\xd8\xff\xe0\x00\x40")
    corrupt = native.fuse(replace(base, inputs=(truncated, paths[0]), output_dir=tmp_path / "truncated",
                                  input_hashes=()))
    assert corrupt.status == "failed" and "valid size header" in corrupt.diagnostic
    for result in (run, timeout, corrupt):
        assert result.output is None
        assert [item.name for item in result.log.parent.iterdir()] == ["execution.log"]


@pytest.mark.native_v11
def test_16bit_png_and_header_memory_guard(native, tmp_path):
    gray = np.tile(np.arange(49, dtype=np.uint16) * 5, (37, 1))
    ok, data = cv2.imencode(".png", gray * 257)
    assert ok
    paths = tuple(tmp_path / f"SYNTHETIC {i}.png" for i in range(2))
    for path in paths:
        path.write_bytes(data.tobytes())
    req = FusionRequest(paths, tmp_path / "two-planes", NativeOptions(threads=2), 20)
    run = native.fuse(req)
    assert run.status == "success", run.diagnostic
    assert np.array_equal(read_image(run.output), np.repeat(gray.astype(np.uint8)[..., None], 3, axis=2))
    bad = tmp_path / "SYNTHETIC oversize.png"
    header = bytearray(data.tobytes())
    header[16:24] = struct.pack(">II", 16385, 1600)
    bad.write_bytes(header)
    failure = native.fuse(replace(req, inputs=(bad, paths[-1]), output_dir=tmp_path / "oversize"))
    assert failure.status == "failed" and "exceed" in failure.diagnostic
    assert failure.output is None


@pytest.mark.native_v11
def test_c_abi_cancel_reentrancy_and_resume(native, dataset, tmp_path):
    stack = dataset.stacks[0]
    paths = [frame.path for frame in stack.frames]
    hashes = [sha256(path) for path in paths]
    dll = NativeLibrary(native.executable)
    root = tmp_path / "C ABI 输出"
    root.mkdir()
    busy = []

    def cancel_with_reentry(_phase):
        with pytest.raises(NativeFailure) as error:
            dll.fuse(paths, root, hashes=hashes)
        busy.append(error.value.status)
        return True

    with pytest.raises(NativeFailure) as interrupted:
        dll.fuse(paths, root, hashes=hashes, progress=cancel_with_reentry)
    assert interrupted.value.status == 3
    assert busy == [4] and not list(root.iterdir())
    assert dll.fuse(paths, root, NativeOptions(threads=2), hashes=hashes)["width"] == 193
    with pytest.raises(NativeFailure) as existing:
        dll.fuse(paths, root, hashes=hashes)
    assert existing.value.status == 1

    runner = ExperimentRunner(native, tmp_path / "experiments")
    trial = trials_for([NATIVE_PRESET], overrides={"threads": 2, "intermediate": True})
    run = runner.run(dataset, [stack.id], trial, 40, Event())
    assert read_json(run / "manifest.json")["status"] == "completed"
    runner.resume(run, Event())
    task, = read_json(run / "manifest.json")["tasks"]
    assert len(task["attempts"]) == 1
    assert main(["doctor", "--backend", NATIVE_BACKEND, "--json"]) == 0
