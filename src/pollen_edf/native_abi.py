"""Synchronous Python access to the file-based PollenEDF Native ABI v1."""
from __future__ import annotations

import ctypes as ct
from pathlib import Path
from typing import Callable, Sequence

from .images import absolute_path
from .native_engine import NativeEngine, NativeOptions

_PHASES = (
    "read", "hash", "decode", "grayscale", "coarse_score", "coarse_selection",
    "coarse_weights", "structure_scan", "native_score", "weight_interpolation_normalization",
    "pyramid_build", "band_accumulation", "reconstruction", "output_encode", "output_write",
)
_Progress = ct.CFUNCTYPE(ct.c_int, ct.c_void_p, ct.c_char_p)


class _Frame(ct.Structure):
    _fields_ = [("path_utf8", ct.c_char_p), ("sha256_hex", ct.c_char_p)]


class _Request(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("abi_version", ct.c_uint32), ("threads", ct.c_uint32),
        ("tile_size", ct.c_uint32), ("diagnostics", ct.c_uint32), ("reserved", ct.c_uint32),
        ("memory_budget", ct.c_uint64), ("frames", ct.POINTER(_Frame)), ("frame_count", ct.c_uint32),
        ("output_dir_utf8", ct.c_char_p), ("progress", _Progress), ("user", ct.c_void_p),
    ]


class _Result(ct.Structure):
    _fields_ = [
        ("struct_size", ct.c_uint32), ("width", ct.c_uint32), ("height", ct.c_uint32),
        ("coarse_width", ct.c_uint32), ("coarse_height", ct.c_uint32), ("input_workers", ct.c_uint32),
        ("tile_workers", ct.c_uint32), ("tiles", ct.c_uint32),
        ("estimated_memory", ct.c_uint64), ("peak_rss_bytes", ct.c_uint64), ("rss_after_bytes", ct.c_uint64),
        ("input_bytes", ct.c_uint64), ("native_scored_pixel_planes", ct.c_uint64),
        ("eligible_native_pixels", ct.c_uint64), ("enabled_detail_pixels", ct.c_uint64),
        ("worker_seconds", ct.c_double), ("cpu_seconds", ct.c_double),
        ("ingestion_wall_seconds", ct.c_double), ("selection_wall_seconds", ct.c_double),
        ("tile_wall_seconds", ct.c_double), ("phase_seconds", ct.c_double * len(_PHASES)),
    ]

    def record(self) -> dict:
        values = {name: getattr(self, name) for name, _ in self._fields_[1:-1]}
        values["task_seconds"] = dict(zip(_PHASES, self.phase_seconds, strict=True))
        return values


class NativeFailure(RuntimeError):
    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class NativeLibrary:
    """Load the DLL once. The caller supplies exclusive empty output directories."""

    def __init__(self, executable: Path | None = None):
        self.capabilities = NativeEngine(executable).validate_environment()
        self._dll = ct.CDLL(self.capabilities.library)
        self._dll.pollen_edf_abi_version.argtypes = []
        self._dll.pollen_edf_abi_version.restype = ct.c_uint32
        if self._dll.pollen_edf_abi_version() != 1:
            raise ValueError("PollenEDF-Native C ABI v1 is required.")
        self._call = self._dll.pollen_edf_fuse_v1
        self._call.argtypes = [ct.POINTER(_Request), ct.POINTER(_Result), ct.POINTER(ct.c_char), ct.c_size_t]
        self._call.restype = ct.c_int

    def fuse(self, paths: Sequence[Path], output: Path, options: NativeOptions = NativeOptions(), *,
             hashes: Sequence[str] = (), progress: Callable[[str], bool] | None = None) -> dict:
        """Return telemetry. A true progress return requests phase-boundary cancellation."""
        options.validate(len(paths))
        if hashes and len(hashes) != len(paths):
            raise ValueError("Supply a SHA-256 for every frame or omit hashes.")
        files = (hashes if hashes else (None,) * len(paths))
        frames = (_Frame * len(paths))(*[
            _Frame(str(absolute_path(path)).encode(), digest.encode("ascii") if digest is not None else None)
            for path, digest in zip(paths, files, strict=True)
        ])
        callback_error = None

        def callback(_user, phase):
            nonlocal callback_error
            try:
                return int(bool(progress(phase.decode("utf-8"))))
            except BaseException as error:
                callback_error = error
                return 1

        notify = _Progress(callback) if progress else _Progress()
        request = _Request(ct.sizeof(_Request), 1, options.threads, options.tile_size, options.intermediate, 0,
                           options.memory_mib * 1024**2, frames, len(paths), str(absolute_path(output)).encode(),
                           notify, None)
        result = _Result(struct_size=ct.sizeof(_Result))
        error = ct.create_string_buffer(4096)
        status = self._call(ct.byref(request), ct.byref(result), error, len(error))
        if callback_error is not None:
            raise callback_error
        if status:
            raise NativeFailure(status, error.value.decode("utf-8", errors="replace"))
        return result.record()
