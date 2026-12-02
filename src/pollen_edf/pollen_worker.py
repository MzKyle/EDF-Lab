"""Subprocess entry point for the project's Python fusion algorithm."""
from __future__ import annotations

import hashlib
from pathlib import Path
import shutil
import sys
from time import perf_counter

import cv2
import numpy as np
import psutil

from .images import absolute_path, decode
from .pollen_algorithm import PollenEDFOptions, diagnostic_images, render_fusion, select_focus
from .records import read_json, write_json


def _write_png(path: Path, image: np.ndarray) -> None:
    ok, encoded = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError(f"无法保存 PNG ({path})")
    path.write_bytes(encoded.tobytes())


def _load(path: Path, expected_hash: str | None) -> np.ndarray:
    data = path.read_bytes()
    if expected_hash and hashlib.sha256(data).hexdigest() != expected_hash:
        raise ValueError(f"预检后输入文件发生变化 ({path})")
    image = decode(data, path, engine_input=True, preserve_depth=True)
    if image.dtype == np.uint16:
        image = np.rint(image.astype(np.float32) * (255.0 / 65535)).astype(np.uint8)
    if image.dtype != np.uint8:
        raise ValueError(f"PollenEDF 需要 8 位或 16 位无符号输入 ({path})")
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    if image.shape[2] == 4:
        return cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    return image


def _detail_worker(folder: Path, load, count: int, options: PollenEDFOptions, progress) -> None:
    from .detail_execution import fuse_parallel
    from .detail_preserve import DetailOptions, fuse_tiled
    from .detail_hybrid import LegacyPrior

    first = load(0)
    size = first.shape[1], first.shape[0]
    shape = (count, *first.shape)
    bytes_needed = count * first.nbytes
    if shutil.disk_usage(folder).free < bytes_needed + first.nbytes * 4:
        raise ValueError("原生像素暂存空间不足。")
    path = folder / "detail-stack.npy"
    started = perf_counter()
    staging = np.lib.format.open_memmap(path, mode="w+", dtype=first.dtype, shape=shape)
    staging[0] = first
    for index in range(1, count):
        progress(f"decode {index + 1}/{count}")
        plane = load(index)
        if plane.shape != first.shape:
            raise ValueError("所有 DetailPreserve 源层必须有相同尺寸。")
        staging[index] = plane
    staging.flush()
    del staging, plane
    decode_s = perf_counter() - started
    staged_bytes = path.stat().st_size
    source = np.load(path, mmap_mode="r", allow_pickle=False)

    def load_tile(area):
        return source[:, area.y:area.y+area.height, area.x:area.x+area.width].copy()

    detail = DetailOptions(**options.detail)
    begin_prior = perf_counter()
    legacy = LegacyPrior.build(source.__getitem__, size, count, progress) if detail.legacy_prior else None
    prior_s = perf_counter() - begin_prior
    diagnostics = options.depth or options.intermediate
    working_side = detail.tile_size + 2 * detail.halo()
    working_bytes = count * min(size[0], working_side) * min(size[1], working_side) * 32
    workers = min(options.threads, 4, max(1, psutil.virtual_memory().available // (3 * working_bytes)))
    if workers > 1:
        fused, maps, stages = fuse_parallel(load_tile, size, first.dtype, detail, progress, diagnostics=diagnostics,
                                           legacy=legacy, workers=workers)
    else:
        fused, maps, stages = fuse_tiled(load_tile, size, first.dtype, detail, progress, diagnostics=diagnostics,
                                       legacy=legacy)
        stages["tile_workers"] = 1
    del source
    path.unlink()
    _write_png(folder / "fused.png", fused)
    for name in options.output_names()[1:]:
        if name == "stages.json":
            write_json(folder / name, {**stages, "decoded_frames": count, "decode_and_stage_seconds": decode_s,
                                       "prior_seconds": prior_s, "temporary_stack_bytes": staged_bytes,
                                       "output_size": list(size)})
        else:
            _write_png(folder / name, maps[name])
    progress("saved " + ", ".join(options.output_names()))


def run(path: Path) -> None:
    spec = read_json(path)
    paths = [absolute_path(name) for name in spec["paths"]]
    hashes = spec["hashes"] or [None] * len(paths)
    if len(hashes) != len(paths):
        raise ValueError("输入哈希数量与输入路径数量不匹配。")
    options = PollenEDFOptions(**spec["options"])
    count = len(paths)
    options.validate(count)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(options.threads)
    print(f"PollenEDF · CPU · OpenCV {cv2.__version__} · {cv2.getNumThreads()} OpenCV threads", flush=True)

    def load(index: int) -> np.ndarray:
        return _load(paths[index], hashes[index])

    def progress(message: str) -> None:
        print(message, flush=True)

    if options.rc is not None:
        from .rc_engine import fuse_rc

        fuse_rc(path.parent, load, count, options, progress, _write_png, write_json)
        return
    if options.detail is not None:
        _detail_worker(path.parent, load, count, options, progress)
        return
    first = load(0)
    size = (int(first.shape[1]), int(first.shape[0]))
    del first
    selection = select_focus(load, size, count, options, progress)
    output = render_fusion(load, size, count, selection, options, progress)
    _write_png(path.parent / "fused.png", output)
    del output
    if options.intermediate:
        write_json(path.parent / "stages.json", selection.stages)
    for name, image in diagnostic_images(selection, size, count, options).items():
        _write_png(path.parent / name, image)
    progress("saved " + ", ".join(options.output_names()))


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("pollen_worker requires one request JSON path")
    run(Path(sys.argv[1]))
