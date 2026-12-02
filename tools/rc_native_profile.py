"""Profile the frozen RC07 worker without changing its source or benchmark timings."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
from pathlib import Path
from threading import Event, Lock, local
from time import perf_counter
from types import SimpleNamespace
import sys

import cv2
import numpy as np

from native_benchmark import FROZEN_RC, REPRESENTATIVE
from pollen_edf import pollen_algorithm, pollen_worker, rc_focus, rc_fusion
from pollen_edf.dataset import load_dataset
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import absolute_path, png_info
from pollen_edf.process_runner import run_process
from pollen_edf.rc_engine import load_rc_config
from pollen_edf.records import read_json, write_json


def instrument(spec: Path) -> None:
    source_paths = {absolute_path(value) for value in read_json(spec)["paths"]}
    totals = {}
    gate = Lock()
    context = local()

    def record(key, elapsed):
        with gate:
            row = totals.setdefault(key, {"seconds": 0.0, "calls": 0})
            row["seconds"] += elapsed
            row["calls"] += 1

    def wrap(module, name, label, *, section=None, contextual=False, predicate=None):
        original = getattr(module, name)

        def timed(*args, **kwargs):
            prior = getattr(context, "section", "")
            if section:
                context.section = section
            start = perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                elapsed = perf_counter() - start
                if section:
                    context.section = prior
                if not predicate or predicate(*args, **kwargs):
                    key = f"{prior}.{label}" if contextual and prior else label
                    record(key, elapsed)

        setattr(module, name, timed)

    wrap(Path, "read_bytes", "input_read", predicate=lambda path: path in source_paths)
    wrap(Path, "write_bytes", "png_write", predicate=lambda path, _data: path.name == "fused.png")
    pollen_worker.hashlib = SimpleNamespace(sha256=hashlib.sha256)
    wrap(pollen_worker.hashlib, "sha256", "input_sha256")
    wrap(pollen_worker, "decode", "jpeg_decode")
    wrap(np.lib.format, "open_memmap", "stage_mmap_open")
    wrap(np.memmap, "flush", "stage_mmap_flush")
    wrap(cv2, "imencode", "png_encode")
    wrap(cv2, "cvtColor", "color", contextual=True)
    wrap(cv2, "pyrDown", "pyr_down", contextual=True)
    wrap(cv2, "pyrUp", "pyr_up", contextual=True)
    wrap(cv2, "boundingRect", "candidate_bbox", contextual=True)
    wrap(pollen_algorithm, "brightfield_score", "brightfield_score")
    wrap(pollen_algorithm, "_rank", "rank")
    wrap(pollen_algorithm, "refine_labels", "refine_labels")
    wrap(pollen_algorithm, "focal_weights", "focal_weights")
    wrap(pollen_algorithm, "_pyramid_add", "base_layer", section="base_layer")
    wrap(pollen_algorithm, "_pyramid_merge", "base_reconstruction", section="base_merge")
    wrap(rc_fusion, "_fine_delta", "fine_delta", section="fine_delta")
    wrap(rc_fusion, "local_focus", "local_focus", section="local_focus")
    wrap(rc_focus, "native_score", "native_sml")
    wrap(rc_focus.Window, "weight", "weight_interpolation")
    wrap(rc_fusion, "_normalize", "weight_normalization")
    pollen_worker.run(spec)
    write_json(spec.parent / "profile.json", totals)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path)
    parser.add_argument("--view", default=REPRESENTATIVE[0])
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        instrument(args.worker)
        return 0
    if not args.index or not args.output:
        parser.error("Pass --index and --output.")
    dataset = load_dataset(args.index.resolve(strict=True))
    root = args.output.resolve()
    ensure_separate_output(root, dataset)
    view = next((stack for stack in dataset.stacks if stack.id == args.view), None)
    if view is None or any(not frame.expected_sha256 for frame in view.frames):
        parser.error("Choose an indexed view with SHA-256 for each frame.")
    root.mkdir(parents=True, exist_ok=False)
    options = pollen_algorithm.PollenEDFOptions(rc=load_rc_config(FROZEN_RC), threads=4, depth=False)
    spec = root / "request.json"
    write_json(spec, {"paths": [str(frame.path) for frame in view.frames],
                      "hashes": [frame.expected_sha256 for frame in view.frames], "options": asdict(options)})
    command = [sys.executable, "-X", "utf8", str(Path(__file__).resolve()), "--worker", str(spec)]
    result = run_process(command, cwd=root, log=root / "execution.log", timeout_s=900, cancel=Event())
    write_json(root / "run.json", {**asdict(result), "command": command, "view": view.id,
                                   "fused": png_info(root / "fused.png") if result.status == "success" else None})
    print(f"RC07 instrumented: {result.status} {result.elapsed_s:.3f}s")
    return int(result.status != "success")


if __name__ == "__main__":
    raise SystemExit(main())
