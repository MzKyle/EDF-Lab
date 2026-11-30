"""Query a pixel or a small window's actual frozen weights at each spatial band."""
from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np

from pollen_edf.dataset import load_dataset
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_preserve import DetailOptions, assemble_tile, responses
from pollen_edf.evaluation import ROI
from pollen_edf.records import write_json
from deconvolution_benchmark import read_source
from detail_full import checked_lock
from detail_oracle import describe_weights, expanded, position


def query(root: Path, split: str, view: str, patch: ROI) -> dict:
    lock = checked_lock(root)
    options = DetailOptions(**lock["params"])
    dataset = load_dataset(root / "inputs" / f"{split}.json")
    candidates = [s for s in dataset.stacks if s.id == view]
    if len(candidates) != 1:
        raise ValueError("Select an indexed view ID.")
    stack = candidates[0]
    count = len(stack.frames)
    size = tuple(stack.metadata["source_size"])
    if (min(patch.width, patch.height) < 1 or max(patch.width, patch.height) > 256
            or min(patch.x, patch.y) < 0 or patch.x + patch.width > size[0] or patch.y + patch.height > size[1]):
        raise ValueError("A probe must be inside the original field and at most 256 × 256 pixels.")
    context = expanded(patch, size, options.halo(), 2**options.levels)
    staged = np.empty((count, context.height, context.width, 3), np.uint8)
    cv2.setNumThreads(4)
    cv2.ocl.setUseOpenCL(False)

    def load(i):
        image = read_source(stack.frames[i])
        staged[i] = context.crop(image)
        return image

    if options.legacy_prior:
        prior = LegacyPrior.build(load, size, count, lambda _: None).at(context)
    else:
        prior = None
        for index in range(count):
            load(index)
    response = responses(staged, options, optical=True)
    probe = position(patch, context)
    _, maps, weights = assemble_tile(staged, response, options, diagnostics=True,
                                     prior=prior, probes={"query": probe})
    rows = weights["query"]
    y, x = probe.y + probe.height // 2, probe.x + probe.width // 2
    selected = int(maps["focus-index.png"][y, x])
    return {"view": view, "camera": asdict(patch), "padded_camera": asdict(context),
            "candidate": lock["candidate"], "source_sha256": lock["source_sha256"],
            "centre_native_index": selected, "centre_confidence": int(maps["focus-confidence.png"][y, x]) / 255,
            "weights": [{"sn": f.z, "z_token": f.metadata["archive_z"], "bands": row}
                        for f, row in zip(stack.frames, rows)],
            "band_summary": [describe_weights([row[k] for row in rows], selected) for k in range(len(rows[0]))]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--split", choices=("dev", "holdout", "coverage", "independent"), required=True)
    parser.add_argument("--view", required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--point", nargs=2, type=int, metavar=("X", "Y"))
    group.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    roi = ROI(*args.roi) if args.roi else ROI(*args.point, 1, 1)
    result = query(args.root.resolve(), args.split, args.view, roi)
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
