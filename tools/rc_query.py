"""Read the per-layer frequency weights used by a frozen RC power or patch run."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_engine import rc_options, staged_stack
from pollen_edf.rc_focus import Prior, local_focus, padded, region_between, slices
from pollen_edf.rc_fusion import _patch_weights, _power_weights
from pollen_edf.records import read_json


def _mean_at_level(plane: np.ndarray, roi: ROI, level: int) -> float:
    for _ in range(level):
        plane = cv2.pyrDown(plane)
    grid = 2**level
    y, x = roi.y // grid, roi.x // grid
    bottom = (roi.y + roi.height - 1) // grid + 1
    right = (roi.x + roi.width - 1) // grid + 1
    return float(plane[y:bottom, x:right].mean())


def query(study: Path, split: str, view: str, roi: ROI) -> dict:
    lock = read_json(study / "freeze.json")
    settings = rc_options(lock["parameters"])
    if settings.mode not in ("base", "power", "patch"):
        raise ValueError("Layer-by-band weights are defined for base, power and patch.")
    stack, = [item for item in load_dataset(study / "inputs" / f"{split}.json").stacks if item.id == view]
    count = len(stack.frames)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(4)

    def decode(i):
        frame = stack.frames[i]
        return _load(frame.path, frame.expected_sha256)

    with TemporaryDirectory(prefix="rc-weight-query-") as folder:
        with staged_stack(Path(folder), decode, count, lambda _: None) as (images, size, _):
            if not roi.fits(*size):
                raise ValueError("Choose a camera ROI of at least 3 × 3 inside the original image.")
            load = images.__getitem__
            wants_detail = settings.mode != "base" and (settings.power > 1 or settings.mode == "patch")
            prior = Prior.build(load, size, count, lambda _: None, analyze=wants_detail)
            # Include the same finite context and align all transforms to the camera origin.
            region = padded(roi, size, settings.halo, 32)
            at = region_between(roi, region)
            window = prior.at(region)
            local = local_focus(load, prior, window, region, count, settings) if wants_detail else None
            if local is not None and settings.mode == "power":
                baseline, concentrated = _power_weights(window, local, count, settings)
            elif local is not None:
                data = read_json(study / "manifest.json")
                record = next(views[view]["baseline_evidence"]["B02"] for views in data["runs"].values()
                              if view in views and "B02" in views[view]["baseline_evidence"])
                path = Path(record["path"])
                if sha256(path) != record["sha256"]:
                    raise ValueError(f"Changed stable Brightfield image: {path}")
                guide = cv2.cvtColor(read_image(path)[slices(region)].astype(np.float32), cv2.COLOR_BGR2GRAY)
                baseline, concentrated = _patch_weights(window, local, count, settings.patch_size, guide)
            else:
                baseline = np.stack([window.weight(i) for i in range(count)])
                concentrated = baseline
            weights = []
            for i, frame in enumerate(stack.frames):
                row = {"sn": frame.z, "archive_z": frame.metadata.get("archive_z"),
                       "raw_sha256": frame.expected_sha256,
                       "brightfield_band0": _mean_at_level(baseline[i], at, 0)}
                for k, values in enumerate((concentrated, concentrated, baseline, baseline)):
                    row[f"band{k}"] = _mean_at_level(values[i], at, k)
                weights.append(row)
    totals = {f"band{k}": sum(row[f"band{k}"] for row in weights) for k in range(4)}
    return {"view": view, "camera_roi": [roi.x, roi.y, roi.width, roi.height],
            "params": lock["parameters"], "partition_sums": totals, "layers": weights,
            "scope": "Linear Brightfield and detail bands before optional reversal or Wiener."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("--split", choices=("dev", "holdout"), default="dev")
    parser.add_argument("--view", required=True)
    parser.add_argument("--roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"), required=True)
    args = parser.parse_args()
    print(json.dumps(query(args.study, args.split, args.view, ROI(*args.roi)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
