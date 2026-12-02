"""Compare native-resolution outputs and the existing source-anchored RC07 ROIs."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from native_benchmark import REPO, read_trials
from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_focus import padded, slices
from pollen_edf.records import read_json, write_json
from rc_feature_dataset import FeatureMeasurement
from rc_selection import paired
from v02_measure import png


def ssim(left: np.ndarray, right: np.ndarray) -> float:
    if np.array_equal(left, right):
        return 1.0

    def smooth(values):
        return cv2.GaussianBlur(values, (11, 11), 1.5)

    def channel(a, b):
        a, b = a.astype(np.float64), b.astype(np.float64)
        ma, mb = smooth(a), smooth(b)
        va, vb, cov = smooth(a * a) - ma * ma, smooth(b * b) - mb * mb, smooth(a * b) - ma * mb
        c1, c2 = (0.01 * 255)**2, (0.03 * 255)**2
        value = ((2 * ma * mb + c1) * (2 * cov + c2)) / ((ma * ma + mb * mb + c1) * (va + vb + c2))
        if min(a.shape) >= 11:
            value = value[5:-5, 5:-5]
        return float(value.mean(dtype=np.float64))

    return float(np.mean([channel(left[..., i], right[..., i]) for i in range(3)]))


def numerical(reference: np.ndarray, candidate: np.ndarray, tile_size: int) -> tuple[dict, np.ndarray]:
    if reference.shape != candidate.shape or reference.ndim != 3 or reference.shape[2] != 3:
        raise ValueError("Full-resolution comparison requires matching BGR images.")
    delta = cv2.absdiff(reference, candidate)
    max_pixel = delta.max(axis=2)
    hist = np.bincount(max_pixel.ravel(), minlength=256)
    rmse = cv2.norm(reference, candidate, cv2.NORM_L2) / np.sqrt(delta.size)
    y, x = np.unravel_index(max_pixel.argmax(), max_pixel.shape)
    h, w = max_pixel.shape
    def near_seam(length):
        at = np.arange(length)
        offset = at % tile_size
        return ((offset < 2) & (at >= tile_size)) | ((offset >= tile_size - 2) & (at - offset + tile_size < length))

    seam = near_seam(h)[:, None] | near_seam(w)
    boundary = max_pixel[seam]
    return {
        "size": [w, h], "equal_pixels": int(hist[0]), "equal_fraction": float(hist[0] / max_pixel.size),
        "max_channel_delta": int(max_pixel[y, x]), "worst_xy": [int(x), int(y)],
        "mae": float(delta.mean()), "rmse": float(rmse),
        "psnr_db": float(20 * np.log10(255 / rmse)) if rmse else None,
        "ssim": ssim(reference, candidate), "hist_max_channel": hist[:int(max_pixel.max()) + 1].tolist(),
        "bgr_mean_signed_delta": (candidate.mean((0, 1)) - reference.mean((0, 1))).tolist(),
        "tile_boundary": {"pixels": int(boundary.size), "max": int(boundary.max(initial=0)),
                          "mean_max_channel": float(boundary.mean()) if boundary.size else None,
                          "interior_mean_max_channel": float(max_pixel[~seam].mean()) if (~seam).any() else None},
    }, max_pixel


def verified_image(path: Path, digest: str) -> np.ndarray:
    if sha256(path) != digest:
        raise ValueError(f"Output differs from its recorded SHA-256 at {path}")
    return read_image(path)


def heatmap(delta: np.ndarray) -> np.ndarray:
    image = cv2.applyColorMap(np.uint8(np.minimum(delta.astype(np.uint16) * 32, 255)), cv2.COLORMAP_INFERNO)
    image[delta == 0] = 0
    return image


def native_pixels(folder: Path, reference: np.ndarray, candidate: np.ndarray, delta: np.ndarray,
                  roi: ROI, source: np.ndarray | None = None) -> dict:
    folder.mkdir(parents=True, exist_ok=True)
    images = {"rc07": roi.crop(reference), "native": roi.crop(candidate), "difference": heatmap(roi.crop(delta))}
    if source is not None:
        images["source"] = source
    files = {}
    for name, image in images.items():
        path = folder / f"{name}.png"
        png(path, image)
        files[name] = {"file": path.name, "sha256": sha256(path)}
    return files


def cases_for_view(root: Path, stack, spec: dict, candidate: np.ndarray,
                   reference: np.ndarray | None, historical: Path | None, delta: np.ndarray | None) -> dict:
    size = candidate.shape[1], candidate.shape[0]
    boxes = {}
    for name, case in spec["cases"].items():
        camera = ROI(**case["camera"])
        if not camera.fits(*size):
            raise ValueError(f"Frozen case lies outside its camera image: {stack.id}/{name}")
        boxes[name] = padded(camera, size, 96, 32)
    windows = {
        name: np.empty((len(stack.frames), box.height, box.width, 3), np.uint8)
        for name, box in boxes.items()
    }

    def load(index):
        frame = stack.frames[index]
        return _load(frame.path, frame.expected_sha256)

    for i in range(len(stack.frames)):
        plane = load(i)
        for name, box in boxes.items():
            windows[name][i] = box.crop(plane)
    rows = {}
    frozen = read_json(historical / "result.json") if historical else None
    if frozen and frozen["input_sha256"] != [frame.expected_sha256 for frame in stack.frames]:
        raise ValueError(f"Historical input order differs for {stack.id}")
    for name, case in spec["cases"].items():
        folder = root / name
        measure = FeatureMeasurement(load, stack, case, boxes[name], windows[name])
        camera = ROI(**case["camera"])
        image = camera.crop(candidate)
        if reference is not None:
            parent = camera.crop(reference)
            artifacts = native_pixels(folder, reference, candidate, delta, camera, measure.source)
        else:
            if historical is None:
                raise ValueError(f"Missing historical reference for {stack.id}/{name}")
            record = frozen["cases"][name]["methods"]["RC07"]
            if frozen["cases"][name]["camera"] != case["camera"]:
                raise ValueError(f"Historical anchor differs for {stack.id}/{name}")
            parent = verified_image(historical / "rois" / name / record["file"], record["sha256"])
            rect = ROI(0, 0, camera.width, camera.height)
            artifacts = native_pixels(folder, parent, image, cv2.absdiff(parent, image).max(axis=2), rect, measure.source)
        rows[name] = {**case, "artifacts": artifacts,
                      "methods": {"RC07": {"metrics": measure.evaluate(parent)},
                                  "Native": {"metrics": measure.evaluate(image)}}}
    return rows


def trials(roots: list[Path]) -> dict:
    rows = {}
    for path in roots:
        for row in read_trials(path):
            if row["status"] == "success":
                rows.setdefault(row["view"], row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, action="append", required=True)
    parser.add_argument("--candidate", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--index", type=Path, action="append", default=[])
    parser.add_argument("--features", type=Path, help="Frozen RC07 feature-dataset/views.json")
    parser.add_argument("--historical", type=Path, help="Frozen RC07 /regression runs for additional source ROI pairs")
    parser.add_argument("--require-full", action="store_true", help="Require a full-resolution pair for every candidate view.")
    args = parser.parse_args()
    if args.features and not args.index:
        parser.error("Pass the source indices to evaluate the frozen features.")
    reference, candidate = trials(args.reference), trials(args.candidate)
    root = args.output.resolve()
    datasets = [load_dataset(path.resolve(strict=True)) for path in args.index]
    for dataset in datasets:
        ensure_separate_output(root, dataset)
    stacks = {stack.id: stack for dataset in datasets for stack in dataset.stacks}
    features = read_json(args.features) if args.features else {}
    if not (reference.keys() & candidate.keys()):
        parser.error("No successful fully paired view.")
    root.mkdir(parents=True, exist_ok=False)
    records, case_runs = {}, {}
    for view, run in candidate.items():
        previous = reference.get(view)
        historical = None
        if not previous and args.historical and view in features:
            slots = sorted((args.historical / view).glob("attempt-*/result.json"))
            historical = slots[-1].parent if slots else None
        if not previous and not historical:
            continue
        info = run["files"]["fused.png"]
        image = verified_image(Path(run["output"]), info["sha256"])
        folder = root / view
        folder.mkdir()
        prior = difference = None
        if previous:
            if previous["input_sha256"] != run["input_sha256"]:
                raise ValueError(f"Different RC07 and Native input hashes for {view}")
            ref_info = previous["files"]["fused.png"]
            prior = verified_image(Path(previous["output"]), ref_info["sha256"])
            record, difference = numerical(prior, image, run["options"]["tile_size"])
            record.update(rc07_sha256=ref_info["sha256"], native_sha256=info["sha256"], layers=run["frames"],
                          reference=previous["output"], candidate=run["output"])
            png(folder / "difference.png", heatmap(difference))
            x, y = record["worst_xy"]
            w, h = record["size"]
            sub = ROI(max(0, x - 48), max(0, y - 48), min(w, x + 49) - max(0, x - 48),
                      min(h, y + 49) - max(0, y - 48))
            record["worst_crop"] = native_pixels(folder / "worst", prior, image, difference, sub)
            records[view] = record
        if view in features:
            stack = stacks[view]
            if [frame.expected_sha256 for frame in stack.frames] != run["input_sha256"]:
                raise ValueError(f"Feature inputs differ from fusion for {view}")
            spec = features[view]
            cases = cases_for_view(folder / "rois", stack, spec, image, prior, historical, difference)
            case_runs[view] = (None, {"xy_group": spec["xy_group"], "cases": cases,
                                     "scope": "full field pair" if previous else "historical frozen RC07 ROI"})
            write_json(folder / "source-rois.json", case_runs[view][1])
        print(f"{view}: " + (f"{records[view]['equal_fraction']:.8%} identical pixels"
                             if view in records else "historical ROI comparison"), flush=True)
    gate = yaml.safe_load((REPO / "configs/production-rc.yaml").read_text(encoding="utf-8"))["quality"]
    quality = paired(case_runs, "Native", "RC07", gate)
    missing = sorted(candidate.keys() - records.keys())
    write_json(root / "summary.json", {
        "numerical": records, "source_roi_comparison": quality,
        "roi_views": {view: record["scope"] for view, (_, record) in case_runs.items()},
        "views_without_reference": sorted(candidate.keys() - records.keys() - case_runs.keys()),
        "features_sha256": sha256(args.features) if args.features else None,
        "difference_scale": "Black=0; colormap intensity 32 per BGR level, saturation at delta 8",
    })
    if args.require_full and missing:
        print(f"Missing complete pairs: {', '.join(missing)}")
    return int(bool(quality["severe_roi_count"] or quality["new_double_edges"] or (args.require_full and missing)))


if __name__ == "__main__":
    raise SystemExit(main())
