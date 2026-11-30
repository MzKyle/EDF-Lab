"""Measure plausible rigid motion before changing the native-coordinate fusion."""
from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from pollen_edf.evaluation import ROI
from pollen_edf.focus_native import gaussian
from pollen_edf.records import experiment_lock, read_json, write_json
from detail_benchmark import window_data
from detail_measure import correlation, gray
from detail_oracle import jobs, position, results
from v02_measure import png


STUDY = {"20250423_000246_v008": "rim", "20250423_000246_v004": "reversal",
         "20250423_000907_v009": "wall", "20250423_004157_v005": "pale"}


def translation(reference: np.ndarray, source: np.ndarray) -> tuple[float, float, float]:
    window = cv2.createHanningWindow(reference.shape[1::-1], cv2.CV_32F)
    (dx, dy), strength = cv2.phaseCorrelate(reference * window, source * window)
    if not np.isfinite([dx, dy, strength]).all():
        return 0.0, 0.0, 0.0
    return float(dx), float(dy), float(strength)


def warp(image: np.ndarray, scale: float, dx: float, dy: float, *, border=cv2.BORDER_REFLECT_101) -> np.ndarray:
    h, w = image.shape[:2]
    center = ((w - 1) / 2, (h - 1) / 2)
    matrix = cv2.getRotationMatrix2D(center, 0, scale)
    matrix[:, 2] -= (dx, dy)
    return cv2.warpAffine(image, matrix, (w, h), flags=cv2.INTER_LINEAR, borderMode=border)


def band_signal(image):
    luminance = gray(image)
    return gaussian(luminance, .9) - gaussian(luminance, 6)


def worker(request: Path) -> None:
    spec = read_json(request)
    cv2.setNumThreads(spec["threads"])
    prior = Path(spec["input"])
    name = spec["case"]
    case = read_json(prior / "result.json")["cases"][name]
    plates = window_data(prior / name, case)
    n = len(plates)
    candidate = case["overview_sn"] - 1
    reference = band_signal(plates[candidate])
    core = position(ROI(**case["camera"]), ROI(**case["parent"]))
    support = [position(ROI(**p["camera"]), ROI(**case["parent"])) for p in case["probes"]]
    measures = []
    field = np.full(reference.shape, 255, np.uint8)
    for i, image in enumerate(plates):
        signal = band_signal(image)
        dx, dy, phase = translation(reference, signal)
        permitted = phase >= .34 and np.hypot(dx, dy) <= 12
        votes = [translation(a.crop(reference), a.crop(signal)) for a in support]
        anchors = [v for v in votes if v[2] >= .38]
        agree = sum(1 for x, y, _ in anchors if np.hypot(x - dx, y - dy) <= 2)
        subdx, subdy = (dx, dy) if permitted else (0, 0)
        guarded = permitted and agree >= 2
        base_corr = correlation(core.crop(reference), core.crop(signal))[0]
        transforms = {"camera": (1.0, 0, 0), "integer": (1.0, round(subdx), round(subdy)),
                      "subpixel": (1.0, subdx, subdy),
                      "local_reject": (1.0, subdx, subdy) if guarded else (1.0, 0, 0)}
        best = (base_corr, 1.0, 0, 0)
        for scale in (0.994, 0.997, 1.0, 1.003, 1.006):
            x, y, confidence = translation(reference, warp(signal, scale, 0, 0))
            if confidence >= .34 and np.hypot(x, y) <= 12:
                moved = core.crop(warp(signal, scale, x, y))
                value = correlation(core.crop(reference), moved)[0]
                if value > best[0] + 0.005:
                    best = value, scale, x, y
        transforms["scale"] = best[1:]
        scored = {}
        for key, (scale, x, y) in transforms.items():
            result = warp(signal, scale, x, y)
            valid = warp(field, scale, x, y, border=cv2.BORDER_CONSTANT) == 255
            scored[key] = {"scale": scale, "translation": [x, y],
                           "core_corr": correlation(core.crop(reference), core.crop(result))[0],
                           "valid_core_fraction": float(core.crop(valid).mean()),
                           "valid_context_fraction": float(valid.mean())}
            if i in {candidate, max(0, candidate - 5), min(n - 1, candidate + 5)}:
                png(request.parent / f"SN{i+1:02}-{key}.png", core.crop(warp(image, scale, x, y)))
        measures.append({"sn": i+1, "reference_sn": candidate+1, "phase_response": phase,
                         "raw_translation": [dx, dy], "local_votes": votes, "agree": agree,
                         "guarded": bool(guarded), "results": scored})
    write_json(request.parent / "result.json", {"view": spec["view"], "roi": name, "measurements": measures})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/detail-preserve.yaml"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.root is None:
        parser.error("Pass the completed development study path.")
    root = args.root.resolve()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    records = results(root, "oracle")
    items = {view: {"case": name, "input": str(records[view][0])} for view, name in STUDY.items()}
    with experiment_lock(root):
        jobs(root, "geometry", items, Path(__file__).resolve(), {"threads": cfg["threads"]}, cfg["timeout_s"])


if __name__ == "__main__":
    main()
