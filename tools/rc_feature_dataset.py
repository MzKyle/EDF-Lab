"""Fixed camera-domain structure references and paired RC quality measurements."""
from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from pollen_edf.evaluation import ROI
from pollen_edf.images import sha256
from pollen_edf.rc_focus import region_between, slices
from pollen_edf.records import read_json, write_json
from detail_measure import correlation, gray, measurement, rim_profile
from detail_validate import roi_inputs
from v02_measure import png


BANDS = {"high": (0.58, 1.38), "mid": (1.38, 2.45)}


def features_for_view(root: Path, history: Path, split: str, stack, detail_config: Path) -> dict:
    config = yaml.safe_load(detail_config.read_text(encoding="utf-8"))
    cases, _ = roi_inputs(root, history, split, stack, config)
    for name, case in cases.items():
        probes = []
        for point in case["probes"]:
            anchor = dict(point)
            frame = stack.frames[anchor["source_sn"] - 1]
            anchor.update(source_sn=frame.z, archive_z=frame.metadata.get("archive_z"),
                          layer=anchor["source_sn"] - 1, source_sha256=frame.expected_sha256,
                          source_status="automatic_candidate", taxon="unknown", physical_particle_id=None)
            probes.append(anchor)
        case["probes"] = probes
        case["case_id"] = name
    return cases


def freeze_features(path: Path, records: dict) -> dict:
    """Cross-capture stage coordinates are conservative groups, with particle identity unknown."""
    identified = defaultdict(list)
    for view, record in sorted(records.items()):
        groups = {}
        for name, case in record["cases"].items():
            if case["region"] == "quiet":
                continue
            for point in case["probes"]:
                roi = ROI(**point["camera"])
                center = (roi.x + roi.width / 2, roi.y + roi.height / 2)
                key = (*center, point["source_sn"])
                if key in groups and not point["target"]:
                    continue
                groups[key] = True
                group = f"{record['xy_group']}/{case['region']}"
                identified[record["split"]].append({"id": f"{view}/{name}/{point['id']}",
                                                     "view": view, "case": name, "group": group,
                                                     "region": case["region"], "tags": case["tags"], **point})
    dev = identified["dev"]
    historical_special = [row for row in identified["holdout"] if row["case"] in {"pale", "dark"}]
    curated = dev + historical_special
    value = {"curated_structural_rois": len(curated), "curated": curated, "all_splits": dict(identified),
             "grouping": "Conservative stage XY and structure region; physical identity unconfirmed.",
             "references": "Frozen source-plane free of candidate output selection. Taxon and focal truth unconfirmed."}
    if len(curated) < 30:
        raise ValueError(f"Only {len(curated)} nonduplicate structure ROI records.")
    existing = read_json(path) if path.is_file() else None
    if existing is not None and existing != value:
        raise ValueError(f"Existing feature index differs: {path}")
    if existing is None:
        write_json(path, value)
    return value


def _bands(luma: np.ndarray) -> dict[str, np.ndarray]:
    filtered = {sigma: cv2.GaussianBlur(luma, (0, 0), sigma)
                for sigma in sorted({sigma for scales in BANDS.values() for sigma in scales})}
    return {key: filtered[a] - filtered[b] for key, (a, b) in BANDS.items()}


def _blur(luma: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(luma, (0, 0), 1.5)


def _profile(source: np.ndarray) -> dict | None:
    if min(source.shape) < 24:
        return None
    source = _blur(source)
    dx = cv2.Sobel(source, -1, 1, 0, scale=0.125)
    dy = cv2.Sobel(source, -1, 0, 1, scale=0.125)
    force = np.hypot(dx, dy)
    radius = min(12, min(source.shape) // 3)
    inner = force[radius:-radius, radius:-radius]
    if not inner.size or inner.max() < 1:
        return None
    y, x = np.unravel_index(inner.argmax(), inner.shape)
    y, x = y + radius, x + radius
    normal = dx[y, x] / force[y, x], dy[y, x] / force[y, x]
    t = np.arange(-radius, radius + 0.25, 0.5, dtype=np.float32)
    coord = (np.float32(x) + t * normal[0])[None], (np.float32(y) + t * normal[1])[None]
    curve = cv2.remap(source, *coord, cv2.INTER_LINEAR)[0]
    if np.median(curve[-5:]) - np.median(curve[:5]) < 5:
        return None
    return {"centre": [int(x), int(y)], "normal": list(map(float, normal)), "t": t,
            "coord": coord, "source": curve}


def _edge_stats(profile: dict, output: np.ndarray) -> dict:
    curve = cv2.remap(_blur(output), *profile["coord"], cv2.INTER_LINEAR)[0]
    t, ref = profile["t"], profile["source"]

    def width(values):
        lo, hi = float(np.median(values[:5])), float(np.median(values[-5:]))
        hits = [np.flatnonzero(values >= lo + fraction * (hi - lo)) for fraction in (0.1, 0.9)]
        return float(t[hits[1][0]] - t[hits[0][0]]) if hi - lo >= 5 and all(a.size for a in hits) else None

    excursions = np.maximum(ref.min() - curve, curve - ref.max())
    return {"centre": profile["centre"], "normal": profile["normal"], "positions_px": t.tolist(),
            "source": ref.tolist(), "output": curve.tolist(), "source_rise_10_90_px": width(ref),
            "rise_10_90_px": width(curve), "profile_abs_error": float(np.mean(np.abs(curve - ref))),
            "profile_overshoot": float(max(0, excursions.max()))}


class FeatureMeasurement:
    def __init__(self, stack, case: dict, outer: ROI, windows: np.ndarray):
        self.case = case
        camera = ROI(**case["camera"])
        self.local = region_between(camera, outer)
        adapted = {**case, "parent": asdict(outer), "probes": [{**point, "source_sn": point["layer"] + 1}
                                                               for point in case["probes"]]}
        self.legacy = measurement(windows, adapted)
        self.source = windows[case["overview_sn"] - 1][slices(self.local)]
        self.points = []
        for point in case["probes"]:
            roi = region_between(ROI(**point["camera"]), camera)
            if not roi.fits(camera.width, camera.height):
                continue
            at = region_between(ROI(**point["camera"]), outer)
            sample = gray(windows[point["layer"]][slices(at)])
            self.points.append((point, roi, sample, _bands(sample), _profile(sample)))
        self.stack = stack

    def write_sources(self, folder: Path, windows: np.ndarray) -> dict:
        folder.mkdir(parents=True, exist_ok=True)
        png(folder / "source.png", self.source)
        rows = [self.stack.frames[i].metadata.get("archive_z") for i in range(len(windows))]
        active = np.stack([plane[slices(self.local)] for plane in windows])
        np.savez_compressed(folder / "source-stack.npz", images=active, sn=[f.z for f in self.stack.frames],
                            archive_z=np.asarray([str(row) if row is not None else "" for row in rows]))
        count = len(active)
        for point, roi, sample, _, _ in self.points:
            patch = active[:, *slices(roi)]
            focus = []
            for plane in patch:
                band = _bands(gray(plane))["high"]
                focus.append(float(band.std()))
            order = sorted(range(count), key=lambda i: (-focus[i], i))
            picked = [point["layer"], *[i for i in order if i != point["layer"]][:2]]
            metadata = self.stack.frames
            write_json(folder / f"{point['id']}-source.json",
                       {"camera": point["camera"], "status": point["source_status"], "peak_candidates": [
                           {"sn": metadata[i].z, "archive_z": rows[i], "sha256": metadata[i].expected_sha256,
                            "high_band_rms": focus[i]} for i in picked], "high_band_curve": focus})
            png(folder / f"{point['id']}-source.png", active[point["layer"]][slices(roi)])
        return {"sequence": str(folder / "source-stack.npz"), "sequence_sha256": sha256(folder / "source-stack.npz")}

    def evaluate(self, image: np.ndarray) -> dict:
        values = self.legacy.evaluate(image)
        lum = gray(image)
        probes = {}
        for point, roi, sample, structure, profile in self.points:
            out = roi.crop(lum)
            observed = _bands(out)
            margin = min(8, max(2, min(out.shape) // 5))
            inner = np.s_[margin:-margin, margin:-margin]
            fixed = {}
            dx = dy = 0
            if not point["target"] and sample[inner].std() >= 0.8:
                match = cv2.matchTemplate(_blur(out), _blur(sample)[inner], cv2.TM_CCOEFF_NORMED)
                _, score, _, (x, y) = cv2.minMaxLoc(match)
                if score >= 0.66:
                    dx, dy = x - margin, y - margin
            for band, source in structure.items():
                truth = source[inner]
                rms = float(truth.std())
                if rms < 0.10:
                    continue
                where = np.s_[margin + dy:margin + dy + truth.shape[0], margin + dx:margin + dx + truth.shape[1]]
                corr, transfer = correlation(truth, observed[band][inner])
                after, aligned = correlation(truth, observed[band][where])
                fixed.update({f"{band}_corr": float(corr), f"{band}_aligned_corr": float(after),
                              f"{band}_transfer": float(transfer), f"{band}_aligned_transfer": float(aligned),
                              f"{band}_error": float(abs(transfer - 1)), f"{band}_source_rms": rms})
            contrast = float(np.ptp(np.percentile(out, (10, 90))))
            ref_contrast = float(np.ptp(np.percentile(sample, (10, 90))))
            row = {**fixed, "shift_px": float(np.hypot(dx, dy)), "contrast": contrast,
                   "contrast_ratio": contrast / max(ref_contrast, 1e-6), "mean_luma": float(out.mean()),
                   "source_mean_luma": float(sample.mean())}
            if profile is not None:
                row["profile"] = _edge_stats(profile, out)
            probes[point["id"]] = row
        if self.case["case_id"] == "rim":
            values["rim"] = rim_profile(image, self.case["camera"])
        return {**values, "features": probes}
