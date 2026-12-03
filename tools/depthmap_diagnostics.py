"""Trace actual retained planes, weights and local risk predictions back to the verified camera inputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from depthmap_screen import score, smooth_z
from native_benchmark import REPRESENTATIVE
from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_focus import padded, region_between, slices
from pollen_edf.records import read_json


def write_csv(file, rows):
    keys = dict.fromkeys(k for row in rows for k in row)
    with file.open("w", encoding="utf-8-sig", newline="") as stream:
        w = csv.DictWriter(stream, keys)
        w.writeheader()
        w.writerows(rows)


def high(image):
    return cv2.GaussianBlur(image, (5, 5), 0.58) - cv2.GaussianBlur(image, (11, 11), 1.38)


def gray(image):
    return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)


def diagnostics(root, history, dest):
    features = read_json(history / "feature-dataset/views.json")
    stacks = {
        s.id: s
        for name in ("dev", "holdout")
        for s in load_dataset(history / "inputs" / f"{name}.json").stacks
    }
    rows, curves, examples, routing = [], [], {}, []
    focus_examples = [
        (REPRESENTATIVE[0], "reversal", "target"),
        (REPRESENTATIVE[1], "small", "anchor-12"),
        (REPRESENTATIVE[-1], "small", "anchor-7"),
        ("20250423_004157_v003", "small", "anchor-2"),
    ]
    for view in dict.fromkeys((*REPRESENTATIVE, "20250423_004157_v003", *features)):
        stack = stacks[view]
        spec = features[view]
        if stack.frames[0].metadata.get("synthetic"):
            raise ValueError("Real source data required")
        points = [(case, p) for case, s in spec["cases"].items() for p in s["probes"]]
        boxes = [ROI(**p["camera"]) for _, p in points]
        size = tuple(stack.metadata["source_size"])
        outer = [padded(box, size, 16, grid=1) for box in boxes]
        raw = [[] for _ in points]
        for frame in stack.frames:
            plane = _load(frame.path, frame.expected_sha256)
            for group, box in zip(raw, outer):
                group.append(box.crop(plane).copy())
        for route in ("native", "hybrid"):
            run = read_json(root / "diagnose" / view / route / "rep-1/run.json")
            full = read_json(root / "regress" / view / route / "rep-1/run.json")
            if run["sha256"] != full["sha256"]:
                raise ValueError(f"Diagnostics changed the product at {view}/{route}")
            folder = Path(run["output"]).parent
            options = run["options"]
            maps = [{} for _ in points]
            overview = {}
            confidence = single = None
            for filename, info in run["files"].items():
                if not filename.endswith(".png"):
                    continue
                path = folder / filename
                if sha256(path) != info["sha256"]:
                    raise ValueError(f"Diagnostic hash differs: {path}")
                image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
                if filename == "confidence.png":
                    confidence = image
                if filename == "source-2.png":
                    single = image == 0
                for data, box in zip(maps, boxes):
                    data[path.stem] = box.crop(image).copy()
                if (
                    route == "hybrid"
                    and view in REPRESENTATIVE[:2]
                    and path.stem
                    in (
                        "fused",
                        "depth-index",
                        "confidence",
                        "retained-2",
                        "competition",
                        "discontinuity",
                        "complex",
                        "weight-1",
                        "switched",
                    )
                ):
                    overview[path.stem] = cv2.resize(image, (512, 375), interpolation=cv2.INTER_NEAREST)
            routing.append(
                dict(
                    view=view,
                    route=route,
                    high_confidence_direct_lower=float(np.mean(single & (confidence >= 159))),
                    high_confidence_direct_upper=float(np.mean(single & (confidence >= 158))),
                    direct_fraction=float(single.mean()),
                    complex_fraction=run["stages"]["complex_pixels"] / single.size,
                )
            )
            if overview:
                fig, ax = plt.subplots(3, 3, figsize=(10, 7.8), layout="constrained")
                planes = (
                    "fused",
                    "depth-index",
                    "retained-2",
                    "confidence",
                    "competition",
                    "weight-1",
                    "discontinuity",
                    "switched",
                    "complex",
                )
                for a, name in zip(ax.flat, planes):
                    field = overview[name]
                    if name == "fused":
                        a.imshow(cv2.cvtColor(field, cv2.COLOR_BGR2RGB))
                    else:
                        limit = (
                            len(stack.frames)
                            if name in ("depth-index", "retained-2")
                            else 65535
                            if name == "weight-1"
                            else 255
                        )
                        img = a.imshow(field, cmap="viridis", vmin=0, vmax=limit)
                        fig.colorbar(img, ax=a, shrink=0.66)
                    a.set_title(name)
                    a.axis("off")
                fig.suptitle(f"{view}   {options['method']}   /   4096 × 3000 camera field")
                fig.savefig(dest / f"maps-{view}.png", dpi=110)
                plt.close(fig)
            for (case, p), box, parent, planes, m in zip(points, boxes, outer, raw, maps):
                cut = slices(region_between(box, parent))
                y, x = box.height // 2, box.width // 2
                inputs = np.stack(planes)
                crops = inputs[:, cut[0], cut[1]]
                signals = np.stack(
                    [score(gray(img), options["scorer"], options["window"])[cut] for img in inputs]
                )
                smoothed = smooth_z(signals, options["axial"])
                k = options["top_k"]
                retained = np.stack([m[f"retained-{j + 1}"].astype(int) for j in range(k)])
                sources = np.stack([m[f"source-{j + 1}"].astype(int) for j in range(k)])
                weights = np.stack([m[f"weight-{j + 1}"].astype(np.float32) / 65535 for j in range(k)])
                yy, xx = np.indices((box.height, box.width))
                sparse = np.zeros((*yy.shape, 3), np.float32)
                for label, w in zip(sources, weights):
                    sparse += crops[np.maximum(label - 1, 0), yy, xx] * w[:, :, None]
                truth = gray(crops[p["layer"]])
                pre = gray(np.uint8(np.rint(np.clip(sparse, 0, 255))))
                post = gray(m["fused"])
                # Prespecified pixel-level proxy inside source-anchored patches. Ignore border filter support.
                h0, h1, h2 = high(truth), high(pre), high(post)
                valid = np.ones(yy.shape, bool)
                valid[:5] = False
                valid[-5:] = False
                valid[:, :5] = False
                valid[:, -5:] = False
                valid &= np.abs(h0) >= 0.5
                need = valid & (np.abs(h1 - h0) >= 1.0)
                flagged = (m["complex"] != 0) & valid
                matched = need & flagged
                target = p["layer"] + 1
                hit = ((retained > 0) & (np.abs(retained - target) <= 1)).any(axis=0)
                raw_hit = np.abs(m["raw-best"].astype(int) - target) <= 1
                final_hit = np.abs(m["depth-index"].astype(int) - target) <= 1
                target_mass = (weights * ((sources > 0) & (np.abs(sources - target) <= 1))).sum(axis=0)
                rec = dict(
                    view=view,
                    route=route,
                    case=case,
                    anchor=p["id"],
                    source_sn=p["source_sn"],
                    source_sha256=p["source_sha256"],
                    camera_x=box.x + x,
                    camera_y=box.y + y,
                    width=box.width,
                    height=box.height,
                    hit_fraction=float(hit.mean()),
                    raw_hit_fraction=float(raw_hit.mean()),
                    refined_hit_fraction=float(final_hit.mean()),
                    refinement_lost_fraction=float((raw_hit & ~final_hit).mean()),
                    refinement_gained_fraction=float((~raw_hit & final_hit).mean()),
                    target_weight_mean=float(target_mass.mean()),
                    center_target_weight=float(target_mass[y, x]),
                    sparse_center_gray=float(pre[y, x]),
                    source_near_endpoint=int(min(target - 1, len(stack.frames) - target) < 2),
                    retained_exact=float((retained == target).any(0).mean()),
                    eligible=int(valid.sum()),
                    risk_needed=int(need.sum()),
                    risk_called=int(flagged.sum()),
                    risk_correct=int(matched.sum()),
                    fine_error_gain=float((np.abs(h1 - h0) - np.abs(h2 - h0))[flagged].sum()),
                    raw_sn=int(m["raw-best"][y, x]),
                    depth_sn=int(m["depth-index"][y, x]),
                    independent_sn=int(m["competitor"][y, x]),
                    confidence=float(m["confidence"][y, x] / 255),
                    competition=float(m["competition"][y, x] / 255),
                    peak_width_1_to_5=int(m["peak-width"][y, x]),
                    complex_at_center=int(m["complex"][y, x] > 0),
                    output_gray=float(post[y, x]),
                    source_gray=float(truth[y, x]),
                    retained_sn="|".join(map(str, retained[:, y, x])),
                    used_sn="|".join(map(str, sources[:, y, x])),
                    weights="|".join(f"{v:.5f}" for v in weights[:, y, x]),
                )
                rows.append(rec)
                for i, (s, z, frame) in enumerate(zip(signals, smoothed, stack.frames)):
                    j = next((j for j in range(k) if sources[j, y, x] == i + 1), None)
                    curves.append(
                        dict(
                            view=view,
                            route=route,
                            case=case,
                            anchor=p["id"],
                            sn=frame.z,
                            archive_z=frame.metadata.get("archive_z"),
                            source_sha256=frame.expected_sha256,
                            source_center_gray=float(gray(crops[i])[y, x]),
                            source_mean_gray=float(gray(crops[i]).mean()),
                            raw_center=float(s[y, x]),
                            axial_center=float(z[y, x]),
                            axial_roi_mean=float(z.mean()),
                            retained=int(i + 1 in retained[:, y, x]),
                            low_weight=float(weights[j, y, x]) if j is not None else 0,
                            exported_score=float(m[f"score-{j + 1}"][y, x]) / 256 if j is not None else None,
                        )
                    )
                if route == "hybrid" and (view, case, p["id"]) in focus_examples:
                    examples[(view, case, p["id"])] = (
                        smoothed[:, y, x],
                        retained[:, y, x],
                        target,
                        [float(gray(img)[y, x]) for img in crops],
                        post[y, x],
                    )
    fig, axes = plt.subplots(
        len(examples), 1, figsize=(9, 2.05 * len(examples)), layout="constrained", squeeze=False
    )
    for ax, (key, (response, indices, target, brightness, out)) in zip(axes[:, 0], examples.items()):
        z = np.arange(1, len(response) + 1)
        ax.plot(z, response, label="axial score", color="#164976")
        idx = indices[indices > 0]
        ax.scatter(idx, response[idx - 1], color="#d26a25", label="retained peak")
        ax.axvline(target, color="#35805e", ls="--", label="source anchor")
        ax.set_ylabel("Focus score")
        ax.set_title(" / ".join(key), loc="left", fontsize=10)
        twin = ax.twinx()
        twin.plot(z, brightness, color="#707780", alpha=0.45)
        twin.set_ylabel("Gray level")
        ax.set_xlabel("Source SN")
        ax.legend(loc="upper left", fontsize=7, ncol=3)
    fig.savefig(dest / "response-curves.png", dpi=125)
    plt.close(fig)
    write_csv(dest / "depth-traces.csv", rows)
    write_csv(dest / "focus-curves.csv", curves)
    write_csv(dest / "routing.csv", routing)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "history", "destination"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    for split in ("dev", "holdout", "coverage"):
        ensure_separate_output(args.destination, load_dataset(args.history / "inputs" / f"{split}.json"))
    args.destination.mkdir(parents=True, exist_ok=True)
    diagnostics(args.root, args.history, args.destination)
