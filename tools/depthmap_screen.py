"""Screen focus responses on the frozen development source anchors, in camera pixels."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_focus import padded, region_between, slices
from pollen_edf.records import read_json, write_json


OPERATORS = ("ml", "sml", "tenengrad", "dog", "variance", "multiscale", "noise")


def score(gray, operator, window):
    g = gray.astype(np.float32)
    f = cv2.GaussianBlur(g, (3, 3), 0.58)
    if operator in ("ml", "sml"):
        d = np.array([[1, -2, 1]], np.float32)
        energy = np.abs(cv2.filter2D(f, -1, d)) + np.abs(cv2.filter2D(f, -1, d.T))
        if operator == "ml":
            return energy
    elif operator == "tenengrad":
        x = cv2.Sobel(f, -1, 1, 0, scale=0.125)
        y = cv2.Sobel(f, -1, 0, 1, scale=0.125)
        energy = x * x + y * y
    elif operator == "variance":
        mean = cv2.blur(g, (window, window))
        return np.sqrt(np.maximum(cv2.blur(g * g, (window, window)) - mean * mean, 0))
    else:
        mid = cv2.GaussianBlur(g, (7, 7), 1.38)
        energy = np.abs(f - mid)
        if operator != "dog":
            coarse = cv2.GaussianBlur(g, (13, 13), 2.45)
            energy = 0.75 * energy + 0.25 * np.abs(mid - coarse)
            if operator == "noise":
                energy = np.maximum(energy - 0.35 * np.abs(g - f), 0)
    pooled = cv2.blur(energy, (window, window))
    return np.sqrt(np.maximum(pooled, 0)) if operator == "tenengrad" else pooled


def smooth_z(scores, size):
    weights = {1: (1,), 3: (1, 2, 1), 5: (1, 4, 6, 4, 1)}[size]
    radius = size // 2
    extended = np.pad(scores, ((radius, radius), (0, 0), (0, 0)), mode="edge")
    return sum(w * extended[i : i + len(scores)] for i, w in enumerate(weights)) / sum(weights)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    history = args.history
    dataset = load_dataset(history / "inputs/dev.json")
    ensure_separate_output(args.output, dataset)
    args.output.mkdir(exist_ok=False, parents=True)
    cv2.setNumThreads(1)
    views = read_json(history / "feature-dataset/views.json")
    rows = []
    for stack in dataset.stacks:
        spec = views[stack.id]
        assert spec["split"] == "dev"
        anchors = [
            (name, p)
            for name, case in spec["cases"].items()
            if case["region"] != "quiet"
            for p in case["probes"]
        ]
        patches = [[] for _ in anchors]
        for frame in stack.frames:
            image = _load(frame.path, frame.expected_sha256)
            for (_, anchor), planes in zip(anchors, patches):
                roi = ROI(**anchor["camera"])
                outer = padded(roi, image.shape[1::-1], 16, grid=1)
                planes.append(cv2.cvtColor(outer.crop(image), cv2.COLOR_BGR2GRAY))
        for (name, anchor), planes in zip(anchors, patches):
            roi = ROI(**anchor["camera"])
            outer = padded(roi, image.shape[1::-1], 16, grid=1)
            at = slices(region_between(roi, outer))
            sn = anchor["layer"]
            for op in OPERATORS:
                for win in (1,) if op == "ml" else (3, 7, 13):
                    raw = np.stack([score(g, op, win)[at] for g in planes])
                    for z in (1, 3, 5):
                        s = smooth_z(raw, z)
                        rank = np.argsort(-s, axis=0, kind="stable")[:5]
                        best = rank[0]
                        left = np.r_[s[:1], s[:-1]]
                        right = np.r_[s[1:], s[-1:]]
                        local = (s >= right) & (s > left)
                        local[0] = s[0] >= right[0]
                        peaks = np.argsort(-np.where(local, s, -1), axis=0, kind="stable")[:5]
                        valid = np.take_along_axis(local, peaks, axis=0)
                        row = dict(
                            view=stack.id,
                            case=name,
                            anchor=anchor["id"],
                            source_sn=anchor["source_sn"],
                            op=op,
                            window=win,
                            axial=z,
                            absolute_z_error=float(np.abs(best - sn).mean()),
                            endpoint_fraction=float(((best == 0) | (best == len(s) - 1)).mean()),
                        )
                        for k in (1, 2, 3, 5):
                            row[f"top{k}_within1"] = float((np.abs(rank[:k] - sn) <= 1).any(0).mean())
                            row[f"peaks{k}_within1"] = float(
                                ((np.abs(peaks[:k] - sn) <= 1) & valid[:k]).any(0).mean()
                            )
                        rows.append(row)
        print(stack.id, len(anchors), flush=True)
    with (args.output / "focus-screen.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, rows[0])
        writer.writeheader()
        writer.writerows(rows)
    # Equal weight per view, then per metric. Raw and independent peaks both matter.
    ranks = []
    for key in sorted({(r["op"], r["window"], r["axial"]) for r in rows}):
        group = [r for r in rows if (r["op"], r["window"], r["axial"]) == key]
        view_scores = [
            np.mean([(r["top1_within1"] + r["peaks3_within1"]) / 2 for r in group if r["view"] == view])
            for view in sorted({r["view"] for r in group})
        ]
        ranks.append(dict(scorer=key[0], window=key[1], axial=key[2], coverage=float(np.mean(view_scores))))
    ranks.sort(key=lambda r: -r["coverage"])
    write_json(
        args.output / "focus-ranking.json",
        dict(
            dev_index=sha256(history / "inputs/dev.json"),
            features=sha256(history / "feature-dataset/views.json"),
            rank=ranks,
        ),
    )


if __name__ == "__main__":
    main()
