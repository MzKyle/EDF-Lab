"""Evaluate full-field products at the RC1 source anchors and freeze on development views only."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import yaml

from depthmap_runs import variants
from native_benchmark import REPRESENTATIVE, read_trials
from native_regression import verified_image
from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.images import sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.records import read_json, timestamp, write_json
from rc_feature_dataset import FeatureMeasurement
from rc_selection import metric, paired, violations

REPO = Path(__file__).resolve().parents[1]
GATE = yaml.safe_load((REPO / "configs/production-rc.yaml").read_text(encoding="utf-8"))["quality"]
HISTORICAL = {"B00": "B00", "B01": "B01", "B02": "B02", "B03": "B04", "B04": "B06"}


def history_for(history, view, split):
    for stage in ("full-resolution", "regression" if split == "holdout" else "texture-ablation"):
        files = sorted((history / stage / view).glob("attempt-*/result.json"))
        if files:
            return files[-1]
    raise FileNotFoundError(f"Missing frozen camera crops for {view}")


def rc_trials(artifacts):
    location = artifacts / "production-native-v11-20261202"
    rows = [r for name in ("reference", "reference-expanded") for r in read_trials(location / name)]
    return {r["view"]: r for r in rows if r["status"] == "success"}


def measure_view(root, history, stack, spec, stages, rc, *, additional=()):
    view = stack.id
    hist_file = history_for(history, view, spec["split"])
    hist = read_json(hist_file)
    expected = [f.expected_sha256 for f in stack.frames]
    if not (hist["input_sha256"] == rc["input_sha256"] == expected):
        raise ValueError(f"Source order or hashes differ for {view}")
    raw = {name: [] for name in spec["cases"]}
    for frame in stack.frames:
        plane = _load(frame.path, frame.expected_sha256)
        for name, case in spec["cases"].items():
            raw[name].append(ROI(**case["camera"]).crop(plane).copy())

    measures, cases = {}, {}
    for name, case in spec["cases"].items():
        camera = ROI(**case["camera"])
        measures[name] = FeatureMeasurement(stack, case, camera, np.stack(raw.pop(name)))
        previous = hist["cases"][name]
        if previous["camera"] != case["camera"]:
            raise ValueError("Frozen ROI mismatch")
        row = {k: case[k] for k in ("camera", "region", "tags")}
        row["probes"] = [
            {k: p[k] for k in ("id", "layer", "camera", "source_sn", "source_sha256", "target")}
            for p in case["probes"]
        ]
        row["methods"] = {}
        for key, old in HISTORICAL.items():
            entry = previous["methods"].get(old, {})
            if not entry.get("metrics"):
                continue
            file = hist_file.parent / "rois" / name / entry["file"]
            if sha256(file) != entry["sha256"]:
                raise ValueError(f"Historical crop hash differs: {file}")
            row["methods"][key] = {
                "metrics": entry["metrics"],
                "provenance": entry.get("provenance", {}),
                "path": str(file),
                "sha256": entry["sha256"],
            }
        cases[name] = row

    def evaluate(key, path, digest):
        image = verified_image(path, digest)
        for name, case in cases.items():
            window = ROI(**case["camera"])
            if not window.fits(*image.shape[1::-1]):
                continue
            values = measures[name].evaluate(window.crop(image))
            case["methods"][key] = {"metrics": values, "full_image": str(path), "sha256": digest}

    evaluate("B05", Path(rc["output"]), rc["files"]["fused.png"]["sha256"])
    helicon = {}
    for key in ("B00", "B01"):
        ref = hist["baselines"].get(key)
        if ref:
            path = Path(ref["record"])
            log = path.parent / "execution.log"
            run = read_json(path)
            if (
                [f["sha256"] for f in run["inputs"]] != expected
                or run["status"] != "success"
                or run["png"]["sha256"] != ref["sha256"]
            ):
                raise ValueError(f"Helicon provenance differs: {path}")
            helicon[key] = {
                "record": str(path),
                "record_sha256": sha256(path),
                "log_bytes": log.stat().st_size,
                "log_sha256": sha256(log),
                "elapsed_s": run["elapsed_s"],
                "settings": run["settings"],
                "command": run.get("command"),
                "peak_tree_rss": run["peak_rss_bytes"],
                "version": run["version"],
                "png_sha256": run["png"]["sha256"],
            }
            evaluate(key + "-camera", Path(ref["path"]), ref["sha256"])
    for stage in stages:
        for file in sorted((root / stage / view).glob("*/rep-1/run.json")):
            run = read_json(file)
            if run["status"] != "success" or run["input_sha256"] != expected:
                raise ValueError(f"Invalid trial: {file}")
            evaluate(run["name"], Path(run["output"]), run["sha256"])
    for name, run in additional:
        if run["status"] != "success" or run["input_sha256"] != expected:
            raise ValueError(f"Invalid trial: {view}/{name}")
        evaluate(name, Path(run["output"]), run["sha256"])
    return {
        "view": view,
        "split": spec["split"],
        "xy_group": spec["xy_group"],
        "cases": cases,
        "historical_result": str(hist_file),
        "historical_sha256": sha256(hist_file),
        "helicon": helicon,
    }


def summarize(records, methods):
    runs = {view: (None, record) for view, record in records.items()}
    comparisons = {}
    for method in methods:
        comparisons[method] = {}
        for ref in ("B00", "B01", "B02", "B03", "B04", "B05", "B00-camera", "B01-camera"):
            p = paired(runs, method, ref, GATE)
            p["violations"] = violations(p, GATE)
            comparisons[method][ref] = p
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "regress"))
    parser.add_argument("history", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root, history = args.output.resolve(), args.history.resolve()
    cv2.setNumThreads(1)
    features = read_json(history / "feature-dataset/views.json")
    rc = rc_trials(history.parent)
    is_dev = args.phase == "freeze"
    stages = ("dev", "pilot", "ablate") if is_dev else ("regress", "locked-panel")
    if is_dev:
        for stage in ("pilot", "ablate"):
            for view in REPRESENTATIVE[:2]:
                for option in variants(stage, root):
                    if not (root / stage / view / option / "rep-1/run.json").is_file():
                        raise ValueError(f"Incomplete development ablation: {stage}/{view}/{option}")
    methods = [k for stage in (stages if is_dev else stages[:1]) for k in variants(stage, root)]
    records = {}
    dest = root / ("dev-quality" if is_dev else "regression-quality")
    dest.mkdir(exist_ok=True)
    for split in ("dev",) if is_dev else ("dev", "holdout"):
        for stack in load_dataset(history / "inputs" / f"{split}.json").stacks:
            if stack.id not in features:
                continue
            assert features[stack.id]["split"] == split
            expected = variants(stages[0], root)
            if not all((root / stages[0] / stack.id / name / "rep-1/run.json").exists() for name in expected):
                raise ValueError(f"Incomplete {stages[0]} series for {stack.id}")
            rec = measure_view(root, history, stack, features[stack.id], stages, rc[stack.id])
            records[stack.id] = rec
            write_json(dest / f"{stack.id}.json", rec)
            print(split, stack.id, flush=True)
    if not is_dev:
        for split in ("dev", "holdout"):
            group = {v: r for v, r in records.items() if r["split"] == split}
            write_json(dest / f"{split}-comparisons.json", summarize(group, methods))
        return
    comparisons = summarize(records, methods)
    write_json(dest / "comparisons.json", comparisons)

    # Prioritise the number of severe structural failures. Resolve ties by
    # small-particle aligned correlation, then fixed-coordinate amplitude.
    def rank(method):
        row = comparisons[method]["B05"]
        return (
            -len(row["new_double_edges"]),
            -row["severe_roi_count"],
            metric(row, "small_high_aligned_corr", default=-2),
            metric(row, "small_high_error", default=-2),
        )

    native = max((m for m in variants("dev", root) if m.startswith("DM")), key=rank)
    config = variants("dev", root)
    lock = {
        "engine": read_json(root / "dev/environment.json")["engine"]["identity_sha256"],
        "source_features": sha256(history / "feature-dataset/views.json"),
        "input_indices": {
            s: sha256(history / "inputs" / f"{s}.json") for s in ("dev", "holdout", "coverage")
        },
        "development": list(records),
        "gate": GATE,
        "comparison_sha256": sha256(dest / "comparisons.json"),
        "native_choice": native,
        "hybrid_choice": "DH02",
        "parameters": {"native": asdict(config[native]), "hybrid": asdict(config["DH02"])},
        "rule": "Native: new double edges, severe ROI count, small aligned HF correlation, small fixed HF amplitude. "
        "Hybrid: prespecified gated multiscale DH02; DH01 is its no-fine-band ablation.",
        "selection_scope": "Six development views only; no holdout tuning.",
    }
    path = root / "freeze.json"
    if path.is_file():
        old = read_json(path)
        if any(old[k] != v for k, v in lock.items()):
            raise ValueError("Frozen candidate differs; use a new study directory")
    else:
        write_json(path, {**lock, "frozen_at": timestamp()})
    print("frozen", native, "DH02", flush=True)


if __name__ == "__main__":
    main()
