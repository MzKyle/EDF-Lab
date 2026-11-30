"""Run resolution, operator and neighbor ablations on the oracle development windows."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.evaluation import ROI
from pollen_edf.focus_native import coarse_candidates, focus_peaks, score_stack, spatial_context
from pollen_edf.images import sha256
from pollen_edf.records import experiment_lock, read_json, write_json
from deconvolution_benchmark import write_csv
from detail_oracle import jobs, position, results


SAMPLE_NAMES = {3: "R01", 2: "R02", 1: "R03"}
NOISE_LEVEL = {"sml": 0.42, "tenengrad": 0.45, "dog": 0.24, "laplacian": 0.52,
               "brightfield": 0.20, "noise_high": 0.18}


def cases_from(root: Path, split: str = "dev") -> dict:
    return {view: {"input": str(path), "split": record["split"]}
            for view, (path, record) in results(root, "oracle").items() if record["split"] == split}


def window_data(path: Path, case: dict) -> np.ndarray:
    data = path / "stack.npy"
    if sha256(data) != case["stack_sha256"]:
        raise ValueError(f"Staged source data changed: {data}")
    return np.load(data, mmap_mode="r", allow_pickle=False)


def probes_for(scores: np.ndarray, case: dict, noise: float) -> list:
    p = focus_peaks(scores, noise, width=False)
    parent = ROI(**case["parent"])
    labels = cv2.resize(p.index, (parent.width, parent.height), interpolation=cv2.INTER_NEAREST)
    confidence = cv2.resize(p.confidence, (parent.width, parent.height))
    measures = []
    for probe in case["probes"]:
        roi = position(ROI(**probe["camera"]), parent)
        indices = roi.crop(labels)
        target = probe["source_sn"]
        sn = int(np.bincount(indices.ravel()).argmax()) + 1
        measures.append({"probe": probe["id"], "candidate_sn": target, "selected_sn": sn,
                         "sn_gap": abs(sn - target),
                         "median_pixel_gap": float(np.median(np.abs(indices.astype(np.int32) + 1 - target))),
                         "within_two_fraction": float(np.mean(np.abs(indices.astype(np.int32) + 1 - target) <= 2)),
                         "confidence": float(roi.crop(confidence).mean()), "confirmed": probe["confirmed"]})
    return measures


def evaluate_resolution(images: np.ndarray, case: dict, cfg: dict) -> dict:
    methods = {"R00": {"params": {"sampling": "archived auto exact", "old": True}, "elapsed_s": None,
                       "probes": [{"probe": p["id"], "candidate_sn": p["source_sn"], "selected_sn": p["current_sn"],
                                   "sn_gap": abs(p["current_sn"] - p["source_sn"]), "median_pixel_gap": None,
                                   "within_two_fraction": float(abs(p["current_sn"] - p["source_sn"]) <= 2),
                                   "confidence": p["confidence"], "confirmed": p["confirmed"]}
                                  for p in case["probes"]]}}
    fixed = cfg["fixed_operator"]
    coarse = fine = None
    for sampling, resolution in SAMPLE_NAMES.items():
        combinations = [(name, 1.0) for name in cfg["operators"]]
        combinations += [(fixed, factor) for factor in cfg["operator_scales"] if factor != 1]
        for operator, factor in combinations:
            begin = perf_counter()
            _, score = score_stack(images, operator, factor, sampling)
            key = resolution if (operator, factor) == (fixed, 1) else f"{resolution}-{operator}-{factor:g}"
            methods[key] = {"params": {"sampling": sampling, "operator": operator, "scale": factor},
                            "elapsed_s": perf_counter() - begin, "probes": probes_for(score, case, NOISE_LEVEL[operator])}
            if key == "R01":
                coarse = focus_peaks(score, NOISE_LEVEL[operator], width=False)
            if key == "R03":
                fine = score
    begin = perf_counter()
    half = cfg["coarse_half_width"]
    masked = coarse_candidates(fine, coarse, half)
    methods["R04"] = {"params": {"sampling": "3→1", "operator": fixed, "scale": 1.0, "half_width": half},
                      "elapsed_s": perf_counter() - begin, "probes": probes_for(masked, case, NOISE_LEVEL[fixed])}
    return methods


def evaluate_context(images: np.ndarray, case: dict, cfg: dict, lock: dict) -> dict:
    operator, factor = lock["operator"], lock["scale"]
    gray, scores = score_stack(images, operator, factor)
    sigma = cfg["context_sigma"]
    trials = {"C00": ("none", sigma, 0)}
    trials.update({f"C-fixed-{weight:g}": ("fixed", 24, weight) for weight in cfg["fixed_context_weights"]})
    trials.update({f"C-sigma-{radius}": ("fixed", radius, 0.30) for radius in cfg["context_radii"] if radius != 24})
    for mode in ("multiple", "edge", "adaptive"):
        trials[f"C-{mode}"] = (mode, sigma, 0.30)
    outputs = {}
    for name, (mode, radius, mass) in trials.items():
        begin = perf_counter()
        constrained = spatial_context(scores, gray, mode, radius, mass, NOISE_LEVEL[operator])
        outputs[name] = {"params": {"context": mode, "context_sigma": radius, "context_weight": mass},
                         "elapsed_s": perf_counter() - begin,
                         "probes": probes_for(constrained, case, NOISE_LEVEL[operator])}
    return outputs


def worker(request: Path) -> None:
    spec = read_json(request)
    phase, path = spec["phase"], Path(spec["input"])
    cv2.setNumThreads(spec["threads"])
    cv2.ocl.setUseOpenCL(False)
    results_in = read_json(path / "result.json")
    all_cases = {}
    for name, case in results_in["cases"].items():
        print(f"{spec['view']} · {phase} · {name}", flush=True)
        images = window_data(path / name, case)
        if phase == "resolution-ablation":
            methods = evaluate_resolution(images, case, spec["ablation"])
        else:
            methods = evaluate_context(images, case, spec["ablation"], spec["focus_lock"])
        all_cases[name] = {"methods": methods, "tags": case["tags"], "region": case["region"]}
        del images
    write_json(request.parent / "result.json", {"view": spec["view"], "cases": all_cases})


def overall(rows: list[dict]) -> dict:
    errors = np.asarray([r["sn_gap"] for r in rows], dtype=np.float64)
    fractional = [r["within_two_fraction"] for r in rows]
    return {"probes": len(rows), "median_sn_gap": float(np.median(errors)),
            "p10_sn_gap": float(np.percentile(errors, 10)), "p90_sn_gap": float(np.percentile(errors, 90)),
            "mean_sn_gap": float(errors.mean()), "within_two": float(np.mean(errors <= 2)),
            "mean_pixel_within_two": float(np.mean(fractional))}


def summarize(root: Path, phase: str) -> dict:
    rows = []
    groups = {}
    parameters = {}
    for view, (_, record) in results(root, phase).items():
        for roi, item in record["cases"].items():
            for method, entry in item["methods"].items():
                parameters[method] = entry["params"]
                for p in entry["probes"]:
                    rows.append({"view": view, "roi": roi, "region": item["region"], "method": method, **p})
                if item["region"] != "quiet":
                    groups.setdefault(method, []).extend(entry["probes"])
    write_csv(root / phase / "probes.csv", rows)
    summary = {key: {"params": parameters[key], **overall(values),
                     "small": overall([r for r in rows if r["region"] == "small" and r["method"] == key])}
               for key, values in groups.items() if values}
    write_json(root / phase / "summary.json", summary)
    return summary


def best_focus(summary: dict, sampling: int) -> str:
    def key(name):
        s = summary[name]
        return (0.65 * s["mean_sn_gap"] + 0.35 * s["small"]["mean_sn_gap"],
                -s["within_two"], abs(s["params"]["scale"] - 1), name)

    return min((name for name, s in summary.items() if s["params"].get("sampling") == sampling), key=key)


def best_context(summary: dict) -> str:
    # Keep the least invasive option at equal observed agreement.
    return min(summary, key=lambda name: (0.65 * summary[name]["mean_sn_gap"] +
                                          0.35 * summary[name]["small"]["mean_sn_gap"],
                                          -summary[name]["within_two"], summary[name]["params"]["context_weight"], name))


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
        parser.error("Pass the completed diagnostic study path.")
    root = args.root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    plan = read_json(root / "manifest.json")
    dev = cases_from(root)
    expected = {key for key, row in plan["views"].items() if row["split"] == "dev"}
    if set(dev) != expected:
        raise ValueError("Complete the diagnostic stage before tuning focus.")
    base = {"threads": config["threads"], "ablation": config["focus_ablation"],
            "implementation": sha256(Path(__file__)),
            "operator_source": sha256(Path(sys.modules["pollen_edf.focus_native"].__file__))}
    with experiment_lock(root):
        jobs(root, "resolution-ablation", dev, Path(__file__).resolve(), {**base, "phase": "resolution-ablation"},
             config["timeout_s"])
        summary = summarize(root, "resolution-ablation")
        tuned = {SAMPLE_NAMES[scale]: best_focus(summary, scale) for scale in (3, 2, 1)}
        focus = summary[tuned["R03"]]["params"]
        jobs(root, "context-ablation", dev, Path(__file__).resolve(),
             {**base, "phase": "context-ablation", "focus_lock": focus}, config["timeout_s"])
        contexts = summarize(root, "context-ablation")
        winner = best_context(contexts)
        write_json(root / "focus-lock.json", {"tuned_by_grid": tuned, "resolution": tuned["R03"],
                                              "context_variant": winner, "provenance": "development probes only",
                                              "params": {**focus, **contexts[winner]["params"]},
                                              "script_sha256": base["implementation"],
                                              "operator_sha256": base["operator_source"]})


if __name__ == "__main__":
    main()
