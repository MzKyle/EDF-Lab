"""Ablate axial and frequency weights on camera-aligned development crops."""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.detail_preserve import DetailOptions, assemble_tile, responses
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import trials_for
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_algorithm import render_fusion, select_focus
from pollen_edf.records import experiment_lock, read_json, write_json
from deconvolution_benchmark import write_csv
from detail_benchmark import NOISE_LEVEL, cases_from, window_data
from detail_measure import measurement, paired, rim_profile
from detail_oracle import BASE, describe_weights, jobs, position, results
from lighting_detail_trial import render_detail
from v02_measure import png


VARIANTS = {
    "W00": {"fusion": "hard"}, "W01": {"fusion": "direct"}, "W02": {},
    "W03": {"axial": "narrow"}, "W04": {"axial": "width"}, "W05": {"axial": "top3"},
    "W06": {"axial": "peaks"}, "W07": {"axial": "conservative"},
    "B01": {"fusion": "multiband", "high_power": 2, "mid_power": 1},
    "B02": {"fusion": "multiband", "high_power": 4, "mid_power": 1.5},
    "B03": {"fusion": "multiband", "high_power": 8, "mid_power": 2},
    "B04": {"fusion": "multiband", "high_power": 4, "mid_power": 1.5, "adaptive_bands": True},
    "B05": {"fusion": "multiband", "high_power": 4, "mid_power": 1.5, "adaptive_bands": True, "independent_fine": True},
    "G00": {"reliability": "clip"}, "G01": {"reliability": "reversal"},
    "G02": {"fusion": "multiband", "high_power": 2, "mid_power": 1, "reliability": "reversal"},
    "G03": {"fusion": "multiband", "high_power": 4, "mid_power": 1.5, "adaptive_bands": True, "reliability": "reversal"},
    "G04": {"fusion": "multiband", "high_power": 4, "mid_power": 1.5, "adaptive_bands": True,
            "independent_fine": True, "reliability": "reversal"},
    "G05": {"fusion": "multiband", "high_power": 4, "mid_power": 1.5, "adaptive_bands": True,
            "axial": "width", "reliability": "reversal"},
}


def run_case(path: Path, prior: Path, case: dict, spec: dict, name: str) -> dict:
    path.mkdir()
    images = window_data(prior, case)
    parent, camera = ROI(**case["parent"]), ROI(**case["camera"])
    core = position(camera, parent)
    probes = {a["id"]: position(ROI(**a["camera"]), parent) for a in case["probes"]}
    evidence = measurement(images, case)
    methods = {}

    def record(method, output, *, elapsed=None, params=None, trace=None, maps=None):
        data = evidence.evaluate(output) if method != "O06" or case["match_helicon"] else {}
        out = path / f"{method}.png"
        png(out, output)
        pk = {**data, "file": out.name, "sha256": sha256(out), "elapsed_s": elapsed, "params": params}
        if name == "rim" or "moving_edge" in case["tags"]:
            pk["edge"] = rim_profile(output, case["camera"])
        if trace is not None:
            pk["probe_weights"] = trace
            target = next((a for a in case["probes"] if a["target"]), None)
            if target is not None and trace.get("target"):
                pk["target_band_stats"] = [describe_weights([row[k] for row in trace["target"]], target["source_sn"])
                                           for k in range(len(trace["target"][0]))]
        if maps:
            pk["focus_probes"] = {}
            for a in case["probes"]:
                box = position(ROI(**a["camera"]), parent)
                ids = box.crop(maps["focus-index.png"])
                pk["focus_probes"][a["id"]] = {"selected_sn": int(np.bincount(ids.ravel()).argmax()),
                                               "candidate_sn": a["source_sn"],
                                               "abs_sn_gap_median": float(np.median(np.abs(ids.astype(np.int32) - a["source_sn"]))),
                                               "confidence": float(box.crop(maps["focus-confidence.png"]).mean() / 255)}
            if name in ("reversal", "rim"):
                for key in ("focus-index.png", "saturation-risk.png", "effective-layer-count.png"):
                    png(path / f"{method}-{key}", core.crop(maps[key]))
        methods[method] = pk

    for method in case["methods"]:
        record(method, read_image(prior / f"{method}.png"))
    current = replace(trials_for([BASE])[0].options, score_scale=spec["old_scale"])
    size = parent.width, parent.height
    selected = select_focus(images.__getitem__, size, len(images), current, lambda _: None)
    record("L00", core.crop(render_fusion(images.__getitem__, size, len(images), selected, current, lambda _: None)))
    record("L01", core.crop(render_detail(images, selected, size, current.pyramid_levels)))
    base = DetailOptions(**spec["params"])
    evidence_volume = responses(images, base, fine=True, optical=True)
    for key, change in VARIANTS.items():
        opts = replace(base, **change)
        started = perf_counter()
        output, maps, trace = assemble_tile(images, evidence_volume, opts, diagnostics=opts.fusion != "hard",
                                            probes=probes)
        record(key, core.crop(output), elapsed=perf_counter() - started, params=asdict(opts), trace=trace, maps=maps)
    return {"region": case["region"], "camera": case["camera"], "tags": case["tags"], "methods": methods}


def worker(path: Path) -> None:
    spec = read_json(path)
    cv2.ocl.setUseOpenCL(False)
    cv2.setNumThreads(spec["threads"])
    prior = Path(spec["input"])
    base = read_json(prior / "result.json")
    spec["old_scale"] = base["old_score_grid"]["effective_scale"]
    rows = {}
    for name, case in base["cases"].items():
        print(f"{spec['view']} · weight and frequency ablation · {name}", flush=True)
        rows[name] = run_case(path.parent / name, prior / name, case, spec, name)
    write_json(path.parent / "result.json", {"view": spec["view"], "split": base["split"], "cases": rows})


def flatten(runs: dict) -> list[dict]:
    result = []
    for view, (_, record) in runs.items():
        for name, case in record["cases"].items():
            for method, row in case["methods"].items():
                result.append({"view": view, "roi": name, "region": case["region"], "method": method,
                               **{key: value for key, value in row.items() if isinstance(value, (int, float)) or value is None},
                               "target_luma": (row.get("target") or {}).get("luma")})
    return result


def score_methods(rows: list, gate: dict, runs: dict, candidates=VARIANTS) -> dict:
    target = next(record["cases"]["reversal"]["methods"] for _, record in runs.values() if "reversal" in record["cases"])
    rim = next(record["cases"]["rim"]["methods"] for _, record in runs.values() if "rim" in record["cases"])
    scores = {}
    for key in candidates:
        wall = paired(rows, key, "O04", "wall", "aligned", True)
        small = paired(rows, key, "O04", "small", "transfer_error", False)
        quiet = paired(rows, key, "O04", "quiet", "quiet_rms", False)
        bright = paired(rows, key, "O04", "quiet", "near_white", False)
        observed = target[key]["target"]["luma"]
        source = target["O00"]["target"]["luma"]
        previous = target["O04"]["target"]["luma"]
        close = abs(previous - source) - abs(observed - source)
        why = []
        if wall.get("median", -1) < -gate["wall_correlation_loss"]:
            why.append("wall alignment")
        if small.get("median", -1) < gate["small_transfer_improvement"]:
            why.append("small detail transfer")
        if quiet.get("median", -1) < -gate["quiet_increase"]:
            why.append("background")
        if close < gate["reversal_improvement"]:
            why.append("bright defocus")
        if bright.get("worst_delta", -1) < -gate["max_white_increase"]:
            why.append("near-white excursion")
        if len(rim[key]["edge"]["distinct_valleys"]) > max(1, len(rim["O04"]["edge"]["distinct_valleys"])):
            why.append("short-stack rim valleys")
        score = (2 * wall.get("median", -1) + small.get("median", -1) + .12 * close / 80
                 + 0.35 * min(quiet.get("median", -1), 0))
        scores[key] = {"wall": wall, "small": small, "quiet": quiet, "near_white": bright, "reversal_luma": observed,
                       "reversal_source_error_decrease": close, "rim": rim[key]["edge"], "passed": not why,
                       "gate_failures": why, "rank_score": score}
    return scores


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
        parser.error("Pass the completed focus study path.")
    root = args.root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    focus = read_json(root / "focus-lock.json")
    params = dict(focus["params"])
    params.pop("sampling")
    params.update(config["candidate"], noise=NOISE_LEVEL[params["operator"]])
    source = Path(sys.modules["pollen_edf.detail_preserve"].__file__)
    fingerprints = {p.name: sha256(p) for p in (source, Path(__file__),
                                                Path(sys.modules["pollen_edf.focus_native"].__file__))}
    with experiment_lock(root):
        jobs(root, "weight-ablation", cases_from(root), Path(__file__).resolve(),
             {"threads": config["threads"], "params": params, "fingerprints": fingerprints}, config["timeout_s"])
        runs = results(root, "weight-ablation")
        rows = flatten(runs)
        write_csv(root / "weight-ablation" / "metrics.csv", rows)
        scores = score_methods(rows, config["development_gate"], runs)
        write_json(root / "weight-ablation" / "summary.json", scores)
        eligible = [key for key in VARIANTS if key != "W00"]
        winner = max(eligible, key=lambda k: (scores[k]["passed"], scores[k]["rank_score"]))
        write_json(root / "frozen.json", {"candidate": winner, "development_pass": scores[winner]["passed"],
                                          "params": asdict(DetailOptions(**(params | VARIANTS[winner]))),
                                          "focus_lock_sha256": sha256(root / "focus-lock.json"),
                                          "source_sha256": fingerprints, "thresholds": config["development_gate"],
                                          "rule": "Pass the recorded wall, small, background, glare and rim checks before ranking."})
        print(f"locked {winner}: {scores[winner]['passed']}", flush=True)


if __name__ == "__main__":
    main()
