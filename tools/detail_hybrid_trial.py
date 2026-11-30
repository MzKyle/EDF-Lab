"""Test only the local, source-supported frequency and glare corrections."""
from __future__ import annotations

import argparse
import sys
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import load_dataset
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_preserve import DetailOptions, assemble_tile, responses
from pollen_edf.evaluation import ROI
from pollen_edf.images import sha256
from pollen_edf.records import experiment_lock, read_json, write_json
from deconvolution_benchmark import read_source, write_csv
from detail_benchmark import NOISE_LEVEL, cases_from, window_data
from detail_fusion_trial import flatten, score_methods
from detail_measure import measurement, rim_profile
from detail_oracle import describe_weights, jobs, position, results
from v02_measure import png


VARIANTS = {
    "H00": {"detail_mix": 0.0},
    "H01": {"detail_mix": 1.0},
    "H02": {"detail_mix": 0.0, "reliability": "reversal"},
    "H03": {"detail_mix": 1.0, "reliability": "reversal"},
    "H04": {"detail_mix": 1.0, "reliability": "reversal", "native_mix": 0.25},
    "H05": {"detail_mix": 1.0, "reliability": "reversal", "glare_mix": 2.2},
}
REFINEMENTS = {key: {**VARIANTS["H05"], **overrides} for key, overrides in (
    ("H05", {}), ("H06", {"detail_confidence_span": .28}), ("H07", {"detail_confidence_span": .18}),
    ("H08", {"detail_confidence_span": .24, "native_mix": .18}),
)}


def worker(request: Path) -> None:
    spec = read_json(request)
    root = Path(spec["root"])
    cv2.setNumThreads(spec["threads"])
    cv2.ocl.setUseOpenCL(False)
    dataset = load_dataset(root / "inputs" / f"{spec['split']}.json")
    stack, = (x for x in dataset.stacks if x.id == spec["view"])
    source = Path(spec["input"])
    cases = read_json(source / "result.json")["cases"]
    raw = results(root, "weight-ablation")[stack.id][1]["cases"]
    size = tuple(stack.metadata["source_size"])
    prior = LegacyPrior.build(lambda i: read_source(stack.frames[i]), size, len(stack.frames), lambda _: None)
    options = DetailOptions(**spec["params"])
    output = {}
    for name, case in cases.items():
        print(f"{stack.id} · supported band corrections · {name}", flush=True)
        path = request.parent / name
        path.mkdir()
        images = window_data(source / name, case)
        parent, camera = ROI(**case["parent"]), ROI(**case["camera"])
        core = position(camera, parent)
        guide = prior.at(parent)
        probes = {p["id"]: position(ROI(**p["camera"]), parent) for p in case["probes"]}
        response = responses(images, options, fine=True, optical=True)
        measure = measurement(images, case)
        methods = {key: value for key, value in raw[name]["methods"].items() if key in {"O00","O04","O06","L01"}}
        for method, values in spec["variants"].items():
            opts = replace(options, **values)
            begin = perf_counter()
            image, maps, trace = assemble_tile(images, response, opts, diagnostics=True, prior=guide, probes=probes)
            sample = core.crop(image)
            row = {**measure.evaluate(sample), "elapsed_s": perf_counter() - begin, "params": asdict(opts),
                   "probe_weights": trace, "file": f"{method}.png"}
            if name == "rim":
                row["edge"] = rim_profile(sample, case["camera"])
            if name in {"rim", "reversal"}:
                for file in ("focus-index.png", "saturation-risk.png", "effective-layer-count.png"):
                    png(path / f"{method}-{file}", core.crop(maps[file]))
                if trace.get("target"):
                    p = next(probe for probe in case["probes"] if probe["id"] == "target")
                    row["target_band_stats"] = [describe_weights([f[b] for f in trace["target"]], p["source_sn"])
                                                for b in range(len(trace["target"][0]))]
            png(path / row["file"], sample)
            row["sha256"] = sha256(path / row["file"])
            methods[method] = row
        output[name] = {"region": case["region"], "camera": case["camera"], "tags": case["tags"], "methods": methods}
    write_json(request.parent / "result.json", {"view": stack.id, "split": spec["split"], "cases": output,
                                               "old_score_scale": prior.score_scale})


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/detail-preserve.yaml"))
    parser.add_argument("--refine", action="store_true", help="Confirm the evidence-driven detail-confidence ablation.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.root is None:
        parser.error("Pass the diagnostic study path.")
    root = args.root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    previous = read_json(root / "frozen.json")
    variants = REFINEMENTS if args.refine else VARIANTS
    phase = "confidence-ablation" if args.refine else "multiband"
    params = dict(read_json(root / "focus-lock.json")["params"])
    params.pop("sampling")
    params.update(config["candidate"], noise=NOISE_LEVEL[params["operator"]],
                  legacy_prior=True, fusion="multiband", high_power=2, independent_fine=True)
    names = ("detail_preserve", "detail_hybrid", "focus_native", "pollen_algorithm", "pollen_brightfield")
    sources = [Path(sys.modules[f"pollen_edf.{key}"].__file__) for key in names] + [Path(__file__)]
    fingerprint = {p.name: sha256(p) for p in sources}
    with experiment_lock(root):
        jobs(root, phase, cases_from(root), Path(__file__).resolve(),
             {"root": str(root), "threads": config["threads"], "params": params,
              "source_sha256": fingerprint, "variants": variants},
             config["timeout_s"])
        runs = results(root, phase)
        rows = flatten(runs)
        scores = score_methods(rows, config["development_gate"], runs, variants)
        winner = max((key for key in variants if key not in {"H00", "H01"}),
                     key=lambda key: (scores[key]["passed"], scores[key]["rank_score"]))
        write_csv(root / phase / "metrics.csv", rows)
        write_json(root / phase / "summary.json", scores)
        lock = {"candidate": winner, "development_pass": scores[winner]["passed"],
                "params": asdict(DetailOptions(**(params | variants[winner]))), "ablation_phase": phase,
                "source_sha256": fingerprint, "thresholds": config["development_gate"],
                "native_only_gate_pass": previous["development_pass"],
                "input_index_sha256": read_json(root / "manifest.json")["input_indices_sha256"]}
        save = root / ("detail-lock-refined.json" if args.refine else "detail-lock.json")
        if save.is_file() and read_json(save) != lock:
            raise ValueError("The chosen DetailPreserve freeze already exists with different parameters.")
        write_json(save, lock)
        print(f"DetailPreserve freeze {winner}, gate {lock['development_pass']}", flush=True)


if __name__ == "__main__":
    main()
