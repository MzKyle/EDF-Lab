"""Measure whole-field and historical ROI results against identical source anchors."""
from __future__ import annotations

import argparse
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import load_dataset
from pollen_edf.detail_preserve import DetailOptions, assemble_tile, responses
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image, sha256
from pollen_edf.records import experiment_lock, read_json, write_json
from pollen_edf.deconvolution import restore
from deconvolution_benchmark import psf_options, quantize, read_source, shifted, study_references, unit, write_csv
from detail_benchmark import window_data
from detail_full import DETAIL, checked_lock
from detail_fusion_trial import flatten
from detail_measure import measurement, paired, rim_profile
from detail_oracle import jobs, make_cases, position, results
from v02_measure import png


COMPARISONS = {"D00": "Helicon B", "D01": "Brightfield-Context", "D02": "E04 Wiener",
               "D03": "E08 registered layer Wiener", "D04": DETAIL, "D05": "DetailPreserve + matched Wiener",
               "D06": "DetailPreserve + contribution-masked layer Wiener", "D07": "Helicon B + matched Wiener",
               "E06": "Prior regularized RL"}


def engine_outputs(root: Path, split: str) -> dict:
    directory = Path(read_json(root / "full-resolution" / split / "engine-run.json")["path"])
    data = read_json(directory / "manifest.json")
    records = {}
    for task in data["tasks"]:
        if task["preset"] == DETAIL and task["status"] == "success":
            attempt = task["attempts"][-1]
            file = directory / attempt["output"]
            if sha256(file) != attempt["files"]["fused.png"]["sha256"]:
                raise ValueError(f"DetailPreserve engine output changed: {file}")
            records[task["xy"]] = {"path": str(file), "sha256": attempt["files"]["fused.png"]["sha256"],
                                   "elapsed_s": attempt["elapsed_s"], "peak_rss_bytes": attempt["peak_rss_bytes"],
                                   "log": str(directory / attempt["log"]), "manifest": str(directory / "manifest.json"),
                                   "stages": read_json(file.with_name("stages.json"))}
    return records


def past_run(previous: Path, stage: str, view: str) -> tuple[Path, dict] | None:
    files = sorted((previous / stage / view).glob("attempt-*/result.json"))
    if not files:
        return None
    latest = files[-1]
    meta = read_json(latest.with_name("run.json"))
    if meta["status"] != "success" or meta["result_sha256"] != sha256(latest):
        raise ValueError(f"Previous study result is unavailable or changed: {latest}")
    return latest.parent, read_json(latest)


def old_patches(old: tuple | None, key: str, method: str, camera: ROI) -> np.ndarray | None:
    if old is None:
        return None
    folder, record = old
    section = record["cases"].get(f"{key}-512")
    if not section or method not in section["methods"]:
        return None
    info = section["methods"][method]
    relative = position(camera, ROI(**section["camera"]))
    path = folder / f"{key}-512" / info["file"]
    if sha256(path) != info["sha256"]:
        raise ValueError(f"Historical ROI PNG changed: {path}")
    image = read_image(path)
    return relative.crop(image) if relative.fits(*image.shape[1::-1]) else None


def roi_inputs(root: Path, history: Path, split: str, stack, config: dict) -> tuple[dict, dict]:
    oracle = root / "oracle" / stack.id
    available = sorted(oracle.glob("attempt-*/result.json"))
    if available:
        selected = available[-1]
        execution = read_json(selected.with_name("run.json"))
        if execution.get("status") != "success" or sha256(selected) != execution.get("result_sha256"):
            raise ValueError(f"Diagnostic result changed: {selected}.")
        record = read_json(selected)
        return record["cases"], {name: available[-1].parent / name for name in record["cases"]}
    old_raw = read_json(history / f"{split}-lighting-rois.json")[stack.id]
    if old_raw["hashes"] != [f.expected_sha256 for f in stack.frames]:
        raise ValueError(f"Fixed source anchor input hashes differ for {stack.id}.")
    spec = make_cases(stack.id, old_raw, config, special=False)
    for case in spec.values():
        for p in case["probes"]:
            p.update(source_sn=p["sn"], confirmed=False)
    return spec, {}


def source_windows(stack, cases: dict, existing: dict) -> dict:
    if existing:
        return {name: window_data(existing[name], case) for name, case in cases.items()}
    parents = {name: ROI(**case["parent"]) for name, case in cases.items()}
    images = {name: np.empty((len(stack.frames), roi.height, roi.width, 3), np.uint8)
              for name, roi in parents.items()}
    for i, frame in enumerate(stack.frames):
        image = read_source(frame)
        for name, roi in parents.items():
            images[name][i] = roi.crop(image)
    return images


def worker(request: Path) -> None:
    spec = read_json(request)
    root, phase, split, view = Path(spec["root"]), spec["phase"], spec["split"], spec["view"]
    frozen, config = spec["frozen"], spec["config"]
    opts = DetailOptions(**frozen["params"])
    study = read_json(root / "manifest.json")
    history = root if split == "independent" else Path(study["history"])
    previous = Path(study["restoration"])
    cv2.setNumThreads(config["threads"])
    cv2.ocl.setUseOpenCL(False)
    dataset = load_dataset(root / "inputs" / f"{split}.json")
    stack, = (x for x in dataset.stacks if x.id == view)
    refs = study_references(history, split, stack)
    mapping = read_json(history / f"{split}-lighting-metrics.json")[view]["Helicon-B"]["regions"]
    cases, staged = roi_inputs(root, history, split, stack, config)
    prior_guide = None
    if phase == "regression-comparison" and opts.legacy_prior:
        if staged:
            windows = source_windows(stack, cases, staged)
            load = lambda i: read_source(stack.frames[i])
        else:
            parents = {name: ROI(**case["parent"]) for name, case in cases.items()}
            windows = {name: np.empty((len(stack.frames), roi.height, roi.width, 3), np.uint8)
                       for name, roi in parents.items()}

            def load(i):
                frame = read_source(stack.frames[i])
                for name, roi in parents.items():
                    windows[name][i] = roi.crop(frame)
                return frame

        prior_guide = LegacyPrior.build(load, tuple(stack.metadata["source_size"]), len(stack.frames), lambda _: None)
    else:
        windows = source_windows(stack, cases, staged)
    models = {"D00": refs["E00"], "D01": refs["E01"]}
    if spec.get("engine"):
        models["D04"] = spec["engine"]
    native = {key: read_image(Path(info["path"])) for key, info in models.items()}
    prior = past_run(previous, "matrix" if split == "dev" else "validate", view) if split != "independent" else None
    prior_whole = past_run(previous, "full", view) if split != "independent" else None
    if prior_whole:
        ref = prior_whole[1]["full"]["E08"]
        if sha256(Path(ref["path"])) != ref["sha256"]:
            raise ValueError("Historical E08 full image changed.")
        native["D03"] = read_image(Path(ref["path"]))
        models["D03"] = ref
    out = request.parent
    frozen_e04 = read_json(previous / "development-lock.json")["parameters"]["E04"]
    psf, restoration = psf_options(read_json(previous / "study.json")["config"], "E04", frozen_e04)
    if phase in {"restoration", "independent-comparison"}:
        post_keys = (("D01", "D02"), ("D04", "D05"), ("D00", "D07"))
    elif phase == "full-comparison":
        post_keys = (("D01", "D02"),)
    else:
        post_keys = ()
    for original, method in post_keys:
        print(f"{view} · {method} fixed Wiener full field", flush=True)
        begin = perf_counter()
        native[method] = quantize(restore(unit(native[original]), psf, restoration))
        path = out / f"{method}.png"
        png(path, native[method])
        models[method] = {"path": str(path), "sha256": sha256(path), "elapsed_s": perf_counter() - begin,
                          "matched_wiener": frozen_e04, "source": original}
    if phase in {"full-comparison", "independent-comparison", "restoration"}:
        for method, image in native.items():
            w = min(800, image.shape[1])
            png(out / f"{method}-field.png", cv2.resize(image, (w, round(w * image.shape[0] / image.shape[1])),
                                                        interpolation=cv2.INTER_AREA))
            models[method]["preview"] = f"{method}-field.png"
            models[method]["size"] = list(image.shape[1::-1])
    output = {}
    for name, case in cases.items():
        print(f"{view} · {phase} · {name}", flush=True)
        local = out / name
        local.mkdir()
        region = case["region"]
        stack_roi = windows[name]
        camera, parent = ROI(**case["camera"]), ROI(**case["parent"])
        core = position(camera, parent)
        evidence = measurement(stack_roi, case)
        old = mapping.get(region, {})
        offset = [b-a for a, b in zip(old.get("camera_xy", [0, 0]), old.get("output_xy", [0, 0]))]
        helicon = shifted(camera, offset)
        methods = {}

        def record(method, patch, *, usable=True, scope="full_field", elapsed=None):
            file = local / f"{method}.png"
            png(file, patch)
            item = evidence.evaluate(patch) if usable else {}
            if name == "rim":
                item["edge"] = rim_profile(patch, case["camera"])
            methods[method] = {**item, "file": file.name, "sha256": sha256(file), "matched": usable,
                               "scope": scope, "elapsed_s": elapsed}

        record("source", core.crop(stack_roi[case["overview_sn"] - 1]), scope="source_plane")
        for method, image in native.items():
            is_helicon = method in {"D00", "D07"}
            area = helicon if is_helicon else camera
            if area.fits(*image.shape[1::-1]):
                record(method, area.crop(image), usable=not is_helicon or old.get("usable", False))
        for old_id, new_id in (("E04", "D02"), ("E08", "D03"), ("E06", "E06")):
            if new_id not in methods:
                patch = old_patches(prior, region, old_id, camera)
                if patch is not None:
                    record(new_id, patch, scope="historic_padded_roi")
        candidate = None
        if "D04" not in methods:
            started = perf_counter()
            data = responses(stack_roi, opts, optical=True)
            candidate, maps, _ = assemble_tile(stack_roi, data, opts, diagnostics=True,
                                                prior=prior_guide.at(parent) if prior_guide else None)
            record("D04", core.crop(candidate), elapsed=perf_counter() - started, scope="padded_roi")
            del data
            for key in ("focus-index.png", "focus-confidence.png", "effective-layer-count.png"):
                png(local / key, core.crop(maps[key]))
        if phase == "regression-comparison":
            matched_hel = helicon.fits(*native["D00"].shape[1::-1])
            if matched_hel:
                hparent = shifted(parent, offset)
                if hparent.fits(*native["D00"].shape[1::-1]):
                    h = core.crop(quantize(restore(unit(hparent.crop(native["D00"])), psf, restoration)))
                    record("D07", h, usable=old.get("usable", False), scope="padded_roi")
            if frozen["development_pass"]:
                # Apply equal padded support to the new fusion for the restoration comparison.
                restored = core.crop(quantize(restore(unit(candidate), psf, restoration)))
                record("D05", restored, scope="padded_roi")
        output[name] = {"camera": case["camera"], "region": region, "methods": methods, "tags": case["tags"],
                        "hel_offset": offset, "helicon_match": old.get("usable", False)}
    write_json(out / "result.json", {"view": view, "split": split, "frames": len(stack.frames),
                                     "full": models, "cases": output})


def summarize(root: Path, phase: str) -> dict:
    runs = results(root, phase)
    rows = flatten(runs)
    for row in rows:
        row["split"] = runs[row["view"]][1]["split"]
        row["capture"] = "_".join(row["view"].split("_")[:2])
        row["scope"] = runs[row["view"]][1]["cases"][row["roi"]]["methods"][row["method"]]["scope"]
    write_csv(root / phase / "metrics.csv", rows)
    tests = (("wall", "aligned", True), ("wall", "fixed", True), ("wall", "transfer_error", False),
             ("small", "aligned", True), ("small", "fixed", True), ("small", "transfer", True),
             ("small", "transfer_error", False), ("quiet", "quiet_rms", False),
             ("quiet", "near_white", False), ("wall", "local_dark_threshold_iou", True))
    pairs = (("D04", "D01"), ("D04", "D00"), ("D04", "D02"), ("D04", "D03"), ("D05", "D04"),
             ("D05", "D07"), ("D07", "D00"), ("D05", "D00"), ("D05", "D02"))
    by_scope = {"all": rows}
    for first in ("split", "capture"):
        for key in sorted({row[first] for row in rows}):
            by_scope[key] = [row for row in rows if row[first] == key]
    output = {}
    for group, values in by_scope.items():
        output[group] = {}
        for a, b in pairs:
            strict = values
            if phase in {"full-comparison", "restoration"} and "D03" in (a, b):
                strict = [row for row in values if row["scope"] == "full_field"]
            output[group][f"{a}-{b}"] = {f"{region}.{metric}": paired(strict, a, b, region, metric, higher)
                                        for region, metric, higher in tests}
    write_json(root / phase / "paired.json", output)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", nargs="?", choices=("full", "regression", "restoration", "independent"))
    parser.add_argument("root", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/detail-preserve.yaml"))
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return
    if args.root is None or args.phase is None:
        parser.error("Pass an output directory and comparison phase.")
    root = args.root.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    frozen = checked_lock(root)
    if args.phase == "restoration" and not frozen["development_pass"]:
        raise ValueError("The independent fusion candidate did not pass development. See frozen.json.")
    phase = args.phase if args.phase == "restoration" else f"{args.phase}-comparison"
    splits = ("independent",) if args.phase == "independent" else ("holdout",) if args.phase == "regression" else ("dev", "holdout")
    work = {}
    for split in splits:
        if args.phase == "regression":
            work.update({s.id: {"split": split} for s in load_dataset(root / "inputs" / f"{split}.json").stacks})
        else:
            work.update({name: {"split": split, "engine": record} for name, record in engine_outputs(root, split).items()})
    with experiment_lock(root):
        jobs(root, phase, work, Path(__file__).resolve(), {"root": str(root), "phase": phase, "frozen": frozen,
                                                          "config": config}, config["timeout_s"])
        summarize(root, phase)


if __name__ == "__main__":
    main()
