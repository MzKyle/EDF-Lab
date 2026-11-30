"""Replay baseline focus weights and record original-plane evidence on the same camera ROIs."""
from __future__ import annotations

import argparse
import shutil
import sys
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import yaml

from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output, trials_for
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_algorithm import _gaussian_pyramid, focus_score, select_focus
from pollen_edf.pollen_brightfield import brightfield_score
from pollen_edf.process_runner import run_process
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json
from deconvolution_benchmark import psf_options, quantize, read_source, shifted, study_references, unit, write_csv
from deconvolution_measure import band
from pollen_edf.deconvolution import restore
from v02_measure import ROI_SIZE, png


BASE = "PollenEDF-Brightfield-Context"
STAGES = ("O00", "O01", "O02", "O03", "O04", "O05", "O06", "O07")
REGION_TAGS = {"wall": ["wall_texture", "contour", "inspect_overlap_or_aperture"],
               "small": ["small_particle", "local_contrast"], "quiet": ["background_control", "gap"]}


def position(crop: ROI, origin: ROI) -> ROI:
    return shifted(crop, (-origin.x, -origin.y))


def bounded(x: int, y: int, side: int, size: tuple[int, int]) -> ROI:
    return ROI(max(0, min(x - side // 2, size[0] - side)),
               max(0, min(y - side // 2, size[1] - side)), side, side)


def expanded(roi: ROI, size: tuple[int, int], halo: int, grid: int = 8) -> ROI:
    x, y = max(0, (roi.x - halo) // grid * grid), max(0, (roi.y - halo) // grid * grid)
    right = min(size[0], ((roi.x + roi.width + halo + grid - 1) // grid) * grid)
    bottom = min(size[1], ((roi.y + roi.height + halo + grid - 1) // grid) * grid)
    return ROI(x, y, right - x, bottom - y)


def make_cases(view_id: str, raw: dict, config: dict, *, special: bool = True) -> dict:
    settings = config["oracle"]
    entries = [{"id": region, "region": region, "tags": REGION_TAGS[region]} for region in raw["regions"]]
    if special:
        entries += [case for case in settings["special"] if case["view"] == view_id]
    size = tuple(raw["meta"]["source_size"])
    results = {}
    for row in entries:
        kind = row["region"]
        example = raw["regions"][kind]
        x, y = example["xy"]
        centre = row.get("centre", (x + ROI_SIZE[0] // 2, y + ROI_SIZE[1] // 2))
        roi = bounded(*centre, settings["side"], size)
        parent = expanded(roi, size, settings["context"])
        tags = list(row["tags"])
        if example["white_fraction_every_layer"] >= 0.10:
            tags.append("persistent_near_white")
        if any(a["at_endpoint"] for a in example["anchors"]):
            tags.append("endpoint_focus_candidate")
        anchors = []
        if "probe" in row:
            anchors.append({"id": "target", "camera": asdict(ROI(*row["probe"])), "sn": row["sn"],
                            "basis": "documented raw-plane structure in 2026-11-27 study", "target": True})
        ordered = sorted(example["anchors"], key=lambda a: a["peak"], reverse=True)
        for anchor in ordered:
            ax, ay = anchor["centre"]
            sample = ROI(x + ax - 24, y + ay - 24, 48, 48)
            relative = position(sample, roi)
            if not relative.fits(roi.width, roi.height):
                continue
            if len(anchors) < 3 and any(abs(anchor["plane"] + 1 - a["sn"]) < 2 for a in anchors):
                continue
            anchors.append({"id": f'anchor-{anchor["index"]}', "camera": asdict(sample), "sn": anchor["plane"] + 1,
                            "basis": "prior source-only local structure anchor", "target": False})
            if len(anchors) >= settings["anchors_per_window"]:
                break
        display = anchors[0]["sn"] if anchors else example["best"]["sn"]
        results[row["id"]] = {"region": kind, "camera": asdict(roi), "parent": asdict(parent), "probes": anchors,
                              "tags": tags, "overview_sn": display}
    return results


def prepare(root: Path, history: Path, config: dict) -> dict:
    if root.is_relative_to(history):
        raise ValueError("Choose a study output outside the historical experiment.")
    paths, cases = {}, {}
    for split in ("dev", "holdout", "coverage"):
        source = history / "inputs" / f"{split}.json"
        ds = load_dataset(source)
        ensure_separate_output(root, ds)
        if root.is_relative_to(Path(ds.metadata["archive"]).resolve()):
            raise ValueError("The original archive is read-only.")
        target = root / "inputs" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
        if sha256(target) != sha256(source):
            raise ValueError(f"Input snapshot changed: {target}")
        paths[split] = sha256(target)
        if split == "coverage":
            continue
        specs = read_json(history / f"{split}-lighting-rois.json")
        for stack in ds.stacks:
            if split == "dev" or stack.id in config["oracle"]["regression_cases"]:
                cases[stack.id] = {"split": split, "frames": len(stack.frames),
                                   "cases": make_cases(stack.id, specs[stack.id], config)}
    return {"input_indices_sha256": paths, "views": cases,
            "source": "verified historical new-light input indices; real microscopy JPEG"}


def panel(image: np.ndarray, label: str, side: int) -> np.ndarray:
    height = round(side * image.shape[0] / image.shape[1])
    thumb = cv2.resize(image, (side, height),
                       interpolation=cv2.INTER_AREA if side < image.shape[1] else cv2.INTER_NEAREST)
    canvas = cv2.copyMakeBorder(thumb, 20, 0, 0, 0, cv2.BORDER_CONSTANT, value=(22, 28, 30))
    cv2.putText(canvas, label, (4, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    return canvas


def contact(images: list[np.ndarray], labels: list[str], side: int, columns: int = 8) -> np.ndarray:
    cells = [panel(image, label, side) for image, label in zip(images, labels)]
    cells += [np.zeros_like(cells[0])] * ((-len(cells)) % columns)
    return np.vstack([np.hstack(cells[i:i+columns]) for i in range(0, len(cells), columns)])


def describe_weights(rows: list[float], selected: int) -> dict:
    weights = np.asarray(rows, np.float64)
    weights /= weights.sum()
    order = np.sort(weights)[::-1]
    live = weights > 0
    return {"peak_sn": int(weights.argmax()) + 1, "peak": float(order[0]), "top3": float(order[:3].sum()),
            "top5": float(order[:5].sum()), "entropy_nats": float(-np.sum(weights[live] * np.log(weights[live]))),
            "effective_layers": float(1 / np.dot(weights, weights)),
            "weight_beyond_4_from_candidate": float(weights[np.abs(np.arange(len(weights)) + 1 - selected) > 4].sum())}


def probe_curves(frames: np.ndarray, ROI_parent: ROI, rows: list, traces: list) -> list[dict]:
    # Score a source tile with ten px of context so the 15 x 13 px probe itself is not the filter boundary.
    support = expanded(ROI_parent, (frames.shape[2], frames.shape[1]), 12, grid=1)
    inner = position(ROI_parent, support)
    output = []
    for image, frame, weights in zip(frames, rows, traces):
        gray = cv2.cvtColor(support.crop(image), cv2.COLOR_BGR2GRAY).astype(np.float32)
        patch = inner.crop(gray)
        smoothed = [cv2.GaussianBlur(gray, (0, 0), sigma) for sigma in (0.7, 1.25, 2.5)]
        scores = {key: float(inner.crop(focus_score(gray, scorer, False)[0]).mean())
                  for key, scorer in (("sml", "sml"), ("tenengrad", "tenengrad"), ("multiscale", "multiscale"))}
        scores["dog"] = float(np.sqrt(np.mean(inner.crop(smoothed[0] - smoothed[2])**2)))
        scores["brightfield"] = float(inner.crop(brightfield_score(gray, False)[0]).mean())
        scores["noise_high"] = float(np.sqrt(np.mean(inner.crop(gray - smoothed[0])**2)))
        scores["laplacian"] = float(np.sqrt(np.mean(inner.crop(cv2.Laplacian(smoothed[1], cv2.CV_32F))**2)))
        output.append({"sn": frame.z, "z_token": frame.metadata["archive_z"], "luma": float(patch.mean()),
                       "dark_centre_contrast": float(np.median(gray) - patch.mean()),
                       "texture_amplitude": float(np.std(inner.crop(band(gray)))),
                       "near_white": float(np.mean(ROI_parent.crop(image).min(axis=2) >= 250)),
                       **scores, **{f"w{k}": value for k, value in enumerate(weights)}})
    return output


def local_constraints(base: np.ndarray, frames: np.ndarray, case: dict, confirmations: dict) -> np.ndarray:
    roi, parent = ROI(**case["camera"]), ROI(**case["parent"])
    delta = np.zeros(base.shape, np.float32)
    mass = np.zeros(base.shape[:2], np.float32)
    for probe in case["probes"]:
        box = ROI(**probe["camera"])
        sn = confirmations.get(probe["id"], probe["sn"])
        if type(sn) is not int or not 1 <= sn <= len(frames):
            raise ValueError(f"Invalid confirmed SN {sn}.")
        patch = position(box, parent).crop(frames[sn - 1]).astype(np.float32)
        area = position(box, roi)
        alpha = np.ones((area.height, area.width), np.float32)
        alpha[[0, -1], :] = 0
        alpha[:, [0, -1]] = 0
        alpha = cv2.GaussianBlur(alpha, (0, 0), 1.5, borderType=cv2.BORDER_CONSTANT) * 0.95
        area.crop(delta)[:] += alpha[..., None] * (patch - area.crop(base))
        area.crop(mass)[:] += alpha
    return np.rint(np.clip(base + delta / np.maximum(mass, 1)[..., None], 0, 255)).astype(np.uint8)


def diagnose(spec_path: Path) -> None:
    job = read_json(spec_path)
    root, history, folder = Path(job["root"]), Path(job["history"]), spec_path.parent
    split, view, cases = job["split"], job["view"], job["cases"]
    ds = load_dataset(root / "inputs" / f"{split}.json")
    stack, = (stack for stack in ds.stacks if stack.id == view)
    size = tuple(stack.metadata["source_size"])
    count = len(stack.frames)
    cv2.setNumThreads(job["threads"])
    cv2.ocl.setUseOpenCL(False)
    refs = study_references(history, split, stack)
    old = read_json(history / f"{split}-lighting-metrics.json")[view]
    params = trials_for([BASE])[0].options
    parents = {name: ROI(**case["parent"]) for name, case in cases.items()}
    cores = {name: ROI(**case["camera"]) for name, case in cases.items()}
    patches = {name: np.empty((count, roi.height, roi.width, 3), np.uint8) for name, roi in parents.items()}

    def load(index):
        image = read_source(stack.frames[index])
        for name, roi in parents.items():
            patches[name][index] = roi.crop(image)
        return image

    started = perf_counter()
    selection = select_focus(load, size, count, params, lambda _: None)
    print(f"{view} · full-grid baseline scoring {selection.stages['effective_scale']}×", flush=True)
    labels = cv2.resize(selection.layer, size, interpolation=cv2.INTER_NEAREST)
    confidence = cv2.resize(selection.confidence, size)
    relevant = {name: {"whole": roi, **{a["id"]: ROI(**a["camera"]) for a in cases[name]["probes"]}}
                for name, roi in cores.items()}
    traces = {name: {tag: [] for tag in sub} for name, sub in relevant.items()}
    soft = {name: np.zeros((r.height, r.width, 3), np.float32) for name, r in cores.items()}
    hard = {name: np.empty(arr.shape, np.uint8) for name, arr in soft.items()}
    for i in range(count):
        weights = _gaussian_pyramid(cv2.resize(selection.focal_weights.weight(i), size), 3)
        for name, roi in cores.items():
            raw_core = position(roi, parents[name]).crop(patches[name][i])
            soft[name] += raw_core * roi.crop(weights[0])[..., None]
            chosen = roi.crop(labels) == i
            hard[name][chosen] = raw_core[chosen]
            for tag, p in relevant[name].items():
                traces[name][tag].append([float(w[p.y//2**k:(p.y+p.height-1)//2**k+1,
                                                   p.x//2**k:(p.x+p.width-1)//2**k+1].mean())
                                          for k, w in enumerate(weights)])
    old_image = read_image(Path(refs["E01"]["path"]))
    old_depth = read_image(Path(refs["E01"]["path"]).with_name("depth-index.png"))
    if not np.array_equal(labels + 1, old_depth):
        raise ValueError("Replayed baseline layer indices differ from the historical full-field manifest.")
    helicon = read_image(Path(refs["E00"]["path"]))
    raw_refs = {"helicon_sha256": refs["E00"]["sha256"], "baseline_sha256": refs["E01"]["sha256"]}
    study = read_json(Path(job["restoration"]) / "study.json")
    frozen = read_json(Path(job["restoration"]) / "development-lock.json")
    psf, options = psf_options(study["config"], "E04", frozen["parameters"]["E04"])
    reviewed = job.get("confirmations", {})
    output = {}
    for name, result in cases.items():
        path, core, parent = folder / name, cores[name], parents[name]
        path.mkdir()
        stack_roi = patches[name]
        np.save(path / "stack.npy", stack_roi, allow_pickle=False)
        relative = position(core, parent)
        c = relative.crop(stack_roi[result["overview_sn"] - 1])
        mode = int(np.bincount(core.crop(labels).ravel()).argmax()) + 1
        old_case = old["Helicon-B"]["regions"].get(result["region"], {})
        origin = old_case.get("camera_xy", [0, 0])
        xy = old_case.get("output_xy", origin)
        offset = [b - a for a, b in zip(origin, xy)]
        compare_rect = shifted(core, offset)
        match = old_case.get("usable", False) and compare_rect.fits(*helicon.shape[1::-1])
        # A saved full field is the actual old O04. O05 restores a padded field cut with frozen E04 parameters.
        o04 = core.crop(old_image)
        o05 = relative.crop(quantize(restore(unit(parent.crop(old_image)), psf, options, origin=(parent.x, parent.y))))
        outputs = {
            "O00": c, "O01": relative.crop(stack_roi[mode - 1]), "O02": hard[name],
            "O03": np.uint8(np.rint(np.clip(soft[name], 0, 255))), "O04": o04, "O05": o05,
            "O07": local_constraints(o04, stack_roi, result, reviewed.get(name, {})),
        }
        if compare_rect.fits(*helicon.shape[1::-1]):
            outputs["O06"] = compare_rect.crop(helicon)
        for method, image in outputs.items():
            png(path / f"{method}.png", image)
        source_names = [f'{f.z:02d} Z{f.metadata["archive_z"]:+d}' for f in stack.frames]
        png(path / "z-contact.png", contact([relative.crop(image) for image in stack_roi], source_names, 76))
        png(path / "baseline-index.png", core.crop(labels) + 1)
        png(path / "baseline-confidence.png", np.uint8(np.rint(core.crop(confidence) * 255)))
        entries = []
        for probe in result["probes"]:
            p = ROI(**probe["camera"])
            tag = probe["id"]
            local = position(p, parent)
            overview = position(p, core)
            sn = reviewed.get(name, {}).get(tag, probe["sn"])
            current = int(np.bincount(p.crop(labels).ravel()).argmax()) + 1
            trace = probe_curves(stack_roi, local, stack.frames, traces[name][tag])
            summaries = [describe_weights([row[f"w{k}"] for row in trace], sn) for k in range(4)]
            images = {**{key: overview.crop(value) for key, value in outputs.items()},
                      "O00": local.crop(stack_roi[sn - 1]), "O01": local.crop(stack_roi[current - 1])}
            metrics = {m: {"luma": float(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).mean()),
                           "texture_amplitude": float(np.std(band(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32))))}
                       for m, a in images.items()}
            width = max(48, p.width * (3 if p.width <= 20 else 1))
            png(path / f"{tag}-oracle.png", contact(list(images.values()), list(images), width, columns=4))
            entries.append({**probe, "source_sn": sn, "confirmed": tag in reviewed.get(name, {}),
                            "current_sn": current, "confidence": float(p.crop(confidence).mean()),
                            "bands": summaries, "curves": trace, "metrics": metrics})
        whole = traces[name]["whole"]
        output[name] = {**result, "match_helicon": match, "helicon_offset": offset, "current_overview_sn": mode,
                        "whole_weights": whole,
                        "whole_weight_summary": [describe_weights([w[k] for w in whole], result["overview_sn"])
                                                 for k in range(4)],
                        "probes": entries, "methods": sorted(outputs),
                        "stack_sha256": sha256(path / "stack.npy"),
                        "images": {f"{m}.png": sha256(path / f"{m}.png") for m in outputs}}
        print(f"{view} · {name} · {len(entries)} source anchors", flush=True)
    write_json(folder / "result.json", {"view": view, "split": split, "frames": count, "cases": output,
                                       "old_score_grid": selection.stages, "archive": raw_refs,
                                       "frame_hashes": [frame.expected_sha256 for frame in stack.frames],
                                       "worker_s": perf_counter() - started})


def jobs(root: Path, phase: str, items: dict, worker: Path, base: dict, timeout: float) -> None:
    cancel = Event()
    for name, view in items.items():
        folder = root / phase / name
        request = {**base, **view, "view": name}
        attempts = sorted(folder.glob("attempt-*"))
        if attempts and (attempts[-1] / "run.json").is_file():
            previous = attempts[-1]
            run = read_json(previous / "run.json")
            if run["status"] == "success":
                if sha256(previous / "result.json") != run["result_sha256"] or read_json(previous / "request.json") != request:
                    raise ValueError(f"Recorded result or request changed: {previous}")
                continue
        out = folder / f"attempt-{len(attempts) + 1:03d}"
        out.mkdir(parents=True)
        path = out / "request.json"
        write_json(path, request)
        command = [sys.executable, "-X", "utf8", str(worker), "--worker", str(path)]
        began = timestamp()
        result = run_process(command, cwd=out, log=out / "execution.log", timeout_s=timeout, cancel=cancel,
                             progress=lambda message: print(message, flush=True))
        record = {**asdict(result), "command": command, "started_at": began, "completed_at": timestamp()}
        if result.status == "success" and (out / "result.json").is_file():
            record["result_sha256"] = sha256(out / "result.json")
        write_json(out / "run.json", record)
        if "result_sha256" not in record:
            raise RuntimeError(f"{name} {phase}: {result.status}. See {out / 'execution.log'}")


def results(root: Path, phase: str) -> dict[str, tuple[Path, dict]]:
    outputs = {}
    for folder in sorted((root / phase).iterdir()):
        attempts = sorted(folder.glob("attempt-*/run.json"))
        if not attempts:
            continue
        path = attempts[-1].parent
        record = read_json(path / "run.json")
        if record["status"] == "success":
            if record["result_sha256"] != sha256(path / "result.json"):
                raise ValueError(f"Recorded result changed: {path}")
            outputs[folder.name] = (path, read_json(path / "result.json"))
    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--history", type=Path, default=Path("artifacts/new-light-20261127"))
    parser.add_argument("--restoration", type=Path, default=Path("artifacts/deconvolution-20261128"))
    parser.add_argument("--config", type=Path, default=Path("configs/detail-preserve.yaml"))
    parser.add_argument("--confirmations", type=Path, help="Optional JSON: view -> ROI -> probe ID -> confirmed SN.")
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        diagnose(args.worker)
        return
    if args.output is None:
        parser.error("--output is required")
    root, history = args.output.resolve(), args.history.resolve()
    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    spec = prepare(root, history, config)
    confirmations = read_json(args.confirmations) if args.confirmations else {}
    template = {view: {key: {} for key in row["cases"]} for view, row in spec["views"].items()}
    with experiment_lock(root):
        write_json(root / "oracle-review-template.json", template)
        plan = {**spec, "history": str(history), "restoration": str(args.restoration.resolve()),
                "oracle_options": config["oracle"], "tool_sha256": sha256(Path(__file__))}
        if (root / "manifest.json").is_file() and read_json(root / "manifest.json") != plan:
            raise ValueError("The diagnostic manifest changed. Choose a new output directory.")
        write_json(root / "manifest.json", plan)
        views = {key: {**row, "confirmations": confirmations.get(key, {})} for key, row in spec["views"].items()}
        jobs(root, "oracle", views, Path(__file__).resolve(),
             {"root": str(root), "history": str(history), "threads": config["threads"],
              "restoration": str(args.restoration.resolve())}, config["timeout_s"])
        rows = []
        for view, (_, record) in results(root, "oracle").items():
            for name, case in record["cases"].items():
                for probe in case["probes"]:
                    rows.append({"view": view, "roi": name, "probe": probe["id"], "candidate_sn": probe["source_sn"],
                                 "current_sn": probe["current_sn"], "confidence": probe["confidence"],
                                 "reviewed": probe["confirmed"], **probe["bands"][0]})
        write_csv(root / "oracle" / "anchors.csv", rows)


if __name__ == "__main__":
    main()
