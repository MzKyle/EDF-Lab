"""Read-only provenance checks and reproduction of missing RC comparators."""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from time import perf_counter

import numpy as np
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_preserve import DetailOptions, assemble_tile, responses
from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image, sha256
from pollen_edf.rc_engine import RCOptions, restore_color
from pollen_edf.rc_focus import BRIGHTFIELD, padded, region_between, slices
from pollen_edf.records import read_json, write_json
from deconvolution_benchmark import full_results, stage_stack, study_references
from detail_post import match
from detail_validate import old_patches, past_run
from v02_benchmark import helicon_run
from v02_measure import png


def checked_image(record: dict) -> np.ndarray:
    path = Path(record["path"])
    if sha256(path) != record["sha256"]:
        raise ValueError(f"Baseline image hash differs: {path}")
    return read_image(path)


def _attempt_for(path: Path, view: str, preset: str) -> tuple[dict, dict]:
    manifest = read_json(path)
    task, = [task for task in manifest["tasks"] if task["xy"] == view and task["preset"] == preset]
    succeeded = [row for row in task["attempts"] if row["status"] == "success"]
    if not succeeded:
        raise ValueError(f"Baseline task did not succeed: {view} {path}")
    return task, succeeded[-1]


def _hashes(stack) -> list[str]:
    return [frame.expected_sha256 for frame in stack.frames]


def _verify_inputs(attempt: dict, stack) -> None:
    if [row["sha256"] for row in attempt["inputs"]] != _hashes(stack):
        raise ValueError(f"Baseline ordered input differs for {stack.id}")


def _helicon_entry(folder: Path, exe: Path, stack, radius: int) -> dict:
    path = folder / "run.json"
    record = read_json(path)
    _verify_inputs(record, stack)
    if (record["status"] != "success" or record["exe_sha256"] != sha256(exe)
            or record["version"] != "Helicon Focus 8.1.0 x64"
            or record["settings"] != f"Method B / radius {radius} / smoothing 4 / TIFF compression 1"
            or sha256(folder / "ordered.tiff") != record["tiff_sha256"]
            or not (folder / "execution.log").is_file()):
        raise ValueError(f"Helicon run identity or TIFF differs: {path}")
    return {"path": str(folder / "fused.png"), "sha256": record["png"]["sha256"], "record": str(path),
            "scope": "full_field", "elapsed_s": record["elapsed_s"], "peak_rss_bytes": record["peak_rss_bytes"],
            "settings": record["settings"], "version": record["version"], "coordinates": "matched_helicon"}


class Baselines:
    def __init__(self, spec: dict, stack, folder: Path, cancel: Event):
        self.stack = stack
        self.view = stack.id
        self.folder = folder
        self.split = spec["split"]
        self.history = Path(spec["history"])
        self.detail = Path(spec["detail"])
        self.restoration = Path(spec["restoration"])
        self.full = {}
        self.record = {}
        self.wiener = RCOptions(mode="base", **spec["config"].get("wiener", {}))
        self.refs = study_references(self.history, self.split, stack)
        self.previous_matches = read_json(self.history / f"{self.split}-lighting-metrics.json")[self.view]["Helicon-B"]["regions"]
        detail_lock = read_json(self.detail / "detail-lock-refined.json")
        study = read_json(self.restoration / "study.json")
        index_hash = sha256(self.history / "inputs" / f"{self.split}.json")
        if index_hash != detail_lock["input_index_sha256"][self.split] or index_hash != study["inputs"][self.split]:
            raise ValueError(f"Historical experiment index mismatch: {self.split}")
        self.detail_options = detail_lock["params"]
        self.old_config = study["config"]
        self.old_parameters = read_json(self.restoration / "development-lock.json")["parameters"]
        self.roi_e08 = past_run(self.restoration, "matrix" if self.split == "dev" else "validate", self.view)
        self.roi_d04 = past_run(self.detail, "regression-comparison", self.view)
        self.d04_prior = None
        rest = past_run(self.detail, "restoration", self.view)
        e08 = past_run(self.restoration, "full", self.view)
        exe = Path(spec["config"]["helicon"])
        self._load("B00", _helicon_entry(Path(self.refs["E00"]["record"]).parent, exe, stack, 8))
        commercial = self.detail / "commercial" / self.view / "B-r5-s4"
        if not (commercial / "run.json").is_file():
            commercial = Path(spec["root"]) / "baselines" / self.view / "helicon-B-r5-s4"
            helicon_run(exe, stack, commercial, cancel, radius=5)
        self._load("B01", _helicon_entry(commercial, exe, stack, 5))
        task, attempt = _attempt_for(Path(self.refs["E01"]["record"]), self.view, "PollenEDF-Brightfield-Context")
        _verify_inputs(attempt, stack)
        base_options = asdict(BRIGHTFIELD)
        fields = ("score_scale", "brightfield", "focus_context_px", "pyramid_levels", "background", "soft", "noise_aware")
        if any(task["options"][name] != base_options[name] for name in fields):
            raise ValueError(f"Brightfield baseline options differ for {self.view}")
        self._load("B02", {**self.refs["E01"], "coordinates": "camera", "scope": "full_field", "params": task["options"]})
        if rest:
            records = rest[1]["full"]
            d04 = records["D04"]
            task, attempt = _attempt_for(Path(d04["manifest"]), self.view, "PollenEDF-DetailPreserve")
            _verify_inputs(attempt, stack)
            if task["options"]["detail"] != self.detail_options:
                raise ValueError(f"Historic D04 did not use the H07 lock: {self.view}")
            self._load("B05", {**d04, "record": d04["manifest"], "coordinates": "camera", "scope": "full_field",
                               "params": self.detail_options})
            for old, new in (("D02", "B03"), ("D05", "B06"), ("D07", "B07-r8")):
                ref = records[old]
                self._load(new, {**ref, "record": str(rest[0] / "result.json"),
                                 "coordinates": "matched_helicon" if old == "D07" else "camera", "scope": "full_field"})
        else:
            self._restored("B02", "B03")
            self._restored("B00", "B07-r8")
        # Match both commercial settings with the same restoration.
        self._restored("B01", "B07-r5")
        if e08 is None and spec["phase"] == "full-resolution":
            e08 = self._full_e08()
        if e08:
            ref = e08[1]["full"]["E08"]
            self._load("B04", {**ref, "record": str(e08[0] / "result.json"),
                               "coordinates": "camera_with_recorded_e08_registration", "scope": "full_field"})

    def _full_e08(self) -> tuple[Path, dict]:
        folder = self.folder / "baseline-E08"
        folder.mkdir()
        print(f"{self.view} | supplementary frozen E08 full field", flush=True)
        with TemporaryDirectory(prefix="baseline-stage-", dir=folder) as temporary:
            work = Path(temporary)
            size = tuple(self.stack.metadata["source_size"])
            files, alignment, seconds = stage_stack(self.stack, {"full": ROI(0, 0, *size)}, work,
                                                   self.old_config, True)
            start = perf_counter()
            records = full_results(folder, self.stack, {}, self.old_parameters, self.old_config, {"E08"},
                                   alignment, files["full"], work)
            elapsed = perf_counter() - start + seconds
        result = {"full": records, "alignment": alignment, "end_to_end_s": elapsed,
                  "inputs": _hashes(self.stack), "parameters": self.old_parameters["E04"],
                  "configuration": self.old_config}
        write_json(folder / "result.json", result)
        return folder, result

    def _load(self, key: str, record: dict) -> None:
        self.full[key] = checked_image(record)
        self.record[key] = record

    def _restored(self, original: str, key: str) -> None:
        start = perf_counter()
        path = self.folder / f"{key}.png"
        self.full[key] = restore_color(self.full[original], self.wiener)
        png(path, self.full[key])
        self.record[key] = {"scope": "full_field", "path": str(path), "sha256": sha256(path), "source": original,
                            "source_sha256": self.record[original]["sha256"], "elapsed_s": perf_counter() - start,
                            "coordinates": self.record[original]["coordinates"], "params": asdict(self.wiener)}

    def _helicon_crop(self, name: str, case: dict, camera: ROI, key: str) -> tuple:
        expected = self.previous_matches.get(case["region"], {})
        dx, dy = [b - a for a, b in zip(expected.get("camera_xy", [0, 0]), expected.get("output_xy", [0, 0]))]
        radius = 5 if key in {"B01", "B07-r5"} else 8
        comparison = self.full["B01" if radius == 5 else "B00"]
        box = ROI(camera.x + dx, camera.y + dy, camera.width, camera.height)
        reference = camera.crop(self.full["B02"])
        matched, ncc = match(reference, comparison, box)
        image = self.full[key]
        if not matched.fits(*image.shape[1::-1]):
            return None, {"scope": "full_field", "reason": "outside matched Helicon coordinates"}
        offset = matched.x - camera.x, matched.y - camera.y
        return matched.crop(image), {"scope": "full_field", "offset": list(offset), "match_ncc": ncc,
                                     "usable": ncc is not None and ncc >= 0.62}

    def for_case(self, name: str, case: dict, load, size: tuple[int, int], count: int) -> dict:
        camera = ROI(**case["camera"])
        crops = {}
        for key, image in self.full.items():
            if key in {"B00", "B01", "B07-r8", "B07-r5"}:
                crops[key] = self._helicon_crop(name, case, camera, key)
            else:
                crops[key] = camera.crop(image), {"scope": "full_field", "usable": True}
        if "B04" not in crops:
            previous = old_patches(self.roi_e08, case["region"], "E08", camera)
            crops["B04"] = (previous, {"scope": "historic_padded_roi", "usable": previous is not None,
                                       "record": str(self.roi_e08[0] / "result.json") if self.roi_e08 else None})
        if "B05" not in crops:
            prior_cases = self.roi_d04[1]["cases"] if self.roi_d04 else {}
            old = prior_cases.get(name)
            if old and old["camera"] == case["camera"]:
                for key, alias in (("B05", "D04"), ("B06", "D05")):
                    item = old["methods"][alias]
                    record = {**item, "path": str(self.roi_d04[0] / name / item["file"])}
                    crops[key] = checked_image(record), {"scope": item["scope"], "usable": True,
                                                          "record": str(self.roi_d04[0] / "result.json")}
            else:
                crops.update(self._reproduce_d04(camera, load, size, count))
        return crops

    def _reproduce_d04(self, camera: ROI, load, size: tuple[int, int], count: int) -> dict:
        options = DetailOptions(**self.detail_options)
        if self.d04_prior is None:
            self.d04_prior = LegacyPrior.build(load, size, count, lambda _: None)
        fused, corrected = reproduced_d04(camera, load, size, count, options, self.d04_prior, self.wiener)
        params = {"scope": "matched_padded_roi", "usable": True, "options": self.detail_options}
        return {"B05": (fused, params), "B06": (corrected, params)}


def reproduced_d04(camera, load, size, count, options, prior, wiener):
    region = padded(camera, size, options.halo() + 24)
    area = slices(region)
    stack = np.stack([load(i)[area] for i in range(count)])
    used = responses(stack, options)
    fused, _, _ = assemble_tile(stack, used, options, prior=prior.at(region))
    corrected = restore_color(fused, wiener, origin=(region.x, region.y))
    where = slices(region_between(camera, region))
    return fused[where].copy(), corrected[where].copy()
