"""Publish compact evidence and a portable Chinese report for the real DepthMap study."""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import os
from pathlib import Path
import re
import shutil
from collections import defaultdict

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont

from depthmap_diagnostics import write_csv
from depthmap_quality import GATE, REPO
from native_benchmark import REPRESENTATIVE, read_trials
from pollen_edf.config import ENGINE_PIN, load_settings
from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FocusStackEngine
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_focus import region_between
from pollen_edf.records import read_json, write_json
from rc_selection import metric, paired


def pct(values, q=50):
    return float(np.percentile(values, q))


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def performance(root, history, assets, reg):
    rows, compute = [], []
    for stage in (
        "pilot",
        "dev",
        "ablate",
        "regress",
        "repeat",
        "tune",
        "diagnose",
        "locked-panel",
        "parity",
        "operators",
        "rebuilt",
    ):
        env = read_json(root / stage / "environment.json")
        for p in sorted((root / stage).glob("*/*/rep-*/run.json")):
            r = read_json(p)
            s = r["stages"]
            opt = r["options"]
            w, h, n = s["width"], s["height"], r["frames"]
            wall = r["end_to_end_s"]
            pixels = w * h
            samples = s["contributing_sources"] + s["multiscale_taps"] * 19 / 18
            row = dict(
                stage=stage,
                view=r["view"],
                split=r["split"],
                variant=r["name"],
                repeat=r["repeat"],
                status=r["status"],
                width=w,
                height=h,
                frames=n,
                format="PNG compression 1 + flush + verification",
                alignment="none",
                cache="fresh worker; OS cache unmanaged",
                cpu=env["machine"]["cpu"],
                logical_cpus=env["machine"]["logical_cores"],
                gpu=False,
                **opt,
                end_to_end_s=wall,
                process_start_s=s["process_start_s"],
                compute_wall_s=s["compute_wall_s"][-1],
                cpu_s=s["process_cpu_s"],
                average_cores=s["process_cpu_s"] / wall,
                cpu_percent_machine=100 * s["process_cpu_s"] / wall / env["machine"]["logical_cores"],
                peak_tree_rss_mib=r["peak_tree_rss"] / 2**20,
                peak_worker_mib=s["peak_working_set"] / 2**20,
                staged_output_bytes=sum(f["size_bytes"] for f in r["files"].values()),
                measurement_scope=(
                    "diagnostic_export"
                    if opt["intermediate"]
                    else "repeated_in_memory_compute"
                    if opt["compute_repeats"] > 1
                    else "single_end_to_end"
                ),
                input_mpix_s=n * pixels / 1e6 / wall if opt["compute_repeats"] == 1 else None,
                decoder_stack_passes=1,
                score_stack_passes=s["score_pixel_planes"] / (n * pixels),
                score_halo_extra=s["score_pixel_planes"] / (n * pixels) - 1,
                fusion_rgb_stack_passes=samples / (n * pixels),
                decode_score_rgb_equivalent=1 + (s["score_pixel_planes"] + samples) / (n * pixels),
                direct_fraction=s["direct_pixels"] / pixels,
                sparse_fraction=s["sparse_pixels"] / pixels,
                complex_fraction=s["complex_pixels"] / pixels,
                mean_sources=s["contributing_sources"] / pixels,
                sha256=r["sha256"],
                engine_sha256=r["engine"],
                record=str(p.relative_to(root)),
            )
            row.update(
                {
                    k: v
                    for k, v in s.items()
                    if k.endswith("_task_s")
                    or k
                    in (
                        "encode_s",
                        "flush_write_s",
                        "ingestion_wall_s",
                        "input_workers",
                        "tile_workers",
                        "stack_temp_bytes",
                        "opencl",
                    )
                }
            )
            rows.append(row)
            for j, value in enumerate(s["compute_wall_s"]):
                compute.append(
                    dict(
                        stage=stage,
                        view=r["view"],
                        variant=r["name"],
                        method=opt["method"],
                        rep=r["repeat"],
                        in_memory_iteration=j + 1,
                        threads=opt["threads"],
                        tile=opt["tile_size"],
                        k=opt["top_k"],
                        frames=n,
                        compute_s=value,
                        input_mpix_s=n * pixels / 1e6 / value,
                        sha256=r["sha256"],
                    )
                )
    write_csv(assets / "performance.csv", rows)
    write_csv(assets / "compute.csv", compute)
    session = read_json(root / "sessions/series.json")
    write_csv(
        assets / "cold-warm.csv",
        [{k: v for k, v in s.items() if k not in ("options", "stages")} for s in session["samples"]],
    )
    baselines = []
    logs = []
    for view, r in reg.items():
        hist = read_json(Path(r["historical_result"]))
        for key in ("B00", "B01"):
            record = r["helicon"][key]
            run = read_json(Path(record["record"]))
            path = Path(record["record"]).parent / "application.log"
            log = path.read_text(encoding="utf-8", errors="replace")
            processed = [int(v) for v in re.findall(r"Processing source .*?frame_(\d+)\.jpg", log)]
            count = len(run["inputs"])
            if (
                processed[:count] != list(range(count))
                or "OpenCL device not selected" not in log
                or "Helicon Focus 8.1.0" not in log
            ):
                raise ValueError(f"Incomplete Helicon evidence: {path}")
            radius = 8 if key == "B00" else 5
            if (
                not {f"-rp:{radius}", "-sp:4", "-mp:1", "-tif:u"}.issubset(run["command"])
                or sha256(path.parent / "ordered.tiff") != run["tiff_sha256"]
            ):
                raise ValueError(f"Historical Helicon configuration or TIFF differs: {path}")
            logs.append(
                dict(
                    view=view,
                    reference=key,
                    settings=record["settings"],
                    version=record["version"],
                    ordered_frames=count,
                    source_events=len(processed),
                    opencl_selected=False,
                    elapsed_s=run["elapsed_s"],
                    application_log=str(path),
                    log_sha256=sha256(path),
                    run_sha256=record["record_sha256"],
                    tiff_sha256=run["tiff_sha256"],
                    png_sha256=run["png"]["sha256"],
                )
            )
            baselines.append(
                dict(
                    view=view,
                    method=key,
                    frames=count,
                    seconds=run["elapsed_s"],
                    boundary="Historical Helicon process to TIFF; staging and TIFF-to-PNG outside",
                    source=record["record"],
                )
            )
        for key, old in (("B02", "B02"), ("B03", "B04"), ("B04", "B06")):
            ref = hist["baselines"].get(old, {})
            if ref:
                baselines.append(
                    dict(
                        view=view,
                        method=key,
                        frames=len(hist["input_sha256"]),
                        seconds=ref.get("elapsed_s"),
                        boundary={
                            "B02": "historical worker if recorded",
                            "B03": "E08 as archived; may be ROI only",
                            "B04": "post-Wiener stage if recorded; excludes D04 generation",
                        }[key],
                        source=ref.get("record", ""),
                        scope=ref.get("scope", ""),
                    )
                )
    for name, stages in (("B05", ("reference", "reference-expanded")), ("RC07-native", ("rc07-native",))):
        for ds in stages:
            folder = (root if ds == "rc07-native" else history.parent / "production-native-v11-20261202") / ds
            for r in read_trials(folder):
                baselines.append(
                    dict(
                        view=r["view"],
                        method=name,
                        frames=r["frames"],
                        seconds=r["end_to_end_s"],
                        boundary="Ordered paths and hashes to verified PNG",
                        source=str(folder / r["run_dir"] / "run.json"),
                    )
                )
    write_csv(assets / "baseline-performance.csv", baselines)
    write_csv(assets / "helicon-logs.csv", logs)
    return rows, baselines, session["samples"]


def quality(dev, reg, root, assets):
    feature_rows, case_rows, profiles = [], [], {}
    for group, records in (("ablation", dev), ("frozen", reg)):
        for view, r in records.items():
            for name, c in r["cases"].items():
                for method, v in c["methods"].items():
                    m = v["metrics"]
                    base = dict(
                        stage=group,
                        view=view,
                        split=r["split"],
                        xy_group=r["xy_group"],
                        case=name,
                        region=c["region"],
                        method=method,
                    )
                    offset = v.get("provenance", {}).get("offset", [0, 0])
                    fields = (
                        "quiet_pixels",
                        "quiet_rms",
                        "near_white",
                        "local_dark_threshold_iou",
                        "source_excursion_p95",
                        "mean_luma",
                    )
                    case_rows.append(
                        {
                            **base,
                            **{k: m.get(k) for k in fields},
                            "offset_x": offset[0],
                            "offset_y": offset[1],
                            "rise_px": m.get("rim", {}).get("rise_10_90_px"),
                            "valleys": len(m["rim"]["distinct_valleys"]) if "rim" in m else None,
                        }
                    )
                    if "rim" in m:
                        profiles[f"{group}/{view}/{name}/{method}"] = m["rim"]
                    for p in c["probes"]:
                        f = m.get("features", {}).get(p["id"], {})
                        if not f:
                            continue
                        profile = f.get("profile", {})
                        feature_rows.append(
                            {
                                **base,
                                "anchor": p["id"],
                                "source_sn": p["source_sn"],
                                "target": p["target"],
                                **p["camera"],
                                "source_sha256": p["source_sha256"],
                                **{k: v for k, v in f.items() if isinstance(v, (int, float))},
                                **{
                                    f"{band}_aligned_error": abs(f[f"{band}_aligned_transfer"] - 1)
                                    for band in ("high", "mid")
                                    if f"{band}_aligned_transfer" in f
                                },
                                "rise_px": profile.get("rise_10_90_px"),
                                "source_rise_px": profile.get("source_rise_10_90_px"),
                                "profile_overshoot": profile.get("profile_overshoot"),
                            }
                        )
    write_csv(assets / "quality.csv", feature_rows)
    write_csv(assets / "case-quality.csv", case_rows)
    write_json(assets / "rim-profiles.json", profiles)
    summaries = {
        s: read_json(root / "regression-quality" / f"{s}-comparisons.json") for s in ("dev", "holdout")
    }
    severe = []
    compact = {}
    for split, methods in summaries.items():
        compact[split] = {}
        for method, refs in methods.items():
            compact[split][method] = {}
            for ref, d in refs.items():
                compact[split][method][ref] = {k: v for k, v in d.items() if k != "severe"}
                severe.extend(dict(split=split, method=method, reference=ref, **s) for s in d["severe"])
    write_json(assets / "quality.json", compact)
    write_csv(assets / "severe.csv", severe)
    return summaries, feature_rows


def source_diagnostics(assets, features):
    source = {
        (r["view"], r["case"], r["anchor"]): r.get("high_source_rms", 0)
        for r in features
        if r["stage"] == "ablation" and r["method"] == "B05"
    }
    bins = defaultdict(list)
    for r in csv_rows(assets / "focus-screen.csv"):
        rms = source[r["view"], r["case"], r["anchor"]]
        level = "<1" if rms < 1 else "1-3" if rms < 3 else ">=3"
        bins[r["op"], r["window"], r["axial"], level].append(r)
    results = []
    for (op, w, z, level), probes in bins.items():
        results.append(
            dict(
                scorer=op,
                window=w,
                axial=z,
                source_high_rms_bin=level,
                probes=len(probes),
                top1_within1=float(np.mean([float(p["top1_within1"]) for p in probes])),
                local_peak3_within1=float(np.mean([float(p["peaks3_within1"]) for p in probes])),
                mean_abs_z_error=float(np.mean([float(p["absolute_z_error"]) for p in probes])),
            )
        )
    write_csv(assets / "focus-contrast.csv", results)
    curves = csv_rows(assets / "focus-curves.csv")
    deltas = [
        abs(float(p["axial_center"]) - float(p["exported_score"])) for p in curves if p["exported_score"]
    ]
    traces = csv_rows(assets / "depth-traces.csv")
    severe = csv_rows(assets / "severe.csv")
    failures = []
    for t in traces:
        path = f"{t['view']}/{t['case']}"
        labels = {path, path + "/" + t["anchor"]}
        matched = [
            s for s in severe if s["reference"] == "B05" and s["method"] == t["route"] and s["roi"] in labels
        ]
        if not matched:
            continue
        failures.append(
            {
                **t,
                "failed_metrics": "|".join(sorted({m["metric"] for m in matched})),
                "candidate_miss_fraction": 1 - float(t["hit_fraction"]),
                "fine_gain_per_flagged_pixel": float(t["fine_error_gain"]) / int(t["risk_called"])
                if int(t["risk_called"])
                else None,
                "acquisition_missing_focus": "undetermined",
            }
        )
    write_csv(assets / "failure-traces.csv", failures)
    return max(deltas)


def sheet(path, title, items, scale):
    fontpath = Path("C:/Windows/Fonts/segoeui.ttf")
    label = ImageFont.truetype(str(fontpath), 15) if fontpath.exists() else ImageFont.load_default()
    w = max(136, items[0][1].shape[1] * scale + 14)
    h = items[0][1].shape[0] * scale + 38
    cols = min(5, len(items))
    img = Image.new("RGB", (cols * w, 46 + ((len(items) + cols - 1) // cols) * h), "#f6f7f5")
    draw = ImageDraw.Draw(img)
    draw.text((8, 12), title, font=label, fill="#172730")
    for j, (name, array) in enumerate(items):
        x = (j % cols) * w + 6
        y = 46 + (j // cols) * h
        draw.text((x, y), name, font=label, fill="#183744")
        pil = Image.fromarray(cv2.cvtColor(array, cv2.COLOR_BGR2RGB))
        img.paste(pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST), (x, y + 24))
    img.save(path)


def contact(assets, dev, reg, history, rows):
    stacks = {
        s.id: s
        for split in ("dev", "holdout")
        for s in load_dataset(history / "inputs" / f"{split}.json").stacks
    }
    selected = [
        (REPRESENTATIVE[0], "reversal", "target"),
        (REPRESENTATIVE[0], "wall", "anchor-13"),
        (REPRESENTATIVE[1], "rim", None),
        (REPRESENTATIVE[1], "small", "anchor-12"),
        (REPRESENTATIVE[2], "small", None),
        (REPRESENTATIVE[3], "pale", None),
        (REPRESENTATIVE[4], "small", "anchor-7"),
        ("20250423_004157_v003", "small", "anchor-2"),
    ]
    # Select best, median and worst held-out small structures by paired aligned amplitude.
    lookup = {
        (r["view"], r["case"], r["anchor"], r["method"]): r
        for r in rows
        if r["stage"] == "frozen" and r["split"] == "holdout"
    }
    effects = sorted(
        (r["high_aligned_error"] - lookup[v, c, a, "hybrid"]["high_aligned_error"], v, c, a)
        for (v, c, a, m), r in lookup.items()
        if c == "small" and m == "B05" and "high_aligned_error" in r
    )
    for i in (0, len(effects) // 2, -1):
        selected.append(tuple(effects[i][1:]))
    names = []
    for view, name, anchor in dict.fromkeys(selected):
        case = reg[view]["cases"][name]
        p = next((p for p in case["probes"] if p["id"] == anchor), case["probes"][0])
        roi = ROI(**p["camera"])
        patch = region_between(roi, ROI(**case["camera"]))
        frame = stacks[view].frames[p["layer"]]
        items = [(f"Source SN {frame.z}", roi.crop(_load(frame.path, frame.expected_sha256)))]
        methods = dict(case["methods"])
        if view in dev:
            methods.update(
                {m: v for m, v in dev[view]["cases"][name]["methods"].items() if m.startswith(("DM", "DH"))}
            )
        for method in (
            "B00-camera",
            "B00",
            "B01",
            "B02",
            "B03",
            "B04",
            "B05",
            "DM01",
            "DM02",
            "DM03",
            "DM04",
            "DM05",
            "DM06",
            "DH01",
            "DH02",
            "native",
            "hybrid",
        ):
            if (
                method not in methods
                or (method == "native" and "DM04" in methods)
                or (method == "hybrid" and "DH02" in methods)
            ):
                continue
            entry = methods[method]
            path = Path(entry.get("full_image") or entry["path"])
            if sha256(path) != entry["sha256"]:
                raise ValueError(f"Changed comparator: {path}")
            crop = (roi if "full_image" in entry else patch).crop(read_image(path))
            items.append(
                (
                    {
                        "B00": "B00 mapped",
                        "B00-camera": "B00 camera",
                        "B01": "B01 mapped",
                        "B03": "B03 E08",
                        "B04": "B04 D05",
                        "B05": "B05 RC07",
                        "native": "DM04",
                        "hybrid": "DH02",
                    }.get(method, method),
                    crop,
                )
            )
        file = f"{view}-{name}-{p['id']}.png"
        sheet(
            assets / file,
            f"{view}   {name}/{p['id']}   ({roi.x},{roi.y})  {roi.width} × {roi.height} camera pixels",
            items,
            min(5, max(2, 120 // roi.width)),
        )
        names.append(file)
    return names


def pareto(assets, dev, rows, baseline, root):
    ids = {REPRESENTATIVE[0], REPRESENTATIVE[2]}
    configs = [f"DM{i:02}" for i in range(1, 7)] + ["DH01", "DH02", "B05", "RC07-native"]
    runs = {v: (None, r) for v, r in dev.items()}
    points = []
    for k in configs:
        if k == "RC07-native":
            q = read_json(root / "rc07-native-qa/summary.json")["source_roi_comparison"]
        else:
            q = paired(runs, k, "B05", GATE)
        times = [
            r["end_to_end_s"] for r in rows if r["stage"] == "dev" and r["variant"] == k and r["view"] in ids
        ]
        if not times:
            times = [r["seconds"] for r in baseline if r["method"] == k and r["view"] in ids]
        points.append(
            dict(
                method=k,
                n_latency=len(times),
                median_s=pct(times),
                severe_rois=q["severe_roi_count"],
                new_double_edges=len(q["new_double_edges"]),
                small_high_gain=metric(q, "small_high_error"),
                small_aligned_corr_gain=metric(q, "small_high_aligned_corr"),
            )
        )
    for p in points:
        p["frontier"] = not any(
            v["median_s"] <= p["median_s"]
            and v["severe_rois"] <= p["severe_rois"]
            and (v["median_s"] < p["median_s"] or v["severe_rois"] < p["severe_rois"])
            for v in points
        )
    write_csv(assets / "pareto.csv", points)
    fig, (ax, ax2) = plt.subplots(
        1, 2, figsize=(10, 4.3), gridspec_kw={"width_ratios": [2, 1]}, layout="constrained"
    )
    for axis in (ax, ax2):
        for i, p in enumerate(points):
            axis.scatter(p["median_s"], p["severe_rois"], s=40, c="#1d7963" if p["frontier"] else "#916044")
            if axis == ax and p["median_s"] < 4:
                offset = [
                    (3, 6),
                    (-22, -12),
                    (-29, 4),
                    (1, -14),
                    (-56, 23),
                    (16, 12),
                    (-5, 34),
                    (11, 24),
                    (0, 6),
                    (-25, 8),
                ][i]
                axis.annotate(
                    p["method"],
                    (p["median_s"], p["severe_rois"]),
                    xytext=offset,
                    textcoords="offset points",
                    fontsize=8,
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "0.5"} if i in (4, 5, 6, 7) else None,
                )
        axis.grid(alpha=0.18)
        axis.set_xlabel("End-to-end median (s)")
        axis.set_ylim(-1.5, max(p["severe_rois"] for p in points) + 5)
    ax.set_xlim(
        min(p["median_s"] for p in points) - 0.1,
        max(3.2, next(p["median_s"] for p in points if p["method"] == "RC07-native") + 0.2),
    )
    ax.set_ylabel("Severely degraded ROIs vs RC07 (six development fields)")
    ax2.set_xscale("log")
    ax2.set_xticks([2, 5, 10, 20, 50], labels=["2", "5", "10", "20", "50"])
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.set_title("All methods, log time")
    ax.set_title("Native implementations")
    ax2.annotate(
        "Python RC07", (points[-2]["median_s"], 0), xytext=(-66, 10), textcoords="offset points", fontsize=9
    )
    fig.savefig(assets / "pareto.png", dpi=140)
    plt.close(fig)
    return points


def verification(root, history, assets, score_error):
    engine = FocusStackEngine(load_settings().engine).validate_environment()
    source = history.parent / "production-native-v11-20261202/focus-stack-pinned-main.cc"
    declared = sorted(set(re.findall(r'"\s+(--[\w-]+)', source.read_text(encoding="utf-8"))))
    prior = read_json(REPO / "docs/reports/production-native-v11/assets/focus-stack.json")
    if (
        sha256(source) != prior["upstream_source_sha256"]
        or set(declared) != engine.options
        or engine.binary_sha256 != ENGINE_PIN["binary_sha256"]
    ):
        raise ValueError("Pinned focus-stack CLI differs")

    def task(directory):
        (path,) = (root / "qa" / directory).glob("experiment_*/manifest.json")
        run = read_json(path)["tasks"][0]
        a = run["attempts"][-1]
        return {
            "status": a["status"],
            "preset": run["preset"],
            "output": a.get("output"),
            "end_to_end_s": a.get("end_to_end_s"),
            "fallback": a.get("fallback"),
            "record": str(path),
            "manifest_sha256": sha256(path),
        }

    qa = {
        "focus_stack": {
            "version": engine.version,
            "exe_sha256": engine.binary_sha256,
            "commit": prior["commit"],
            "source_sha256": sha256(source),
            "source_help_options": declared,
            "help_sha256": hashlib.sha256(engine.help_text.encode()).hexdigest(),
        },
        "cli": task("lab"),
        "forced_timeout": task("fallback"),
        "source_response_max_abs_error": score_error,
        "rebuild": read_json(root / "rebuilt/environment.json")["engine"],
    }
    rebuilt = [read_json(p) for p in (root / "rebuilt").glob("*/*/rep-1/run.json")]
    if len(rebuilt) != 80 or not all(r["frozen_match"] for r in rebuilt):
        raise ValueError("Independent rebuild needs all 80 frozen outputs")
    qa["rebuild"]["matched_full_fields"] = len(rebuilt)
    qa["frozen_engine"] = read_json(root / "freeze.json")["engine"]
    qa["source_files"] = {
        str(p.relative_to(REPO)).replace("\\", "/"): sha256(p)
        for p in [
            *sorted((REPO / "native/depthmap").glob("*")),
            REPO / "native/src/input.cpp",
            REPO / "native/src/pipeline.hpp",
            REPO / "native/src/workers.hpp",
            REPO / "native/CMakeLists.txt",
            REPO / "src/pollen_edf/depthmap_engine.py",
        ]
    }
    if (
        qa["cli"]["status"] != "success"
        or (qa["forced_timeout"]["fallback"] or {}).get("status") != "success"
    ):
        raise ValueError("CLI or Helicon fallback evidence missing")
    write_json(assets / "verification.json", qa)
    return qa


class Report:
    def __init__(self):
        self.md = []
        self.body = []

    @staticmethod
    def inline(value):
        escaped = html.escape(str(value))
        return re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r'<a href="\2">\1</a>', escaped)

    def heading(self, text, level=2):
        self.md.append("#" * level + " " + text)
        self.body.append(f"<h{level}>{self.inline(text)}</h{level}>")

    def para(self, text):
        self.md.append(text)
        self.body.append("<p>" + self.inline(text) + "</p>")

    def table(self, headers, rows):
        rows = list(rows)
        self.md.append(
            "\n".join(
                "| " + " | ".join(map(str, row)) + " |" for row in [headers, ["---"] * len(headers), *rows]
            )
        )

        def tr(items, cell):
            return "<tr>" + "".join(f"<{cell}>{self.inline(v)}</{cell}>" for v in items) + "</tr>"

        self.body.append(
            '<div class="scroll"><table><thead>'
            + tr(headers, "th")
            + "</thead><tbody>"
            + "".join(tr(r, "td") for r in rows)
            + "</tbody></table></div>"
        )

    def figure(self, name, caption):
        self.md.append(f"![{caption}](assets/{name})")
        self.body.append(
            f'<figure><a href="assets/{name}"><img loading="lazy" src="assets/{name}" alt="{html.escape(caption)}"></a>'
            f"<figcaption>{html.escape(caption)}</figcaption></figure>"
        )

    def code(self, code):
        self.md.append("```powershell\n" + code + "\n```")
        self.body.append("<pre>" + html.escape(code) + "</pre>")

    def save(self, folder):
        (folder / "README.md").write_text("\n\n".join(self.md) + "\n", encoding="utf-8")
        style = """body{max-width:1080px;margin:auto;padding:28px 5vw 64px;background:#fafaf7;color:#1a2a30;
          font:16px/1.75 'Segoe UI','Microsoft YaHei',sans-serif}h1{font-size:2.2rem;line-height:1.3}
          h2{margin:2.5rem 0 .6rem;border-top:2px solid #27685d;padding-top:.65rem}p{margin:.75rem 0}
          a{color:#096451}table{border-collapse:collapse;background:white;font-size:.92rem;min-width:70%}
          .scroll{overflow-x:auto;margin:1rem 0}td,th{padding:.36rem .7rem;border-bottom:1px solid #d9ded9;text-align:left}
          th{background:#e7efea;white-space:nowrap}figure{margin:1.25rem 0}img{max-width:100%;height:auto}
          figcaption{font-size:.9rem;color:#50615d}pre{background:#e9efeb;padding:1rem;overflow-x:auto}"""
        (folder / "report.html").write_text(
            '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width,initial-scale=1"><title>PollenEDF V1.1 深度图实拍研发报告</title>'
            f"<style>{style}</style><main>" + "\n".join(self.body) + "</main></html>",
            encoding="utf-8",
        )


def render(
    root, history, folder, assets, dev, reg, rows, base, sessions, summary, features, points, sheets, qa
):
    doc = Report()
    history_docs = (REPO / "docs/reports").resolve()
    try:
        history_url = Path(os.path.relpath(history_docs, folder.resolve())).as_posix()
    except ValueError:  # Windows cannot express a relative path across drives.
        history_url = history_docs.as_uri()
    run_location = root.relative_to(REPO) if root.is_relative_to(REPO) else root
    lock = read_json(root / "freeze.json")
    standard = {
        m: [r for r in rows if r["stage"] == "repeat" and r["variant"] == m and r["frames"] == 50]
        for m in ("native", "hybrid")
    }

    def times(group):
        return [r["end_to_end_s"] for r in group]

    def val(n, d=3):
        return "—" if n is None else f"{n:.{d}f}"

    def percent(n):
        return f"{n:.1%}"

    def fe(view, case, m, anchor):
        return reg[view]["cases"][case]["methods"][m]["metrics"]["features"][anchor]

    def select(stage, view, method):
        return next(r for r in rows if r["stage"] == stage and r["view"] == view and r["variant"] == method)

    doc.heading("PollenEDF V1.1 DepthMap-Native & Hybrid 实拍研发报告", 1)
    doc.para(
        f"建议保留 RC07 的 CPU 原生实现作为后续集成候选。4096 × 3000、50 层 JPEG 在 i7-14700K 上，"
        f"DM04 和 DH02 的端到端 P95 分别为 {pct(times(standard['native']), 95):.3f} 和 {pct(times(standard['hybrid']), 95):.3f} 秒。"
        f"16 个回归视野相对 RC07 分别出现 {summary['holdout']['native']['B05']['severe_roi_count']} 和 "
        f"{summary['holdout']['hybrid']['B05']['severe_roi_count']} 个严重退化项，计数按窗口或探针 ID 去重。"
        "两条深度图路线均未通过含画质条件的 L1、L2、L3。"
    )
    doc.para(
        "40 个现有实拍视野均按冻结参数生成两张原尺寸成片。焦层总数 1,979，其中 39 栈为 50 层，一栈为 29 层。"
        "六个开发视野用于选择方案，16 个旧留出视野用于结构回归，其余 18 个视野用于整图执行、哈希和资源覆盖。"
        "已有历史留出样本不能替代最终光学配置下的独立生产批次。"
        " [原片索引及哈希](assets/inputs.csv) · [参数冻结](assets/freeze.json) · [逐次性能](assets/performance.csv) · [逐探针质量](assets/quality.csv)"
    )
    doc.heading("基准、原片与坐标")
    doc.para(
        "远端 main 核验为 b3204f9aeae8f99c4375999a842b31267da9caa2。工作分支另含 d55f8fd 的 RC07 原生移植历史。"
        f"本轮对冻结实验与原片只读，完整运行目录为 {run_location.as_posix()}。每次从有序路径读取 JPEG，按既有 SHA-256 核验，再解码。"
        "批内顺序沿用相机 SN；诊断 PNG 用从 1 起的输入序号，0 表示空候选。实验采用原相机坐标，无几何配准。"
        f" [RC07 实验]({history_url}/2026-12-01-production-rc/README.md) · [RC07 原生移植]({history_url}/production-native-v11/README.md)"
    )
    doc.table(
        ["编号", "算法", "评价口径"],
        [
            [
                "B00 / B01",
                "Helicon Focus 8.1.0 B，8/4 和 5/4",
                "历史 TIFF 与 PNG，原片顺序、设置与应用日志核验",
            ],
            ["B02", "Brightfield-Context", "历史整图或同坐标裁片"],
            ["B03", "E08", "使用已有配准与复原记录，沿用原始匹配状态"],
            ["B04", "D05", "D04 加同参数 Wiener；单独记录后处理耗时"],
            ["B05", "冻结 Python RC07", "40 张有序输入匹配的完整参考图"],
            ["RC07-native", "既有 C++ RC07", "六个开发视野重新融合、逐像素及结构复验"],
        ],
    )
    doc.para(
        "B00、B01 在历史评价中先按每个窗口的已记录位移匹配到同一标本位置；在该窗口同时报告固定与受限对齐结果。"
        "另列 B00-camera、B01-camera，直接使用商业成片的相同数值坐标。每个匹配偏移、探针搜索位移及配对分母均可查。"
        "历史对照编号按本报告定义重映射。缺失或历史匹配失败的样本保留空值。"
        f" [窗口指标及偏移](assets/case-quality.csv) · [旧报告]({history_url}/2026-11-30-detail-preserve/README.md)"
    )
    doc.para(
        "Python RC07 先暂存全部彩色层，建立 Brightfield 粗评分和连续权重，对每层放大全分辨率权重并构建颜色、权重金字塔。"
        "随后在带 Halo 的 Tile 内重算原生 SML，比较焦层一致性，以固定 p=4 重配两个细频带，再构建相应图像金字塔。"
        "v004 的历史基础重建 14.02 秒，局部阶段墙钟 30.59 秒，精评候选占 86.5%，评分像素层访问为全栈的 1.70 倍。"
        "RC04 在邻像素标签间优化并将可信源像素混回基图。短栈强端点、透明结构和切换位置出现暗谷；单标签损失了中低频连续性。"
        "D05 在反转区保留暗相位，E08 在小颗粒固定坐标幅度上有优势，RC07 的部分外壁在受限对齐后相关性较好。"
        f" [RC07 探针与任务计时]({history_url}/production-native-v11/assets/rc07-profile.json)"
    )
    hc = [r for r in base if r["method"] == "B00" and r["frames"] == 50]
    doc.para(
        f"Helicon 官方说明方法 B 选取最佳焦点源片形成深度图，Radius 改变分析邻域，Smoothing 控制深度图平滑。"
        f"复核两档参数共 {len(reg) * 2} 份真实应用日志，记录均显示未选择 OpenCL，首轮处理顺序与有序输入一致。"
        f"已审 50 层 B00 历史进程墙钟中位 {pct([r['seconds'] for r in hc]):.2f} 秒，含输出 TIFF，暂存及 TIFF 转 PNG 另计。"
        "深度图可减少全层重建，这是本研究的计算解释。日志并未提供商业实现的滤波器、并行调度、缓存、候选数或分阶段成本。"
        " [Helicon 官方手册](https://www.heliconsoft.com/focus/help/english/HeliconFocus.html) · [原始日志索引和哈希](assets/helicon-logs.csv)"
    )
    doc.heading("流式选层、深度优化与稀疏重建")
    doc.para(
        "C++17 Release 将经过预算预检的 BGR8 和灰度帧保存在内存，各解码任务有界。每个 Tile 顺序读 Z，使用最多五个原始响应和五个轴向响应的环形缓冲；"
        "未分配 N × H × W 的全分辨率浮点评分。候选按评分、标签分别连续存储，使用 FP32 评分和 uint16 标签。"
        "保留 FP32 避免近似并列峰换序；本轮没有将未经误差验证的量化评分用于决策。"
        "输入暂存磁盘为 0，已解码图像驻留量随层数增加，超预算输入在批量解码前失败。"
    )
    rank = read_json(assets / "focus-ranking.json")["rank"]
    doc.para(
        "七种算子在六个开发视野的源片锚点筛查。ML 逐像素，其余比较 3、7、13 像素窗口；Z 向比较 1、3、5 层。"
        "筛查分数为每视野平均的 Top-1 与三个局部峰命中焦层 ±1 的均值，锚点为历史自动候选。"
        "噪声自适应 13 像素窗口的单层筛查得分 "
        f"{rank[0]['coverage']:.4f}；选取三层二项式平滑以保留相邻层证据，该组合得分 "
        f"{next(r['coverage'] for r in rank if r['scorer'] == 'noise' and r['window'] == 13 and r['axial'] == 3):.4f}。"
        "筛查阶段接受局部极大值，原生独立峰分支另合并间距小于三层的峰。"
        " [七种算子及所有窗口](assets/focus-screen.csv) · [开发集排序](assets/focus-ranking.json) · [按源片对比度分层](assets/focus-contrast.csv)"
    )
    doc.table(
        ["方案", "实际重建"],
        [
            ["DM01", "Argmax 直接取该层的 RGB。另测未作轴向平滑的 SML 最低成本基线。"],
            ["DM02", "原片亮度引导有限候选选层；置信度高时锁定，直接取 RGB。"],
            ["DM03", "可信像素直接取层，过渡区对所选层及相邻层使用 1∶4∶1。"],
            ["DM04", "普通 Top-K 层内按焦点评分的四次方加权，空间支持的层获得额外权重。"],
            ["DM05", "使用轴向独立局部峰作为候选，低分候选退出重建。"],
            ["DM06", "对多源像素叠加原片局部粗、中、细三个频带。"],
            ["DH01", "独立峰稀疏融合，亮暗相位竞争时提升得到焦点评分支持的暗源权重。"],
            ["DH02", "在 DH01 上，用竞争、标签跳变、置信度、明暗两相与焦程端点决定局部频带融合。"],
        ],
    )
    doc.para(
        "峰置信度使用强度、峰肩、独立竞争峰比值及端点折减。峰宽报告最佳峰两侧各两层内连续超过峰值 78% 的支持，最大值 5 表示截断。"
        "深度优化只在保留的候选中选层，比较原始、5×5 中值、置信度加权、引导、边缘感知及带置信度的局部候选一致性。"
        "局部频带仅访问路由像素、候选层与两个尺度的 3×3 原片邻域。低频权重 w，中频、高频分别重新归一化 w²、w⁴，结果约束到该位置候选 RGB 包络。"
        "无全局锐化或弱颗粒删除。"
    )
    ranked = csv_rows(assets / "focus-contrast.csv")
    op_rows = [r for r in rows if r["stage"] == "operators"]
    doc.table(
        ["原生算子", "窗口 / 轴向", "低对比锚点数、Top-1 ±1 命中率", "全部 50 层纯计算中位秒"],
        [
            [
                r["scorer"],
                f"{r['window']} / {r['axial']}",
                f"{f['probes']}，{float(f['top1_within1']):.1%}",
                val(pct(read_json(root / r["record"])["stages"]["compute_wall_s"])),
            ]
            for r in op_rows
            for f in ranked
            if f["scorer"] == r["scorer"]
            and int(f["window"]) == r["window"]
            and int(f["axial"]) == r["axial"]
            and f["source_high_rms_bin"] == "<1"
        ],
    )
    doc.para(
        "低对比列以源片高频 RMS 小于 1 灰度级分组，各探针等权。耗时列使用 v004 硬选层同管线对每种原生算子重复三次，均包含候选更新和取色。"
    )
    ab = read_json(root / "dev-quality/comparisons.json")
    doc.table(
        [
            "六视野开发消融",
            "严重 ROI 数，相对 RC07",
            "新增双暗谷窗口",
            "小颗粒固定高频幅度误差改善",
            "小颗粒对齐高频相关变化",
        ],
        [
            [
                m,
                ab[m]["B05"]["severe_roi_count"],
                len(ab[m]["B05"]["new_double_edges"]),
                val(metric(ab[m]["B05"], "small_high_error")),
                val(metric(ab[m]["B05"], "small_high_aligned_corr")),
            ]
            for m in [f"DM{i:02}" for i in range(1, 7)] + ["DH01", "DH02"]
        ],
    )
    doc.para(
        "冻结规则优先比较新增双边缘、严重结构退化数，再比较小颗粒对齐相关与固定坐标幅度。"
        f"Native 选中 {lock['native_choice']}；DH02 预先指定用于验证受限多尺度，DH01 为其关闭细频带的消融。"
        "K=1、2、3、5，六种深度优化及不同风险覆盖的额外对照只使用 v004、v008。"
        " [消融汇总](assets/ablation.csv) · [Native 配置](assets/native.yaml) · [Hybrid 配置](assets/hybrid.yaml)"
    )
    doc.heading("整图性能与计算成本")
    doc.table(
        [
            "路线",
            "层数",
            "重复样本",
            "端到端 P50 / P95 秒",
            "纯计算 P50 秒",
            "峰值进程树 MiB",
            "输入 MP/s 中位",
        ],
        [
            [
                m,
                n,
                len(group),
                f"{pct(times(group)):.3f} / {pct(times(group), 95):.3f}",
                val(pct([r["compute_wall_s"] for r in group])),
                f"{max(r['peak_tree_rss_mib'] for r in group):.0f}",
                f"{pct([r['input_mpix_s'] for r in group]):.0f}",
            ]
            for m in ("native", "hybrid")
            for n in (50, 29)
            if (
                group := [
                    r for r in rows if r["stage"] == "repeat" and r["variant"] == m and r["frames"] == n
                ]
            )
        ],
    )
    doc.para(
        "CPU 为 Intel Core i7-14700K，20 个物理核、28 个逻辑线程，主实验 12 个工作线程、192 像素 Tile，OpenCV 算子单线程。"
        "端到端从提交已排序 JPEG 路径及预期哈希到原尺寸 PNG 刷盘并由 Python 校验，含新建进程、SHA-256、解码和输出。"
        "工作台数据集预检、编排和 GUI 渲染另计；实际工作台命令的计时见验证记录。P95 取线性分位数，50 层重复组由四个视野各三次组成。"
        "纯计算只统计已解码内存帧到完成输出矩阵的墙钟，所有计时默认关闭诊断。"
        " [逐次及分阶段 CSV](assets/performance.csv) · [纯计算 CSV](assets/compute.csv) · [历史边界](assets/baseline-performance.csv)"
    )
    rep = [select("regress", REPRESENTATIVE[0], m) for m in ("native", "hybrid")]
    doc.table(
        [
            "v004 实测",
            "输入墙钟 s",
            "评分 / 候选任务秒",
            "深度 / 稀疏 / 精细任务秒",
            "编码 / 刷盘秒",
            "平均逻辑核心",
        ],
        [
            [
                r["method"],
                val(r["ingestion_wall_s"]),
                f"{r['score_task_s']:.2f} / {r['candidate_task_s']:.2f}",
                f"{r['refine_task_s']:.2f} / {r['sparse_task_s']:.2f} / {r['fine_task_s']:.2f}",
                f"{r['encode_s']:.3f} / {r['flush_write_s']:.3f}",
                val(r["average_cores"], 1),
            ]
            for r in rep
        ],
    )
    doc.para(
        "任务秒为并发任务经过时间之和，不可加为端到端墙钟。主要计算开销在全分辨率滤波和候选更新，PNG 编码也是可见的串行成本。"
        "管线只解码一次，等效评分遍历为实际含 Halo 的评分像素层数除以 NWH。CSV 另计中心 RGB 与频带邻域读取，"
        "decode_score_rgb_equivalent 是解码、评分及重建的逻辑工作量总和；缓存复用、灰度极值和环形缓冲的实际 DRAM 字节须由硬件计数器测量。"
        "当前证据未能把内存带宽与算术执行周期进一步拆分。沿用 OpenCV 已有 CPU 分派，未增加手写 SIMD。"
    )
    doc.table(
        ["v004 路线", "直接 / 稀疏 / 精细", "平均源层数", "含 Halo 评分遍历", "重建 RGB 遍历"],
        [
            [
                r["method"],
                " / ".join(percent(r[k]) for k in ("direct_fraction", "sparse_fraction", "complex_fraction")),
                val(r["mean_sources"], 2),
                val(r["score_stack_passes"], 2),
                val(r["fusion_rgb_stack_passes"], 2),
            ]
            for r in rep
        ],
    )
    route = csv_rows(assets / "routing.csv")
    masks = [r for r in route if r["view"] == REPRESENTATIVE[0]]
    doc.para(
        "单源输出包括可信直接选层和剪枝后只余一个候选的位置。按 0.62 的运行阈值，v004 可信且直接取源的比例区间为 "
        + "、".join(
            f"{r['route']} {float(r['high_confidence_direct_lower']):.2%}–{float(r['high_confidence_direct_upper']):.2%}"
            for r in masks
        )
        + "。上下界来自 8 位置信图在判定阈值处的舍入。临时焦栈字节为零，最终改名发布前的产物字节另列 staged_output_bytes。"
        " [22 视野逐图路由](assets/routing.csv)"
    )
    tune = [r for r in rows if r["stage"] == "tune"]
    doc.table(
        ["线程 / Tile", "三次内存计算中位秒", "成片与 12 线程 / 192 px"],
        [
            [
                f"{r['threads']} / {r['tile_size']}",
                val(pct(read_json(root / r["record"])["stages"]["compute_wall_s"])),
                "逐字节相同" if r["sha256"] == rep[0]["sha256"] else "存在差异",
            ]
            for r in tune
        ],
    )
    doc.table(
        ["进程复用试验", "层数", "新进程首次秒", "同进程再跑两次秒"],
        [
            [
                m,
                n,
                val(
                    next(
                        r["end_to_end_s"]
                        for r in sessions
                        if r["route"] == m and r["frames"] == n and r["repeat"] == 1
                    )
                ),
                " / ".join(
                    val(r["end_to_end_s"])
                    for r in sessions
                    if r["route"] == m and r["frames"] == n and r["repeat"] > 1
                ),
            ]
            for m in ("native", "hybrid")
            for n in (50, 29)
        ],
    )
    doc.para(
        "复用进程试验由同源码的常驻基准入口执行，每次重新核验、解码和落盘，再验证成片与冻结 EXE 的哈希。"
        "系统文件缓存由 Windows 管理，未清空磁盘页缓存。启动状态指进程生命周期；本次复用未带来稳定的延迟收益。"
        " [冷／热进程逐次数据](assets/cold-warm.csv)"
    )
    for trial in [r for r in rows if r["stage"] == "parity"]:
        if trial["sha256"] != select("regress", trial["view"], trial["variant"])["sha256"]:
            raise ValueError("Full-frame parity failed in the alternative tile configuration")
    doc.para(
        "v004 和 v008 的两条路线另以 8 线程、320 像素 Tile 重算；四张全图都与 12 线程、192 像素成片逐字节相同，覆盖分块交界。"
        "22 个有结构索引的视野开启诊断后，两条路线的整图哈希也分别与常规运行一致。"
    )
    doc.heading("实拍结构与最差个案")
    doc.para(
        "高频采用 Gaussian σ 0.58–1.38 px，中频为 1.38–2.45 px。记录同坐标投影的有符号传递幅度、与单位幅度的绝对误差、相关、"
        "受限模板匹配后的位移及同一组量。每个 XY／类别先取中位数再汇总；严重退化沿用相关损失 0.04、幅度误差增加 0.15、形态 IoU 损失 0.05 等冻结门槛。"
        "回归同时记录平坦背景残差、超出源包络的亮暗偏差、剖面超调、10%–90% 上升宽度和双暗谷。"
    )

    def aligned_gain(method, reference):
        subset = [
            r
            for r in features
            if r["stage"] == "frozen"
            and r["split"] == "holdout"
            and r["region"] == "small"
            and not r["target"]
            and "high_aligned_error" in r
        ]
        ref = {(r["view"], r["case"], r["anchor"]): r for r in subset if r["method"] == reference}
        grouped = {}
        for r in subset:
            key = (r["view"], r["case"], r["anchor"])
            if r["method"] == method and key in ref:
                grouped.setdefault(r["xy_group"], []).append(
                    ref[key]["high_aligned_error"] - r["high_aligned_error"]
                )
        return pct([pct(v) for v in grouped.values()])

    doc.table(
        [
            "16 视野回归",
            "参考",
            "小颗粒固定 / 对齐高频误差改善",
            "小颗粒固定 / 对齐高频相关变化",
            "外壁对齐相关变化",
            "严重 ROI 数",
        ],
        [
            [
                m,
                b,
                f"{metric(d, 'small_high_error'):+.3f} / {aligned_gain(m, b):+.3f}",
                f"{metric(d, 'small_high_corr'):+.3f} / {metric(d, 'small_high_aligned_corr'):+.3f}",
                f"{metric(d, 'wall_high_aligned_corr'):+.3f}",
                d["severe_roi_count"],
            ]
            for m in ("native", "hybrid")
            for b in ("B00", "B03", "B04", "B05")
            if (d := summary["holdout"][m][b])
        ],
    )
    doc.para(
        "正的误差改善表示更接近该探针的源片单位传递幅度。单项改善可以与外壁、背景或其它位置严重退化同时出现。"
        "可下载两频带逐结构原值、配对数量、分位数、最差坐标和严重原因。"
        " [逐项质量](assets/quality.csv) · [分布及最差项](assets/quality.json) · [全部严重项](assets/severe.csv) · [外壁原始剖面](assets/rim-profiles.json)"
    )
    traces = csv_rows(assets / "depth-traces.csv")
    hybrid = [r for r in traces if r["route"] == "hybrid"]
    doc.table(
        ["六个重点视野", "探针窗口数（不含背景）", "Top-K ±1 命中像素比例中位 / 最差", "同层命中比例中位"],
        [
            [
                route,
                len(t),
                f"{percent(pct([float(r['hit_fraction']) for r in t]))} / {percent(min(float(r['hit_fraction']) for r in t))}",
                percent(pct([float(r["retained_exact"]) for r in t])),
            ]
            for route in ("native", "hybrid")
            if (
                t := [
                    r
                    for r in traces
                    if r["route"] == route
                    and r["case"] != "quiet"
                    and r["view"] in (*REPRESENTATIVE, "20250423_004157_v003")
                ]
            )
        ],
    )
    tp = sum(int(r["risk_correct"]) for r in hybrid)
    flagged = sum(int(r["risk_called"]) for r in hybrid)
    need = sum(int(r["risk_needed"]) for r in hybrid)
    doc.para(
        f"复杂区检测以冻结锚点为局部代理检验。剔除滤波边界，在源片高频绝对值 ≥0.5 灰度级的像素上，"
        f"若细化前稀疏输出的高频误差 ≥1.0 级，将其记为需要修正。DH02 标记 {flagged:,}，重合 {tp:,}，代理需要修正的像素 {need:,}。"
        f"精确率 {percent(tp / flagged)}，召回率 {percent(tp / need)}，标记区细化使平均绝对误差改善 "
        f"{sum(float(r['fine_error_gain']) for r in hybrid) / flagged:+.3f} 灰度级。分母为探针像素观察，重叠窗口可重复计数。"
        "该代理检验覆盖 22 个有结构索引的视野，表征候选源片方向上的误差，真实透明颗粒可能同时支持多个焦层，人工逐像素真值仍缺。"
    )
    detector = []
    for case in ("reversal", "rim", "wall", "small", "pale", "dark", "quiet"):
        group = [t for t in hybrid if t["case"] == case]
        called = sum(int(t["risk_called"]) for t in group)
        needed = sum(int(t["risk_needed"]) for t in group)
        correct = sum(int(t["risk_correct"]) for t in group)
        gain = sum(float(t["fine_error_gain"]) for t in group)
        detector.append(
            [
                case,
                len(group),
                f"{correct} / {called} / {needed}",
                percent(correct / called) if called else "—",
                percent(correct / needed) if needed else "—",
                val(gain / called) if called else "—",
            ]
        )
    doc.table(
        ["源片窗口", "探针数", "重合 / 标记 / 代理需要", "精确率", "召回率", "标记区细化误差改善（灰度级）"],
        detector,
    )
    doc.para(
        "反转处的标记较集中，但细化后的源片高频误差仍有增加；大量外壁误差发生在掩膜外。当前数据支持先纠正候选及相位权重，再决定哪些局部频带值得重建。"
    )
    doc.para(
        "v004 反转中心的源片 SN36 均值为 102.72。相同位置 B00、D05、RC07、DM04、DH02 的均值分别为 "
        + "、".join(
            val(fe(REPRESENTATIVE[0], "reversal", m, "target")["mean_luma"], 2)
            for m in ("B00", "B04", "B05", "native", "hybrid")
        )
        + "。中心像素的 DM04 仅保留 SN27、28、26。DH02 引入 SN34，但其低频权重仅 0.107，SN27 为 0.893。"
        "此处同时有焦点选择和权重分配错误，空间优化没有改变中心的错误标签。原片已有明确暗相位。"
    )
    rim = reg[REPRESENTATIVE[1]]["cases"]["rim"]["methods"]
    doc.table(
        ["v008 短栈外壁", "10%–90% 上升宽度 px", "独立暗谷数"],
        [
            [
                m,
                val(rim[m]["metrics"]["rim"]["rise_10_90_px"], 2),
                len(rim[m]["metrics"]["rim"]["distinct_valleys"]),
            ]
            for m in ("B00", "B05", "native", "hybrid")
        ],
    )
    doc.para(
        "v008 外壁的上升沿变窄，同时出现两条额外暗谷。DM01 开始即出现新增暗谷，DM02 的深度优化以及 DH02 的局部频带修正均未消除。"
        "v014 的 anchor-7 与历史 v003 的 anchor-2 在 DH02 下对齐高频传递分别为 "
        + val(fe(REPRESENTATIVE[-1], "small", "hybrid", "anchor-7")["high_aligned_transfer"])
        + " 和 "
        + val(fe("20250423_004157_v003", "small", "hybrid", "anchor-2")["high_aligned_transfer"])
        + "，后者仍低于 B00。对比保留了开发、浅色、暗色、短栈、指定旧失效以及按留出对齐误差排序的两端和中位例。"
    )
    doc.para(
        "错误归因以实际标签和权重为限。raw-best 与 depth-index 不同才计为空间换层；保留暗源但权重过低归入分配问题；"
        "同一组源权重下，细化前后的差给出局部重建贡献。端点峰被截断提示光学焦程风险，现有证据不能把未采到的焦层确认为这些缺陷的唯一原因。"
        "候选索引图与融合实际使用的源层图分别保存。导出的评分按 256 倍写入 uint16，权重按 65535 倍写入；CSV 使用解码后的数值。"
        " [每探针候选及权重](assets/depth-traces.csv) · [每一源层的亮度和响应](assets/focus-curves.csv) · [严重退化的阶段追踪](assets/failure-traces.csv)"
    )
    doc.figure("response-curves.png", "实际原片响应、保留独立峰与冻结源层；曲线在原相机坐标按同一算子复算。")
    for view in REPRESENTATIVE[:2]:
        doc.figure(
            f"maps-{view}.png", f"{view} 的深度、第二候选、置信度、竞争、权重、跳变、优化换层与复杂区掩膜。"
        )
    doc.figure(sheets[0], "v004 明暗反转，同像素裁片，所有方法使用相同亮度映射和最近邻放大。")
    doc.para(
        "其他同坐标裁片可按视野和探针查看。"
        + " · ".join(f"[{name[:-4]}](assets/{name})" for name in sheets[1:])
    )
    doc.heading("质量与延迟的取舍")
    doc.figure(
        "pareto.png",
        "开发集 Pareto 图。横轴为两个共同的 50 层开发视野的端到端中位数，纵轴为六个开发视野相对 RC07 的严重退化数。",
    )
    doc.para(
        "在上述双目标下，非支配方案为 "
        + "、".join(p["method"] for p in points if p["frontier"])
        + "。不同参照的质量、单项幅度与最差结构仍需分别判断。商业 TIFF 进程计时、E08 复原阶段和 D05 的后置时间具有不同边界，另列历史表。"
        " [Pareto 数值和辅助指标](assets/pareto.csv)"
    )
    doc.heading("生产决策与后续研发")
    doc.table(
        ["问题", "本轮结论"],
        [
            [
                "1. Helicon B 为什么快",
                "公开的选层、深度平滑路线允许稀疏重建。实测日志支持数秒级 CPU 运行；私有优化细节未知。",
            ],
            [
                "2. 自主深度图能否接近 Helicon",
                "部分小颗粒指标达到或超过 B00，反转中心、短栈轮廓与最差结构仍有可见差距。",
            ],
            [
                "3. 直接提取源纹理是否更好",
                "焦层正确时可保留源片高频；选中亮相位或邻粒时会直接带入错误形态，硬取源片未通过外壁门槛。",
            ],
            [
                "4. Top-K 能否覆盖真实结构",
                "K=3 对多数自动锚点有覆盖，最低命中率和已证实的反转漏选排除了普遍充分性。",
            ],
            [
                "5. 哪些位置需要多尺度",
                "竞争峰及切换区是可检验的候选；风险掩膜在源片代理上的低召回与实际细化收益限制了当前设计。",
            ],
            [
                "6. Hybrid 是否减少重复计算",
                "DH02 跳过全层金字塔，只在风险像素读取候选邻域。总体计算量下降，结构保真仍未达到 RC07。",
            ],
            [
                "7. 主要瓶颈",
                "旧 Python RC07 集中在插值、评分和重复金字塔，新管线集中在评分、候选更新及 PNG 编码。磁盘读与哈希在本测试条件下占比较小。",
            ],
            [
                "8. 纯 CPU 整图能否低于十秒",
                "开发机上的两条新路线及既有 RC07 原生移植均已实测低于十秒。生产设备 P95 尚待实测。",
            ],
            [
                "9. 哪条路线最有生产价值",
                "保留 RC07 原生移植。本轮六个开发视野再次与冻结 Python 输出对照，最大通道差 1 灰度级，严重结构退化为零。",
            ],
            [
                "10. 距离 M-A100 集成",
                "需核证最终光路、曝光、Z 间距和独立颗粒身份，完成专家盲评，再在目标工控机持续执行 121 个典型 50 层视野，核验 P95、吞吐、积压及异常回退。",
            ],
        ],
    )
    doc.para(
        "下一轮优先采集 v004 类反转及 v008 类短栈的延长焦程、重复曝光和同一颗粒的专家标注；先验证正确暗相位能进入候选且不伤邻近外壁，"
        "再决定是否继续精细融合。历史 RC07 移植在开发机重复运行 39 个标准视野共 121 次的结果可作部署起点。"
        "目标工控机、独立生产批次及在线分类影响均待验收。"
    )
    doc.heading("构建、复跑与证据")
    doc.para(
        "Windows x64 Release，C++17、OpenCV core/imgproc/imgcodecs、CMake。复用已有 Windows 构建脚本与静态 OpenCV；"
        "可通过 POLLEN_EDF_DEPTHMAP_EXE 选择独立 CLI。本轮发布二进制 SHA-256 为 " + lock["engine"] + "。"
        "线程、内存、区域与算法均可通过 YAML 冻结；GUI 和 CLI 共用同一引擎适配器、取消、超时和日志。"
        "未来 C ABI 可复用 Options、候选和重建函数，由调用方提供有序输入、预算、进度与取消回调。"
    )
    doc.code(""".\\scripts\\build_pollen_native.ps1 -OpenCVDir 'C:\\opencv\\x64\\vc17\\staticlib'
$py = '.\\.venv\\Scripts\\python.exe'
$study = 'artifacts/depthmap-rerun'
$history = 'artifacts/production-rc-20261201'
& $py -m pollen_edf fuse --input "$history/inputs/dev.json" --view 20250423_000246_v004 --preset PollenEDF-DepthMap-Hybrid --depthmap-config docs/reports/2026-12-03-depthmap/assets/hybrid.yaml --intermediate
& $py tools/depthmap_screen.py $history "$study/screen"
foreach ($phase in 'pilot','dev','ablate') { & $py tools/depthmap_runs.py $phase $history $study }
& $py tools/depthmap_quality.py freeze $history $study
foreach ($phase in 'regress','locked-panel','repeat','tune','diagnose','parity','operators') { & $py tools/depthmap_runs.py $phase $history $study }
& $py tools/depthmap_quality.py regress $history $study
& $py -m pytest -q
& $py -m pytest -q -m native""")
    doc.para(
        "构建时将 OpenCVDir 替换为与编译器匹配的 OpenCVConfig.cmake 所在目录。纯计算复用同一批解码图；常驻进程基准需另外构建 "
        "pollen-edf-depthmap-bench 并运行 tools/depthmap_session.py。完整原图、诊断 PNG 和每个进程的日志存放于独立 artifacts 目录。"
        "小型审阅附件随本报告保存，离线打开 report.html 即可。"
    )
    doc.para(
        f"实际工作台 CLI 已运行；对 v008 强制主流程超时后，Helicon B 8/4 成功产生独立参考，商业进程耗时 "
        f"{qa['forced_timeout']['fallback']['elapsed_s']:.2f} 秒。回退需在工作台 YAML 中显式配置 helicon_fallback，"
        "并复核每张 JPEG 的预期哈希；记录保留主引擎超时和商业输出来源。固定 focus-stack 1.5 的 EXE、源码选项与实际帮助已核对。"
        f"最终源码干净重编译后，40 个视野的 80 张成片全部与冻结实测二进制逐字节相同。各源层复算响应与导出的 Q8 评分的最大差为 {qa['source_response_max_abs_error']:.5f}。"
        " [CLI、重编译与回退证据](assets/verification.json) · [测试结果](assets/pytest.txt) · [固定引擎集成](assets/pytest-pinned.txt)"
    )
    doc.para(
        "完整复跑脚本还会生成常驻进程、重编译、RC07 同机对照、超时回退、测试和离线报告。使用相同编译器和 OpenCV 安装，分别构建发布程序、可选的 pollen-edf-depthmap-bench 目标及第二个独立构建目录。提供已有 RC1 的原片索引与比较记录，以及旧原生实验的 reference、reference-expanded 和固定 focus-stack 源码归档。"
    )
    doc.code(
        r""".\scripts\run_depthmap_study.ps1 -Study artifacts/depthmap-reproduction -RebuiltExe build/depthmap-source-verify/bin/pollen-edf-depthmap.exe -HeliconExe 'D:\Helicon Focus 8\_HeliconFocus.exe'"""
    )
    doc.save(folder)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("study", "history", "report"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    root, history, folder = args.study.resolve(), args.history.resolve(), args.report.resolve()
    for split in ("dev", "holdout", "coverage"):
        ensure_separate_output(folder, load_dataset(history / "inputs" / f"{split}.json"))
    assets = folder / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    dev = {p.stem: read_json(p) for p in (root / "dev-quality").glob("20*.json")}
    reg = {p.stem: read_json(p) for p in (root / "regression-quality").glob("20*.json")}
    if len(dev) != 6 or len(reg) != 22:
        raise ValueError("Incomplete frozen feature regression")
    lock = read_json(root / "freeze.json")
    original = []
    for split in lock["input_indices"]:
        index = history / "inputs" / f"{split}.json"
        if sha256(index) != lock["input_indices"][split]:
            raise ValueError(f"Input index differs: {index}")
        for stack in load_dataset(index).stacks:
            for position, f in enumerate(stack.frames, 1):
                original.append(
                    dict(
                        split=split,
                        view=stack.id,
                        ordered_layer=position,
                        source_sn=f.z,
                        archive_z=f.metadata.get("archive_z"),
                        path=str(f.path),
                        sha256=f.expected_sha256,
                    )
                )
    write_csv(assets / "inputs.csv", original)
    for m, o in lock["parameters"].items():
        (assets / f"{m}.yaml").write_text(yaml.safe_dump(o, sort_keys=False), encoding="utf-8")
    for src in (root / "freeze.json", root / "screen/focus-ranking.json", root / "screen/focus-screen.csv"):
        shutil.copyfile(src, assets / src.name)
    for name in ("pytest.txt", "pytest-pinned.txt"):
        src = (root / "qa" / name).read_bytes()
        content = src.decode("utf-16") if src.startswith(b"\xff\xfe") else src.decode("utf-8-sig")
        (assets / name).write_text("\n".join(content.splitlines()) + "\n", encoding="utf-8")
    rows, base, sessions = performance(root, history, assets, reg)
    summary, features = quality(dev, reg, root, assets)
    score_error = source_diagnostics(assets, features)
    if score_error > 0.5 / 256 + 0.001:
        raise ValueError(f"Source response replay differs from the exported Q8 diagnostic: {score_error}")
    ab = read_json(root / "dev-quality/comparisons.json")
    write_csv(
        assets / "ablation.csv",
        [
            dict(
                method=m,
                severe_roi=d["B05"]["severe_roi_count"],
                double_edges=len(d["B05"]["new_double_edges"]),
                **{k: v.get("median") for k, v in d["B05"]["metrics"].items()},
                small_n=d["B05"]["metrics"]["small_high_error"]["n"],
                complex_fraction=pct(
                    [
                        r["complex_fraction"]
                        for r in rows
                        if r["variant"] == m and r["stage"] in ("pilot", "dev", "ablate")
                    ]
                ),
            )
            for m, d in ab.items()
        ],
    )
    sheets = contact(assets, dev, reg, history, features)
    points = pareto(assets, dev, rows, base, root)
    qa = verification(root, history, assets, score_error)
    render(
        root, history, folder, assets, dev, reg, rows, base, sessions, summary, features, points, sheets, qa
    )


if __name__ == "__main__":
    main()
