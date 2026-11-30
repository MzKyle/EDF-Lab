"""Package the V0.4 evidence as local and portable offline reports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from html import escape
import os
from pathlib import Path
import re
import shutil
from urllib.parse import quote

import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image, sha256
from pollen_edf.records import read_json, write_json, write_text
from deconvolution_benchmark import write_csv
from detail_oracle import contact, position, results
from detail_full import checked_lock
from detail_measure import gray, paired
from detail_validate import COMPARISONS, old_patches, past_run
from v02_measure import png


STYLES = """
body{margin:0;background:#eef2ef;color:#1d322c;font:16px/1.6 system-ui,sans-serif}
main{max-width:1240px;margin:auto;padding:1rem clamp(.8rem,3vw,3rem) 3rem}
header{padding:1rem 0}.top{font-size:clamp(2rem,5vw,3.4rem);margin:.25rem 0;line-height:1.1}
nav{display:flex;gap:1.1rem;flex-wrap:wrap;margin-top:.8rem}a{color:#126450}
section{background:white;border:1px solid #d7e2dc;border-radius:12px;margin:1rem 0;padding:1rem 1.25rem}
h2,h3{line-height:1.2}h2{margin:.25rem 0 1rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}th{background:#e4eee7}
td,th{border-bottom:1px solid #d8e4dc;padding:.35rem .55rem;text-align:left}
.scroll,figure div{overflow:auto}figure{margin:.6rem 0}img{display:block;max-width:100%;height:auto}
.pixels figure img{max-width:none}figcaption,.muted{color:#4c665b;font-size:.9rem}
button{padding:.4rem .65rem;border:1px solid #6e8f80;border-radius:7px;color:inherit;background:#edf6f0;font:inherit}
details{padding:.4rem 0;border-top:1px solid #d8e4dc}summary{cursor:pointer;font-weight:600}
"""
CSS_SCRIPT = """
const zoom = document.querySelector('#pixels');
zoom.addEventListener('click', () => {
  const isNative = document.body.classList.toggle('pixels');
  zoom.setAttribute('aria-pressed', isNative);
  zoom.textContent = isNative ? '适合窗口' : '查看原像素 1:1';
});
"""
LABELS = {**COMPARISONS, "source": "原片候选", "O00": "原片候选", "O02": "当前硬融合",
          "O03": "当前软融合", "O04": "当前金字塔", "O05": "当前 + E04", "O06": "Helicon B",
          "O07": "局部约束", "H00": "亮场先验复放"}
PHASE_LABELS = {"full-comparison": "新打光整图", "regression-comparison": "历史回归裁片",
                "restoration": "同参数 Wiener 整图", "independent-comparison": "独立档案整图"}
VISUAL_EVIDENCE = {
    ("20250423_000907_v015", "wall"): "可见孔沟候选和亮环，未判定具体花粉形态",
    ("20250423_000907_v009", "wall"): "颗粒相接处及暗间隙",
    ("20250423_000246_v008", "wall"): "相邻凸起、沟谷与位置随 Z 变化的外缘",
    ("20250423_000246_v001", "wall"): "高亮壁纹与轮廓完整的常规对照",
    ("20250423_000246_v004", "wall"): "大颗粒与小颗粒相邻，间隙高亮",
    ("20250423_004157_v014", "wall"): "两枚暗色颗粒和局部壁纹",
    ("20250423_004157_v005", "pale"): "相邻浅色颗粒与局部低对比边界",
}


def optional(root: Path, phase: str) -> dict:
    return results(root, phase) if (root / phase).is_dir() else {}


def relative(path: Path, base: Path) -> str:
    return quote(os.path.relpath(path, base).replace("\\", "/"))


def link(path: Path, label: str, base: Path) -> str:
    return f'<a href="{relative(path, base)}">{escape(label)}</a>'


def figure(path: Path, label: str, base: Path) -> str:
    return (f'<figure><div><a href="{relative(path, base)}"><img src="{relative(path, base)}" loading="lazy" '
            f'alt="{escape(label)}"></a></div><figcaption>{escape(label)}</figcaption></figure>')


def fmt(value, places=3):
    return "—" if value is None else f"{round(value, places) + 0.0:.{places}f}"


def table(head: list[str], rows: list[list]) -> str:
    def cells(values, tag):
        return "<tr>" + "".join(f"<{tag}>{escape(str(value))}</{tag}>" for value in values) + "</tr>"

    return ('<div class="scroll"><table><thead>' + cells(head, "th") + "</thead><tbody>" +
            "".join(cells(row, "td") for row in rows) + "</tbody></table></div>")


def failure_rows(oracle: dict, context: dict, geometry: dict) -> list[dict]:
    rows = []
    for view, (_, data) in oracle.items():
        for name, case in data["cases"].items():
            flags = {}
            probes = case["probes"]
            mismatch = [p for p in probes if abs(p["current_sn"] - p["source_sn"]) > 3]
            if mismatch:
                flags["F1"] = [[p["id"], p["current_sn"], p["source_sn"]] for p in mismatch]
            if view in context:
                variants = context[view][1]["cases"][name]["methods"]
                fixed = {p["probe"]: p for p in variants["C-fixed-0.62"]["probes"]}
                diverted = [{"probe": p["probe"], "automatic_sn": p["candidate_sn"], "no_context": p["selected_sn"],
                             "fixed_context": fixed[p["probe"]]["selected_sn"]}
                            for p in variants["C00"]["probes"] if p["sn_gap"] == 0 and fixed[p["probe"]]["sn_gap"] > 0]
                if diverted:
                    flags["F2"] = diverted
            spread = [p for p in probes if p["bands"][3]["effective_layers"] > 3 and
                      p["metrics"]["O03"]["texture_amplitude"] < .9 * p["metrics"]["O02"]["texture_amplitude"]]
            if spread:
                flags["F3"] = [[p["id"], p["bands"][3]["effective_layers"]] for p in spread]
            if view in geometry and geometry[view][1]["roi"] == name:
                rr = geometry[view][1]["measurements"]
                disagree = sum(len([v for v in item["local_votes"] if v[2] >= .38]) >= 2 and item["agree"] < 2
                               for item in rr)
                if disagree:
                    flags["F4"] = {"locally_inconsistent_layers": disagree, "description": "geometric or defocus variation"}
            if name == "reversal":
                p = probes[0]
                flags["F5"] = {"luma_span": max(f["luma"] for f in p["curves"]) - min(f["luma"] for f in p["curves"]),
                               "automatic_dark_source": p["source_sn"], "bright_peak": p["current_sn"]}
            else:
                secondary = []
                for p in probes:
                    curve = np.asarray([row["texture_amplitude"] for row in p["curves"]])
                    if curve.max() < .75:
                        continue
                    peaks = np.flatnonzero((curve[1:-1] > curve[:-2]) & (curve[1:-1] >= curve[2:])) + 1
                    peaks = [int(i) for i in peaks if curve[i] >= curve.max() * .65]
                    competing = next(((i, j) for i in peaks for j in peaks if j - i > 5
                                      and curve[i:j+1].min() < .78 * min(curve[i], curve[j])), None)
                    if competing:
                        secondary.append({"probe": p["id"], "observed_sn_peaks": [i + 1 for i in competing]})
                if secondary:
                    flags["F5"] = {"axial_peak_candidates": secondary, "basis": "multiple separated raw texture peaks"}
            if any(p["source_sn"] in (1, data["frames"]) for p in probes):
                flags["F6"] = "possible axial coverage limit; endpoint candidate"
            if "persistent_near_white" in case["tags"]:
                flags["F7"] = "source near-white support persists across measured focal range"
            halos = [p for p in probes if p["metrics"]["O05"]["texture_amplitude"] >
                     1.25 * max(.05, p["metrics"]["O04"]["texture_amplitude"]) and
                     p["metrics"]["O05"]["texture_amplitude"] > 1.25 * max(.05, p["metrics"]["O00"]["texture_amplitude"])]
            if halos:
                flags["F8"] = {"risk": "Wiener amplitude increase; inspect the edge", "probes": [p["id"] for p in halos]}
            rows.append({"view": view, "split": data["split"], "roi": name, "camera": case["camera"],
                         "tags": case["tags"], "failure_evidence": flags, "candidate_status": "automatic unless reviewed",
                         "visual_observation": VISUAL_EVIDENCE.get((view, name)),
                         "anchors": [{"id": p["id"], "camera": p["camera"], "sn": p["source_sn"],
                                      "confirmed": p["confirmed"], "baseline_sn": p["current_sn"]} for p in probes]})
    return rows


def endpoint_screen(root: Path, assets: Path) -> list[dict]:
    history = Path(read_json(root / "manifest.json")["history"])
    examples = []
    for view, sample in read_json(history / "holdout-lighting-rois.json").items():
        for name, region in sample["regions"].items():
            if name == "quiet":
                continue
            for anchor in (x for x in region["anchors"] if x["at_endpoint"]):
                index, plane = anchor["index"], anchor["plane"]
                filename = f"{view}-{name}-endpoint-{index}.png"
                shutil.copyfile(history / region["folder"] / f"source-anchor-{index}.png", assets / filename)
                examples.append({"view": view, "roi": name, "png": filename, "anchor": anchor,
                                 "camera_centre": [c + d for c, d in zip(region["xy"], anchor["centre"])],
                                 "source_sha256": sample["hashes"][plane], "candidate_status": "automatic endpoint",
                                 "curve": [{"sn": sn, "z": frame["z"], "score": weights[index]}
                                           for sn, (frame, weights) in enumerate(zip(region["curve"], region["anchor_curve"]), 1)]})
    return examples


def oracle_amplitudes(oracle: dict) -> list[dict]:
    rows = []
    for view, (_, data) in oracle.items():
        for name, case in data["cases"].items():
            for probe in case["probes"]:
                source = probe["metrics"]["O00"]["texture_amplitude"]
                if case["region"] == "quiet" or probe["target"] or source <= .75:
                    continue
                amplitudes = {name: row["texture_amplitude"] / source for name, row in probe["metrics"].items()}
                rows.append({"split": data["split"], "view": view, "roi": name, "region": case["region"],
                             "probe": probe["id"], "source_sn": probe["source_sn"], "old_sn": probe["current_sn"],
                             "source_amplitude": source, **amplitudes,
                             "soft_minus_hard": amplitudes["O03"] - amplitudes["O02"],
                             "pyramid_minus_soft": amplitudes["O04"] - amplitudes["O03"],
                             "wiener_minus_pyramid": amplitudes["O05"] - amplitudes["O04"]})
    return rows


def reversal_plot(assets: Path, oracle_case: dict, hybrid_case: dict, method: str) -> None:
    target = next(p for p in oracle_case["probes"] if p["id"] == "target")
    rows = target["curves"]
    arm = hybrid_case["methods"][method]
    variant = arm["probe_weights"]["target"]
    z = [r["z_token"] for r in rows]
    fig, axes = plt.subplots(3, 1, figsize=(10.8, 7.5), sharex=True, layout="constrained")
    ax = axes[0]
    ax.plot(z, [r["luma"] for r in rows], label="Raw 15 x 13 px mean luma", lw=2)
    for key, style in (("O00", ":"), ("O04", "--"), ("O06", "-.")):
        ax.axhline(target["metrics"][key]["luma"], ls=style, lw=1.2, label=key)
    ax.legend(fontsize=8)
    ax.set_ylabel("Camera luma")
    for name in ("dog", "sml", "tenengrad", "brightfield", "laplacian", "noise_high", "texture_amplitude"):
        sample = np.asarray([row[name] for row in rows])
        axes[1].plot(z, sample / max(float(sample.max()), 1e-5), label=name)
    axes[1].legend(fontsize=7, ncol=4)
    axes[1].set_ylabel("Response / own peak")
    ax = axes[2]
    ax.plot(z, [r["w0"] for r in rows], label="Old finest")
    ax.plot(z, [r["w3"] for r in rows], label="Old low")
    ax.plot(z, [v[0] for v in variant], label=f"{method} finest")
    ax.plot(z, [v[-1] for v in variant], label=f"{method} low")
    ax.legend(fontsize=8)
    ax.set(xlabel="Z token from original filename", ylabel="Actual band weight")
    for ax in axes:
        ax.grid(alpha=.17)
    fig.savefig(assets / "reversal-curves.png", dpi=140)
    plt.close(fig)
    write_csv(assets / "reversal-curves.csv", [{**row, **{f"new_band{j}": p for j, p in enumerate(bands)}}
                                               for row, bands in zip(rows, variant)])
    write_json(assets / "reversal-band-audit.json", {"camera": target["camera"], "source_sn": target["source_sn"],
               "old_focus_sn": target["current_sn"], "old": target["bands"], "candidate": method,
               "candidate_weights": arm["target_band_stats"],
               "summary_basis": "spatially averaged weights, from finest band to coarsest"})


def reversal_e08(root: Path, assets: Path, view: str, oracle: dict, full: dict, post: dict) -> dict:
    source = next(p for p in oracle[view][1]["cases"]["reversal"]["probes"] if p["id"] == "target")
    target = ROI(**source["camera"])
    area = ROI(target.x + target.width // 2 - 48, target.y + target.height // 2 - 48, 96, 96)
    previous = Path(read_json(root / "manifest.json")["restoration"])
    earlier = past_run(previous, "matrix", view)
    e08 = old_patches(earlier, "wall", "E08", area)
    if e08 is None:
        return {}
    collections = {k: full[view] for k in ("source", "D00", "D01", "D02", "D04")}
    if view in post:
        collections.update({k: post[view] for k in ("D05", "D07")})
    patches = {}
    for method, (folder, data) in collections.items():
        case = data["cases"]["reversal"]
        patch = position(area, ROI(**case["camera"]))
        patches[method] = patch.crop(read_image(folder / "reversal" / case["methods"][method]["file"]))
    patches["D03"] = e08
    order = [key for key in ("source", "D00", "D01", "D02", "D03", "D04", "D05", "D07") if key in patches]
    png(assets / "reversal-with-e08.png", contact([patches[key] for key in order], order, area.width, columns=4))
    core = position(target, area)
    return {"view": view, "camera": source["camera"], "display_camera": vars(area),
            "target_mean_luma": {key: float(gray(core.crop(patches[key])).mean()) for key in order},
            "D03": {"scope": "archived 512 px result", "sha256": earlier[1]["cases"]["wall-512"]["methods"]["E08"]["sha256"]}}


def rim_plot(assets: Path, comparison: dict, restoration: dict, local_wiener: dict) -> None:
    view = "20250423_000246_v008"
    analysis = comparison[view][1]["cases"]["rim"]["methods"]
    fig, ax = plt.subplots(figsize=(9.6, 3.5), layout="constrained")
    series = {method: row["edge"] for method, row in analysis.items() if method in {"source","D00","D01","D02","D03","D04"}}
    if view in restoration:
        for method in ("D05", "D07"):
            series[method] = restoration[view][1]["cases"]["rim"]["methods"][method]["edge"]
    if view in local_wiener:
        series["D06"] = local_wiener[view][1]["cases"]["rim"]["methods"]["D06"]["edge"]
    for method, row in series.items():
        xs = np.arange(len(row["samples"])) + row["x_first"]
        ax.plot(xs, row["samples"], label=method)
    ax.set(xlabel="Camera x (px)", ylabel="Mean luma", title="29-plane stack, right wall, rows 1089–1095")
    ax.legend(ncol=4, fontsize=8)
    ax.grid(alpha=.2)
    fig.savefig(assets / "rim-profile.png", dpi=145)
    write_json(assets / "rim-profile.json", series)
    plt.close(fig)


def atlas(assets: Path, full: dict, post: dict, oracle: dict, independent: dict, local_wiener: dict) -> list:
    requests = [("20250423_000246_v004", "reversal"), ("20250423_000246_v008", "rim"),
                ("20250423_000907_v009", "wall"), ("20250423_000246_v004", "quiet"),
                ("20250423_004157_v005", "pale"), ("20250423_004157_v014", "wall"),
                ("20250423_004157_v014", "dark")]
    requests += [(view, roi) for view in sorted(independent) for roi in ("wall", "small")
                 if roi in independent[view][1]["cases"]]
    pictures = []
    for view, name in requests:
        path, field = (full | independent)[view]
        methods = field["cases"][name]["methods"]
        inputs = [(method, path / name / methods[method]["file"]) for method in ("source","D00","D01","D02","D03","D04")
                  if method in methods]
        if view in post:
            after, record = post[view]
            for method in ("D05","D07"):
                info = record["cases"][name]["methods"].get(method)
                if info:
                    inputs.append((method, after / name / info["file"]))
        elif view in independent:
            for method in ("D05", "D07"):
                if method in methods:
                    inputs.append((method, path / name / methods[method]["file"]))
        if view in local_wiener and name == "rim":
            directory, data = local_wiener[view]
            inputs.append(("D06", directory / name / data["cases"][name]["methods"]["D06"]["file"]))
        filename = f"{view}-{name}-1to1.png"
        images = [read_image(p) for _, p in inputs]
        columns = 3 if len(images) == 9 else 4
        png(assets / filename, contact(images, [tag for tag, _ in inputs], images[0].shape[1], columns=columns))
        entry = {"view": view, "roi": name, "png": filename, "methods": [tag for tag, _ in inputs]}
        entry["visual_only"] = [tag for tag in entry["methods"] if tag in methods and methods[tag].get("matched") is False]
        if name in {"reversal", "rim", "pale", "dark"} and view in oracle:
            diagnostics, case = oracle[view]
            for key, name_in in (("stack", "z-contact.png"), ("local", f'{case["cases"][name]["probes"][0]["id"]}-oracle.png')):
                target = assets / f"{view}-{name}-{key}.png"
                shutil.copyfile(diagnostics / name / name_in, target)
                entry[key] = target.name
        pictures.append(entry)
    return pictures


def performance(root: Path, full: dict, independent: dict) -> list:
    rows = []
    for view, (_, data) in (full | independent).items():
        d = data["full"]["D04"]
        s = d["stages"]
        rows.append({"view": view, "split": data["split"], "planes": data["frames"],
                     "width": d["size"][0], "height": d["size"][1], "elapsed_s": d["elapsed_s"],
                     "peak_tree_rss_mib": d["peak_rss_bytes"] / 2**20, "tiles": s["tiles"], "halo_px": s["halo_px"],
                     "tile_workers": s.get("tile_workers", 1),
                     "decode_and_stage_s": s["decode_and_stage_seconds"], "tile_read_s": s["tile_read_seconds"],
                     "prior_seconds": s["prior_seconds"], "staged_mib": s["temporary_stack_bytes"] / 2**20,
                     "read_mib": s["tile_bytes_read"] / 2**20, "native_score_scale": s["score_scale"],
                     "legacy_prior_scale": s.get("brightfield_prior_score_scale")})
    return rows


def commercial_evidence(root: Path, trials: dict, full: dict) -> dict:
    selected, receipts, rows = trials["selected"], [], []
    for item in trials["tested"]:
        view, name = item["view"], item["trial"]["name"]
        folder = root / "commercial" / view / name
        run = read_json(folder / "run.json")
        app = folder / "application.log"
        process_text = (app if app.is_file() else folder / "execution.log").read_text(encoding="utf-8")
        frames = [{key: plane[key] for key in ("sn", "sha256")} for plane in run["inputs"]]
        order = [int(s) + 1 for s in re.findall(r"Processing source .*?frame_(\d+)\.jpg", process_text)][:len(frames)]
        receipts.append({**{key: run[key] for key in ("view", "version", "exe_sha256", "status", "elapsed_s", "settings",
                                                       "tiff_sha256", "png")},
                         "trial": item["trial"], "inputs": frames, "processed_sn": order,
                         "cpu_verified": "OpenCL device not selected" in process_text})
        if name != selected:
            continue
        for roi, matched in item["evidence"].items():
            if not matched["metrics"]:
                continue
            case = full[view][1]["cases"][roi]
            for method, result in (("D08", matched["metrics"]), ("D04", case["methods"].get("D04", {})),
                                   ("D00", case["methods"].get("D00", {}))):
                rows.append({**result, "view": view, "roi": roi, "region": case["region"], "method": method})
    return {**{key: value for key, value in trials.items() if key != "tested"}, "runs": receipts,
            "overlap_with_selected": {f"D08-{ref}": {f"{region}.{metric}": paired(rows, "D08", ref, region, metric, higher)
                                                       for region, metric, higher in (("wall", "aligned", True),
                                                                                      ("small", "transfer_error", False))}
                                      for ref in ("D04", "D00")}}


def study_observations(root: Path, oracle: dict, full: dict, priority: dict, frozen: dict,
                       resolution: dict, context: dict, ablation: dict) -> list[str]:
    reversal = "20250423_000246_v004"
    target = next(p for p in oracle[reversal][1]["cases"]["reversal"]["probes"] if p["id"] == "target")
    peers = full[reversal][1]["cases"]["reversal"]["methods"]
    old, new, commercial = (peers[key]["target"]["luma"] for key in ("D01", "D04", "D00"))
    arm = ablation[frozen["candidate"]]
    native_variation = optional(root, "weight-ablation")
    stronger = sum(p["aligned"] >= .8 and 0 < p["transfer"] < .9
                   for _, obj in native_variation.values() for entry in obj["cases"].values()
                   if entry["region"] in {"wall", "small"}
                   for p in entry["methods"].get("O06", {}).get("patches", []))
    values = [
        f"在开发窗口的 {stronger} 个配对探针，源纹理方向与 Helicon B 的局部相关至少为 0.80，"
        "Helicon B 对该纹理的相对带通幅度低于 0.90。这些原片位置有可用的细节证据。",
        f"15 × 13 px 反转窗口的旧算法选择 SN {target['current_sn']}，暗结构候选为 SN {target['source_sn']}。"
        f"原有软融合为 {target['metrics']['O03']['luma']:.1f}，金字塔整图为 {old:.1f}，"
        f"{frozen['candidate']} 整图为 {new:.1f}，Helicon B 为 {commercial:.1f}。"
        "亮相位本身在相邻焦层出现近白峰，单纯压低当前层的饱和像素无法清除错误亮贡献。",
        f"固定 DoG 像素尺度时，2 倍和原生评分的小颗粒平均 SN 偏差为 "
        f"{resolution['R02']['small']['mean_sn_gap']:.2f} 和 {resolution['R03']['small']['mean_sn_gap']:.2f}。"
        f"选择原生 SML 后，无邻域时为 {context['C00']['small']['mean_sn_gap']:.2f}，"
        f"固定 62% 邻域时为 {context['C-fixed-0.62']['small']['mean_sn_gap']:.2f}。"
        f"固定邻域使探针内像素落在候选 ±2 层内的平均比例由 {context['C00']['small']['mean_pixel_within_two']:.1%} "
        f"升至 {context['C-fixed-0.62']['small']['mean_pixel_within_two']:.1%}，同时移动了个别局部峰。"
        "原生分数的普遍收益有限，反转位置仍需分辨两种光学相位。",
        f"冻结候选在 {arm['small']['n']} 个开发小颗粒窗口的相对带通幅度误差中位收益为 "
        f"{arm['small']['median']:.4f}。全原生独立权重的外壁和背景出现退化，"
        "最终由同坐标多频带保留稳定低频，仅在有结构支撑的位置调整细节。",
    ]
    for phase, a, b in (("full-comparison", "D04", "D01"), ("regression-comparison", "D04", "D01"),
                        ("independent-comparison", "D04", "D00"), ("restoration", "D05", "D04")):
        path = root / phase / "paired.json"
        if not priority[phase] or not path.is_file():
            continue
        summary = read_json(path)["all"][f"{a}-{b}"]
        wall, small, bg = (summary[name] for name in ("wall.aligned","small.transfer_error","quiet.quiet_rms"))
        values.append(f"{PHASE_LABELS[phase]}的 {a} 相对 {b} 在外壁结构相关、小颗粒幅度误差和背景残差上的中位收益依次为 "
                      f"{fmt(wall.get('median'),4)}、{fmt(small.get('median'),4)}、{fmt(bg.get('median'),4)}。")
    if priority["local-restoration"]:
        path, data = next(iter(priority["local-restoration"].values()))
        work = data["actual_work"]
        run = read_json(path / "run.json")
        values.append(f"局部逐层复原 D06 实际求解 {work['solved_pixel_visits']:,} 次像素访问，"
                      f"其中 {work['active_pixel_visits']:,} 次像素访问落在混合权重支持内。"
                      f"包含评分、复原和写出的实拍进程耗时 {run['elapsed_s']:.1f} s。")
    values.append("焦层误差、面积及纹理对照基于自动源候选。本轮缺少人工焦层标注与固定下游识别标注。"
                  "原片近白截断、焦程端点与随 Z 改变的边缘需要从光学或采集侧复核。")
    return values


def package(root: Path, destination: Path, *, local: bool) -> None:
    assets = destination / ("report-assets" if local else "assets")
    frozen = checked_lock(root)
    previous = assets / "manifest.json"
    if not local and (destination / "report.html").is_file():
        if not previous.is_file() or read_json(previous).get("frozen") != frozen:
            raise ValueError(f"Choose a new published report directory: {destination}")
    assets.mkdir(parents=True, exist_ok=True)
    oracle, contexts, geometry = (optional(root, phase) for phase in ("oracle","context-ablation","geometry"))
    priority = {phase: optional(root, phase) for phase in ("full-comparison","regression-comparison",
                "restoration","independent-comparison","local-restoration")}
    full, post, independent = (priority[k] for k in ("full-comparison","restoration","independent-comparison"))
    hybrid_phase = frozen.get("ablation_phase", "multiband")
    hybrid = optional(root, hybrid_phase)
    phase_files = (
        ("oracle/anchors.csv","oracle-anchors.csv"), ("resolution-ablation/probes.csv","resolution-probes.csv"),
        ("context-ablation/probes.csv","context-probes.csv"), ("weight-ablation/metrics.csv","native-weight-compared.csv"),
        ("resolution-ablation/summary.json","resolution-settings-and-results.json"),
        ("context-ablation/summary.json","context-settings-and-results.json"),
        ("weight-ablation/summary.json","native-weight-summary.json"), ("multiband/summary.json","hybrid-summary.json"),
        ("multiband/metrics.csv","hybrid-compared.csv"), ("full-comparison/metrics.csv","full-compared.csv"),
        ("regression-comparison/metrics.csv","historical-regression.csv"), ("restoration/metrics.csv","wiener-compared.csv"),
        ("independent-comparison/metrics.csv","independent-compared.csv"), ("commercial/metrics.csv","helicon-abc.csv"),
        ("detail-lock.json","initial-freeze.json"), ("tile-consistency.json","tile-consistency.json"),
        ("scheduler-consistency.json","scheduler-consistency.json"), ("scheduler-parity.json","scheduler-parity.json"),
        ("focus-lock.json","focus-lock.json"), ("oracle-review-template.json","review-template.json"),
        (f"{hybrid_phase}/summary.json","selected-ablation.json"), ("confidence-ablation/metrics.csv","confidence.csv"),
        ("independent-status.json","independent-inputs.json"), ("reversal-query.json","reversal-query.json"),
        ("pytest.txt","pytest.txt"),
    )
    downloads = []
    for folder, file in phase_files:
        if (root / folder).is_file():
            shutil.copyfile(root / folder, assets / file)
            downloads.append((assets / file, file))
    write_json(assets / "frozen.json", frozen)
    downloads.append((assets / "frozen.json", "最终冻结参数与源码哈希"))
    failures = failure_rows(oracle, contexts, geometry)
    endpoints = endpoint_screen(root, assets)
    evidence = {"windows": failures, "supplemental_endpoint_risk": endpoints}
    write_json(assets / "failure-evidence.json", evidence)
    if local:
        write_json(root / "failure-analysis" / "evidence.json", evidence)
    downloads.append((assets / "failure-evidence.json", f"{len(failures)} 个窗口的证据和标注状态"))
    amplitudes = oracle_amplitudes(oracle)
    write_csv(assets / "oracle-fusion-stages.csv", amplitudes)
    downloads.append((assets / "oracle-fusion-stages.csv", "从硬融合到 Wiener 的逐探针幅度"))
    view = "20250423_000246_v004"
    reversal_plot(assets, oracle[view][1]["cases"]["reversal"], hybrid[view][1]["cases"]["reversal"], frozen["candidate"])
    e08 = reversal_e08(root, assets, view, oracle, full, post)
    if e08:
        write_json(assets / "reversal-with-e08.json", e08)
        downloads.append((assets / "reversal-with-e08.json", "E08 同位置反转探针对照"))
    rim_plot(assets, full, post, priority["local-restoration"])
    images = atlas(assets, full, post, oracle, independent, priority["local-restoration"])
    times = performance(root, full, independent)
    write_csv(assets / "performance.csv", times)
    downloads += [(assets / "reversal-curves.csv", "明暗反转逐 SN 数据"),
                  (assets / "reversal-band-audit.json", "逐频带有效层数与远端权重"),
                  (assets / "rim-profile.json", "外壁灰度剖面"),
                  (assets / "performance.csv", "整图耗时、I/O 和进程树 RSS")]
    logs = assets / "execution"
    run_records = {}
    for view, (_, data) in (full | independent).items():
        detail = data["full"]["D04"]
        path = Path(detail["log"])
        raw_log = path.read_text(encoding="utf-8", errors="replace")
        cleaned = re.sub(r'[A-Za-z]:\\[^\r\n]+', "<local path>", raw_log)
        dest = logs / f"{view}.log"
        write_text(dest, cleaned)
        downloads.append((dest, view + " 进程日志"))
        manifest = read_json(Path(detail["manifest"]))
        task, = (task for task in manifest["tasks"] if task["xy"] == view and task["preset"] == COMPARISONS["D04"])
        attempt = task["attempts"][-1]
        run_records[view] = {"experiment": manifest["id"], "options": task["options"],
                             **{key: attempt[key] for key in ("status", "elapsed_s", "peak_rss_bytes", "files")}}
    write_json(assets / "full-run-records.json", run_records)
    downloads.append((assets / "full-run-records.json", "整图与诊断文件 SHA-256"))
    counts = {phase: len(runs) for phase, runs in priority.items()}
    manifest = {"inputs": read_json(root / "manifest.json")["input_indices_sha256"], "frozen": frozen,
                "window_count": len(failures), "candidate_probes": sum(len(row["anchors"]) for row in failures),
                "comparisons": counts, "atlas": images, "run_evidence": times}
    write_json(assets / "manifest.json", manifest)
    downloads.append((assets / "manifest.json", "输入哈希和研究运行摘要"))
    if local:
        all_rows = []
        for phase in ("weight-ablation", "multiband", "confidence-ablation", "full-comparison",
                      "regression-comparison", "restoration", "independent-comparison"):
            sample = root / phase / "metrics.csv"
            if sample.is_file():
                with sample.open(encoding="utf-8-sig", newline="") as file:
                    all_rows.extend({"phase": phase, **row} for row in csv.DictReader(file))
        write_csv(root / "summary.csv", all_rows)
        downloads.append((root / "summary.csv", "分阶段全量 ROI 指标"))
        checks = {phase: {"views": sorted(priority[phase]), "summary": f"{phase}/paired.json",
                          "measurements": f"{phase}/metrics.csv"}
                  for phase in PHASE_LABELS if (root / phase / "paired.json").is_file()}
        write_json(root / "validation" / "summary.json", {"paths_relative_to": "study directory", "comparisons": checks})
        downloads.append((root / "validation" / "summary.json", "验证视野和阶段文件"))
    if geometry:
        write_json(assets / "geometry.json", {view: obj for view, (_, obj) in geometry.items()})
        downloads.append((assets / "geometry.json", "层间平移、尺度和拒绝记录"))
    commercial = root / "commercial" / "comparison.json"
    trials = read_json(commercial) if commercial.is_file() else {}
    if trials:
        write_json(assets / "helicon-tuned.json", commercial_evidence(root, trials, full))
        downloads.append((assets / "helicon-tuned.json", "商业参数共同匹配窗口筛选"))
    if oracle:
        panels, labels = [], []
        for name, (path, source) in oracle.items():
            for case in source["cases"]:
                folder = path / case
                ref = folder / "O06.png"
                panels.append(read_image(ref if ref.is_file() else folder / "O04.png"))
                labels.append(name.split("_", 1)[1] + " " + case)
        png(assets / "oracle-atlas.png", contact(panels, labels, 162, columns=6))
    native_weight = read_json(root / "weight-ablation" / "summary.json")
    if priority["local-restoration"]:
        path, raw = next(iter(priority["local-restoration"].values()))
        save = {k: v for k, v in raw.items() if k not in {"image","cases"}}
        run = read_json(path / "run.json")
        save["process"] = {key: run[key] for key in ("status", "elapsed_s", "peak_rss_bytes")}
        save["roi_comparison"] = {name: {method: {key: result[key] for key in ("aligned", "transfer_error", "quiet_rms")}
                                         for method, result in case["methods"].items()}
                                  for name, case in raw["cases"].items()}
        write_json(assets / "local-wiener.json", save)
        downloads.append((assets / "local-wiener.json", "D06 实际复原像素和耗时"))
    for phase in ("full-comparison","regression-comparison","restoration","independent-comparison"):
        from_file = root / phase / "paired.json"
        if from_file.is_file():
            destination_file = assets / f"{phase}-paired.json"
            shutil.copyfile(from_file, destination_file)
            downloads.append((destination_file, destination_file.name))
    resolution = read_json(root / "resolution-ablation" / "summary.json")
    ctx = read_json(root / "context-ablation" / "summary.json")
    focus = read_json(root / "focus-lock.json")
    methods = read_json(root / hybrid_phase / "summary.json")
    observations = study_observations(root, oracle, full, priority, frozen, resolution, ctx, methods)
    small = [row for row in amplitudes if row["split"] == "dev" and row["region"] == "small"]
    if small:
        medians = [float(np.median([row[key] for row in small])) for key in ("soft_minus_hard", "pyramid_minus_soft",
                                                                            "wiener_minus_pyramid")]
        observations.insert(1, f"{len(small)} 个开发小颗粒探针从硬融合到软融合的相对幅度中位变化为 {medians[0]:+.3f}，"
                               f"换成金字塔后再变化 {medians[1]:+.3f}，Wiener 后变化 {medians[2]:+.3f}。"
                               "幅度接近源片是局部证据，结构位置和光晕仍需对照原片。")
    if (root / "findings.json").is_file():
        observations += read_json(root / "findings.json").get("observations", [])
    content = [f"<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' "
               f"content='width=device-width,initial-scale=1'><title>EDF-Lab V0.4</title><style>{STYLES}</style><body><main>",
               "<header><h1 class='top'>PollenEDF V0.4 · 原生细节保真</h1>",
               f'<p>以新打光实拍完成 {len(failures)} 个窗口的焦层诊断。冻结候选为 {escape(frozen["candidate"])}，'
               f'整图复验 {len(full)} 个视野，同批历史回归 {len(priority["regression-comparison"])} 个视野，'
               f'独立档案复验 {len(independent)} 个视野。</p>',
               '<nav><a href="#observations">结果</a><a href="#oracle">原片和 Oracle</a><a href="#ablation">消融</a>'
               '<a href="#atlas">1:1 对照</a><a href="#runtime">整图资源</a><a href="#evidence">证据文件</a></nav></header>',
               '<section id="observations"><h2>结果</h2>']
    content.extend(f"<p>{escape(line)}</p>" for line in observations)
    content += ['</section><section id="oracle"><h2>原片与局部失效证据</h2>',
                '<p>候选焦层来自原片局部结构与已有同窗证据。一个窗口可以包含多处特征。F6 表示需要人工确认的焦程风险。'
                '临近截断的焦层和强光响应应结合原片序列判断。</p>',
                figure(assets / "reversal-curves.png", "15 × 13 px 反转区域。原始亮度、评分以及实际焦层权重。", destination),
                figure(assets / "rim-profile.png", "相同相机坐标的短栈外壁法向剖面。", destination),
                table(["失效标记", "有证据的窗口"], [[tag, count] for tag,count in
                       sorted(Counter(f for row in failures for f in row["failure_evidence"]).items())]),
                ]
    if e08:
        content.append(figure(assets / "reversal-with-e08.png", "反转中心同坐标 96 × 96 px。D03 来自既有 512 px 裁片。"
                              "原片之外的其余结果均由完整视野裁出。", destination))
    if (assets / "oracle-atlas.png").is_file():
        content.append(figure(assets / "oracle-atlas.png", "28 个实拍诊断窗口，等比例缩览", destination))
    for sample in endpoints:
        sn, z = sample["anchor"]["plane"] + 1, sample["anchor"]["z"]
        content.append(figure(assets / sample["png"], f'{sample["view"]} 外壁补查。SN {sn}，Z={z:+} 达到端点峰值。'
                              '该探针提示焦程覆盖风险，全部原始层的响应记录附在失败样本库中。', destination))
    if local:
        for name, (path, entry) in oracle.items():
            content.append(f'<details><summary>{escape(name)} 的原始焦层和权重</summary><p>'
                           f'{link(path / "result.json", "逐探针评分、SN、置信度和权重", destination)} · '
                           + " · ".join(link(path / case / "z-contact.png", case, destination)
                                        for case in entry["cases"]) + "</p></details>")
    content.append('</section><section id="ablation"><h2>评分和频带消融</h2>')
    names = list(dict.fromkeys(("R00","R01","R02","R03","R04",*focus["tuned_by_grid"].values())))
    content += [table(["评分", "峰位平均偏差 SN", "小颗粒平均偏差 SN", "±2 层占比"],
                      [[k, fmt(resolution[k]["mean_sn_gap"]), fmt(resolution[k]["small"]["mean_sn_gap"]),
                        fmt(resolution[k]["within_two"])] for k in names]),
                table(["空间邻域", "峰位平均偏差 SN", "小颗粒平均偏差 SN"],
                      [[k, fmt(row["mean_sn_gap"]), fmt(row["small"]["mean_sn_gap"])] for k,row in ctx.items()]),
                table(["全原生权重", "小颗粒幅度误差收益", "背景收益", "反转亮度"],
                      [[name, fmt(native_weight[name]["small"].get("median")), fmt(native_weight[name]["quiet"].get("median")),
                        fmt(native_weight[name]["reversal_luma"],1)]
                       for name in ("W00","W01","W02","W03","W04","W05","W06","W07","B01","B02","B03","B04",
                                    "B05","G00","G01","G02","G03","G04","G05")]),
                table(["混合候选", "小颗粒幅度误差收益", "外壁相关变化", "反转窗口亮度", "门槛"],
                      [[name, fmt(d["small"].get("median")), fmt(d["wall"].get("median")), fmt(d["reversal_luma"],1),
                        "通过" if d["passed"] else ", ".join(d["gate_failures"])] for name,d in methods.items()]),
                '</section><section id="atlas"><h2>同坐标原像素对照</h2><button id="pixels" '
                'type="button" aria-pressed="false">查看原像素 1:1</button>',
                '<p>' + " · ".join(f"{key} {escape(value)}" for key,value in LABELS.items() if key.startswith("D")) + "</p>"]
    for obj in images:
        note = f' · {", ".join(obj["visual_only"])} 仅作图像对照' if obj["visual_only"] else ""
        content.append(figure(assets / obj["png"], f'{obj["view"]} · {obj["roi"]} · 256 × 256 px{note}', destination))
        if obj.get("stack"):
            content.append('<details><summary>原始 Z 层和局部 Oracle</summary>' +
                           figure(assets / obj["stack"], "完整 SN 顺序缩览", destination) +
                           figure(assets / obj["local"], "原像素局部证据，15 px 特征以相同整数倍显示", destination) +
                           "</details>")
    if not local:
        for view in ("20250423_000246_v004", "20250423_000246_v008", *sorted(independent)[:1]):
            folder, data = (full | independent)[view]
            target = assets / f"{view}-field.png"
            shutil.copyfile(folder / data["full"]["D04"]["preview"], target)
            content.append(figure(target, f"{view} · D04 整图定位缩览", destination))
    if trials:
        for view in ("20250423_000246_v004", "20250423_000246_v008"):
            name = "reversal" if view.endswith("v004") else "rim"
            origin = oracle[view][0] / name / "O06.png"
            controlled = [("B-r8-s4", origin)]
            for item in trials["tested"]:
                if item["view"] == view:
                    key = item["trial"]["name"]
                    alternative = root / "commercial" / view / key / f"{name}.png"
                    if alternative.is_file():
                        controlled.append((key, alternative))
            if len(controlled) > 1:
                filename = assets / f"{view}-helicon-abc.png"
                png(filename, contact([read_image(path) for _, path in controlled],
                                      [label for label, _ in controlled], 256, columns=4))
                content.append(figure(filename, f"{view} · 商业 A/B/C 开发对照", destination))
    if local:
        for view, (path, field) in (full | independent).items():
            content.append(f'<details><summary>{view} 整图及执行记录</summary>')
            variants = {method: (path, record) for method, record in field["full"].items()}
            if view in post:
                after, processed = post[view]
                variants.update({method: (after, processed["full"][method]) for method in ("D05", "D07")})
            for method, (folder, record) in variants.items():
                if "preview" in record:
                    content.append(figure(folder / record["preview"], method, destination))
                    content.append(link(Path(record["path"]), method + " 全分辨率 PNG", destination))
            d = field["full"]["D04"]
            content.append("<p>" + " · ".join((link(Path(d["log"]), "执行日志", destination),
                                                link(Path(d["manifest"]), "运行 Manifest", destination))) + "</p>")
            maps = Path(d["path"]).parent
            content.append("<p>" + " · ".join(link(maps / name, name, destination) for name in run_records[view]["files"]
                                               if name.endswith(".png") and name != "fused.png") + "</p>")
            if view in priority["local-restoration"]:
                content.append(link(Path(priority["local-restoration"][view][1]["image"]), "D06 全分辨率 PNG", destination))
            content.append("</details>")
    content += ['</section><section id="runtime"><h2>整图资源与配对统计</h2>',
                '<p>配对收益的正值表示改善。绝对变化不超过 0.001 的窗口计为持平。各采集批次的详细统计附于证据文件。</p>',
                table(["视野","层数","Tile 并发","耗时 s","进程树 RSS MiB","暂存 MiB","按 Tile 读取 MiB"],
                      [[r["view"],r["planes"],r["tile_workers"],fmt(r["elapsed_s"],1),fmt(r["peak_tree_rss_mib"],0),
                        fmt(r["staged_mib"],0),fmt(r["read_mib"],0)] for r in times])]
    for phase in ("full-comparison","regression-comparison","restoration","independent-comparison"):
        source = root / phase / "paired.json"
        if source.is_file():
            data = read_json(source)["all"]
            rows = []
            for comparison in ("D04-D01","D04-D00","D04-D02","D04-D03","D05-D04","D05-D07"):
                for metric in ("wall.aligned","small.transfer_error","quiet.quiet_rms"):
                    q = data[comparison][metric]
                    if q["n"]:
                        rows.append([comparison,metric,q["n"],fmt(q["median"]),fmt(q["p10"]),fmt(q["p90"]),
                                     f'{q["better"]}/{q["worse"]}/{q.get("severe_worse", 0)}', "/".join(q["worst"])])
            content += [f"<h3>{PHASE_LABELS[phase]}</h3>",
                        table(["候选与参考","指标","配对数","收益中位数","P10","P90","改善/退化/严重","最差窗口"], rows)]
    if geometry:
        rows = []
        for view, (_, item) in geometry.items():
            measurements = item["measurements"]
            for mode in ("integer", "subpixel", "local_reject", "scale"):
                difference = [row["results"][mode]["core_corr"] - row["results"]["camera"]["core_corr"]
                              for row in measurements]
                move = [np.hypot(*row["results"][mode]["translation"]) for row in measurements]
                valid = [row["results"][mode]["valid_context_fraction"] for row in measurements]
                rows.append([view, item["roi"], mode, fmt(float(np.median(difference)),4),
                             fmt(float(np.max(move)),2), fmt(float(np.min(valid)))])
        content += ["<h3>受限层间几何对照</h3>",
                    table(["视野","窗口","模型","相对相机坐标相关变化","最大平移 px","最小有效比例"], rows)]
    content += ['</section><section id="evidence"><h2>原始测量和复现记录</h2>',
                '<p>完整原始焦栈、整图和逐焦层临时数组由本地研究目录保存。源结构锚点是可见细节的实拍证据。'
                '历史 00:41:57 组用于回归。独立组来自其他日期和采集。焦层索引用 1 基序号，软融合仍有多层贡献。</p>',
                "<p>" + " · ".join(link(path,label,destination) for path,label in downloads) + "</p>",
                f"</section></main><script>{CSS_SCRIPT}</script></body></html>"]
    write_text(destination / "report.html", "\n".join(content))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--publish", type=Path)
    args = parser.parse_args()
    package(args.root.resolve(), args.root.resolve(), local=True)
    if args.publish:
        package(args.root.resolve(), args.publish.resolve(), local=False)
