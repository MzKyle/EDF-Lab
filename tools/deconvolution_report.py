"""Render an offline report from verified restoration experiment records."""
from __future__ import annotations

import argparse
import os
from html import escape
from pathlib import Path
from statistics import median
from urllib.parse import quote

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
from matplotlib import pyplot as plt

from pollen_edf.images import read_image, sha256
from pollen_edf.deconvolution import luma
from pollen_edf.evaluation import ROI
from pollen_edf.records import read_json, write_json, write_text
from deconvolution_benchmark import METHODS, collect_stage, psf_options, stage_quality, write_csv
from deconvolution_measure import paired_quality
from lighting_measure import compare_roi
from v02_measure import ROI_SIZE


CSS = """
body{margin:0;background:#f2f5f4;color:#19322e;font:16px/1.6 system-ui, sans-serif}
main{max-width:1360px;margin:auto;padding:1.5rem clamp(1rem,4vw,3.2rem) 3rem}
h1,h2,h3{line-height:1.25}h1{font-size:clamp(1.8rem,4vw,3.1rem);margin:.35rem 0 1rem}
h2{margin-top:0}a{color:#075c53}nav{display:flex;gap:1rem;flex-wrap:wrap}
section{background:white;border:1px solid #d5e0dc;border-radius:12px;margin-top:1.2rem;padding:1.2rem}
details{border-top:1px solid #d5e0dc;padding:.55rem .15rem}summary{cursor:pointer;font-weight:600}
figure{margin:.25rem 0;min-width:0}figcaption{margin:.25rem 0;font-size:.88rem}
img{display:block;max-width:100%;height:auto;background:#e9eeeb}
.panels{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,261px),1fr));gap:12px}
.pixel-scroll{overflow:auto;max-height:620px}.one-to-one .roi img{max-width:none}
.chart img{max-width:min(100%,1120px)}.subtle{color:#4a625b;font-size:.92rem}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #dce6e1;padding:.38rem .55rem;text-align:left;vertical-align:top}
.scroll{overflow:auto}th{background:#e9f3ef}
button,select{padding:.35rem .65rem;border:1px solid #76928b;border-radius:6px;color:inherit;background:#f5faf8;font:inherit}
.tools{display:flex;flex-wrap:wrap;gap:.8rem;align-items:center}
"""


SCRIPT = """
const pixel = document.querySelector('#pixels');
pixel.addEventListener('click', () => {
  const active = document.body.classList.toggle('one-to-one');
  pixel.setAttribute('aria-pressed', active);
  pixel.textContent = active ? '适合窗口' : '原像素 1:1';
});
const method = document.querySelector('#method');
method.addEventListener('change', () => {
  for (const panel of document.querySelectorAll('.roi-method')) {
    panel.hidden = method.value && !['E00', 'E01', method.value].includes(panel.dataset.method);
  }
});
"""


def href(root: Path, path: Path | str) -> str:
    path = Path(path)
    return quote(Path(os.path.relpath(path, root)).as_posix()) if path.is_absolute() else quote(path.as_posix())


def link(root, path, label):
    return f'<a href="{href(root, path)}">{escape(label)}</a>'


def figure(root, image, caption, *, target=None, css="", method=""):
    url = href(root, image)
    target = href(root, target) if target is not None else url
    return (f'<figure class="{css}" data-method="{escape(method)}"><div class="pixel-scroll">'
            f'<a href="{target}"><img loading="lazy" src="{url}" alt="{escape(caption)}"></a></div>'
            f'<figcaption>{escape(caption)}</figcaption></figure>')


def number(value, precision=4) -> str:
    return "—" if value is None else f"{round(value, precision) + 0.0:.{precision}f}"


def quality_table(quality: dict) -> str:
    rows = []
    for method, row in quality.items():
        columns = [f"{method} {METHODS[method]}", str(row["paired_structure"]), number(row["contrast_gain"]),
                   number(row["correlation_delta"]), number(row["quiet_delta"]),
                   "通过" if row["passed"] else "、".join(row["reasons"])]
        rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in columns) + "</tr>")
    return ('<div class="scroll"><table><thead><tr><th>算法</th><th>结构窗口</th><th>细节幅度误差减少</th>'
            '<th>源结构相关变化</th><th>背景残差变化</th><th>门槛判定</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")


def helicon_comparison(runs: list, side: int, method: str) -> tuple[dict, str]:
    items = (("wall", "correlation", "外壁结构相关", True),
             ("wall", "transfer_error", "外壁细节幅度误差", False),
             ("small", "correlation", "小颗粒结构相关", True),
             ("small", "transfer_error", "小颗粒细节幅度误差", False),
             ("quiet", "quiet_rms", "背景残差 RMS", False))
    values, rows = {}, []
    for region, key, label, higher in items:
        pairs = []
        for _, view in runs:
            case = view["cases"].get(f"{region}-{side}")
            if not case:
                continue
            a = case["methods"].get("E00", {}).get("metrics", {}).get(key)
            b = case["methods"].get(method, {}).get("metrics", {}).get(key)
            if a is not None and b is not None:
                pairs.append((a, b))
        base = median(a for a, _ in pairs) if pairs else None
        candidate = median(b for _, b in pairs) if pairs else None
        wins = sum((b > a) if higher else (b < a) for a, b in pairs)
        values[f"{region}-{key}"] = {"metric": key, "region": region, "pairs": len(pairs), "helicon": base,
                                    "candidate": candidate, "candidate_wins": wins,
                                    "median_paired_delta": median(b-a for a, b in pairs) if pairs else None}
        columns = (label, number(base), number(candidate), str(len(pairs)), str(wins))
        rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in columns) + "</tr>")
    html = (f'<div class="scroll"><table><thead><tr><th>指标中位数</th><th>Helicon B</th><th>{method}</th>'
            '<th>可配对视野</th><th>候选优于参考</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>")
    return values, html


def alignment_sensitivity(history: Path, runs: list, side: int, method: str) -> tuple[dict, str]:
    """Repeat the published anchor comparison with small local translation allowed."""
    specifications = read_json(history / "holdout-lighting-rois.json")
    groups = {"wall": [], "small": []}
    for path, view in runs:
        raw = specifications[view["view"]]["regions"]
        for region, pairs in groups.items():
            name = f"{region}-{side}"
            case = view["cases"].get(name)
            if not case or not case["methods"]["E00"].get("usable", False) or method not in case["methods"]:
                continue
            x, y = raw[region]["xy"]
            camera = case["camera"]
            roi = ROI(x - camera["x"], y - camera["y"], *ROI_SIZE)
            if not roi.fits(camera["width"], camera["height"]):
                continue
            pair = []
            for key in ("E00", method):
                file = path.parent / name / case["methods"][key]["file"]
                image = roi.crop(read_image(file))
                pair.append(compare_roi(history / raw[region]["folder"], image, raw[region]))
            if all(data["edge_correlation"] is not None for data in pair):
                pairs.append(pair)
    result, rows = {}, []
    for region, pairs in groups.items():
        for key, desc, higher in (("edge_correlation", "结构相关", True), ("edge_transfer", "相对细节幅度", None),
                                  ("anchor_shift_px", "局部平移 px", None)):
            label = ("外壁" if region == "wall" else "小颗粒") + desc
            hel, ours = (median(pair[i][key] for pair in pairs) if pairs else None for i in (0, 1))
            wins = sum(b[key] > a[key] for a, b in pairs) if higher else None
            result[f"{region}-{key}"] = {"pairs": len(pairs), "helicon": hel, "candidate": ours, "candidate_wins": wins}
            columns = (label, number(hel), number(ours), str(len(pairs)), "—" if wins is None else str(wins))
            rows.append("<tr>" + "".join(f"<td>{escape(value)}</td>" for value in columns) + "</tr>")
    table = (f'<div class="scroll"><table><thead><tr><th>局部配对后的中位数</th><th>Helicon B</th><th>{method}</th>'
             '<th>可配对视野</th><th>候选相关更高</th></tr></thead><tbody>'
             + "".join(rows) + "</tbody></table></div>")
    return result, table


def psf_gallery(root: Path, config: dict, locked: dict) -> str:
    specs = []
    for method in ("E02", "E03", "E04", "E05", "E06"):
        psf, _ = psf_options(config, method, locked["parameters"][method])
        specs.append((method, psf.kernel()))
    axial, _ = psf_options(config, "E09", axial=True)
    specs += [(f"E09/E10, ΔSN={offset}", axial.kernel(offset)) for offset in (0, 1, 2)]
    limit = max(float(kernel.max()) for _, kernel in specs)
    radius = max(max(kernel.shape) // 2 for _, kernel in specs)
    fig, axes = plt.subplots(2, 4, figsize=(10.5, 4.7), layout="constrained")
    for ax, (label, kernel) in zip(axes.flat, specs):
        padded = np.zeros((2 * radius + 1, 2 * radius + 1), np.float32)
        h, w = kernel.shape
        y, x = radius - h // 2, radius - w // 2
        padded[y:y+h, x:x+w] = kernel
        image = ax.imshow(padded, vmin=0, vmax=limit, cmap="magma", interpolation="nearest",
                          extent=(-radius - 0.5, radius + 0.5, radius + 0.5, -radius - 0.5))
        ax.set_title(label, fontsize=10)
    fig.colorbar(image, ax=axes, shrink=0.75, label="Normalized PSF weight")
    path = root / "psf.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    return figure(root, path, f"PSF · {axial.provenance} · 各核总能量为 1，使用相同色标", css="chart")


def profiles(root: Path, history: Path, matrix: list, full: list, config: dict) -> str:
    old = read_json(history / "case-measurements" / "case-profiles.json")
    rim = old["rim"]
    old_x, old_y = rim["roi_camera_xy"]
    left, right = 245, 369
    rows = rim["roi_rows"]
    xs = np.arange(left, right)
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.65), sharey=True, layout="constrained")
    for z, values in rim["raw"].items():
        axes[0].plot(xs, values[left:right], label=f"Raw Z {int(z):+d}")
    measurements = {"rim": {"camera_x": [old_x + left, old_x + right],
                            "camera_rows": [old_y + row for row in rows], "outputs": {}}, "spot": {}}
    key = f"wall-{config['rois']['matrix_side']}"
    for label, runs in (("ROI", matrix), ("full", full)):
        match = next(((path, view) for path, view in runs if view["view"] == rim["view"]), None)
        if match is None:
            continue
        path, view = match
        case = view["cases"][key]
        x, y = case["camera"]["x"], case["camera"]["y"]
        sample = ROI(old_x + left - x, old_y + rows[0] - y, right - left, rows[1] - rows[0])
        if not sample.fits(case["size"], case["size"]):
            continue
        for method, record in case["methods"].items():
            if method == "E01full" or not record.get("usable", True):
                continue
            data = luma(read_image(path.parent / key / record["file"]).astype(np.float32))
            line = sample.crop(data).mean(axis=0)
            smooth = cv2.GaussianBlur(line.reshape(1, -1), (0, 0), 1.25).ravel()
            valley = int(np.argmin(smooth[298-left:342-left])) + 298 - left
            low = float(smooth[valley])
            high = float(np.median(smooth[min(valley+10, len(smooth)-1):valley+25]))
            width = None
            if high - low >= 5:
                crossings = []
                for level in (0.1, 0.9):
                    target = low + level * (high - low)
                    hits = np.flatnonzero(smooth[valley+1:] >= target)
                    if len(hits):
                        index = int(hits[0]) + valley + 1
                        crossings.append(index - 1 + float((target - smooth[index-1]) / (smooth[index] - smooth[index-1])))
                if len(crossings) == 2:
                    width = crossings[1] - crossings[0]
            measurements["rim"]["outputs"][f"{label}-{method}"] = {
                "valley_offset_from_original_roi_x": int(xs[valley]), "valley_level": low,
                "right_rise_10_90_px": width, "profile": line.tolist()}
            if label == "ROI" and method in ("E00", "E01", "E04", "E08", "E09", "E10", "A01"):
                axes[1].plot(xs, line, label=method)
    for title, ax in zip(("Source focal planes", "Matched restoration ROIs"), axes):
        ax.set(title=title, xlabel="Horizontal position in original wall ROI (px)", ylabel="Mean luma (code values)")
        if ax.lines:
            ax.legend(fontsize=7)
        ax.grid(alpha=0.18)
    rim_path = root / "rim-profiles.png"
    fig.savefig(rim_path, dpi=150)
    plt.close(fig)
    spot = old["spot"]
    path, view = next((path, view) for path, view in matrix if view["view"] == spot["view"])
    case = view["cases"][key]
    bx, by = spot["roi_camera_xy"]
    x, y, w, h = spot["roi_xywh"]
    x, y = bx+x-case["camera"]["x"], by+y-case["camera"]["y"]
    signals = {}
    for method, record in case["methods"].items():
        if record.get("usable", True) and method != "E01full":
            data = luma(read_image(path.parent / key / record["file"]).astype(np.float32))
            signals[method] = float(data[y:y+h, x:x+w].mean())
    measurements["spot"] = {"camera": [bx + spot["roi_xywh"][0], by + spot["roi_xywh"][1], w, h],
                            "source": spot["raw"], "outputs": signals}
    fig, axes = plt.subplots(1, 2, figsize=(11.4, 3.4), sharey=True, layout="constrained")
    axes[0].plot([row["z"] for row in spot["raw"]], [row["mean_luma"] for row in spot["raw"]], lw=2)
    axes[0].set(xlabel="Z token in filename", ylabel="Mean luma (code values)", title="Source focal planes")
    names = [name for name in ("E00", "E01", "E04", "E05", "E07", "E08", "E09", "E10", "A01") if name in signals]
    axes[1].bar(names, [signals[name] for name in names], color="#427f74")
    axes[1].set(title="Same 15 × 13 px camera region", ylim=(0, 255))
    for ax in axes:
        ax.grid(axis="y", alpha=0.17)
    spot_path = root / "spot-profile.png"
    fig.savefig(spot_path, dpi=150)
    plt.close(fig)
    write_json(root / "profiles.json", measurements)
    return (figure(root, rim_path, "29 层短栈右外壁。左为原片，右为相同位置的融合剖面。", css="chart")
            + figure(root, spot_path, "同一小区域跨焦层亮度反转及各结果的平均亮度。", css="chart")
            + link(root, root / "profiles.json", "剖面数据、主谷位置和 10–90% 右缘宽度"))


def cases(root: Path, runs: list[tuple[Path, dict]], stage: str) -> str:
    entries = []
    order = ("E00", "E01", "E01full", "E02", "E03", "E04", "E05", "E06", "E01R", "E07",
             "E08", "E09", "E10", "N00", "N01", "A01")
    for path, view in runs:
        folder = path.parent
        process = read_json(folder / "run.json")
        rss = process["peak_rss_bytes"] / 2**20 if process["peak_rss_bytes"] is not None else None
        listing = [f'<details><summary>{escape(view["view"])} · {view["frames"]} 层</summary>',
                   f'<p class="subtle">进程 {number(process["elapsed_s"], 2)} s · '
                   f'采样峰值 RSS {number(rss, 0)} MiB · '
                   f'{link(root, folder / "process.log", "执行日志")} · '
                   f'{link(root, path, "各 ROI 参数与指标")} · '
                   f'{link(root, folder / "request.json", "任务配置")} · '
                   f'{link(root, folder / "run.json", "进程记录")}</p>']
        if stage == "full":
            listing.append('<div class="panels">' + "".join(figure(
                root, folder / method["preview"], f"{key} · {method['size'][0]} × {method['size'][1]}",
                target=method["path"]) for key, method in view["full"].items()) + "</div>")
        for name, case in view["cases"].items():
            location = case["camera"]
            base = folder / name
            best = case["source"]
            listing.append(f'<details><summary>{escape(name)} · x={location["x"]}, y={location["y"]}'
                           f' · {location["width"]} × {location["height"]}</summary><div class="panels">')
            listing.append(figure(root, base / "source.png", f'原始焦层 SN {best["sn"]} · Z {best["z"]:+d}', css="roi"))
            for method in order:
                if method not in case["methods"]:
                    continue
                data = case["methods"][method]
                label = METHODS.get(method, "整图自研基准的同位置裁片")
                if not data.get("usable", True):
                    label += " · 配对可信度不足"
                listing.append(figure(root, base / data["file"], f"{method} · {label}", css="roi roi-method", method=method))
            listing.append("</div>")
            links = [link(root, case["focus_plot"], "原始焦层曲线")]
            for method in order:
                diff = base / f"{method}-difference.png"
                maps = [("depth-index.png", "索引"), ("confidence.png", "置信度"),
                        ("depth-continuous.png", "亚焦层"), ("support.png", "模型支持"),
                        ("residual-initial.png", "初始残差"), ("residual-final.png", "复原残差")]
                files = [(base / method / file, label) for file, label in maps if (base / method / file).is_file()]
                if diff.is_file():
                    files.append((diff, "亮度差"))
                if files:
                    links.append(method + " " + " / ".join(link(root, file, label) for file, label in files))
            listing.append('<p class="subtle">' + " · ".join(links) + "</p></details>")
        listing.append("</details>")
        entries += listing
    return "".join(entries)


def summarize_records(root: Path, groups: dict, study: dict) -> dict:
    rows, audit = [], {}
    for stage, runs in groups.items():
        files = 0
        for path, view in runs:
            for name, case in view["cases"].items():
                for method, record in case["methods"].items():
                    file = path.parent / name / record["file"]
                    if sha256(file) != record["sha256"]:
                        raise ValueError(f"Changed comparison image: {file}")
                    files += 1
                    rows.append({"stage": stage, "split": view["split"], "view": view["view"], "roi": name,
                                 "method": method, "elapsed_s": record.get("elapsed_s"),
                                 "usable": record.get("usable", True), **record["metrics"]})
            for record in view.get("full", {}).values():
                if sha256(Path(record["path"])) != record["sha256"]:
                    raise ValueError(f"Changed full-resolution image: {record['path']}")
                files += 1
        audit[stage] = {"completed_views": len(runs), "verified_png": files,
                        "frame_visits": sum(view["frames"] for _, view in runs)}
    write_csv(root / "roi-metrics.csv", rows)
    indices = {}
    for split, digest in study["inputs"].items():
        path = root / "inputs" / f"{split}.json"
        if sha256(path) != digest:
            raise ValueError(f"An input index has changed: {path}")
        data = read_json(path)
        indices[split] = {"views": len(data["views"]), "frames": len(data["frames"]), "sha256": digest}
    write_json(root / "audit.json", {"stages": audit, "indices": indices})
    return audit


def render(root: Path, findings: Path | None = None) -> None:
    study = read_json(root / "study.json")
    config, history = study["config"], Path(study["historical_root"])
    locked = read_json(root / "development-lock.json")
    holdout = read_json(root / "holdout-quality.json")
    groups = {stage: collect_stage(root, stage) for stage in ("search", "matrix", "validate", "full")}
    post = root / "full-post"
    post_quality = None
    if (post / "full").is_dir():
        post_study = read_json(post / "study.json")
        post_lock = read_json(post / "development-lock.json")
        if post_study != study or post_lock["parameters"] != locked["parameters"]:
            raise ValueError("The supplementary full-resolution run changed the frozen inputs or settings.")
        groups["full-post"] = collect_stage(post, "full")
        post_quality = stage_quality(post, config, "full")
    audit = summarize_records(root, groups, study)
    full_quality = stage_quality(root, config, "full")
    write_json(root / "full-quality.json", full_quality)
    if post_quality is not None:
        write_json(root / "full-post-quality.json", post_quality)
    finalist = locked["finalist"]
    name = f"{finalist} {METHODS[finalist]}" if finalist else "无晋级候选"
    comparison_method = finalist or "E04"
    direct, direct_table = helicon_comparison(groups["validate"], config["rois"]["matrix_side"], comparison_method)
    local, local_table = alignment_sensitivity(history, groups["validate"], config["rois"]["matrix_side"],
                                               comparison_method)
    comparisons = {"candidate": comparison_method, "holdout": direct, "local_translation_sensitivity": local}
    post_table = ""
    if comparison_method != "E04" and "E04" in config["validation_methods"]:
        post_local, post_table = alignment_sensitivity(history, groups["validate"], config["rois"]["matrix_side"], "E04")
        comparisons["E04_local_translation_sensitivity"] = post_local
    write_json(root / "helicon-comparison.json", comparisons)
    camera = {}
    for stage in ("matrix", "validate", "full"):
        pairs = {}
        for _, run in groups[stage]:
            for case in run["cases"].values():
                if case["size"] != config["rois"]["matrix_side"]:
                    continue
                methods = case["methods"]
                for key in ("E01R", "E07", "E08"):
                    if key in methods:
                        pairs.setdefault(key, []).append((methods["E01"]["metrics"], methods[key]["metrics"],
                                                           case["region"]))
        camera[stage] = {key: paired_quality(data, config["gate"]) for key, data in pairs.items()}
    write_json(root / "camera-baseline-comparison.json", camera)
    title = "新打光花粉 · 景深合成与反卷积"
    output = ["<!doctype html><html lang='zh-CN'><meta charset='utf-8'><meta name='viewport' "
              f"content='width=device-width,initial-scale=1'><title>{title}</title><style>{CSS}</style><body><main>",
              f"<header><h1>{title}</h1><p>实拍输入为 E:\\新打光方案\\各焦层图片。"
              f'在 {audit["matrix"]["completed_views"]} 个开发视野比较 E00–E10，'
              f'冻结参数后检查 {audit["validate"]["completed_views"]} 个留出视野与 '
              f'{audit["full"]["completed_views"]} 个整图视野。</p>',
              '<nav><a href="#results">质量统计</a><a href="#profiles">原片与边缘剖面</a>'
              '<a href="#full">整图</a><a href="#matrix">开发裁片</a><a href="#validate">留出裁片</a>'
              '<a href="#evidence">复现记录</a></nav></header>',
              f'<section id="results"><h2>质量统计</h2><p>开发筛选结果为 {escape(name)}。'
              '细节幅度误差减少越大越好。源结构相关越高越好，背景残差越低越好。'
              '所有指标基于同位置像素和源焦层，Helicon B 用作商业参考。</p>']
    if findings is not None:
        review = read_json(findings)
        output += [f"<p>{escape(note)}</p>" for note in review["observations"]]
    for label, table in (("512 × 512 开发", locked["quality"]), ("冻结参数后的留出", holdout),
                         ("整图同位置裁片", full_quality)):
        output.append(f"<h3>{label}</h3>{quality_table(table)}")
    if post_quality is not None:
        output.append(f"<h3>后置 Wiener 的整图复验</h3>{quality_table(post_quality)}")
    output += [f"<h3>留出集中的 {comparison_method} 与 Helicon B</h3>",
               '<p>固定像素位置直接比较。Helicon 的配准形变会改变局部位置，'
               '另用 48 px 源锚点模板逐块复核，允许最多 8 px 的横向和纵向平移。</p>',
               direct_table, local_table]
    if post_table:
        output += ["<h3>留出集中的 E04 与 Helicon B</h3>", post_table]
    output += [
               '</section><section id="profiles"><h2>原片与边缘剖面</h2>',
               profiles(root, history, groups["matrix"], groups["full"], config),
               psf_gallery(root, config, locked), '</section>',
               '<div class="tools"><button id="pixels" type="button" aria-pressed="false">原像素 1:1</button>'
               '<label for="method">裁片比较</label><select id="method"><option value="">所有方法</option>'
               + "".join(f'<option value="{key}">{key} {escape(value)}</option>'
                         for key, value in METHODS.items() if key not in {"E00", "E01"})
               + "</select></div>"]
    for stage, label in (("full", "4096 × 3000 整图验证"), ("matrix", "开发裁片和诊断图"),
                         ("validate", "留出采集裁片和诊断图")):
        output += [f'<section id="{stage}"><h2>{label}</h2>', cases(root, groups[stage], stage)]
        if stage == "full" and post_quality is not None:
            output += ["<h3>同视野后置 Wiener</h3>", cases(root, groups["full-post"], stage),
                       link(root, root / "full-post-quality.json", "后置 Wiener 整图统计")]
        output.append("</section>")
    synthetic = read_json(root / "synthetic" / "result.json")
    output += ['<section id="synthetic"><h2>合成退化对照</h2>'
               '<p>解析纹理和已知深度。RMSE 采用内区的 8 位亮度量级。栈重建从已知深度加入固定偏差后初始化。</p>',
               '<div class="panels">', figure(root, root / "synthetic" / "truth.png", "已知合成纹理")]
    for group in (synthetic["single_image"], synthetic["stack"]):
        for key, row in group.items():
            output.append(figure(root, root / "synthetic" / row["file"], f'{key} · RMSE {row["rmse_levels"]:.3f}'))
    output += ["</div></section>", '<section id="evidence"><h2>复现记录</h2>',
               '<p>差值图以 128 为零，亮度变化每级映射为 8 个灰阶。残差图使用 0–40 个亮度等级，'
               '在模型支持区域内显示。深度索引从 1 开始，连续深度将 0 到层数减一映射至 16 位。'
               '整图链接保留实际输出尺寸，Helicon 和原生引擎的坐标平移见视野记录。</p>',
               "<p>" + " · ".join(link(root, root / file, label) for file, label in
                                  (("study.json", "完整配置与输入哈希"), ("audit.json", "证据审计"),
                                   ("roi-metrics.csv", "裁片指标"), ("search-summary.csv", "参数搜索汇总"),
                                   ("search-observations.csv", "参数搜索明细"), ("development-lock.json", "冻结参数"),
                                   ("holdout-quality.json", "留出统计"), ("full-quality.json", "整图统计"),
                                   ("helicon-comparison.json", "Helicon 同窗比较"),
                                   ("camera-baseline-comparison.json", "逐层方案与未配准基准"),
                                   ("synthetic/result.json", "合成数据配置和指标"), ("native-doctor.json", "固定引擎实测"),
                                   ("pytest.txt", "pytest 记录"), ("benchmark.log", "串行运行日志"),
                                   ("verify-source-after.log", "原片复核")) if (root / file).is_file()) + "</p>",
               "</section></main>", f"<script>{SCRIPT}</script></body></html>"]
    write_text(root / "report.html", "\n".join(output))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--findings", type=Path)
    args = parser.parse_args()
    render(args.root.resolve(), args.findings)
