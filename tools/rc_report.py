"""Freeze the measured RC candidate and publish its paired evidence."""
from __future__ import annotations

from dataclasses import asdict
from html import escape
from pathlib import Path
import random

import cv2
import numpy as np
import yaml

from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_engine import PollenEDFEngine
from pollen_edf.rc_engine import rc_options
from pollen_edf.records import read_json, timestamp, write_json, write_text
from deconvolution_benchmark import write_csv
from detail_oracle import results
from rc_selection import case_pairs, describe, development, metric, paired, postprocess, violations
from v02_measure import png


def _settings(runs, name):
    for _, run in runs.values():
        for case in run["cases"].values():
            if name in case["methods"]:
                return case["methods"][name]["params"]
    raise ValueError(f"No successful result with options for {name}.")


def _phase_results(root, name):
    return results(root, name) if (root / name).is_dir() else {}


def _freeze(path, data):
    if path.is_file():
        if read_json(path) != data:
            raise ValueError(f"Existing outcome lock changed: {path}")
    else:
        write_json(path, data)


def finish_study(root, views, spec, run_views, *, report_only=False) -> None:
    gates = spec["config"]["quality"]
    ablation = _phase_results(root, "texture-ablation")
    if not ablation:
        raise ValueError("Run the development ablations before candidate selection.")
    _, example = next(iter(ablation.values()))
    case = next(iter(example["cases"].values()))
    detail_modes = [name for name in case["methods"] if name.startswith("RC") and name != "RC00"]
    stage_b = development(ablation, detail_modes, gates)
    _freeze(root / "texture-ablation" / "selection.json", stage_b)
    precursor = stage_b["parent_for_reversal"]
    original = _settings(ablation, precursor)
    endpoint_evidence = any(
        row["roi"].startswith("20250423_000246_v008/small/")
        for row in stage_b["variants"].get(precursor, {}).get("vs_rc00", {}).get("severe", [])
    )
    parent = f"{precursor}-guard" if endpoint_evidence and original["mode"] == "power" else precursor
    base = {**original, "endpoint_guard": 4} if parent != precursor else original
    corrected = {**base, "reversal": True}
    variants = {**({precursor: original, "RC00": _settings(ablation, "RC00")} if parent != precursor else {}),
                parent: base, "RC05-HM": {**corrected, "reversal_low": False}, "RC05": corrected,
                "RC06-base": {**base, "wiener": True}, "RC06-HM": {**corrected, "reversal_low": False, "wiener": True},
                "RC06": {**corrected, "wiener": True}}
    spec = {**spec, "helicon_radius": stage_b["helicon_radius"]}
    dev = {view: item for view, item in views.items() if item["split"] == "dev"}
    if not report_only:
        run_views(root, "reversal-correction", dev, spec, variants, detail_parent=parent)
    optical = _phase_results(root, "reversal-correction")
    if not optical:
        raise ValueError("No complete constrained-reversal and Wiener comparison.")
    stage_cd = postprocess(optical, parent, gates)
    if parent != precursor:
        stage_cd["endpoint_guard"] = {"parent": precursor, "guarded": parent,
                                      "paired": paired(optical, parent, precursor, gates),
                                      "vs_base": paired(optical, parent, "RC00", gates),
                                      "vs_d05": paired(optical, parent, "B06", gates)}
    _freeze(root / "reversal-correction" / "selection.json", stage_cd)
    feather_trials = {}
    if stage_cd["corrected"] == parent:
        feather_params = {name: {**corrected, "reversal_feather": width}
                          for name, width in (("RC05-F6", 6), ("RC05-F10", 10))}
        feather_methods = {"RC05-F6": "RC06-F6", "RC05-F10": "RC06-F10"}
        tests = {parent: base, "RC06-base": {**base, "wiener": True}, **feather_params,
                 **{wiener: {**feather_params[name], "wiener": True} for name, wiener in feather_methods.items()}}
        if not report_only:
            run_views(root, "reversal-feather", dev, spec, tests, detail_parent=parent)
        feather_trials = _phase_results(root, "reversal-feather")
        if feather_trials:
            check = postprocess(feather_trials, parent, gates, feather_methods)
            _freeze(root / "reversal-feather" / "selection.json", check)
            stage_cd["edge_feather_trial"] = check
            if check["corrected"] != parent:
                stage_cd["corrected"] = check["corrected"]
                stage_cd["wiener_candidate"] = check["wiener_candidate"]
                stage_cd["wiener"] = check["wiener"]
                stage_cd["wiener_reasons"] = check["wiener_reasons"]
                stage_cd["quality_recipe"] = check["quality_recipe"]
                variants.update(tests)
    chosen = stage_cd["quality_recipe"]
    best_detail = stage_b["best_detail"]
    quality = variants[chosen]
    qualified = rc_options(quality)
    speed = {**quality, "tile_workers": min(4, spec["config"]["threads"]) if qualified.local else 1,
             "compact_fixed_weights": qualified.mode == "power" and not qualified.adaptive_power}
    full_options = {chosen: quality} if rc_options(speed) == qualified else {"RC07": speed}
    evaluated = next(iter(full_options))
    full_views = {view: views[view] for view in spec["config"]["full_views"]}
    representative = spec["config"]["full_views"][0]
    full_views = {view: {**item, "extras": (
        {**({"RC-serial": quality} if evaluated == "RC07" else {}),
         **({"RC00": _settings(ablation, "RC00")} if evaluated != "RC00" else {}),
         **({best_detail: _settings(ablation, best_detail)} if parent == "RC00" and evaluated != best_detail else {})}
        if view == representative else {})} for view, item in full_views.items()}
    freeze = {"selected_for_full": evaluated, "parent": parent, "development_recipe": chosen,
              "best_detail_ablation": best_detail, "parameters": asdict(rc_options(speed)), "gate": gates,
              "helicon_radius": stage_b["helicon_radius"], "engine": PollenEDFEngine().validate_environment().record(),
              "feature_index_sha256": sha256(root / "feature-dataset" / "index.json"),
              "inputs": read_json(root / "inputs" / "audit.json"),
              "validation_status": "historical new-lighting only; independent production acceptance pending"}
    lock = root / "freeze.json"
    if not lock.is_file():
        _freeze(lock, freeze)
    elif not report_only:
        _freeze(lock, freeze)
    else:
        freeze = read_json(lock)
    write_text(root / "frozen-rc.yaml", yaml.safe_dump(freeze["parameters"], sort_keys=False))
    if not report_only:
        run_views(root, "full-resolution", full_views, spec, full_options)
        historical = {view: item for view, item in views.items() if item["split"] == "holdout"}
        run_views(root, "regression", historical, spec, full_options)
    all_fields = _phase_results(root, "full-resolution")
    regression = _phase_results(root, "regression")
    full_paired = {ref: paired(all_fields, evaluated, ref, gates) for ref in ("B00", "B01", "B02", "B03", "B04", "B05", "B06", "B07-r8", "B07-r5")}
    historical_paired = {ref: paired(regression, evaluated, ref, gates) for ref in ("B00", "B01", "B03", "B06")}
    overall = {**freeze, "development": stage_b, "restoration": stage_cd, "full_paired": full_paired,
               "historical_paired": historical_paired, "full_views_completed": sum(
                   run["full"].get(evaluated, {}).get("status") == "success" for _, run in all_fields.values()),
               "historical_views_completed": len(regression)}
    print(f"RC full-run recipe {evaluated} ({chosen}); {overall['full_views_completed']} full fields", flush=True)
    write_reports(root, overall, {"texture-ablation": ablation, "reversal-correction": optical, "reversal-feather": feather_trials,
                                  "full-resolution": all_fields, "regression": regression},
                  spec["config"]["blind_seed"])


def _performance(runs) -> list[dict]:
    rows = []
    for view, (path, run) in runs.items():
        for name, record in run["full"].items():
            stages = record["stage"]
            peak = record["peak_rss_bytes"]
            rows.append({"view": view, "split": run["split"], "method": name, "status": record["status"],
                         "layers": len(record["input_sha256"]), "end_to_end_s": record["end_to_end_s"],
                         "peak_rss_mib": peak / 1024**2 if peak else None,
                         **{key: value for key, value in stages.items()
                            if isinstance(value, (int, float))},
                         "sha256": record["files"].get("fused.png", {}).get("sha256"),
                         "execution_log": str(path / name / "execution.log")})
    return rows


def _pixel_comparison(left: dict, right: dict) -> dict:
    a, b = read_image(Path(left["output"])), read_image(Path(right["output"]))
    if a.shape != b.shape:
        return {"same_shape": False}
    delta = np.max(np.abs(a.astype(np.int16) - b), axis=2)
    return {"same_shape": True, "changed_pixels": int(np.count_nonzero(delta)),
            "changed_fraction": float(np.count_nonzero(delta) / delta.size), "max_abs_code_delta": int(delta.max())}


def _parity(runs, winner):
    for _, run in runs.values():
        methods = run["full"]
        if "RC-serial" in methods and methods["RC-serial"]["status"] == "success" and methods[winner]["status"] == "success":
            record = _pixel_comparison(methods[winner], methods["RC-serial"])
            record.update(view=run["view"], serial_s=methods["RC-serial"]["end_to_end_s"],
                          candidate_s=methods[winner]["end_to_end_s"])
            return record
    return {}


def _aligned_amplitude(runs, winner, reference):
    effects = []
    for identifier, group, case, candidate, baseline in case_pairs(runs, winner, reference):
        if case["region"] != "small":
            continue
        for point in case["probes"]:
            key = point["id"]
            a = candidate["features"].get(key, {}).get("high_aligned_transfer")
            b = baseline["features"].get(key, {}).get("high_aligned_transfer")
            if a is not None and b is not None:
                effects.append((f"{identifier}/{key}", group, abs(b - 1) - abs(a - 1)))
    return describe(effects)


def _numeric_rows(phases):
    for stage, runs in phases.items():
        for view, (_, run) in runs.items():
            for case, item in run["cases"].items():
                for name, method in item["methods"].items():
                    for point in item["probes"]:
                        feature = method.get("metrics", {}).get("features", {}).get(point["id"], {})
                        yield {"stage": stage, "split": run["split"], "view": view, "case": case, "region": item["region"],
                               "probe": point["id"], "algorithm": name, "candidate_sn": point["source_sn"],
                               "camera_x": point["camera"]["x"], "camera_y": point["camera"]["y"],
                               "source_z": point["archive_z"], "match_available": bool(feature),
                               "scope": method.get("scope", method.get("provenance", {}).get("scope")),
                               **{key: value for key, value in feature.items() if isinstance(value, (float, int))}}


def _blind_review(root: Path, runs: dict, algorithm: str, radius: int, seed: int) -> dict:
    folder = root / "blind-review"
    folder.mkdir(exist_ok=True)
    reference = "B01" if radius == 5 else "B00"
    methods = (reference, "B03", "B06", algorithm)
    rows, key, snippets = [], {}, []
    randomizer = random.Random(seed)
    for view, (path, run) in sorted(runs.items()):
        for name, case in run["cases"].items():
            if case["region"] == "quiet" or any(not case["methods"].get(label, {}).get("metrics") for label in methods):
                continue
            index = f"{len(rows) + 1:03}"
            by_label = list(methods)
            randomizer.shuffle(by_label)
            sample = folder / index
            sample.mkdir(exist_ok=True)
            parent = path / "rois" / name
            png(sample / "source.png", read_image(parent / "source.png"))
            key[index] = {"view": view, "case": name, "mapping": dict(zip("ABCD", by_label))}
            images = [f'<figure><img src="{index}/source.png"><figcaption>原片自动候选</figcaption></figure>']
            for anonymous, label in zip("ABCD", by_label):
                png(sample / f"{anonymous}.png", read_image(parent / case["methods"][label]["file"]))
                images.append(f'<figure><img src="{index}/{anonymous}.png"><figcaption>{anonymous}</figcaption></figure>')
            snippets.append(f'<section><h2>样本 {index}</h2><div class="row">{"".join(images)}</div></section>')
            rows.append({"sample": index, "结构最完整": "", "最接近原片": "", "分类特征最可辨": "",
                         "伪影及图号": "", "复核者": "", "备注": ""})
    review = folder / "review.csv"
    mapping = {"seed": seed, "samples": key}
    _freeze(folder / "algorithm-key.json", mapping)
    if not review.is_file():
        write_csv(review, rows)
    header = ("<h1>盲测裁片</h1><p>按结构完整性、源层一致性、分类纹理与伪影填写 review.csv。"
              "所有图使用原像素与相同亮度映射。人工反馈待收集。</p>")
    write_text(folder / "index.html", _html("PollenEDF RC1 盲测", header + "".join(snippets)))
    return {"count": len(rows), "status": "awaiting human review", "set": "blind-review/index.html"}


def _comparison(folder, source, items, roi_name, algorithm, correction):
    origin, row = items
    if roi_name not in row["cases"]:
        return None
    value = row["cases"][roi_name]
    path = origin / "rois" / roi_name
    methods = ("Source", "B00", "B03", "B06", algorithm, correction)
    samples = []
    for name in methods:
        row = value["methods"].get(name, {})
        if name == "Source":
            image = read_image(path / "source.png")
        elif row.get("file"):
            image = read_image(path / row["file"])
        else:
            # An absent comparator needs its own caption, and never masquerades as a specimen.
            source_image = read_image(path / "source.png")
            image = np.full(source_image.shape, 240, np.uint8)
            name = f"{name} unavailable"
        canvas = np.full((image.shape[0] + 26, image.shape[1], 3), 245, np.uint8)
        canvas[26:] = image
        cv2.putText(canvas, name, (7, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (38, 38, 38), 1, cv2.LINE_AA)
        samples.append(canvas)
    figure = np.concatenate([np.concatenate(samples[:3], axis=1), np.concatenate(samples[3:], axis=1)])
    output = folder / f"{source}-{roi_name}.png"
    png(output, figure)
    return output


def _figures(root, full, optical, winner, comparison):
    folder = root / "report-assets"
    folder.mkdir(exist_ok=True)
    assets = []
    for view, case, phase in (
        ("20250423_000246_v004", "reversal", optical),
        ("20250423_000246_v008", "rim", full),
        ("20250423_004157_v005", "pale", full),
        ("20250423_004157_v014", "dark", full),
        ("20250423_000907_v009", "small", full),
    ):
        if view in phase:
            result = _comparison(folder, view, phase[view], case, winner if phase is full else comparison,
                                 "RC05" if phase is optical else "B04")
            if result is not None:
                assets.append(result.relative_to(root).as_posix())
    return assets


def _special_figures(root, phases, winner, parent):
    folder = root / "report-assets"
    assets = []
    target = "20250423_000246_v004"
    feather = phases.get("reversal-feather", {}).get(target)
    correction = phases["reversal-correction"].get(target)
    if feather and correction:
        labels = ("Raw SN36", "B00", "B05", parent, "RC05", "RC05-F10")
        first = correction[0] / "rois" / "reversal"
        second = feather[0] / "rois" / "reversal"
        paths = [first / f"{name}.png" for name in ("source", "B00", "B05", parent, "RC05")]
        paths.append(second / "RC05-F10.png")
        panels = []
        for label, path in zip(labels, paths):
            image = read_image(path)[90:166, 90:166]
            image = cv2.resize(image, (228, 228), interpolation=cv2.INTER_NEAREST)
            tile = cv2.copyMakeBorder(image, 0, 26, 0, 0, cv2.BORDER_CONSTANT, value=(244, 244, 244))
            cv2.putText(tile, label, (7, 246), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (35, 35, 35), 1, cv2.LINE_AA)
            panels.append(tile)
        cropped = folder / "reversal-native-pixel-enlargement.png"
        png(cropped, np.vstack([np.hstack(panels[:3]), np.hstack(panels[3:])]))
        assets.append(cropped.relative_to(root).as_posix())
        curve = _source_curves(folder, phases, correction, feather, target, parent)
        if curve:
            assets.append(curve.relative_to(root).as_posix())
    full = phases["full-resolution"]
    ranking = []
    for view, (path, result) in full.items():
        for case, value in result["cases"].items():
            if value["region"] != "small":
                continue
            candidate = value["methods"].get(winner, {}).get("metrics", {}).get("features", {})
            helicon = value["methods"].get("B00", {}).get("metrics", {}).get("features", {})
            for point in value["probes"]:
                key = point["id"]
                a, b = candidate.get(key, {}).get("high_error"), helicon.get(key, {}).get("high_error")
                if a is None or b is None:
                    continue
                ranking.append((b - a, view, case, point, path, value))
    ranking.sort(key=lambda item: item[:3])
    if ranking:
        for label, entry in zip(("worst", "typical", "best"), (ranking[0], ranking[len(ranking)//2], ranking[-1])):
            _, view, name, point, path, value = entry
            camera = value["camera"]
            roi = point["camera"]
            x, y = roi["x"] - camera["x"], roi["y"] - camera["y"]
            direction = path / "rois" / name
            tags = (f"Source SN {point['source_sn']}", "B00", "E04", "D05", winner)
            images = []
            # The same source layer was separately exported during the ROI pass.
            source_record = phases["texture-ablation"].get(view) or phases["regression"].get(view)
            if source_record is None:
                continue
            source = source_record[0] / "rois" / name / f"{point['id']}-source.png"
            if not source.is_file():
                continue
            images.append(read_image(source))
            for method in ("B00", "B03", "B06", winner):
                sample = read_image(direction / f"{method}.png")
                images.append(sample[y:y + roi["height"], x:x + roi["width"]])
            proven = []
            for tag, image in zip(tags, images):
                enlarged = cv2.resize(image, None, fx=4, fy=4, interpolation=cv2.INTER_NEAREST)
                panel = cv2.copyMakeBorder(enlarged, 0, 26, 0, 0, cv2.BORDER_CONSTANT, value=(244, 244, 244))
                cv2.putText(panel, tag, (6, panel.shape[0] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                            0.44, (35, 35, 35), 1, cv2.LINE_AA)
                proven.append(panel)
            output = folder / f"small-{label}-{view}-{name}-{point['id']}.png"
            png(output, np.hstack(proven))
            assets.append(output.relative_to(root).as_posix())
    return assets


def _source_curves(folder, phases, correction, feather, view, parent):
    record = phases["texture-ablation"].get(view)
    if record is None:
        return None
    from matplotlib.figure import Figure

    path, run = record
    case = run["cases"]["reversal"]
    source = path / "rois" / "reversal" / "source-stack.npz"
    point = next(row for row in case["probes"] if row["target"])
    camera = case["camera"]
    x = point["camera"]["x"] - camera["x"]
    y = point["camera"]["y"] - camera["y"]
    w, h = point["camera"]["width"], point["camera"]["height"]
    with np.load(source, allow_pickle=False) as saved:
        stack = saved["images"]
        sn = saved["sn"]
        means = [float(cv2.cvtColor(image[y:y+h, x:x+w].astype(np.float32), cv2.COLOR_BGR2GRAY).mean())
                 for image in stack]
    figure = Figure(figsize=(8.4, 4.5), layout="constrained")
    ax = figure.subplots()
    ax.plot(sn, means, color="#192b33", marker=".", linewidth=1.3, label="Observed focal planes")
    trials = correction[1]["cases"]["reversal"]["methods"]
    refined = feather[1]["cases"]["reversal"]["methods"]
    for name, row, color in (("Helicon B 8/4", trials["B00"], "#007a72"), ("D04", trials["B05"], "#285b97"),
                             ("RC guarded p=4", trials[parent], "#a34810"), ("RC05", trials["RC05"], "#91479c"),
                             ("RC05 taper 10 px", refined["RC05-F10"], "#737512")):
        mean = row["metrics"]["features"]["target"]["mean_luma"]
        ax.axhline(mean, color=color, linewidth=1.05, linestyle="--", label=f"{name}   {mean:.1f}")
    ax.set(xlabel="Source layer (SN ascending)", ylabel="Mean luma in the 15 × 13 px target", xlim=(1, len(sn)))
    ax.grid(alpha=0.22)
    ax.legend(loc="upper right", fontsize=8, frameon=True)
    figure.suptitle("Real contrast reversal · 20250423_000246_v004", fontsize=13)
    dest = folder / "reversal-source-curve.png"
    figure.savefig(dest, dpi=160)
    return dest


def _fmt(value, digits=3):
    return f"{value:.{digits}f}" if isinstance(value, (int, float)) else "待测"


def _html(title, body):
    return f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>{escape(title)}</title>
<style>body{{font:16px/1.6 system-ui,sans-serif;max-width:1250px;margin:32px auto;padding:0 20px;color:#13282d}}
table{{border-collapse:collapse;width:100%}}th,td{{border-bottom:1px solid #cad8d9;padding:7px;text-align:left}}
img{{max-width:none}}figure{{display:inline-block;margin:4px}}.row{{display:flex;overflow-x:auto}}a{{color:#006270}}
section{{margin:22px 0}}figcaption{{font-size:13px}}h1,h2{{line-height:1.25}}</style>{body}</html>"""


def _table(rows, columns):
    header = "".join(f"<th>{escape(label)}</th>" for _, label in columns)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(row.get(key, '')))}</td>" for key, _ in columns) + "</tr>"
                   for row in rows)
    return f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table>"


def write_reports(root, summary, phases, blind_seed):
    winner = summary["selected_for_full"]
    full, optical = phases["full-resolution"], phases["reversal-correction"]
    performance = _performance(full) + _performance(_phase_results(root, "performance-repeat"))
    parity = _parity(full, winner)
    blind = _blind_review(root, full, winner, summary["helicon_radius"], blind_seed)
    figures = _figures(root, full, optical, winner, summary["parent"])
    figures += _special_figures(root, phases, winner, summary["parent"])
    write_csv(root / "summary.csv", list(_numeric_rows(phases)))
    write_csv(root / "performance" / "views.csv", performance)
    gates = summary["gate"]
    d05 = summary["full_paired"]["B06"]
    reasons = violations(d05, gates)
    if metric(d05, "small_high_error", default=-1) < gates["minimum_d05_gain"]:
        reasons.append("small-particle high-band gain over D05")
    if summary["full_views_completed"] < 5:
        reasons.append("representative full field incomplete")
    if parity and (parity.get("max_abs_code_delta", 256) > 1 or parity.get("changed_fraction", 1) > 0.0005):
        reasons.append("lightweight rendition differs from its matched serial parent")
    aligned_amplitude = {
        phase: {ref: _aligned_amplitude(phases[phase], winner, ref) for ref in ("B00", "B01", "B03", "B04", "B06")}
        for phase in ("full-resolution", "regression")
    }
    summary.update(performance=performance, blind_review=blind, figures=figures, lightweight_parity=parity,
                   aligned_amplitude=aligned_amplitude, production_acceptance="pending", full_quality_reasons=reasons)
    write_json(root / "patch-ablation" / "summary.json", {
        name: row for name, row in summary["development"]["variants"].items() if name.startswith("RC02")})
    write_json(root / "detail-injection" / "summary.json", summary["development"]["variants"]["RC03"])
    write_json(root / "restoration" / "summary.json", summary["restoration"])
    write_json(root / "validation" / "status.json",
               {"independent_ma100": "pending", "reason": "The supplied captures have historical research exposure.",
                "historic_views_completed": summary["historical_views_completed"], "human_blind_review": blind["status"],
                "industrial_cpu_qualification": "pending"})
    write_json(root / "summary.json", summary)
    runs = {}
    for phase, data in phases.items():
        runs[phase] = {view: {"record": str(path / "run.json"), "result_sha256": sha256(path / "result.json"),
                             "input_sha256": run["input_sha256"], "baseline_evidence": run.get("baselines", {}),
                             "experiments": {key: value.get("status") for key, value in run.get("full", {}).items()}}
                       for view, (path, run) in data.items()}
    write_json(root / "manifest.json", {"release": "PollenEDF V1.0-RC1", "created_at": timestamp(),
                                       "freeze_sha256": sha256(root / "freeze.json"), "runs": runs,
                                       "machine": read_json(root / "machine.json"), "blind_review": blind})
    columns = (("method", "方法"), ("pairs", "配对"), ("median", "中位改善"), ("p10", "P10"), ("p90", "P90"),
               ("severe", "严重退化 ROI"))

    def quality_table(records, key="small_high_error"):
        data = []
        for name, record in records.items():
            stats = record["metrics"].get(key, {})
            row = {"method": name, "pairs": stats.get("n", 0), "severe": record["severe_roi_count"]}
            row.update({item: _fmt(stats.get(item)) for item in ("median", "p10", "p90")})
            data.append(row)
        return _table(data, columns)

    variants = {name: row["vs_d05"] for name, row in summary["development"]["variants"].items()}
    timing = [{"method": row["method"], "view": row["view"], "layers": row["layers"],
               "seconds": _fmt(row["end_to_end_s"], 2), "rss": _fmt(row["peak_rss_mib"], 0),
               "native": _fmt(row.get("native_eligible_fraction")), "status": row["status"]} for row in performance]
    picture_html = "".join(f'<figure><img src="{escape(path)}"><figcaption>{escape(Path(path).stem)}</figcaption></figure>'
                           for path in figures)
    status = "独立 M-A100 批次、人工盲测和工控机验收待完成。"
    body = (f"<h1>PollenEDF V1.0-RC1 实拍实验</h1><p>整图配方 {escape(winner)}。{status}</p>"
            f"<p>整图成功 {summary['full_views_completed']} 个，历史回归 {summary['historical_views_completed']} 个。</p>"
            "<p><a href='freeze.json'>冻结记录</a> · <a href='summary.json'>完整配对指标</a> · "
            "<a href='summary.csv'>逐结构 CSV</a> · <a href='manifest.json'>运行清单</a> · "
            "<a href='blind-review/index.html'>盲测图与评分表</a></p>"
            f"<h2>开发消融相对 D05 的小颗粒高频误差收益</h2>{quality_table(variants)}"
            f"<h2>整图配对</h2>{quality_table(summary['full_paired'])}"
            f"<p>同位置对齐后，小颗粒高频幅度误差相对 Helicon B 8/4 的中位收益为 "
            f"{_fmt(aligned_amplitude['full-resolution']['B00']['median'])}。配对分布见完整指标。</p>"
            f"<h2>历史回归配对</h2>{quality_table(summary['historical_paired'])}"
            f"<h2>新打光实拍原像素裁片</h2><div class='row' style='flex-wrap:wrap'>{picture_html}</div>"
            f"<h2>开发机性能</h2>{_table(timing, (('view', '视野'), ('method', '配方'), ('layers', '层数'), ('seconds', '秒'), ('rss', 'MiB'), ('native', '原生分析像素比例'), ('status', '状态')))}")
    write_text(root / "report.html", _html("PollenEDF V1.0-RC1", body))
