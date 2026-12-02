"""Generate the V1.1 offline HTML report from preserved experiment records."""
from __future__ import annotations

import argparse
import csv
from html import escape
import os
from pathlib import Path
from shutil import copyfile
from statistics import median
from urllib.parse import quote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from native_benchmark import latency, read_trials
from pollen_edf.records import read_json, write_json

MIB = 1024**2
STANDARD = [4096, 3000]
STUDIES = ("reference", "reference-expanded", "native-r1", "native-r2", "native-r3", "native-final",
           "native-sse2", "thread-sweep", "thread-sweep-192", "soak-121")


def link(path: Path, directory: Path, label: str) -> str:
    uri = quote(Path(os.path.relpath(path, directory)).as_posix())
    return f'<a href="{escape(uri)}">{escape(label)}</a>'


def table(headers, rows):
    return ("<div class='scroll'><table><thead><tr>" + "".join(f"<th>{h}</th>" for h in headers)
            + "</tr></thead><tbody>" + "".join("<tr>" + "".join(f"<td>{v}</td>" for v in row)
                                              + "</tr>" for row in rows) + "</tbody></table></div>")


def med(values):
    return median(values) if values else 0


def rss(row):
    return max(row.get("peak_rss_bytes") or 0, row.get("stages", {}).get("peak_rss_bytes") or 0) / MIB


def standard(rows):
    return [r for r in rows if r["status"] == "success" and r["frames"] == 50
            and [r["files"]["fused.png"][k] for k in ("width", "height")] == STANDARD]


def plot_tuning(assets, studies):
    fig, (thread, tile) = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for key, label in (("thread-sweep", "256 px"), ("thread-sweep-192", "192 px")):
        rows = studies.get(key, [])
        if not rows:
            continue
        counts = sorted({r["threads"] for r in rows})
        thread.plot(counts, [med([r["end_to_end_s"] for r in rows if r["threads"] == n]) for n in counts],
                    marker="o", label=label)
    tile_data = {256: [r for r in studies.get("thread-sweep", []) if r["threads"] == 12]}
    tile_data.update({int(key.split("-")[1]): rows for key, rows in studies.items() if key.startswith("tile-")})
    sizes = sorted(tile_data)
    tile.plot(sizes, [med([r["end_to_end_s"] for r in tile_data[n]]) for n in sizes], marker="o", color="#188074")
    thread.set(xlabel="Requested threads", ylabel="End-to-end P50 (s)", title="Thread scaling")
    tile.set(xlabel="Tile extent (px)", title="12 threads")
    for axis in (thread, tile):
        axis.grid(alpha=0.25)
    thread.legend(frameon=False)
    fig.savefig(assets / "tuning.png", dpi=150)
    plt.close(fig)


def plot_soak(assets, soak):
    fig, (timing, memory) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, layout="constrained")
    axis = list(range(1, len(soak) + 1))
    timing.plot(axis, [r["end_to_end_s"] for r in soak], color="#176a88", lw=1.1)
    timing.axhline(10, color="#b2493a", linestyle="--", lw=1, label="10 s target")
    timing.set(ylabel="End-to-end (s)", ylim=(0, max(11, max(r["end_to_end_s"] for r in soak) * 1.1)))
    timing.legend(loc="upper right", frameon=False)
    for key, label, color in (("private_bytes", "Private commit", "#188074"), ("rss_bytes", "Working set", "#a05930")):
        memory.plot(axis, [r["post_verify_resources"][key] / MIB for r in soak], label=label, color=color)
    memory.set(xlabel="Serial view number", ylabel="After verification (MiB)")
    for a in (timing, memory):
        a.grid(alpha=0.25)
    memory.legend(frameon=False)
    fig.savefig(assets / "soak.png", dpi=150)
    plt.close(fig)


def write_trials(path, series):
    headers = ("study", "sequence", "view", "frames", "threads", "tile_size", "end_to_end_s", "peak_rss_mib",
               "mean_cpu_cores", "rss_after_mib", "private_after_mib", "handles", "fused_sha256", "status")
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        csv_out = csv.writer(stream)
        csv_out.writerow(headers)
        for name, rows in series.items():
            for i, row in enumerate(rows, 1):
                stages = row.get("stages", {})
                post = row.get("post_verify_resources", {})
                mean = stages.get("mean_cpu_cores") or (stages.get("cpu_seconds", 0) / stages["worker_seconds"]
                                                       if stages.get("worker_seconds") else None)
                csv_out.writerow((name, i, row["view"], row["frames"], row["options"]["threads"],
                                  row["options"].get("tile_size"), row["end_to_end_s"], rss(row), mean,
                                  post.get("rss_bytes", 0) / MIB if post else None,
                                  post.get("private_bytes", 0) / MIB if post else None, post.get("handles"),
                                  row["files"].get("fused.png", {}).get("sha256"), row["status"]))


def gallery(assets, quality):
    picks = (
        ("20250423_000246_v004", "wall"), ("20250423_000246_v004", "reversal"),
        ("20250423_000246_v008", "rim"), ("20250423_000907_v009", "small"),
        ("20250423_004157_v014", "dark"), ("20250423_004157_v003", "small"),
    )
    groups = []
    for view, case in picks:
        folder = quality / view / "rois" / case
        if not folder.is_dir():
            continue
        figures = []
        for name, label in (("source", "源焦层"), ("rc07", "RC07"), ("native", "Native"), ("difference", "绝对差")):
            target = assets / f"{view}-{case}-{name}.png"
            copyfile(folder / f"{name}.png", target)
            figures.append(f'<figure><figcaption>{label}</figcaption><img src="assets/{target.name}" '
                           f'alt="{label} {view} {case}" loading="lazy"></figure>')
        groups.append(f"<h3>{view} · {case}</h3><div class='gallery'>{''.join(figures)}</div>")
    return "".join(groups)


def text_log(path):
    data = path.read_bytes()
    encoding = "utf-16" if data.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8"
    return data.decode(encoding).replace("\r\r\n", "\n").replace("\r\n", "\n")


def verification(root, assets, output):
    notes = []
    for name in ("pytest.txt", "pytest-native.txt", "pytest-sanitize.txt"):
        log = root / name
        if log.is_file():
            (assets / name).write_text(text_log(log), encoding="utf-8", newline="\n")
            notes.append(link(assets / name, output, name))
    text = "<p>" + " · ".join(notes) + "</p>" if notes else ""
    fallback = root / "fallback/trials.json"
    if fallback.is_file():
        item = read_trials(fallback.parent)[0]
        if item.get("fallback", {}).get("status") == "success":
            path = Path(item["fallback"]["record"])
            record = read_json(path)
            size = record["png"]
            text += (f'<p>29 层短栈强制超时后，Helicon B 8/4 实际返回 '
                     f'{size["width"]}×{size["height"]}，耗时 {record["elapsed_s"]:.2f} 秒。'
                     f'原生失败和回退分别记录。 {link(path, output, "回退证据")}</p>')
    return text


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("study", type=Path)
    p.add_argument("--quality", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True, help="Directory for HTML and self-contained evidence assets.")
    p.add_argument("--commit", required=True)
    args = p.parse_args()
    root, output, quality_path = args.study.resolve(), args.output.resolve(), args.quality.resolve()
    assets = output / "assets"
    assets.mkdir(parents=True, exist_ok=True)
    keys = (*STUDIES, *(path.name for path in sorted(root.glob("tile-*"))))
    studies = {key: read_trials(root / key) for key in keys if (root / key / "trials.json").is_file()}
    quality = read_json(quality_path / "summary.json")
    reference = {r["view"]: r for r in studies["reference"]}
    final = standard(studies["native-final"])
    soak = studies.get("soak-121", [])
    native_stats = latency([r["end_to_end_s"] for r in final])
    soak_stats = latency([r["end_to_end_s"] for r in standard(soak)])
    engine = read_json(root / "native-final/run.json")
    write_trials(assets / "performance.csv", studies)
    write_json(assets / "quality.json", quality)
    write_json(assets / "engine-lock.json", {
        "git_commit": args.commit, "frozen_rc_sha256": engine["frozen_rc_sha256"], "machine": engine["machine"],
        "binary": {key: val for key, val in engine["engine"].items() if key not in ("library", "executable")},
        "reference_version": read_json(root / "reference/run.json")["engine"],
    })
    write_json(assets / "reference-freeze.json", {
        "frozen_rc_sha256": engine["frozen_rc_sha256"],
        "ordered_source_and_result_sha256": {
            row["view"]: {"inputs": row["input_sha256"], "fused_png": row["files"]["fused.png"]["sha256"],
                          "end_to_end_s": row["end_to_end_s"], "pixels": [row["files"]["fused.png"][dimension]
                                                                        for dimension in ("width", "height")]}
            for row in (*studies["reference"], *studies.get("reference-expanded", []))
            if row["status"] == "success"
        },
        "engine_identities": {key: read_json(root / key / "run.json")["engine"]["identity_sha256"]
                              for key in studies},
    })
    for name, rel in (("rc07-profile.json", "rc-profile/profile.json"), ("focus-stack.json", "focus-stack-verification.json"),
                      ("soak-summary.json", "soak-121/summary.json"), ("iteration-quality.json", "iteration-quality.json"),
                      ("build-provenance.json", "build-provenance.json"),
                      ("lab-cli-verification.json", "lab-cli-verification.json")):
        if (root / rel).is_file():
            copyfile(root / rel, assets / name)
    plot_tuning(assets, studies)
    if soak:
        plot_soak(assets, soak)

    view_rows = []
    for view, ref in reference.items():
        rows = [r for r in studies["native-final"] if r["view"] == view and r["status"] == "success"]
        if not rows:
            continue
        middle = med([r["end_to_end_s"] for r in rows])
        view_rows.append((view, ref["frames"], f'{ref["end_to_end_s"]:.3f}', f"{middle:.3f}",
                          f'{ref["end_to_end_s"] / middle:.1f}×', f"{max(map(rss, rows)):.0f}",
                          link(Path(ref["output"]), output, "RC07"), link(Path(rows[0]["output"]), output, "Native")))
    view_table = table(("视野", "层", "RC07 秒", "Native P50 秒", "加速", "RSS MiB", "原尺寸", "原尺寸"), view_rows)
    distribution = []
    for name in ("reference", "reference-expanded", "native-r1", "native-r2", "native-r3", "native-final",
                 "native-sse2", "soak-121"):
        rows = standard(studies.get(name, []))
        summary = latency([row["end_to_end_s"] for row in rows])
        if rows:
            distribution.append((escape(name), len(rows), *(f'{summary[k]:.3f}' for k in ("p50_s", "p90_s", "p95_s",
                                                                                       "p99_s", "max_s")),
                                 f"{max(map(rss, rows)):.0f}"))
    performance = table(("实验", "n", "P50 秒", "P90 秒", "P95 秒", "P99 秒", "最大秒", "峰值 RSS MiB"), distribution)
    numbers = []
    for view, data in quality["numerical"].items():
        psnr = data["psnr_db"]
        numbers.append((view, data["layers"], f'{data["equal_fraction"]:.6%}', data["max_channel_delta"],
                        f'{data["mae"]:.8f}', f'{data["rmse"]:.6f}', f"{psnr:.2f}" if psnr else "∞",
                        f'{data["ssim"]:.9f}', link(quality_path / view / "difference.png", output, "差异图"),
                        link(Path(data["reference"]), output, "RC07"), link(Path(data["candidate"]), output, "Native")))
    numeric_table = table(("视野", "层", "完全相同", "最大差", "MAE", "RMSE", "PSNR dB", "SSIM", "全图差异",
                           "原尺寸", "原尺寸"),
                          numbers)
    images = list(quality["numerical"].values())
    total_pixels = sum(d["size"][0] * d["size"][1] for d in images)
    equal_fraction = sum(d["equal_pixels"] for d in images) / total_pixels
    max_delta = max(d["max_channel_delta"] for d in images)
    roi = quality["source_roi_comparison"]
    roi_rows = [(escape(key), data["n"], data["groups"], f'{data["median"]:.6f}', f'{data["worst"]["delta"]:.6f}')
                for key, data in sorted(roi["metrics"].items()) if data["n"]]
    feature_table = table(("指标", "可配对", "位置组", "改善中位数", "最差改善"), roi_rows)
    sample = studies["native-final"][0]["stages"]
    phase_table = table(("阶段", "任务秒"), [(key, f"{value:.4f}") for key, value in sample["task_seconds"].items()])
    soak_note = ""
    if soak:
        info = read_json(root / "soak-121/summary.json")
        soak_note = (f'<p>{info["success"]}/{info["requested"]} 次成功，来自 {info["unique_views"]} 个实拍视野。'
                     f'同进程首视野 {info["first_s"]:.3f} 秒，全部 P95 {soak_stats["p95_s"]:.3f} 秒。'
                     f'稳态 P95 {info["after_first"]["p95_s"]:.3f} 秒，峰值工作集 {max(map(rss, soak)):.0f} MiB。</p>'
                     '<img class="chart" src="assets/soak.png" alt="连续运行耗时、常驻内存与私有提交">')
    machine = engine["machine"]
    build_lock = assets / "build-provenance.json"
    windows = read_json(build_lock)["windows_caption"] if build_lock.is_file() else machine["os"]
    status = "达到" if native_stats["p95_s"] <= 10 else "高于"
    sources = " · ".join(link(root / key / "trials.json", output, key) for key in studies)
    html = f"""<!doctype html>
<html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>PollenEDF V1.1 CPU 实拍验证</title>
<style>
:root{{--line:#d3dfe4;--ink:#172c36;--accent:#146e6d}}*{{box-sizing:border-box}}
body{{margin:0;background:#f8fbfb;color:var(--ink);font:15px/1.65 system-ui,sans-serif}}
main{{max-width:1180px;margin:auto;padding:36px 24px 64px}}header{{border-bottom:3px solid var(--accent);padding-bottom:16px}}
h1{{font-size:clamp(26px,4vw,40px);line-height:1.15;margin:.3em 0}}h2{{margin-top:2em}}a{{color:#126280}}
.scroll,.gallery{{overflow:auto}}table{{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}}
th,td{{text-align:left;white-space:nowrap;padding:7px 10px;border-bottom:1px solid var(--line)}}th{{background:#e8f1f2}}
.chart{{max-width:100%;height:auto}}.gallery{{display:flex;gap:12px;padding-bottom:12px}}
figure{{margin:0}}figure img{{display:block;image-rendering:pixelated}}figcaption{{padding-bottom:5px}}
code{{overflow-wrap:anywhere}}details{{padding:.45em 0}}summary{{cursor:pointer}}
</style>
<main><header><h1>PollenEDF V1.1 CPU 实拍验证</h1>
<p>4096 × 3000 · 50 层 · Windows x64 Release · 纯 CPU</p>
<p>开发机端到端 P95 <strong>{native_stats["p95_s"]:.3f} 秒</strong>，{status} 10 秒指标。
目标工控机和独立生产批次待验收。</p></header>
<h2>运行环境和口径</h2>
<p>{escape(machine["cpu"])}，{machine["physical_cores"]} 核 {machine["logical_cores"]} 线程，
{machine["memory_bytes"] / 1024**3:.1f} GiB，{escape(windows)}。
构建 <code>{escape(engine["engine"]["version"])}</code>，代码 <code>{escape(args.commit)}</code>。</p>
<p>端到端包括读取并核对原片 SHA-256、解码、精评与权重、融合、PNG 编码及写入和结果校验。
各组起始调用单列于原始记录。Windows 自行管理文件缓存，稳态百分位按其余运行计算。29 层短栈单独展示。</p>
<h2>代表性视野</h2>{view_table}
<h2>标准 50 层延迟分布</h2>{performance}
<h2>优化和线程扩展</h2>
<p>R1 共享分块金字塔并替换磁盘暂存。R2 恢复 float16 标签投票，保留固定 p=4 与基础成片量化。
R3 共用两类累加的拉普拉斯差值，增加 JPEG/PNG 解码前的尺寸校验和物理刷盘。最终使用 12 线程、192 px 分块。</p>
<img class="chart" src="assets/tuning.png" alt="线程数与分块边长对端到端耗时的影响">
<p>v004 首次 Native 用时 {studies["native-final"][0]["end_to_end_s"]:.3f} 秒。
任务用时按线程累计，融合阶段墙钟为 {sample["tile_wall_seconds"]:.3f} 秒，
平均占用 {sample["mean_cpu_cores"]:.2f} 个逻辑核心。保留实际的内存估计和峰值。</p>{phase_table}
<h2>同进程连续运行</h2>{soak_note}
<h2>数值回归</h2>
<p>{len(images)} 个原尺寸视野的逐像素一致率为 <strong>{equal_fraction:.6%}</strong>，
最大通道差为 {max_delta} 级。</p>{numeric_table}
<p>绝对差图按每像素三通道最大差显示。黑色表示一致，色图在 8 级处饱和。
全量直方图、通道偏差、分块交界误差和 SHA-256 见下方质量记录。</p>
<h2>固定坐标源焦层回归</h2>
<p>覆盖 {len(quality["roi_views"])} 个视野。严重 ROI {roi["severe_roi_count"]} 处，新增双边 {len(roi["new_double_edges"])} 处。
比较使用既有源焦层锚点和预设门槛。正向差值表示相对源层更接近。</p>
<details><summary>逐指标和最差项</summary>{feature_table}</details>
{gallery(assets, quality_path)}
<h2>兼容路径和异常回退</h2>
<p>关闭 AVX2 实测使用 SSE2 基线路径。指令路径改变后需复核目标工控机的画质及稳定性。</p>
{verification(root, assets, output)}
<h2>可复验记录</h2>
<p><a href="assets/performance.csv">性能和哈希 CSV</a> · <a href="assets/quality.json">画质 JSON</a> ·
<a href="assets/engine-lock.json">版本锁</a> · <a href="assets/rc07-profile.json">RC07 分段数据</a> ·
<a href="assets/reference-freeze.json">RC07 成片与有序原片锁</a> ·
<a href="assets/focus-stack.json">固定 focus-stack 核验</a></p>
<p>{link(root / "PollenEDF-Native-1.1.0-Windows-x64.zip", output, "Windows x64 Release ZIP") if build_lock.is_file() else ""}</p>
<p>{sources}</p>
</main></html>
"""
    (output / "report.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    main()
