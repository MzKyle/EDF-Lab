"""Build the offline Markdown and HTML reports from recorded V1.2 trials."""

from __future__ import annotations

import argparse
import csv
from html import escape
import os
from pathlib import Path
from shutil import copyfile
from urllib.parse import quote

import cv2
import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depthmap_diagnostics import write_csv
from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_focus import padded, region_between
from pollen_edf.records import read_json, write_json
from rc_selection import metric
from structure_v12_diagnostics import map_image
from structure_v12_quality import compare, native_baselines
from structure_v12_study import REPO, indices


def csv_rows(path):
    with path.open(encoding='utf-8-sig', newline='') as file:
        return list(csv.DictReader(file))


def number(value, digits=3):
    return '—' if value is None or value == '' else f'{float(value):.{digits}f}'


def signed(value):
    return '—' if value is None else f'{value:+.4f}'


def trend(values, p=50):
    return float(np.percentile(values, p)) if values else None


class Report:
    def __init__(self, target):
        self.target = target
        self.md, self.html = [], []

    def heading(self, title, level=2):
        self.md.append('#' * level + ' ' + title)
        self.html.append(f'<h{level}>{escape(title)}</h{level}>')

    def paragraph(self, content, links=()):
        markdown, html = [], []
        for label, path in links:
            href = quote(os.path.relpath(path, self.target).replace(os.sep, '/'))
            markdown.append(f'[{label}]({href})')
            html.append(f'<a href="{href}">{escape(label)}</a>')
        self.md.append(content + (' ' + ' · '.join(markdown) if markdown else ''))
        self.html.append('<p>' + escape(content) + (' ' + ' · '.join(html) if html else '') + '</p>')

    def table(self, headers, rows):
        def markdown(values):
            return '| ' + ' | '.join(str(x).replace('|', r'\|') for x in values) + ' |'

        def html(values, tag):
            return '<tr>' + ''.join(f'<{tag}>{escape(str(x))}</{tag}>' for x in values) + '</tr>'

        data = list(rows)
        self.md.append('\n'.join((markdown(headers), markdown(['---'] * len(headers)), *map(markdown, data))))
        self.html.append('<div class="table"><table><thead>' + html(headers, 'th') + '</thead><tbody>' +
                         ''.join(html(row, 'td') for row in data) + '</tbody></table></div>')

    def image(self, caption, file):
        href = quote(os.path.relpath(file, self.target).replace(os.sep, '/'))
        self.md.append(f'![{caption}]({href})')
        self.html.append(f'<figure><img src="{href}" alt="{escape(caption)}" loading="lazy">'
                         f'<figcaption>{escape(caption)}</figcaption></figure>')

    def code(self, content):
        self.md.append('```powershell\n' + content + '\n```')
        self.html.append(f'<pre><code>{escape(content)}</code></pre>')

    def save(self):
        (self.target / 'README.md').write_text('\n\n'.join(self.md) + '\n', encoding='utf-8')
        shell = '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport"
content="width=device-width,initial-scale=1"><title>PollenEDF V1.2 实拍研发报告</title>
<style>
:root{color:#18251d;background:#f3f6f1;font:16px/1.7 system-ui,'Microsoft YaHei',sans-serif}
body{margin:0}main{max-width:1120px;margin:auto;padding:42px clamp(16px,4vw,62px) 84px}
h1{font-size:clamp(30px,4vw,50px);line-height:1.14;letter-spacing:-.045em;margin:0 0 26px}
h2{margin:52px 0 8px;border-top:1px solid #bac9b9;padding-top:20px}h3{margin:26px 0 4px}
p{max-width:92ch;margin:12px 0}a{color:#16623f;text-underline-offset:3px}
.table{overflow:auto;margin:18px 0 25px}table{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}
th,td{border-bottom:1px solid #d5ded5;padding:8px 10px;text-align:left;vertical-align:top}
th{background:#e2ebe1;font-weight:650}figure{margin:20px 0}img{display:block;max-width:100%;height:auto}
figcaption{color:#44564a;font-size:.9rem;margin-top:5px}pre{background:#e7eee6;padding:13px;overflow:auto}
</style><main>'''
        (self.target / 'report.html').write_text(shell + '\n'.join(self.html) + '</main></html>\n', encoding='utf-8')


def print_plot(fig, path):
    fig.savefig(path, dpi=155, bbox_inches='tight', facecolor='white')
    plt.close(fig)


def plots(root, assets, history, data, stacks, method):
    oracle_plots(root, assets)
    routing_plots(root, assets, data, method)
    gallery(root, assets, history, data, stacks, method)
    performance_plots(root, assets)


def oracle_plots(root, assets):
    records = []
    lookup = {}
    for split in ('dev', 'holdout'):
        group = read_json(root / f'oracle-{split}/oracle.json')['probes']
        for row in group:
            item = f'{row["view"]}/{row["case"]}-{row["probe"]}'
            curves = csv_rows(root / f'oracle-{split}' / item / 'curves.csv')
            lookup[item] = (row, curves)
            for curve in curves:
                records.append(dict(view=row['view'], case=row['case'], probe=row['probe'],
                                    reference_sn=row['source_sn'], **curve))
    write_csv(assets / 'focus-curves.csv', records)
    peaks = []
    for row, curves in lookup.values():
        for band in ('focus_noise', 'positive_dog', 'negative_dog'):
            values = [float(s[band]) for s in curves]
            k = int(np.argmax(values))
            a = b = k
            while a > 0 and values[a-1] >= .78*values[k]:
                a -= 1
            while b+1 < len(values) and values[b+1] >= .78*values[k]:
                b += 1
            peaks.append(dict(view=row['view'], case=row['case'], probe=row['probe'], reference_sn=row['source_sn'],
                              signal=band, maximum_sn=int(curves[k]['sn']), maximum_value=values[k],
                              contiguous_width_at_78_percent=b-a+1 if values[k] > 0 else None,
                              peak_shoulder_hits_endpoint=(a == 0 or b == len(values)-1) if values[k] > 0 else None,
                              near_white_at_peak=curves[k]['near_white']))
    write_csv(assets / 'axial-peaks.csv', peaks)
    gallery_items = [
        '20250423_000246_v004/reversal-target', '20250423_000246_v008/rim-target',
        '20250423_004157_v014/small-anchor-7', '20250423_004157_v003/small-anchor-2',
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 6.5), layout='constrained')
    for ax, name in zip(axes.flat, gallery_items):
        row, curves = lookup[name]
        x = [int(c['sn']) for c in curves]
        for k, label, color in (('focus_noise', 'Noise-adaptive |DoG|', '#233e79'),
                                ('positive_dog', 'Positive DoG', '#bb6536'),
                                ('negative_dog', 'Negative DoG', '#168269')):
            ax.plot(x, [float(c[k]) for c in curves], label=label, color=color, linewidth=1.35)
        ax.axvline(row['source_sn'], color='#1b2125', linestyle='--', linewidth=.8, label='Locked source SN')
        ax.set(title=name.split('_')[-1], xlabel='Input SN', ylabel='Response (gray levels)')
        twin = ax.twinx()
        twin.plot(x, [float(c['luma']) for c in curves], color='#77868c', linewidth=.9, alpha=.7)
        twin.set_ylim(0, 255)
        twin.set_ylabel('Mean luma')
    axes[0, 0].legend(fontsize=8, loc='upper left')
    print_plot(fig, assets / 'focus-curves.png')
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 5.5), layout='constrained')
    for ax, name in zip(axes.flat, gallery_items):
        row, curves = lookup[name]
        x = [int(c['sn']) for c in curves]
        ax.plot(x, [float(c['rc_weight_base']) for c in curves], color='#788cae', label='RC07 context')
        ax.plot(x, [float(c['rc_weight_hf']) for c in curves], color='#29644f', label='RC07 high-band')
        ax.plot(x, [float(c['rc_retained']) for c in curves], color='#a36935', label='RC07 scored coverage')
        ax.axvline(row['source_sn'], color='#1b2125', linestyle='--', linewidth=.8)
        ax.set(title=name.split('_')[-1], xlabel='Input SN', ylabel='Weight / coverage', ylim=(-.03, 1.02))
    axes[0, 0].legend(loc='upper left', fontsize=8)
    print_plot(fig, assets / 'axial-weights.png')


def routing_plots(root, assets, data, method):
    for view, case in (('20250423_000246_v004', 'reversal'), ('20250423_000246_v008', 'rim'),
                       ('20250423_004157_v014', 'small'), ('20250423_004157_v003', 'small')):
        run = read_json(root / 'diagnostics' / view / method / 'run.json')
        box = ROI(**data[view]['cases'][case]['camera'])
        entries = [('focus-index', 'RC07 depth index', True), ('focus-confidence', 'RC07 confidence', False),
                   ('structure-conventional', 'Conventional peak', True),
                   ('structure-high-source', 'High-band candidate', True),
                   ('structure-mid-source', 'Mid-band candidate', True),
                   ('structure-dark-source', 'Negative phase candidate', True),
                   ('structure-risk', 'Signed phase risk', False), ('structure-endpoint', 'Endpoint caution', False),
                   ('structure-high-weight', 'Executed high-band mass', False),
                   ('structure-mid-weight', 'Executed mid-band mass', False),
                   ('structure-low-weight', 'Executed low-band mass', False),
                   ('structure-bright-source', 'Positive phase candidate', True)]
        fig, ax = plt.subplots(3, 4, figsize=(11, 8.8), layout='constrained')
        for subplot, (name, label, indices_map) in zip(ax.flat, entries):
            p = subplot.imshow(box.crop(map_image(run, name)), cmap='viridis' if indices_map else 'magma',
                               vmin=0, vmax=50 if indices_map else 255, interpolation='nearest')
            subplot.set_title(label, fontsize=9)
            subplot.set_axis_off()
            fig.colorbar(p, ax=subplot, shrink=.65, ticks=[0, 25, 50] if indices_map else [0, 127, 255])
        fig.suptitle(f'{view}  ·  {case}  ·  x={box.x}  y={box.y}')
        print_plot(fig, assets / f'maps-{view}.png')


def gallery(root, assets, history, data, stacks, method):
    features = read_json(history / 'feature-dataset/views.json')
    selected = (
        ('20250423_000246_v004', 'reversal', 'target'), ('20250423_000246_v004', 'reversal', 'anchor-0'),
        ('20250423_000246_v004', 'wall', 'anchor-13'), ('20250423_000246_v008', 'rim', 'target'),
        ('20250423_000246_v008', 'small', 'anchor-12'), ('20250423_000907_v009', 'small', 'anchor-8'),
        ('20250423_004157_v014', 'small', 'anchor-7'), ('20250423_004157_v003', 'small', 'anchor-2'),
        ('20250423_004157_v005', 'pale', 'anchor-1'), ('20250423_004157_v012', 'small', 'anchor-1'),
    )
    headings = [('Helicon-B8/4-camera', 'Helicon B 8/4'), ('Helicon-B5/4-camera', 'Helicon B 5/4'),
                ('RC07-native', 'RC07-native'), ('E08', 'E08'), ('D05', 'D05'),
                ('DM04', 'DM04'), ('DH02', 'DH02'), (method, f'V1.2 {method}')]
    for view, case, ident in selected:
        _, stack = stacks[view]
        spec = features[view]['cases'][case]
        metric_case = data[view]['cases'][case]
        point, = [p for p in spec['probes'] if p['id'] == ident]
        probe, outer = ROI(**point['camera']), ROI(**spec['camera'])
        context = outer if case == 'rim' and ident == 'target' else padded(probe, (4096, 3000), 10, 1)
        context = ROI(max(context.x, outer.x), max(context.y, outer.y),
                      min(context.x + context.width, outer.x + outer.width) - max(context.x, outer.x),
                      min(context.y + context.height, outer.y + outer.height) - max(context.y, outer.y))
        frame = stack.frames[point['layer']]
        raw = context.crop(_load(frame.path, frame.expected_sha256))
        images = [(f'Raw SN{point["source_sn"]}', raw)]
        for name, title in headings:
            trial = metric_case['methods'].get(name)
            if not trial:
                images.append((title + ' (unavailable)', None))
                continue
            file = Path(trial.get('full_image') or trial['path'])
            if sha256(file) != trial['sha256']:
                raise ValueError(f'Gallery reference changed: {file}')
            image = read_image(file)
            at = context if 'full_image' in trial else region_between(context, outer)
            images.append((title, at.crop(image) if at.fits(*image.shape[1::-1]) else None))
        fig, axes = plt.subplots(3, 3, figsize=(9, 8), layout='constrained')
        for subplot, (title, image) in zip(axes.flat, images):
            if image is not None:
                subplot.imshow(image[..., ::-1], interpolation='nearest')
                if case == 'reversal' and ident == 'target':
                    p = region_between(probe, context)
                    subplot.add_patch(plt.Rectangle((p.x-.5, p.y-.5), p.width, p.height, fill=False,
                                                    edgecolor='#eaad39', linewidth=1))
            subplot.set(xlim=(-.5, context.width-.5), ylim=(context.height-.5, -.5), title=title)
            subplot.set_axis_off()
        fig.suptitle(f'{view}  /  {case}  /  {ident}    ({context.x}, {context.y}, {context.width}, {context.height})')
        print_plot(fig, assets / f'{view}-{case}-{ident}.png')


def performance_plots(root, assets):
    p = csv_rows(root / 'regression/performance.csv')
    trials = csv_rows(root / 'soak/trials.csv')
    fig, (axis, mem) = plt.subplots(2, 1, figsize=(11.6, 5.2), layout='constrained', sharex=True)
    x = [int(r['trial']) for r in trials]
    axis.plot(x, [float(r['end_to_end_s']) for r in trials], color='#14624d', linewidth=.8, marker='.', ms=3)
    axis.axhline(10, color='#a14b39', linestyle='--', linewidth=1, label='10 s gate')
    axis.legend(loc='upper right', frameon=False)
    axis.set(ylabel='End-to-end (s)', ylim=(0, 10.6))
    for key, label, color in (('private_bytes', 'Private bytes, post verify', '#3f518a'),
                               ('rss_bytes', 'Working set, post verify', '#1b795d'),
                               ('peak_working_set', 'Cumulative peak working set', '#aa673d')):
        mem.plot(x, [float(r[key]) / 2**30 for r in trials], label=label, color=color, linewidth=1.05)
    mem.set(xlabel='Serial request in the same process', ylabel='GiB')
    mem.legend(frameon=False, fontsize=8, loc='lower right')
    print_plot(fig, assets / 'soak.png')
    fig, ax = plt.subplots(figsize=(10.5, 4.3), layout='constrained')
    x = np.arange(1, len(p) + 1)
    ax.plot(x, [float(r['end_to_end_s']) for r in p], label='End-to-end', color='#31744b')
    ax.plot(x, [float(r['rc_tile_s']) for r in p], label='RC07 tile fusion', color='#354778')
    ax.plot(x, [float(r['wall_s']) for r in p], label='V1.2 structure pass', color='#b65f3a')
    ax.plot(x, [float(r['rc_output_encode_s']) for r in p], label='PNG encode', color='#7d8290')
    ax.set(xlabel='Full-field regression order', ylabel='Wall seconds')
    ax.legend(frameon=False, ncol=2)
    print_plot(fig, assets / 'profiling.png')


def pareto(root, assets, development):
    previous = {r['method']: r for r in csv_rows(REPO / 'docs/reports/2026-12-03-depthmap/assets/pareto.csv')}
    dev = root / development
    current = csv_rows(dev / 'performance.csv')
    records = {p.stem: read_json(p) for p in (root / f'{development}-quality').glob('2025*.json')}
    methods = read_json(root / f'{development}-quality/selection.json')['variants']
    ids = {'20250423_000246_v004', '20250423_000907_v009'}
    rows = []
    for name in ('RC07-native', 'DM04', 'DH02', *methods):
        results = compare(records, name, 'RC07-native')
        t = [float(r['end_to_end_s']) for r in current if r['view'] in ids and r['method'] == name]
        latency = trend(t) if t else float(previous[name]['median_s'])
        source = feature(records, '20250423_000246_v004', 'reversal', name, 'target')
        rows.append(dict(method=name, median_s=latency, latency_scope='this study' if t else 'historical same fields',
                         severe_rois=results['severe_roi_count'], new_double_edges=len(results['new_double_edges']),
                         reversal_luma_error=abs(source['mean_luma'] - source['source_mean_luma']),
                         small_high_gain=metric(results, 'small_high_error'),
                         small_aligned_corr_gain=metric(results, 'small_high_aligned_corr')))
    for r in rows:
        keys = ('median_s', 'severe_rois', 'reversal_luma_error')
        r['frontier'] = not any(all(q[k] <= r[k] for k in keys) and any(q[k] < r[k] for k in keys) for q in rows)
    write_csv(assets / 'pareto.csv', rows)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.25), layout='constrained')
    positions = (
        ((-48, 26), (-25, -19), (7, 12), (21, 16), (20, 41), (-35, -22), (-17, -23), (5, -18)),
        ((-26, 17), (-22, -18), (6, 12), (9, 2), (-5, 30), (-14, -19), (-30, -19), (4, -15)),
    )
    for ax, key, label, offsets in zip(axes, ('severe_rois', 'reversal_luma_error'),
                                      ('Severe ROIs vs RC07-native', 'v004 reversal luma error'), positions):
        for i, item in enumerate(rows):
            x, y = item['median_s'], item[key]
            color = '#08795c' if item['frontier'] else '#8c6b5b'
            ax.scatter(x, y, c=color, s=36, marker='o' if item['latency_scope'] == 'this study' else 's')
            ax.annotate(item['method'], (x, y), xytext=offsets[i], textcoords='offset points', fontsize=8,
                        arrowprops={'arrowstyle': '-', 'lw': .45, 'color': '#878781'})
        ax.set(xlabel='End-to-end median, two common 50-plane fields (s)', ylabel=label,
               xlim=(1.78, max(p['median_s'] for p in rows) + .38))
        ax.grid(alpha=.18)
    axes[0].set_ylim(-3, max(p['severe_rois'] for p in rows) + 5)
    axes[1].set_ylim(35, max(p['reversal_luma_error'] for p in rows) + 15)
    print_plot(fig, assets / 'pareto.png')
    return rows


def snapshots(root, assets, development):
    files = {
        'freeze.json': 'freeze.json', 'frozen-v12.yaml': 'frozen-v12.yaml',
        'performance.csv': 'regression/performance.csv', 'latency.json': 'regression/performance.json',
        'machine.json': 'regression/environment.json', 'full-field.csv': 'regression-quality/full-field.csv',
        'quality-probes.csv': 'regression-quality/probes.csv', 'quality-windows.csv': 'regression-quality/windows.csv',
        'quality-comparisons.json': 'regression-quality/comparisons.json',
        'soak.csv': 'soak/trials.csv', 'soak-summary.json': 'soak/summary.json', 'parity.csv': 'parity/performance.csv',
        'oracle-dev.csv': 'oracle-dev/oracle.csv', 'oracle-holdout.csv': 'oracle-holdout/oracle.csv',
        'oracle-dev.json': 'oracle-dev/oracle.json', 'oracle-holdout.json': 'oracle-holdout/oracle.json',
        'geometry.csv': 'optics/motion.csv', 'detection.csv': 'evidence/detection.csv',
        'routing.csv': 'evidence/routing.csv', 'verification.json': 'qa/verification.json',
        'pytest.txt': 'qa/pytest.txt', 'pytest-pinned.txt': 'qa/pytest-pinned.txt',
    }
    if (root / 'engineering.json').is_file():
        files['engineering.json'] = 'engineering.json'
        files['engineering-parity.csv'] = 'engineering-parity.csv'
    series = [r for r in ('dev', 'dev-r2', 'dev-r3', 'dev-r4') if (root / f'{r}-quality/selection.json').is_file()]
    if development not in series:
        series.append(development)
    for run in series:
        files[f'{run}-selection.json'] = f'{run}-quality/selection.json'
        files[f'{run}-performance.csv'] = f'{run}/performance.csv'
        files[f'{run}-probes.csv'] = f'{run}-quality/probes.csv'
    for name, src in files.items():
        copyfile(root / src, assets / name)
    return series


def feature(data, view, case, method, probe):
    return data[view]['cases'][case]['methods'].get(method, {}).get('metrics', {}).get('features', {}).get(probe, {})


def source_probe_summary(assets, data, method):
    rows = []
    for view, case, probe in (('20250423_000246_v004', 'reversal', 'target'),
                              ('20250423_000246_v004', 'reversal', 'anchor-0'),
                              ('20250423_000246_v008', 'rim', 'target'),
                              ('20250423_000246_v008', 'small', 'anchor-12'),
                              ('20250423_000907_v009', 'small', 'anchor-8'),
                              ('20250423_004157_v014', 'small', 'anchor-7'),
                              ('20250423_004157_v003', 'small', 'anchor-2'),
                              ('20250423_004157_v005', 'pale', 'anchor-1'),
                              ('20250423_004157_v012', 'small', 'anchor-1')):
        for algo in ('Helicon-B8/4-matched', 'Helicon-B5/4-matched', 'RC07-native', 'E08', 'D05', 'DM04', 'DH02', method):
            item = feature(data, view, case, algo, probe)
            if item:
                rows.append(dict(view=view, case=case, probe=probe, method=algo, **{k: v for k, v in item.items() if k != 'profile'}))
    write_csv(assets / 'priority-probes.csv', rows)


def coverage_references(root, assets):
    rows = []
    for path in sorted((root / 'references/helicon-b5').glob('*/run.json')):
        record = read_json(path)
        rows.append(dict(view=record['view'], case='', method='Helicon B 5/4', scope='worker to TIFF',
                         seconds=record['elapsed_s'], sha256=record['png']['sha256'], record=str(path)))
    for path in sorted((root / 'references/restoration-rois').glob('*/run.json')):
        record = read_json(path)
        for key, item in record['cases'].items():
            for name, result in item['methods'].items():
                rows.append(dict(view=record['view'], case=key, method=name, scope=result['scope'],
                                 seconds=result['elapsed_s'], sha256=result['sha256'], record=str(path)))
    if rows:
        write_csv(assets / 'coverage-references.csv', rows)


def input_report(r, assets, history, lock):
    r.heading('输入、历史证据和比较边界')
    r.paragraph(f'源码起点为 {lock["baseline"]}，当时的 origin/main 与本地 HEAD 一致。'
                '2025-04-23 新打光采集共 1,979 张 JPEG，全部按冻结索引的 SN 顺序和 SHA-256 核验。'
                '39 栈为 50 层，v008 为 29 层。6 个开发视野用于筛选。另 16 个历史留出和 18 个覆盖视野在冻结后评价。'
                '覆盖组使用历史新打光的源片锚点，物理颗粒身份依据现有索引仍待核实。Oracle 使用人工或历史指定源层，'
                '实验 C++ 引擎的候选建立只读取输入像素和顺序。',
                [('历史明场报告', REPO / 'docs/reports/2026-11-27-new-lighting-edf/README.md'),
                 ('历史 V0.2', REPO / 'docs/reports/2026-11-27-pollen-edf-v02/README.md'),
                 ('帧索引及哈希冻结', assets / 'freeze.json'), ('原片索引', history / 'inputs/dev.json')])
    r.paragraph('历史实验中的硬选层、稀疏 RGB 混合、全图 Wiener 和局部低频暗团修正出现过外壁退化、'
                '短焦栈双暗谷或幅度与相关性取舍。V1.2 延续 RC07 的 Brightfield-Context 和原生多频带基图。'
                'Helicon B 8/4 与 5/4 为商业参考。表内同时保留原数值坐标与历史同标本位置匹配的结果。'
                'E08、D05 的覆盖组以原冻结配方重算带边距的历史探针 ROI。比较表保留实际配对数量，'
                '这些补充裁片的耗时与原生整图耗时分开记录。',
                [('DepthMap / Hybrid', REPO / 'docs/reports/2026-12-03-depthmap/README.md'),
                 ('RC07 原生移植', REPO / 'docs/reports/production-native-v11/README.md'),
                 ('RC01–RC07', REPO / 'docs/reports/2026-12-01-production-rc/README.md'),
                 ('反卷积', REPO / 'docs/deconvolution-study.md'),
                 ('细节保真', REPO / 'docs/reports/2026-11-30-detail-preserve/README.md')])


def oracle_report(r, assets, oracles):
    r.heading('源层干预和失效归因')
    r.table(('视野 / 探针', '源 SN', 'DM04 / DH02 同层覆盖', 'DM04 / DH02 实际源权重',
             'RC07 / 锁定细带 / 锁定全带 HF 传递', '配准后 / 原始 RC 局部 MAE'), (
          (f'{o["view"][-4:]} / {o["case"]} {o["probe"]}', o['source_sn'],
           ' / '.join(f'{x["retained_exact"]:.1%}' for x in o['coverage']),
           ' / '.join(f'{x["actual_weight"]:.3f}' for x in o['coverage']),
           ' / '.join(number(o['methods'][k]['high_transfer']) for k in ('rc07-native', 'locked-fine', 'locked-all')),
           ' / '.join(number(o['methods'][k]['mae']) for k in ('registered-rc-weights', 'rc07-native')))
          for o in oracles))
    r.paragraph('诊断依次测量候选保留、已保留层剪枝、空间优化前后标签、实际融合权重、直接源片、'
                '锁定焦层的 RC 频带替换、独立层频带及受限配准。强制入选试验用导出的实际槽权重与评分复算旧四次方，'
                '将近似权重用于同坐标源片与实际输出。该重放近似处理 DH02 的局部重建和标签优化。'
                '锁层和独立频带以带边距的 RC 权重复算在真实 RC07-native 成片上叠加差量。'
                '单源成片的单位传递是诊断上限。', [('开发 Oracle', assets / 'oracle-dev.json'),
                ('冻结后 Oracle', assets / 'oracle-holdout.json'), ('逐层曲线和权重', assets / 'focus-curves.csv')])
    r.image('实拍源层响应。虚线为用于诊断的源 SN，细灰线使用 0–255 强度轴。', assets / 'focus-curves.png')
    r.image('同一探针的源层访问和 RC07 融合权重。', assets / 'axial-weights.png')
    r.paragraph('焦程端点风险用实际曲线的 78% 连续峰宽和峰肩触边记录。',
                [('峰宽与端点表', assets / 'axial-peaks.csv')])
    v4 = next(o for o in oracles if o['case'] == 'reversal' and o['probe'] == 'target')
    r.paragraph(f'v004 的 SN36 在两条深度图路线的目标窗均未获同层权重。沿用旧配权强制加入时，'
                f'DM04 平均新增权重 {v4["coverage"][0]["inserted_weight"]:.3f}，'
                f'DH02 为 {v4["coverage"][1]["inserted_weight"]:.3f}。'
                f'RC07 锁定精细频带后的中心均值为 {v4["methods"]["locked-fine"]["mean"]:.2f}，'
                f'四级共同调整后为 {v4["methods"]["locked-all"]["mean"]:.2f}。'
                '这一区域同时有评分、候选漏选和低频权重问题。v008 的探针存在源层覆盖不足、空间换层和端点风险，'
                '双暗谷从硬选层阶段已出现。焦程外结构能否恢复需要延长焦程复拍。')
    details = []
    for view, probe in (('v003', 'anchor-2'), ('v014', 'anchor-7')):
        entry = next(o for o in oracles if o['view'].endswith(view) and o['probe'] == probe)
        before, after = (entry['methods'][k]['high_transfer'] for k in ('rc07-native', 'locked-fine'))
        details.append(f'{view}/{probe} 的 HF 传递由 {before:.3f} 升至 {after:.3f}')
    r.paragraph('锁定真实源层后，' + '，'.join(details) + '。这两个探针的配准权重对照收益很小。'
                '小颗粒上限首先取决于可信源层能否进入候选并获得足量的细带权重。')


def ablation_report(r, root, assets, series, development):
    r.heading('原生评分、分频重建和消融')
    r.paragraph('在全局对齐的 8 px 网格上，16 个空间样点用中心和不同半径的相邻样点构成有符号带通响应。'
                '相位分支分别保留正、负峰，按局部背景、近远两尺度响应、峰间隔与相邻焦层支持评级。'
                '常规清晰度、高频、中频与正负峰共保留最多五个候选索引。可信区域评估粗标签和竞争峰附近的焦层。'
                '低置信或弱纹理时扩大轴向搜索。候选更新只保留前、当前和后一层响应，端点按可靠性规则回退。'
                '常规与细节峰使用各自局部极大值，相位门控对正负候选使用不同的峰肩规则。',
                [('有符号评分', REPO / 'native/structure/focus.cpp')])
    r.paragraph('高频和中频可选独立源层，以有符号频带相关、源片传递估计和端点证据决定凸组合权重。'
                '普通区域继承基图的低频。反转区检查相邻两层的梯度一致性，低频差量与细带使用同一相位候选。'
                '低频差量在相机坐标域卷积后回加，限制局部边界向高频泄漏。低证据区域使用基图，纹理增量来自已核验源片。'
                'RC07 原有固定四次方仍参与基础融合，V1.2 局部权重由源片证据控制，全局锐化用量为零。',
                [('融合与平滑过渡', REPO / 'native/structure/fusion.cpp')])
    ablation = []
    for dev in series:
        for label, item in read_json(root / f'{dev}-quality/selection.json')['variants'].items():
            ablation.append(dict(series=dev, variant=label, severe=item['severe_roi_count'],
                                 new_contour=len(item['new_double_edges'])+len(item['additional_profile_events']),
                                 reversal_gain=metric(item, 'reversal_luma_error'),
                                 surround_fixed_hf=metric(item, 'reversal_surround_corr'),
                                 small_hf_gain=metric(item, 'small_high_error'),
                                 conditions=', '.join(item['promotion_failures'])))
    write_csv(assets / 'ablation.csv', ablation)
    labels = {'dev': '初筛', 'dev-r2': '双极性与峰肩', 'dev-r3': '低频差量平滑', 'dev-r4': '扩大纹理候选与边界平滑'}
    if series == ['dev']:
        labels['dev'] = '当前源码'
    r.table(('开发轮次', '方案', '严重项', '新增轮廓', '反转误差改善', '周围外壁 HF 相关变化', '小颗粒 HF 幅度收益'),
            ((labels.get(x['series'], x['series']), x['variant'], x['severe'], x['new_contour'],
              number(x['reversal_gain'], 2), signed(x['surround_fixed_hf']), signed(x['small_hf_gain'])) for x in ablation))
    r.paragraph('初筛几乎没有可写入成片的改动。第二轮扩展候选后，带低频的方案拉近了反转中心与源片，'
                '同时降低了附近外壁指标。第三轮单独平滑低频差量，固定坐标外壁相关性改善，'
                '部分受限对齐和幅度指标仍触发门槛。最终轮扩大过渡、重新筛选细带，反转项达到开发门槛。'
                '小颗粒固定坐标的幅度误差中位改善未达到 0.005。开发轮次和失败输出已保留。',
                [('全部消融 CSV', assets / 'ablation.csv'), ('冻结前筛选', assets / f'{development}-selection.json')])


def quality_report(r, assets, primary, method, full, data):
    r.heading('40 视野结构回归')
    r.paragraph('高频为 Gaussian σ 0.58–1.38 px，中频为 1.38–2.45 px。每个 XY 与结构类别先按探针汇总，再对组取中位数。'
                '高频幅度误差为源片的单位投影偏差，相关性使用固定坐标及受限对齐。'
                '表中正数表示相对该参考，在源片代理上获得收益。'
                '严重门槛为相关下降 0.04、幅度误差增加 0.15 或形态 IoU 损失 0.05。'
                '源片法向剖面用于检出同向双边缘和显著暗谷。外壁连续性使用源方向梯度的覆盖比例，'
                'Halo 用剖面过冲与源片包络偏差量化。',
                [('逐结构 CSV', assets / 'quality-probes.csv'), ('逐窗 CSV', assets / 'quality-windows.csv'),
                 ('配对分位数及严重项', assets / 'quality-comparisons.json')])
    rows = []
    for split in ('dev', 'holdout', 'coverage'):
        for key in ('RC07-native', 'Helicon-B8/4-matched', 'Helicon-B5/4-matched',
                    'Helicon-B8/4-camera', 'Helicon-B5/4-camera', 'E08', 'D05', 'DM04', 'DH02'):
            q = primary[split][method][key]
            if not q['metrics']:
                continue
            rows.append((split, key, metric(q, 'small_high_error', 'n', 0), signed(metric(q, 'small_high_error')),
                         signed(metric(q, 'small_high_aligned_corr')), signed(metric(q, 'wall_high_aligned_corr')),
                         signed(metric(q, 'local_dark_threshold_iou')), q['severe_roi_count'],
                         len(q['new_double_edges'])+len(q['additional_profile_events'])))
    r.table(('组别', '参考', '小颗粒配对探针', '固定 HF 幅度误差改善', '对齐后小颗粒 HF 相关变化',
             '对齐后外壁 HF 相关变化', '形态 IoU 变化', '严重项', '轮廓项'), rows)
    r.paragraph(f'全域像素审计覆盖 {full["fields"]} 个 4096 × 3000 输出。{full["exactly_equal"]} 张与 RC07-native '
                f'逐通道完全一致，整库合计 {full["changed_pixels"]:,} 个改动像素。'
                '成片及真实进程日志按视野保存，综合超越 Helicon 的目标仍待满足。',
                [('整图回归逐图', assets / 'full-field.csv'), ('指定成败案例逐项', assets / 'priority-probes.csv')])
    coverage = assets / 'coverage-references.csv'
    if coverage.is_file():
        r.paragraph('覆盖组的商业复跑和 E08、D05 补充裁片包括原参数记录与成片哈希。',
                    [('补充参考逐次记录', coverage)])
    for view, case, point, title in (
        ('20250423_000246_v004', 'reversal', 'target', 'v004 反转目标窗及上下文。'),
        ('20250423_000246_v004', 'reversal', 'anchor-0', 'v004 反转旁外壁。'),
        ('20250423_000246_v008', 'rim', 'target', 'v008 短栈外壁。'),
        ('20250423_004157_v014', 'small', 'anchor-7', 'v014 暗颗粒与高频纹理。'),
        ('20250423_004157_v003', 'small', 'anchor-2', 'v003 小颗粒。'),
        ('20250423_004157_v005', 'pale', 'anchor-1', 'v005 浅色低对比结构。'),
    ):
        r.image(title, assets / f'{view}-{case}-{point}.png')
    r.paragraph('照片使用同一数值坐标、裁切尺寸、最近邻显示和原 8 位 RGB 强度。图中 Helicon 采用其输出的相同数值坐标。'
                'E08 保留原报告的输入配准状态。自动源片锚点用于局部结构评价，孔沟与分类结构仍需人工确认。',
                [('v004 外壁', assets / '20250423_000246_v004-wall-anchor-13.png'),
                 ('v008 小颗粒', assets / '20250423_000246_v008-small-anchor-12.png'),
                 ('v009 小颗粒', assets / '20250423_000907_v009-small-anchor-8.png'),
                 ('v012 纹理', assets / '20250423_004157_v012-small-anchor-1.png')])
    rim = data['20250423_000246_v008']['cases']['rim']['methods']
    r.table(('v008 外壁剖面', '10–90% 上升宽度 px', '显著暗谷数'), (
        (k, number(rim[k]['metrics']['rim']['rise_10_90_px']),
         len(rim[k]['metrics']['rim']['distinct_valleys']))
        for k in ('Helicon-B8/4-matched', 'Helicon-B5/4-matched', 'RC07-native', 'DM04', 'DH02', method)))
    fig, ax = plt.subplots(figsize=(10.5, 4.0), layout='constrained')
    for k in ('Helicon-B8/4-matched', 'RC07-native', 'D05', 'DM04', 'DH02', method):
        if k not in rim:
            continue
        p = rim[k]['metrics']['rim']
        ax.plot(np.arange(len(p['samples'])) + p['x_first'], p['samples'], label=k, linewidth=1.35)
    ax.set(xlabel='Camera X coordinate (px)', ylabel='Luma', title='v008 · fixed outer-wall transect')
    ax.legend(ncol=3, fontsize=8, frameon=False)
    print_plot(fig, assets / 'rim-profile.png')
    r.image('v008 外壁相同相机坐标剖面。Helicon 线使用历史记录匹配到标本位置。', assets / 'rim-profile.png')
    failures = []
    for view, roi, probe in (('20250423_004157_v014', 'small', 'anchor-7'),
                             ('20250423_004157_v003', 'small', 'anchor-2'),
                             ('20250423_004157_v005', 'pale', 'anchor-1'),
                             ('20250423_000907_v009', 'small', 'anchor-8')):
        vals = [feature(data, view, roi, k, probe)
                for k in ('RC07-native', method, 'E08', 'D05', 'Helicon-B8/4-matched')]
        failures.append((f'{view[-4:]} / {probe}', *(number(x.get('high_transfer'), 4) for x in vals),
                         number(vals[1].get('high_aligned_corr'), 4)))
    r.table(('优先结构', 'RC07 HF 传递', 'V1.2', 'E08', 'D05', 'Helicon B 8/4', 'V1.2 对齐后 HF 相关'), failures)


def detection_report(r, root, assets, routing, detectors, history, data, stacks, method):
    r.heading('局部检测、覆盖率和低对比度')
    r.paragraph('检测的分母为有历史结构索引的探针像素观察。源片高频绝对值至少 0.5 灰度级才参与，'
                'RC07-native 与该源片的高频误差至少 1 灰度级计作代理失真。重叠窗可重复计数。'
                '用同一个代理同时测 DH02 复杂掩膜、V1.2 的风险／频带权重与实际改动。'
                '此口径提供精确率、召回率和实际改动收益的可复算估计，独立人工像素真值仍待采集。',
                [('逐探针路由和端点证据', assets / 'routing.csv'), ('检测混淆计数', assets / 'detection.csv')])
    r.table(('检测', '分组', '探针', '标记 / 代理需要', 'Precision', 'Recall', '标记区 HF 误差改善'), (
        (x['detector'], x['region'], x['probes'], f'{x["marked"]} / {x["needs"]}',
         f'{x["precision"]:.2%}' if x['precision'] is not None else '—',
         f'{x["recall"]:.2%}' if x['recall'] is not None else '—', number(x['hf_error_improvement'], 4))
        for x in detectors if x['region'] in ('all', 'reversal', 'rim', 'small', 'low-contrast')))
    unique = [x for x in routing if x['detector'] == 'V1.2-evidence' and x['region'] != 'quiet']
    weak = [x for x in unique if float(x['source_hf_rms']) < 1]
    q = csv_rows(assets / 'quality-probes.csv')
    by_id = {(x['view'], x['case'], x['probe'], x['method']): x for x in q}
    weak_delta = []
    for x in weak:
        key = (x['view'], x['case'], x['probe'])
        older = by_id.get((*key, 'RC07-native'), {})
        newer = by_id.get((*key, method), {})
        if older.get('high_error') and newer.get('high_error'):
            weak_delta.append(float(older['high_error']) - float(newer['high_error']))
    valid_edges = [float(x['fixed_edge_continuity_new']) - float(x['fixed_edge_continuity_rc'])
                   for x in unique if x['region'] in ('wall', 'rim', 'pale') and x['fixed_edge_continuity_rc']]
    r.paragraph(f'结构探针同层候选覆盖中位 {number(trend([100*float(x["candidate_exact"]) for x in unique]),2)}%，'
                f'±1 层覆盖中位 {number(trend([100*float(x["candidate_pm1"]) for x in unique]),2)}%。'
                f'低对比组含 {len(weak_delta)} 个可配对探针，其固定坐标 HF 幅度误差改善中位 {number(trend(weak_delta),4)}。'
                f'外壁／短栈／浅色结构的固定坐标梯度覆盖比例变化中位 {number(trend(valid_edges),4)}。'
                '候选图中的 0 为空槽，非零值为有序源索引。权重图是最终插值到该像素的实际频带替换质量。')
    view = '20250423_000246_v004'
    box, = [p for p in data[view]['cases']['reversal']['probes'] if p['id'] == 'target']
    roi = ROI(**box['camera'])
    _, stack = stacks[view]
    frame = stack.frames[box['layer']]
    run = read_json(root / 'diagnostics' / view / method / 'run.json')
    original = roi.crop(_load(frame.path, frame.expected_sha256))
    baseline = roi.crop(read_image(Path(native_baselines(history.parent)[view]['output'])))
    corrected = roi.crop(read_image(Path(run['output'])))
    truth, before, after = (cv2.cvtColor(p, cv2.COLOR_BGR2GRAY).astype(np.float32)
                            for p in (original, baseline, corrected))
    need = (before - truth) >= 20
    mark = roi.crop(map_image(run, 'structure-risk')) >= 87
    applied = roi.crop(map_image(run, 'structure-low-weight')) >= 13
    phase_rows = []
    for name, mask in (('相位风险', mark), ('低频权重', applied)):
        hits, needed, marked = int((need & mask).sum()), int(need.sum()), int(mask.sum())
        phase_rows.append(dict(view=view, detector=name, probe='reversal/target', threshold_luma=20,
                               needs=needed, marked=marked, overlap=hits,
                               precision=hits/marked if marked else None, recall=hits/needed if needed else None,
                               mean_luma_error_improvement=float((abs(before-truth)-abs(after-truth))[mask].mean())
                               if marked else None))
    write_csv(assets / 'phase-target-detection.csv', phase_rows)
    r.paragraph('v004 反转目标窗另以 RC07 基图高于暗源片 20 灰度级作为代理，'
                '记录相位风险和实际低频权重的检出率，以及标记像素的亮度误差改善。',
                [('相位目标单独核对', assets / 'phase-target-detection.csv')])
    for view, label in (('20250423_000246_v004', 'v004 反转'),
                        ('20250423_000246_v008', 'v008 短栈外壁'),
                        ('20250423_004157_v014', 'v014 暗颗粒'),
                        ('20250423_004157_v003', 'v003 小颗粒')):
        r.image(f'{label} · 深度、置信度、候选、端点和频带权重。', assets / f'maps-{view}.png')


def optics_report(r, root, assets, motion, oracles):
    r.heading('光学与几何对照')
    base = [x for x in motion if x['basis'] == 'center' and int(x['sn']) != int(x['center_sn'])]
    adj = [x for x in motion if x['basis'] == 'adjacent']
    rows = []
    for label, traces in (('相对中心焦层', base), ('相邻焦层', adj)):
        good = [x for x in traces if x['accepted'] == 'True']
        dx = [float(x['dx_px']) for x in good]
        dy = [float(x['dy_px']) for x in good]
        scale = [100*abs(float(x['isotropic_scale'])-1) for x in good]
        errors = [float(x['leave_one_out_median_px']) for x in good]
        rows.append((label, f'{len(good)}/{len(traces)}', number(trend(list(map(float, np.hypot(dx, dy))), 95)),
                     number(trend(scale, 95), 4), number(trend(errors, 95), 3)))
    r.table(('几何比较', '通过局部一致性校验', '位移模长 P95 px', '倍率偏差 P95 %', '局部留一残差 P95 px'), rows)
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 6), layout='constrained')
    for ax, view in zip(axes.flat, ('20250423_000246_v004', '20250423_000246_v008',
                                    '20250423_004157_v014', '20250423_004157_v003')):
        rows = [x for x in motion if x['view'] == view and x['basis'] == 'center']
        sn = [int(x['sn']) for x in rows]
        for key, color in (('dx_px', '#b36339'), ('dy_px', '#366990')):
            ax.plot(sn, [float(x[key]) if x['accepted'] == 'True' else np.nan for x in rows],
                    '.-', label=key[:-3], linewidth=1, color=color)
        twin = ax.twinx()
        twin.plot(sn, [100*(float(x['isotropic_scale'])-1) if x['accepted'] == 'True' else np.nan for x in rows],
                  ':', color='#146e53', linewidth=1)
        twin.set_ylabel('Scale change (%)')
        ax.set(title=view[-4:], xlabel='Input SN', ylabel='Displacement (px)')
    axes[0, 0].legend(loc='upper left', frameon=False, fontsize=8)
    print_plot(fig, assets / 'geometry.png')
    r.image('相对中心焦层的可靠几何估计。曲线断点表示子窗证据不足。', assets / 'geometry.png')
    delta = [o['methods']['rc07-native']['mae'] - o['methods']['registered-rc-weights']['mae'] for o in oracles]
    r.paragraph('在实拍帧降采样后的 3 × 3 不重叠子窗中估计相位相关位移，以跨窗一致性和留一残差检验平移及等方倍率。'
                '局部 Oracle 配准把位移限制在 2.5 相机像素，检查参考窗口两半的结构相关改善后才允许变换。'
                f'配准后沿用原 RC 频带权重，{len(delta)} 个探针的局部灰度 MAE 降低中位为 {number(trend(delta),4)}。'
                '焦点变化本身影响相位相关，倍率数值是有纹理支持的影像估计。轴向以归档 Z 与 SN 记录。'
                '接近饱和以 JPEG 的 248/253 码值代理，物理饱和、实际步进和 PSF 需要标定。',
                [('几何逐层拟合和饱和分数', assets / 'geometry.csv'), ('逐窗注册及对照', root / 'optics')])
    r.heading('补采与下一轮研发', 3)
    r.paragraph('同颗粒固定 XY，先在现有焦程两端各扩展至少 20% 的物理位移。检查目标的双侧焦点响应已回落后，'
                '在同一物理范围以设备当前步长 Δz、Δz/2 和 2Δz 各做重复采集。记录位移标定、回程方向、曝光时间、增益、'
                '照明电流、物镜 NA、倍率、像元尺寸与实测 PSF。以线性 RAW 或无损高位深保存数据，'
                '分别采标称曝光及 ±1 EV，保留暗场和空白场。每条件至少三次重复，另用校准靶测 Z–XY 漂移与倍率。')
    r.paragraph('按独立物理颗粒和采集批次留出，人工盲评外壁、孔沟、小颗粒、低对比纹理和明暗相位。'
                '优先排查小颗粒候选选层与真实高频权重。先用重复采集确定哪些微小差异在原片内稳定存在，'
                '再决定是否启用几何修复与更强的源纹理转移。')


def resource_report(r, root, assets, performance, stage, soak, pareto_rows):
    r.heading('画质—性能 Pareto 与资源占用')
    r.paragraph('端到端从提交有序路径和哈希起，包含 JPEG 读取、校验、解码、计算、PNG 编码、刷盘与 Python 完整性校验。'
                '常驻测试预先写好单次请求文件，从将它提交给进程起计时。'
                '诊断 PNG 单列，文件缓存由 Windows 管理。开发机 20 个物理核、28 个逻辑线程。'
                '主配置为 12 线程及 192 px Tile，OpenCV 算子单线程、OpenCL 关闭。'
                '沿用读取预算、线程池、相机坐标金字塔。结构阶段复用已解码数据和粗评分，避免全分辨率浮点分数体积和额外整栈金字塔。')
    perf = [x for x in performance if x['frames'] == '50']
    mem = max(float(x['peak_tree_rss'] or x['peak_working_set']) for x in perf) / (1 << 30)
    short = [x for x in performance if x['frames'] == '29']
    r.table(('运行序列', '样本数', 'P50 s', 'P95 s', '最大 s', '峰值工作集 GiB'), (
        ('独立进程标准 50 层', stage['n'], number(stage['p50_s']), number(stage['p95_s']), number(stage['max_s']),
         number(mem)),
        ('独立进程 29 层短栈', len(short), number(trend([float(x['end_to_end_s']) for x in short])),
         '单样本', number(trend([float(x['end_to_end_s']) for x in short])),
         number(max(float(x['peak_working_set']) for x in short)/(1 << 30))),
        ('同进程标准 50 层', soak['success'], number(soak['all']['p50_s']), number(soak['all']['p95_s']),
         number(soak['all']['max_s']), number(soak['final_resources']['peak_working_set']/(1 << 30)))))
    r.paragraph(f'标准栈独立进程样本的 RC07 分块融合墙钟中位 {number(trend([float(x["rc_tile_s"]) for x in perf]))} 秒，'
                f'新增结构阶段 {number(trend([float(x["wall_s"]) for x in perf]))} 秒，'
                f'PNG 编码 {number(trend([float(x["rc_output_encode_s"]) for x in perf]))} 秒。'
                '评分和重建的任务秒可跨线程重合。'
                f'同进程覆盖 {soak["unique_views"]} 个标准栈，全部结果哈希与独立进程一致。'
                f'末次验证后私有提交 {soak["final_resources"]["private_bytes"]/(1<<20):.1f} MiB，'
                f'工作集 {soak["final_resources"]["rss_bytes"]/(1<<20):.1f} MiB，'
                f'句柄 {soak["final_resources"]["handles"]}。',
                [('逐次 Profiling', assets / 'performance.csv'), ('资源和连续延迟 CSV', assets / 'soak.csv')])
    r.image('40 个实拍进程的端到端、融合、结构和编码阶段墙钟。', assets / 'profiling.png')
    r.image('121 次连续重放的延迟与工作集。', assets / 'soak.png')
    front = '、'.join(x['method'] for x in pareto_rows if x['frontier'])
    r.paragraph(f'Pareto 以两个共同标准视野的端到端中位数、六开发视野的严重项和 v004 反转源片亮度误差为目标，'
                f'非支配方案包括 {front}。历史 DM04、DH02、RC07-native 使用同一开发机的已有重复边界。'
                'Helicon 的历史 TIFF 进程及 E08、D05 的历史计时边界单列。', [('Pareto CSV', assets / 'pareto.csv'),
                ('历史商业及复原耗时边界', REPO / 'docs/reports/2026-12-03-depthmap/assets/baseline-performance.csv')])
    r.image('方点为历史同机记录，圆点为本轮消融记录。绿色表示在三目标上非支配。', assets / 'pareto.png')


def verification_report(r, root, assets, verification):
    r.heading('工程验证和生产接入')
    trials = csv_rows(assets / 'parity.csv')
    r.paragraph(f'{len(trials)} 次改变线程和 Tile 的真实栈重算，与 12 线程 / 192 px 的 V1.2 成片及诊断 PNG 哈希一致。'
                '诊断默认关闭。实验 GUI 与 CLI 共享 Python 后端、预算、取消和隔离超时。'
                '原生生产基线的独立 DLL 和 EXE 已核对版本与哈希，C ABI 仍为 1。'
                f'固定 focus-stack 的源码选项、二进制与实际帮助共核对 {len(verification["focus_stack"]["options"])} 个选项。',
                [('自动化结果', assets / 'pytest.txt'), ('固定原生集成测试', assets / 'pytest-pinned.txt'),
                 ('环境和真实 CLI 验证', assets / 'verification.json'), ('线程及 Tile 重算', assets / 'parity.csv')])
    if (assets / 'engineering.json').is_file():
        engineering = read_json(assets / 'engineering.json')
        r.paragraph('首次 Tile 对照在 v004 的 x=1791、y=2418 发现 1 个通道差 1 级。'
                    '冻结 RC07-native 发布程序复现了同一个像素差异。V1.2 因此将 RC07 基图固定在原 192 px 窗口，'
                    '不同 Tile 仍用于调度新结构阶段。'
                    f'最终重编译的默认配置在 {engineering["unchanged_default_fields"]} 个视野逐图确认哈希一致，'
                    '随后重跑并逐图验证最终二进制的诊断、一致性和连续稳定性。冻结的候选、权重和阈值沿用首次选择。',
                    [('工程复核', assets / 'engineering.json'), ('修复前后逐图 SHA-256', assets / 'engineering-parity.csv')])
    if 'forced_timeout' in verification:
        fallback = verification['forced_timeout']['fallback']
        r.paragraph(f'真实 29 层短栈的强制 1 ms 超时触发隔离进程回收，Helicon B 8/4 回退实测 {fallback["elapsed_s"]:.3f} 秒。'
                    '结构引擎主运行与商业产物的状态、输出和哈希分别登记。', [('工作台及回退记录', root / 'qa')])
    r.paragraph('当前生产接入候选为 RC07-native。V1.2 作为实验预设用于同焦栈复核。晋级条件还包括小颗粒与低对比结构的'
                '稳定收益、人工结构验证、最终光学配置独立批次，以及目标工控机端到端和与采集并行的 121 视野验收。'
                '本报告的画质与延迟结论来自开发机的实拍档案重放。')
    r.heading('复跑入口', 3)
    r.code('\n'.join((
        'cmake --build build/pollen-native/engine --config Release --target pollen-edf-structure',
        "$py = '.\\.venv\\Scripts\\python.exe'",
        "$index = '.\\artifacts\\production-rc-20261201\\inputs\\dev.json'",
        "$configuration = '.\\configs\\structure-v12\\frozen.yaml'",
        '& $py -X utf8 -m pollen_edf fuse --input $index --view 20250423_000246_v004 '
        '--preset PollenEDF-Structure-V1.2 --structure-config $configuration --intermediate',
        ".\\scripts\\run_structure_v12.ps1 -Study artifacts/structure-v12-rerun "
        "-HeliconExe 'D:\\Helicon Focus 8\\_HeliconFocus.exe'",
    )))
    r.paragraph('在 GUI 选择 PollenEDF-Structure-V1.2，加载同一份冻结 YAML，勾选保留中间结果即可导出诊断。'
                '复跑脚本从当前源码构建版本开展开发消融、冻结、整图与稳定性验证。历次开发二进制、'
                '单次日志、原尺寸 PNG 和完整进程证据位于本机实验目录。',
                [('复跑脚本', REPO / 'scripts/run_structure_v12.ps1'), ('冻结 YAML', assets / 'frozen-v12.yaml'),
                 ('完整实验目录', root)])


def acceptance_report(r, assets, gates):
    r.heading('晋级标准核对')
    r.table(('项目', '本轮证据', '结论'), ((entry['name'], entry['observed'], entry['status']) for entry in gates))
    r.paragraph('目标工控机、独立生产批次与人工标注是后续生产验收项目。',
                [('结构与资源验收数据', assets / 'acceptance.json')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root, target, history = args.root.resolve(), args.output.resolve(), args.history.resolve()
    assets = target / 'assets'
    assets.mkdir(exist_ok=True, parents=True)
    lock = read_json(root / 'freeze.json')
    method, development = lock['options']['method'], lock['development_directory']
    stacks, _ = indices(history, root)
    directory = root / 'regression-quality'
    data = {v: read_json(directory / f'{v}.json') for v in stacks}
    full = read_json(directory / 'full-field.json')
    stage = read_json(root / 'regression/performance.json')['methods'][method]
    soak = read_json(root / 'soak/summary.json')
    verification = read_json(root / 'qa/verification.json')
    primary = read_json(directory / 'comparisons.json')
    series = snapshots(root, assets, development)
    pareto_data = pareto(root, assets, development)
    source_probe_summary(assets, data, method)
    coverage_references(root, assets)
    plots(root, assets, history, data, stacks, method)
    oracles = [p for split in ('dev', 'holdout') for p in read_json(root / f'oracle-{split}/oracle.json')['probes']]

    counts = [primary[split][method]['RC07-native'] for split in ('dev', 'holdout', 'coverage')]
    severe = sum(x['severe_roi_count'] for x in counts)
    edges = [e for x in counts for e in x['new_double_edges'] + x['additional_profile_events']]
    view = '20250423_000246_v004'
    ref, candidate = (feature(data, view, 'reversal', k, 'target') for k in ('RC07-native', method))
    ref_wall, new_wall = (feature(data, view, 'reversal', k, 'anchor-0') for k in ('RC07-native', method))
    r = Report(target)
    r.heading('PollenEDF V1.2 实拍结构保真研发报告', 1)
    r.paragraph('2026-12-04 · Intel Core i7-14700K 开发机 · Windows x64 Release · C++17 / OpenCV CPU')
    r.paragraph(f'V1.2 的冻结实验方案为 {method}。保留 RC07-native 作为当前生产接入候选。'
                f'v004 反转中心由 {ref["mean_luma"]:.2f} 降到 {candidate["mean_luma"]:.2f}，源片为 {ref["source_mean_luma"]:.2f}，'
                f'相对源片误差减少 {ref["mean_luma"] - candidate["mean_luma"]:.2f} 灰度级，'
                f'周围外壁固定坐标高频相关性变化 {signed(new_wall["high_corr"] - ref_wall["high_corr"])}。'
                f'40 个实拍视野完成原尺寸回归，标准栈独立进程 P95 {stage["p95_s"]:.3f} 秒，'
                f'同进程 {soak["success"]}/{soak["requested"]} 次连续运行 P95 {soak["all"]["p95_s"]:.3f} 秒。'
                f'冻结量化回归相对 RC07-native 共 {severe} 个严重结构项、{len(edges)} 个新增轮廓或暗谷代理事件。'
                '小颗粒高频幅度收益仍低于晋级门槛。',
                [('冻结参数', assets / 'freeze.json'), ('全视野核验', assets / 'full-field.csv'),
                 ('逐次稳定性', assets / 'soak.csv')])
    input_report(r, assets, history, lock)
    oracle_report(r, assets, oracles)
    ablation_report(r, root, assets, series, development)
    quality_report(r, assets, primary, method, full, data)
    detection_report(r, root, assets, csv_rows(assets / 'routing.csv'), read_json(root / 'evidence/detection.json')['methods'],
                     history, data, stacks, method)
    optics_report(r, root, assets, csv_rows(assets / 'geometry.csv'), oracles)
    resource_report(r, root, assets, csv_rows(assets / 'performance.csv'), stage, soak, pareto_data)
    verification_report(r, root, assets, verification)
    small = [metric(x, 'small_high_error') for x in counts]
    gate = lock['gate']
    reversal = ref['mean_luma'] - candidate['mean_luma']
    wall_change = new_wall['high_corr'] - ref_wall['high_corr']
    rows = [
        ('严重结构项', str(severe), severe == 0),
        ('新增轮廓、暗谷代理事件', str(len(edges)), not edges),
        ('反转和邻域', f'中心改善 {reversal:.2f} 级，外壁 HF 相关 {signed(wall_change)}',
         reversal >= gate['reversal_min_gain_luma'] and wall_change >= -gate['severe_correlation_loss']),
        ('小颗粒幅度', f'开发、留出、覆盖中位收益 {" / ".join(map(signed, small))}',
         all(x is not None and x >= gate['minimum_parent_gain'] for x in small[:2])),
        ('低对比度', '已做同坐标源片评估，画质提升需独立验证', None),
        ('原始分辨率', '4096 × 3000 全库逐图核验', all((x['width'], x['height']) == (4096, 3000) for x in full['views'])),
        ('纯 CPU 标准栈 P95', f'{stage["p95_s"]:.3f} / {soak["all"]["p95_s"]:.3f} 秒',
         max(stage['p95_s'], soak['all']['p95_s']) <= 10),
        ('实拍整图回归', str(full['fields']), full['fields'] == 40),
        ('同进程连续运行', f'{soak["success"]}/{soak["requested"]}', soak['success'] == 121),
        ('自动化与固定原生集成', 'pytest 与固定 focus-stack 实跑',
         verification.get('pytest', {}).get('exit_code') == verification.get('pytest_pinned', {}).get('exit_code') == 0),
    ]
    gates = [{'name': name, 'observed': observed, 'status': '待补证' if passed is None else '通过' if passed else '未达标'}
             for name, observed, passed in rows]
    write_json(assets / 'acceptance.json', {'scope': 'development machine and frozen image proxies', 'gates': gates})
    acceptance_report(r, assets, gates)
    r.save()
    write_json(assets / 'delivery.json', {'fields': full['fields'], 'frames': full['frame_count'],
               'severe_vs_rc07': severe, 'new_profile_events_vs_rc07': len(edges),
               'standalone_p95_s': stage['p95_s'], 'soak_success': soak['success'], 'soak_p95_s': soak['all']['p95_s'],
               'report_markdown_sha256': sha256(target / 'README.md'), 'report_html_sha256': sha256(target / 'report.html')})


if __name__ == '__main__':
    main()
