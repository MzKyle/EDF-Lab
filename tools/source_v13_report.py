"""Render the V1.3 research report from verified experiment records and native-pixel crops."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
import os
import shutil

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from depthmap_diagnostics import write_csv
from source_v13_compare import median, trial_rows
from source_v13_metrics import CORE, RADIUS, cut
from source_v13_study import REPO
from pollen_edf.helicon import write_png
from pollen_edf.images import read_image, sha256
from pollen_edf.records import read_json, write_json, write_text


KIND = {'small':'小颗粒代理', 'wall-like':'外壁代理', 'texture':'表面纹理代理', 'pore-like':'孔沟代理',
        'low-contrast':'低对比度代理', 'phase':'明暗反转代理', 'quiet':'平坦背景'}
GATE_NAMES = dict(paired_quality_evidence='小颗粒配对样本', severe='零新增严重退化', contours='零新增双暗谷或双轮廓',
                  small_amp='小颗粒 HF 幅度改善 ≥10%', precision='修复 Precision ≥60%', recall='修复 Recall ≥30%',
                  wall='外壁梯度覆盖', pore_proxy='孔沟频带相关代理', polarity='明暗反转保真', time='端到端 P95 ≤10 s',
                  memory='峰值工作集 ≤4 GiB', complete='全部选定视野输出成功', spatial_holdout_33='33 个空间留出视野',
                  top_k_recall='原始 Top-K 召回 ≥95%', top_k_neighbor_recall='原始 Top-K ±1 召回 ≥99%',
                  retained_source_recall='保留候选召回 ≥95%', history_no_new_severe='历史回归零新增严重项',
                  soak_121='同进程连续完成 121/121', soak_p95='连续运行 P95 ≤10 s', soak_memory='连续运行工作集 ≤4 GiB',
                  native_resolution='保持 4096×3000', deterministic='线程数、分块和诊断不改变输出',
                  recovery='取消、超时、异常输入与商业回退', independently_collected_batch='独立采集批次',
                  target_industrial_pc='目标工控机验证')


def opt(path):
    return read_json(path) if path.is_file() else {}


def number(value, digits=3):
    return '—' if value is None else f'{value:,.{digits}f}'


def percent(value, digits=1):
    return '—' if value is None else f'{100*value:.{digits}f}%'


def table(headings, rows):
    columns = ''.join(f'<th scope="col">{escape(str(x))}</th>' for x in headings)
    entries = ''.join('<tr>' + ''.join(f'<td>{escape(str(x))}</td>' for x in row) + '</tr>' for row in rows)
    return f'<div class="scroll"><table><thead><tr>{columns}</tr></thead><tbody>{entries}</tbody></table></div>'


def href(out, path, label):
    url = Path(os.path.relpath(path, out)).as_posix()
    return f'<a href="{escape(url, quote=True)}">{escape(label)}</a>'


def copy(path, assets, name=None):
    if path.is_file():
        dest = assets / (name or path.name)
        shutil.copyfile(path, dest)
        return dest
    return None


def audit_exports(root, assets):
    source = read_json(root / 'audit/audit.json')
    stepped = opt(root / 'stepped/audit.json')
    split = read_json(root / 'audit/split-freeze.json')
    known = {s: k for k, data in split['assignments'].items() for s in data['accepted']}
    rows, frame_rows, groups = [], [], []
    verified_repeats = {(p['capture'], p['field']) for p in stepped.get('views', [])}
    snapshot_views = [p for p in source['per_view'] if (p['capture'],p['field']) not in verified_repeats]
    for row in snapshot_views + stepped.get('views', []):
        journal = root / ('stepped' if row['view'].startswith('S') else 'audit/views') / f"{row['view']}.json"
        source_row = read_json(journal)
        record = {'view': row['view'], 'capture': row['capture'], 'split': known.get(row['view'], 'history' if row.get('historical')
                  else 'repeat/extra'), 'paired_primary': row.get('matched_primary') or split['repeat_assignment'].get(row['view']),
                  'nominal_xy_stage_deg': row.get('nominal_xy_stage_deg'), 'grid': row.get('grid'),
                  'frames': len(source_row['frames']), 'eligible_at_snapshot': row['eligible'],
                  'missing': row['missing'], 'duplicate': row['duplicate_sha256'], 'resolution_ok': row['size_ok'],
                  'order_ok': row['order_ok'], 'capture_settings': row.get('capture_settings'),
                  'z_feedback_monotonic': row.get('feedback_z_monotonic'), 'physical_particle_id': None,
                  'specimen_batch': None, 'z_step_um': None, 'pixel_size_um': None, 'objective_na': None}
        rows.append({**record, **{k: v for k, v in row['acquisition'].items()
                                  if k not in ('focus_curve', 'focus_curve_z', 'geometry')}})
        for frame in source_row['frames']:
            frame_rows.append({'view': row['view'], 'capture': row['capture'], 'split': record['split'], **frame})
    write_csv(assets / 'acquisition-views.csv', rows)
    write_csv(assets / 'frame-sha256.csv', frame_rows)
    for name in ('dev', 'validation', 'heldout', 'guard'):
        dest = copy(root / 'audit' / f'{name}.json', assets, f'dataset-{name}.json')
        groups.append((name, len(split['assignments'][name]['accepted']), len(split['assignments'][name]['selected']), sha256(dest)))
    copy(root / 'audit/split-freeze.json', assets)
    if stepped:
        copy(root / 'stepped/index.json', assets, 'dataset-stepped.json')
        copy(root / 'stepped/audit.json', assets, 'stepped-feedback.json')
    qs = [r['acquisition'] for r in source['per_view'] if r['primary']]
    hq = [r['acquisition'] for r in source['per_view'] if r.get('historical')]
    scopes = defaultdict(list)
    for r in source['per_view']:
        if r['primary']:
            scopes[r['capture_settings']['SweepRpm']].append(r)
    report = dict(snapshot_views=source['views'], snapshot_frames=source['frames'], breakdown=dict(Counter(
        r['capture'] for r in source['per_view'])), groups=groups, xy_p95=float(np.percentile(
        [r['xy_max_px'] for r in qs if r['xy_max_px'] is not None],95)),
        scale_p95=float(np.percentile([r['scale_max_percent'] for r in qs if r['scale_max_percent'] is not None],95)),
        geometry_views=sum(r['xy_max_px'] is not None for r in qs), geometry_layer_median=median([r['geometry_valid'] for r in qs]),
        top_drift=sorted((r for r in rows if r['split'] in known.values() and r.get('xy_max_px') is not None),
                         key=lambda a: a['xy_max_px'], reverse=True)[:3],
        global_endpoints=sum(r['peak_global_z'] in (1, 2, 49, 50) for r in qs),
        local_endpoint_median=median([r['endpoint_cell_fraction'] for r in qs if r['endpoint_cell_fraction'] is not None]),
        luma_span_median=median([r['luma_span'] for r in qs]),
        near_white_p95=float(np.percentile([r['near_white_peak'] for r in qs],95)),
        noise_median=median([r['quiet_noise_dn_proxy'] for r in qs]),
        history_noise_median=median([r['quiet_noise_dn_proxy'] for r in hq]),
        history_local_endpoint_median=median([r['endpoint_cell_fraction'] for r in hq if r['endpoint_cell_fraction'] is not None]),
        history_near_white_p95=float(np.percentile([r['near_white_peak'] for r in hq],95)),
        exposure_ms=sorted({r['capture_settings']['ExposureMs'] for r in source['per_view'] if r['primary']}),
        rpm_groups={rpm: dict(views=len(data), split=dict(Counter(known.get(r['view'], 'none') for r in data)),
                              raw_counter_gaps=sum(r['capture_settings']['FrameNumberGaps'] for r in data))
                    for rpm, data in scopes.items()},
        stepped=len(stepped.get('views', [])), stepped_valid=sum(r['eligible'] for r in stepped.get('views', [])),
        stepped_monotonic=sum(r['feedback_z_monotonic'] for r in stepped.get('views', [])),
        stepped_frames=stepped.get('total', 0), paired_endpoints=stepped.get('paired_global_endpoints', {}),
        primary_cross_split_duplicate=len(split['cross_split_identical_frames']))
    write_json(assets / 'audit-summary.json', report)
    return report


def rows_for(report):
    rows = []
    for name, m in report.get('performance', {}).items():
        p = report.get('absolute', {}).get(name, {})
        pair = report.get('paired', {}).get('RC07-native', {}).get(name, {})
        small = p.get('small', {})
        phase = p.get('phase', {})
        paired = pair.get('structures', {}).get('small', {}).get('n')
        rows.append((name, m.get('n', 0), small.get('n', 0), paired if paired is not None else '—',
                     number(small.get('high_error')), number(small.get('high_corr')),
                     number(phase.get('phase_error')), number(m.get('p95_s')), m.get('failures', 0)))
    return rows


def metrics_path(run):
    return Path(run['output_dir']) / 'metrics.json'


def index_runs(root, group, split):
    return {(r['view'], r['method']): r for r in trial_rows(root / group, split) if r['status']=='success'}


def gallery(root, assets, choice):
    media = assets / 'crops'
    media.mkdir(exist_ok=True)
    started = []
    exports = []
    for split in ('heldout', 'validation', 'dev'):
        group = 'heldout' if split == 'heldout' else 'final'
        data = index_runs(root, group, split)
        if split != 'heldout':
            data.update(index_runs(root, 'selection' if split == 'validation' else 'round2', split))
            data.update(index_runs(root, 'baseline', split))
        for view in sorted({view for view, method in data if method == choice}):
            labels = ('RC07-native', 'V1.2', choice, 'Helicon-B8-4')
            if any((view, l) not in data for l in labels):
                continue
            records = {l: data[(view, l)] for l in labels}
            metrics = {l: opt(metrics_path(r)) for l, r in records.items()}
            if not all(metrics.values()):
                continue
            directory = root / 'probes' / split / view
            for probe in read_json(directory / 'probes.json')['probes']:
                key, kind = probe['id'], probe['kind']
                if kind == 'quiet':
                    continue
                notes = {l: metrics[l]['probes'][key] for l in labels}
                err = 'phase_error' if kind == 'phase' else 'high_error'
                gain = notes['RC07-native'][err] - notes[choice][err]
                started.append((split, view, probe, notes, records, directory, gain))
    severe = opt(root / 'comparisons/heldout-heldout.json').get('paired', {}).get('RC07-native', {}).get(choice, {}).get('severe', [])
    for kind in [k for k in KIND if k != 'quiet']:
        source = [r for r in started if r[2]['kind'] == kind and r[3]['Helicon-B8-4']['matched']]
        if len(source) < 2:
            source = [r for r in started if r[2]['kind'] == kind]
        if not source:
            continue
        min_case, max_case = (min(source, key=lambda r:r[-1]), max(source, key=lambda r:r[-1]))
        examples = [('best', max_case), ('worst', min_case)]
        for loss in severe:
            view, key = loss['probe'].split('/')
            failure = next((r for r in started if r[0]=='heldout' and r[1]==view and r[2]['id']==key and r[2]['kind']==kind), None)
            if failure is not None:
                examples.append(('severe', failure))
        for label, case in examples:
            split, view, probe, metrics, records, directory, gain = case
            key, x, y = probe['id'], probe['x'], probe['y']
            if label == 'worst' and max_case is min_case:
                continue
            phase = kind == 'phase'
            z = probe['z_phase'] if phase else probe['zh']
            stem = f'{kind}-{label}-{view}-{key}'
            refs = read_json(directory / 'probes.json')
            with np.load(directory / 'source-patches.npz') as file:
                crop = file[key][z][CORE]
            photos = {'源层': f'{stem}-source.png'}
            write_png(media / photos['源层'], crop)
            for method, record in records.items():
                point = metrics[method]
                if not point['matched']:
                    continue
                dx, dy = point['shift']
                result = read_image(Path(record['output']))
                dest = f'{stem}-{method}.png'
                write_png(media / dest, cut(result, x+dx, y+dy, RADIUS))
                photos[method] = dest
            row = dict(view=view, split=split, probe=key, kind=kind, order=label, x=x, y=y, source_layer=z+1,
                       source_sha256=refs['source_hashes'][z], photos=photos, gain=gain, curves=probe, metrics=metrics)
            exports.append(row)
    write_json(assets / 'gallery.json', exports)
    return sorted(exports, key=lambda a: (list(KIND).index(a['kind']), a['order']))


def figures(assets, cases, suites, choice, oracles):
    paths = []
    plt.rcParams.update({'axes.spines.top': False, 'axes.spines.right': False, 'font.size': 10,
                         'axes.grid': True, 'grid.alpha': .22, 'figure.dpi': 130})
    case = next((r for r in cases if r['kind']=='phase'), None)
    if case:
        _, ax = plt.subplots(figsize=(9, 3))
        p = case['curves']
        z = np.arange(1, len(p['high'])+1)
        for tag, color in (('high','#127d76'), ('mid','#a95430')):
            response = np.asarray(p[tag]); ax.plot(z, response/max(float(response.max()), .0001), label=f'{tag.upper()} response', color=color)
        ax.axvline(p['zh']+1, color='#127d76', ls='--', lw=1)
        ax2 = ax.twinx(); ax2.plot(z, p['phase_curve'], label='Signed phase', color='#634880', lw=1)
        ax.set(xlabel='Acquisition layer', ylabel='Normalized focus response', title=f"{case['view']}  {case['probe']}")
        ax2.set_ylabel('Central minus annular luma (DN)')
        ax.legend(loc='upper left', frameon=False); ax2.legend(loc='upper right', frameon=False)
        paths.append(('axial.png', '源层 HF、MF 与有符号明暗响应'))
        plt.tight_layout(); plt.savefig(assets / paths[-1][0]); plt.close()
    wall = next((r for r in cases if r['kind']=='wall-like' and r['metrics'][choice].get('profile')), None)
    if wall:
        _, ax = plt.subplots(figsize=(8, 3))
        profile = wall['metrics'][choice]['profile']
        at = profile['positions_px']
        ax.plot(at, profile['source'], label='Real source', color='#202822', lw=2)
        for label, color in (('RC07-native','#b26330'), ('V1.2','#67756d'), (choice,'#127d76'), ('Helicon-B8-4','#755093')):
            values = wall['metrics'][label].get('profile')
            if values:
                ax.plot(at, values['output'], label=label, color=color, lw=1.2)
        ax.set(xlabel='Distance along the source normal (px)', ylabel='Luma (DN)', title=f"{wall['view']}  {wall['probe']}")
        ax.legend(ncol=3, frameon=False)
        paths.append(('wall-profile.png', '实拍源片法向剖面与各成片'))
        plt.tight_layout(); plt.savefig(assets / paths[-1][0]); plt.close()
    traces = [r for o in oracles for r in o.get('probes', []) if r.get('source_traces')]
    picked = next(((r, q) for r in traces for tag, q in r['source_traces'].items()
                   if tag == choice+'-maps' and sum(q['high']['weights']) > .02), None)
    if picked:
        r, t = picked
        _, ax = plt.subplots(figsize=(8, 3))
        for key, color, ofs in (('high','#127d76',-.13), ('mid','#a95430',.13)):
            data = t[key]
            x = [z+ofs for z in data['retained'] if z]
            y = [w for z,w in zip(data['retained'],data['weights']) if z]
            ax.bar(x, y, width=.25, label=key.upper(), color=color)
        ax.axvline(t['high']['oracle'], ls='--', color='#30513e', label='HF source proxy')
        ax.set(xlabel='Acquisition layer', ylabel='Effective anchor weight', title=f"{r['view']}  {r['probe']}  {t['camera_anchor']}")
        ax.legend(frameon=False)
        paths.append(('effective-weights.png', '实际源层权重，已包含锚点处的保护限幅'))
        plt.tight_layout(); plt.savefig(assets / paths[-1][0]); plt.close()
    method_points = {}
    for desc, data in suites:
        for method, p in data.get('performance', {}).items():
            q = data.get('paired', {}).get('RC07-native', {}).get(method)
            if method.startswith('V13-') and q and p.get('p95_s') and q['small_relative_hf_gain'] is not None:
                method_points[desc, method] = [p['p95_s'], q['small_relative_hf_gain'], len(q['severe']), p['peak_working_set_bytes']]
    if method_points:
        _, ax = plt.subplots(figsize=(9, 4))
        for (desc, label), (wall, gain, severe, memory) in method_points.items():
            ax.scatter(wall, 100*gain, s=15 + 17*memory/(1024**3), c=('#982f1a' if severe else '#127d76'), alpha=.63)
            if label in ('V13-08', 'V13-09', choice) and not (desc=='sweeps' and label != choice):
                ax.annotate(label, (wall, 100*gain), xytext=(5, 4), textcoords='offset points', fontsize=8)
        ax.axhline(10, ls=':', color='#30513e')
        ax.set(xlabel='End-to-end P95 (s)', ylabel='Small-proxy HF error reduction (%)', title='Quality vs. runtime on compared subsets')
        paths.append(('pareto.png', '红色表示出现严重代理退化，点面积随峰值内存增大。Pareto 状态按相同面板和视野计算。'))
        def frontier(key, stats):
            target = (stats[0], -stats[1], stats[2], stats[3])
            for other_key, value in method_points.items():
                if other_key[0] != key[0] or other_key == key:
                    continue
                trial = (value[0], -value[1], value[2], value[3])
                if all(a <= b for a,b in zip(trial,target)) and any(a < b for a,b in zip(trial,target)):
                    return False
            return True
        write_csv(assets / 'pareto.csv', [dict(stage=stage, recipe=tag, p95_s=a, relative_gain=b, severe=c, peak_rss=d,
                  pareto_within_panel=frontier((stage,tag),(a,b,c,d))) for (stage, tag), (a,b,c,d) in method_points.items()])
        plt.tight_layout(); plt.savefig(assets / paths[-1][0]); plt.close()
    return paths


def freeze_assets(root, assets):
    for p in (root / 'comparisons').glob('*'):
        copy(p, assets)
    for relative, name in (
        ('candidate-freeze.json','candidate-freeze.json'), ('gates.json','promotion-gates.json'),
        ('acceptance.json','acceptance.json'),
        ('release/frozen.yaml','frozen.yaml'), ('engineering/summary.json','engineering.json'),
        ('historical/summary.json','historical.json'), ('historical/full-field.csv','historical-full-field.csv'),
        ('soak/summary.json','soak.json'), ('qa/pytest.txt','pytest.txt'), ('qa/pytest-pinned.txt','pytest-pinned.txt'),
        ('qa/verification.json','verification.json')):
        copy(root / relative, assets, name)
    copy(REPO / 'configs/source-v13/ablation.yaml', assets)
    soak = opt(root / 'soak/summary.json')
    if soak.get('attempt'):
        copy(Path(soak['attempt']) / 'trials.csv', assets, 'soak-trials.csv')
    oracles = []
    for d in sorted((root / 'oracle').glob('*')):
        if (d / 'oracle.json').is_file():
            oracles.append({**read_json(d / 'oracle.json'), 'label': d.name})
            copy(d / 'oracle.json', assets, f'oracle-{d.name}.json')
            copy(d / 'candidate-recall.csv', assets, f'candidate-recall-{d.name}.csv')
    run_data = []
    logical_cores = read_json(root / 'baseline/environment.json')['machine']['logical_cores']
    for phase in ('baseline','round1','sweeps','round2','selection','final','heldout','candidate-maps','heldout-maps'):
        for split in ('dev', 'validation', 'heldout'):
            for r in trial_rows(root / phase, split):
                row = {k:r[k] for k in ('view','method','status','error','output_dir','source_size','end_to_end_s','peak_tree_rss','sha256')}
                stage = r['stages']
                row.update(stage=phase, split=split, engine=r['engine_sha256'], **{k:stage.get(k) for k in (
                    'cpu_seconds','mean_cpu_cores','peak_rss_bytes','ingestion_wall_seconds',
                    'selection_wall_seconds','tile_wall_seconds','input_workers','tile_workers')},
                    **{f'worker_task_s_{k}':v for k,v in stage.get('task_seconds',{}).items()},
                    **stage.get('source_guided',{}))
                if stage.get('mean_cpu_cores') is not None:
                    row['mean_cpu_percent_of_machine'] = 100 * stage['mean_cpu_cores'] / logical_cores
                execution = Path(r['output_dir']) / 'execution.log'
                if execution.is_file():
                    row['execution_log_sha256'] = sha256(execution)
                run_data.append(row)
    write_csv(assets / 'profiling.csv', run_data)
    reference_geometry = []
    for group in ('baseline', 'heldout'):
        for split in ('dev','validation','heldout'):
            for r in trial_rows(root / group, split):
                if r['status']=='success' and (r['method'].startswith('Helicon') or r['method']=='focus-stack'):
                    m = opt(metrics_path(r))
                    reference_geometry.append(dict(view=r['view'], split=split, method=r['method'],
                        observed_output_size=r['source_size'], evidence=r['evidence'], comparison_transform=m.get('geometry')))
    write_json(assets / 'reference-geometry.json', {'references':reference_geometry})
    restore = [read_json(p) for p in sorted((root / 'restoration').glob('*/*/run.json'))]
    write_json(assets / 'restoration-rois.json', {'runs':restore})
    return oracles, restore


def render(root, out):
    assets = out / 'assets'
    assets.mkdir(parents=True, exist_ok=True)
    qa = opt(root / 'qa/verification.json')
    lock = opt(root / 'candidate-freeze.json')
    acceptance = opt(root / 'acceptance.json')
    choice = lock.get('name','V1.3')
    audit = audit_exports(root, assets)
    oracles, restore = freeze_assets(root, assets)
    historical = opt(root / 'historical/summary.json')
    soak = opt(root / 'soak/summary.json')
    suites = [(tag, opt(root / f'comparisons/{tag}-dev.json')) for tag in ('round1','sweeps','round2')]
    selected = opt(root / 'comparisons/selection-validation.json')
    held = opt(root / 'comparisons/heldout-heldout.json')
    baselines = {split: opt(root / f'comparisons/baseline-{split}.json') for split in ('dev','validation')}
    galleries = gallery(root, assets, choice) if lock else []
    plots = figures(assets, galleries, suites, choice, oracles)
    page = []
    page.append('<header><p class="kicker">EDF LAB · 2026-12-04</p><h1>PollenEDF V1.3 实拍验证</h1>'
                '<p class="lead">源焦层引导的自适应融合 · 连续扫焦与阶梯复拍</p></header>')
    decision = '保留 RC07-native 作为生产接入候选' if not acceptance.get('promote') else f'{choice} 通过本轮晋级门槛'
    page.append(f'<section><h2>验收结论</h2><p><strong>{escape(decision)}</strong>。'
                f' 冻结实验候选 {escape(choice)}。两套新采集共享宫格，留出仅代表同批次空间泛化。</p>')
    if held:
        metric = held['paired']['RC07-native'].get(choice,{})
        speed = held['performance'].get(choice,{})
        page.append('<dl class="stats">'+''.join(f'<div><dt>{escape(a)}</dt><dd>{escape(str(b))}</dd></div>' for a,b in (
            ('留出视野',held.get('views',0)), ('小颗粒 HF 幅度改善',percent(metric.get('small_relative_hf_gain'))),
            ('新增严重项',len(metric.get('severe',[]))), ('留出 CPU P95',number(speed.get('p95_s'))+' s'),
            ('连续运行',f"{soak.get('success',0)}/121")))+'</dl>')
    if acceptance.get('checks'):
        page.append(table(('门槛','结果'),[(GATE_NAMES.get(k,k), '通过' if v else '未通过或证据不足')
                                         for k,v in acceptance['checks'].items()]))
    page.append('</section>')
    page.append(f'<section><h2>原片和采集覆盖</h2><p>首次审计汇总 {audit["snapshot_views"]} 栈、{audit["snapshot_frames"]:,} 张 JPEG。'
                f'连扫主网格 121 栈均由逐帧 SHA-256、解码、序号和相机时间戳核验。阶梯最终复拍核验 '
                f'{audit["stepped_valid"]}/{audit["stepped"]} 栈，位置反馈单调 {audit["stepped_monotonic"]} 栈。'
                f'历史回归保留 40 栈，短栈 v008 保持 29 层。</p>')
    page.append(table(('分组','通过','计划','冻结索引 SHA-256'),audit['groups']))
    page.append(f'<p>全局清晰度代理峰触及首尾两层的视野为 {audit["global_endpoints"]}/121，含可见结构的网格中端点比例中位数为 '
                f'{percent(audit["local_endpoint_median"])}。亮度层间跨度中位数 {number(audit["luma_span_median"],2)} DN，'
                f'近饱和占比峰值的跨视野 P95 为 {percent(audit["near_white_p95"],2)}，平坦区噪声代理中位数 {number(audit["noise_median"],2)} DN。'
                f'{audit["geometry_views"]} 个视野具备足够匹配点，可信层数中位数 {number(audit["geometry_layer_median"],0)}/50。'
                f'这些视野的最大位移 P95 为 {number(audit["xy_p95"],2)} px，最大倍率变化 P95 为 {number(audit["scale_p95"],2)}%。</p>')
    page.append(f'<p>历史栈用同一口径估计的局部端点比例中位数为 {percent(audit["history_local_endpoint_median"])}，'
                f'平坦区噪声代理为 {number(audit["history_noise_median"],2)} DN。近饱和峰值 P95 为 '
                f'{percent(audit["history_near_white_p95"],2)}。两组照明和标本有差异，统计属于采集描述。</p>')
    page.append(table(('连扫电机 RPM','视野','分区','相机原始计数跳号'),[
        (rpm, item['views'], str(item['split']), item['raw_counter_gaps']) for rpm,item in audit['rpm_groups'].items()]))
    page.append('<p>同坐标复拍绑定同一主视野分组。两条缓冲行未参与调参和分组画质评估。颗粒身份、批次独立性、物理微米步距、'
                '像素标定及物镜数值孔径缺少原始记录。焦点端点数据可提示覆盖不足，恢复上限需更长焦程复拍验证。</p>')
    if audit['paired_endpoints']:
        counts = audit['paired_endpoints']
        page.append(f'<p>沿用名义 XY 的端点配对共有 {sum(counts.values())} 组。两次均出现 {counts.get("both",0)} 组，'
                    f'仅连续扫焦出现 {counts.get("continuous_only",0)} 组，仅阶梯出现 {counts.get("stepped_only",0)} 组。'
                    f' {href(out,assets / "stepped-feedback.json","逐层电机反馈和采集日志校验")}</p>')
    change = opt(root / 'input-relocation.json')
    if change:
        page.append(f'<p>留出回放时有 {len(change["views"])} 栈移出原目录。{len(change["frames"])} 帧经逐帧 SHA-256 核验后'
                    '以实验室副本继续回放，沿用原索引顺序和冻结算法。 '
                    f'{href(out,assets / "input-relocation.json","副本核验和恢复记录")} · '
                    f'{href(out,assets / "heldout-interrupted.log","初次中断日志")}</p>')
    page.append('<p>'+ ' · '.join(href(out, assets / name, label) for name,label in (
        ('acquisition-views.csv','逐视野采集记录'), ('frame-sha256.csv','逐帧哈希'), ('split-freeze.json','冻结划分'))) +'</p></section>')
    page.append('<section><h2>冻结基线</h2><p>HF 和 MF 分别采用 σ 0.58–1.38 px 与 1.38–2.45 px 的带通。'
                '参考焦层从原片峰值与邻层相干性自动确定。外壁、孔沟和颗粒名称指代理形态。'
                'Helicon 8.1.0 的 B 方法使用 8/4 和 5/4 两档，A/C 走同一有序输入。商业输出的精确裁切原点未写入日志。'
                '使用整图相似变换与有界局部校验配对，同位置裁片保留原像素。</p>')
    for split, data in baselines.items():
        page.append(f'<h3>{"开发集" if split=="dev" else "验证集"}</h3>')
        page.append(table(('算法','成功','小颗粒样本','RC07 配对','HF 误差','HF 相关','反转误差 DN','P95 s','失败'),rows_for(data)))
    if held:
        page.append('<h3>冻结留出集</h3>')
        page.append(table(('算法','成功','小颗粒样本','RC07 配对','HF 误差','HF 相关','反转误差 DN','P95 s','失败'),rows_for(held)))
    page.append(f'<p>focus-stack 采用固定 1.5 Windows 发布版、CPU、12 线程和配准后保留尺寸。'
                f'DM04/DH02 使用曾通过历史 80 张全图一致核验的独立构建。E08/D05 使用冻结配方进行带边距原尺寸裁片对照，'
                f'执行 {len(restore)} 个视野。 {href(out,assets / "reference-geometry.json","尺寸与配准证据")} · '
                f'{href(out,assets / "restoration-rois.json","E08/D05 逐裁片指标")} · '
                '<a href="https://www.heliconsoft.com/focus/help/english/HeliconFocus.html">Helicon Focus 8 参数手册</a></p></section>')
    page.append('<section><h2>源层干预与失效定位</h2>')
    for data in [item for item in oracles if item.get('label')=='baseline-dev']:
        values = data.get('kinds',{})
        page.append(table(('用途','探针','端点','HF/MF 异层','RC07 HF 误差','锁 HF','独立 HF/MF','锁全带'),[
            (KIND.get(k,k),v['probes'],v['endpoints'],v.get('independent_mid_count','—'),*[number(v['variants'][tag]['high_error']) for tag in (
             'observed','fixed_high','independent_hf_mf','fixed_all')]) for k,v in values.items()]))
        page.append('<p>实际源层或独立频带按原采样凸混合。另以候选槽原生诊断记录原始标签、空间优化标签、'
                    '剪枝及实际权重，强制入选重放使用导出评分推算归一化。受限配准仅在探针外的两半均有改善时采用。</p>')
        traces = [(tag, [r['baseline_traces'][tag] for r in data['probes'] if tag in r['baseline_traces']])
                  for tag in ('DM04', 'DH02')]
        page.append(table(('深度图对照','探针','候选同层覆盖','剪枝像素','空间换层','实际源权重','强制入选 HF 改善'),[
            (tag,len(rows),*[percent(median([r[key] for r in rows])) for key in (
                'retained','pruned','label_change','actual_source_weight')],
             number(median([r['native']['high_error']-r['force_insert']['high_error'] for r in rows])))
            for tag,rows in traces if rows]))
    rank = [(label,band,p) for o in oracles for label,bands in o.get('retrieval',{}).items() for band,p in bands.items()]
    if rank:
        page.append(table(('方案','频带','N','原始命中','原始 ±1','保留命中','保留 ±1','原始命中后丢失','源权重'),[
            (label,b,p['n'],*[percent(p.get(k)) for k in ('raw_exact','raw_pm1','exact','pm1','lost_fraction_of_raw_hits','source_weight')]) for label,b,p in rank]))
    for plot,label in [p for p in plots if p[0]!='pareto.png']:
        page.append(f'<figure><img src="assets/{plot}" alt="{escape(label)}"><figcaption>{escape(label)}</figcaption></figure>')
    page.append('</section>')
    page.append('<section><h2>消融、性能与历史回归</h2><p>固定相机网格以 RC07 和 V1.2 phase 为基础。独立'
                '源片高频和中频经邻层一致性、置信度与同符号响应筛选后凸组合，低频继承基础输出。'
                '候选保护识别端点、饱和和相位冲突。诊断槽同时记录收到候选的原始层、保留层及锚点实际权重。</p>')
    for stage, data in suites+[('验证选型',selected), ('冻结留出',held)]:
        if not data:
            continue
        page.append(f'<h3>{escape(stage)}</h3>')
        page.append(table(('方案','小颗粒配对','HF 幅度收益','Precision','Recall','严重','轮廓','P95 s','峰值 GiB'),[
            (name, q['structures'].get('small',{}).get('n',0), percent(q['small_relative_hf_gain']),
             percent(q['repair_precision']),percent(q['repair_recall']),len(q['severe']),len(q['contours']),
             number(data['performance'][name].get('p95_s')),number(data['performance'][name]['peak_working_set_bytes']/1024**3,2))
            for name,q in data.get('paired',{}).get('RC07-native',{}).items() if name.startswith('V13-')]))
    if any(p[0]=='pareto.png' for p in plots):
        page.append('<figure><img src="assets/pareto.png" alt="画质、性能与严重退化散点图"><figcaption>' +
                    escape(dict(plots)['pareto.png']) + '</figcaption></figure>')
    checks = opt(root / 'engineering/summary.json')
    hq = historical.get('comparison',{})
    page.append(f'<p>历史回归 {historical.get("completed",0)}/40。原历史口径严重项 {hq.get("severe_roi_count","—")}，'
                f'新增法向剖面事件 {len(hq["additional_profile_events"]) if "additional_profile_events" in hq else "—"}。'
                f'单进程连续运行 {soak.get("success",0)}/121，P95 {number(soak.get("latency",{}).get("p95_s"))} s，'
                f'与单进程外基准哈希一致 {soak.get("compared",0)} 次。CPU 和内存为开发机实测。目标工控机验收待执行。</p>')
    performance = [('留出 / '+name, stats, stats['peak_working_set_bytes']) for name,stats in held.get('performance',{}).items()]
    if soak:
        performance.append(('连续 / '+choice, soak['latency'], soak['peak_working_set']))
    if performance:
        page.append(table(('运行','N','P50 s','P90 s','P95 s','P99 s','最大 s','峰值 GiB'),[
            (name,stats.get('n',0),*[number(stats.get(k)) for k in ('p50_s','p90_s','p95_s','p99_s','max_s')],number(memory/1024**3,2))
            for name,stats,memory in performance]))
    if checks:
        page.append(table(('工程测试','实际状态','通过'),[(k,v.get('status'),v.get('passed')) for k,v in checks['cases'].items()]))
    page.append('<p>'+ ' · '.join(href(out, assets / file, label) for file,label in (
        ('profiling.csv','逐试次 Profiling'), ('historical-full-field.csv','历史全图回归'), ('soak-trials.csv','121 次稳定性记录'),
        ('engineering.json','故障和确定性记录'), ('candidate-freeze.json','冻结参数和二进制哈希')) if (assets/file).is_file())+'</p></section>')
    if galleries:
        page.append('<section><h2>同位置 1:1 成败裁片</h2><p>40×40 原像素裁片。点击图片查看原 PNG。'
                    'Helicon 栏使用局部验证坐标，缺项表示该窗没有可信同位置配对。每个结构组展示观察到的最好与最差结果。</p>')
        for row in galleries:
            imgs = ''.join(f'<figure><a href="assets/crops/{file}"><img src="assets/crops/{file}" width="40" height="40" '
                           f'alt="{escape(label)}"></a><figcaption>{escape(label)}</figcaption></figure>'
                           for label,file in row['photos'].items())
            show = {'best':'较好案例','worst':'较差案例','severe':'严重退化门槛触发案例'}[row['order']]
            page.append(f'<article><h3>{escape(KIND[row["kind"]])} · {row["view"]}/{row["probe"]}</h3>'
                        f'<p>{row["split"]} · ({row["x"]}, {row["y"]}) · 原片第 {row["source_layer"]} 层 '
                        f'· 相对 RC07 误差改善 {number(row["gain"])} · {show}</p>'
                        f'<div class="film">{imgs}</div></article>')
        page.append('</section>')
    page.append('<section><h2>复跑记录</h2><p>'+ href(out,out / 'README.md','README 与完整复跑命令')+
                (' · '+href(out,assets / 'pytest.txt','pytest') if (assets/'pytest.txt').is_file() else '')+
                (' · '+href(out,assets / 'pytest-pinned.txt','固定发布版集成测试') if (assets/'pytest-pinned.txt').is_file() else '')+'</p></section>')
    css = ('body{margin:0;background:#eef0e9;color:#1b2c26;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif} '
           'main{max-width:1140px;margin:auto;padding:34px 24px 70px} header{padding:45px 38px;background:#193f37;color:#fff;'
           'border-radius:14px} h1{font-size:clamp(30px,5vw,58px);line-height:1.1;margin:3px 0 15px} .kicker{letter-spacing:.15em;'
           'font-size:12px;color:#d1e9c5} .lead{margin:0;color:#e4eee7;font-size:17px} section{background:#fbfcf9;border:1px solid #dce2d8;'
           'margin:18px 0;padding:24px 30px;border-radius:12px} h2{line-height:1.25;margin:0 0 14px;font-size:25px} '
           'h3{font-size:17px;margin:17px 0 6px} a{color:#0b6359;text-underline-offset:3px} th,td{text-align:left;'
           'padding:8px 12px;border-bottom:1px solid #dce2d8;vertical-align:top} th{background:#e9efe7;white-space:nowrap} '
           'table{border-collapse:collapse;width:100%;font-size:13px} .scroll{overflow-x:auto} figure{margin:16px 0} '
           'figure img{max-width:100%;height:auto} figcaption{color:#426155;font-size:12px} .film{display:flex;flex-wrap:wrap;gap:20px} '
           '.film figure{margin:0;padding:9px;background:#eef1e9;border:1px solid #dce2d8;border-radius:6px;min-width:88px} '
           '.film img{width:40px;height:40px;image-rendering:pixelated;max-width:none} article{padding:8px 0 15px;border-bottom:1px solid #ddd} '
           '.stats{display:flex;flex-wrap:wrap;gap:12px}.stats div{background:#eaf0e7;border-radius:8px;padding:10px 15px} '
           '.stats dt{font-size:12px;color:#43594f}.stats dd{margin:0;font-size:22px;font-weight:650} @media(max-width:600px){main{padding:15px}'
           'section{padding:18px}header{padding:25px}}')
    write_text(out / 'report.html', '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
               '<meta name="viewport" content="width=device-width, initial-scale=1"><title>PollenEDF V1.3 实拍验证</title>'
               f'<style>{css}</style></head><body><main>{"".join(page)}</main></body></html>')
    return audit, lock, acceptance, baselines, selected, held, historical, soak, qa


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    render(args.root.resolve(), args.output.resolve())


if __name__ == '__main__':
    main()
