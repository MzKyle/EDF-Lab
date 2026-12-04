"""Paired source-level changes, negative outcomes and pre-tuning promotion gates."""
from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np

from depthmap_diagnostics import write_csv
from native_benchmark import latency
from source_v13_study import PRIMARY
from pollen_edf.images import sha256
from pollen_edf.records import read_json, timestamp, write_json


GATES = dict(severe_corr_loss=.04, severe_amplitude_loss=.15, severe_shape_loss=.05,
             distorted_hf_error=.18, distorted_corr=.85, repair_hf_gain=.04, repair_corr_gain=.03,
             action_delta=.015, minimum_pairs=20, minimum_amp_gain=.10,
             minimum_precision=.60, minimum_recall=.30, minimum_top_k=.95, minimum_top_k_pm1=.99,
             max_p95_s=10., max_working_set_bytes=4*1024**3, max_new_severe=0, max_new_contours=0,
             maximum_wall_coverage_loss=.01, maximum_pore_mf_corr_loss=.01, max_phase_error_delta=.01,
             required_soak_success=121)


def trial_rows(parent, split):
    if not parent.is_dir():
        return []
    return [read_json(path) for path in sorted((parent / split).glob('*/**/study-run.json'))
            if path.parent.parent.parent.name == split]


def median(items):
    return float(np.median(items)) if items else None


def merged_metrics(root, locations, split):
    data, runs = {}, []
    for location in locations:
        for run in trial_rows(root / location, split):
            runs.append(run)
            if run['status'] != 'success':
                continue
            key = run['view'], run['method']
            if key in data:
                raise ValueError(f'Duplicate result for {key} in {locations}')
            rec = read_json(Path(run['output_dir']) / 'metrics.json')
            if rec['output_sha256'] != run['sha256']:
                raise ValueError(f'Metrics were measured on another file: {key}')
            data[key] = rec['probes']
    return data, runs


def compare_views(root, data, runs, split, gates):
    structure, flat, summaries = [], [], {}
    for view in sorted({view for view, _ in data}):
        folder = root / 'probes' / split / view
        refs = read_json(folder / 'probes.json')['probes']
        by_method = {name: values for (v, name), values in data.items() if v == view}
        for p in refs:
            key, kind = p['id'], p['kind']
            for name, values in by_method.items():
                row = values[key]
                fields = {k: v for k, v in row.items() if k not in ('profile', 'camera')}
                flat.append(dict(view=view, probe=key, kind=kind, method=name,
                                 x=p['x'], y=p['y'], source_high_sn=p['zh']+1, source_mid_sn=p['zm']+1,
                                 endpoint=p['peak_at_endpoint'], **fields))
                structure.append((view, p, name, row))
    raw = defaultdict(list)
    for _, p, name, sample in structure:
        if sample['matched']:
            raw[name, p['kind']].append(sample)
    absolute = {}
    for name in sorted({name for name, _ in raw}):
        absolute[name] = {}
        for (other, kind), rows in raw.items():
            if name == other:
                absolute[name][kind] = {k: median([r[k] for r in rows if r.get(k) is not None]) for k in (
                    'high_error', 'high_corr', 'mid_error', 'mid_corr', 'shape_iou', 'noise_rms', 'phase_error',
                    'mean_luma_delta', 'source_gradient_coverage')}
                absolute[name][kind].update(n=len(rows), phase_reversed=sum(r.get('reversed', False) for r in rows))
    for parent in ('RC07-native', 'V1.2'):
        table = defaultdict(list)
        for view, p, name, sample in structure:
            baseline = data.get((view, parent), {}).get(p['id'])
            if name != parent and sample['matched'] and baseline and baseline['matched']:
                table[name].append((view, p, baseline, sample))
        summaries[parent] = {name: paired(items, gates) for name, items in table.items()}
    performance = {name: {**latency([r['end_to_end_s'] for r in runs if r['method'] == name and r['status'] == 'success']),
                         'peak_working_set_bytes': max([max(r['stages'].get('peak_rss_bytes', 0),
                             r['peak_tree_rss'] or 0) for r in runs if r['method'] == name and r['status'] == 'success'], default=0),
                         'failures': sum(r['status'] != 'success' for r in runs if r['method'] == name)}
                   for name in sorted({row['method'] for row in runs})}
    return {'absolute': absolute, 'paired': summaries, 'performance': performance, 'views': len({v for v, _ in data})}, flat


def paired(rows, g):
    severe, contours, cases, repairs = [], [], defaultdict(list), defaultdict(list)
    for view, p, base, value in rows:
        kind, ident = p['kind'], f"{view}/{p['id']}"
        delta_amp = base['high_error'] - value['high_error']
        delta_corr = value['high_corr'] - base['high_corr']
        delta_iou = value.get('shape_iou', 0) - base.get('shape_iou', 0)
        if kind != 'quiet' and (delta_amp < -g['severe_amplitude_loss'] or delta_corr < -g['severe_corr_loss']
                                or delta_iou < -g['severe_shape_loss']):
            severe.append(dict(probe=ident, amplitude_delta=delta_amp, correlation_delta=delta_corr, iou_delta=delta_iou))
        if 'normal_events' in value and any(a > b for a, b in zip(value['normal_events'], base.get('normal_events', (0, 0)))):
            contours.append(dict(probe=ident, baseline=base.get('normal_events'), output=value['normal_events']))
        cases[kind].append(dict(probe=ident, amp=delta_amp, corr=delta_corr, iou=delta_iou,
                                base_error=base['high_error'], error=value['high_error'],
                                coverage_delta=value.get('source_gradient_coverage', 0) - base.get('source_gradient_coverage', 0),
                                phase_error_delta=value.get('phase_error', 0) - base.get('phase_error', 0),
                                new_reversal=value.get('reversed', False) and not base.get('reversed', False),
                                mid_corr_delta=value['mid_corr'] - base['mid_corr']))
        if kind == 'small':
            distort = base['high_error'] >= g['distorted_hf_error'] or base['high_corr'] < g['distorted_corr']
            acted = max(abs(value['high_transfer'] - base['high_transfer']), abs(delta_corr)) >= g['action_delta']
            repaired = (distort and acted and (delta_amp >= g['repair_hf_gain'] or delta_corr >= g['repair_corr_gain'])
                        and delta_amp >= -.015 and delta_corr >= -.02 and delta_iou >= -.025)
            for label, test in (('distorted', distort), ('acted', acted), ('repaired', repaired)):
                if test:
                    repairs[label].append(ident)
    metrics = {}
    for kind, records in cases.items():
        metrics[kind] = {k: median([r[k] for r in records]) for k in ('amp', 'corr', 'iou', 'base_error', 'error',
                         'coverage_delta', 'phase_error_delta', 'mid_corr_delta')}
        metrics[kind].update(n=len(records), new_reversals=sum(r['new_reversal'] for r in records),
                             worst_amplitude=min(records, key=lambda r: r['amp']), best_amplitude=max(records, key=lambda r: r['amp']))
    small = metrics.get('small', {})
    relative = 1 - small['error']/small['base_error'] if small and small['base_error'] > 1e-8 else None
    return dict(structures=metrics, severe=severe, contours=contours, small_relative_hf_gain=relative,
                repair_counts={name: len(repairs[name]) for name in ('distorted', 'acted', 'repaired')},
                repair_precision=len(repairs['repaired'])/len(repairs['acted']) if repairs['acted'] else None,
                repair_recall=len(repairs['repaired'])/len(repairs['distorted']) if repairs['distorted'] else None,
                repair_ids=dict(repairs))


def decide_gates(result, method, g):
    rc = result['paired']['RC07-native'].get(method)
    phase = result['paired']['V1.2'].get(method)
    p = result['performance'].get(method, {})
    if rc is None or phase is None:
        return {'paired_quality_evidence': False}
    wall, pore = (rc['structures'].get(key, {}) for key in ('wall-like', 'pore-like'))
    sign = phase['structures'].get('phase', {})
    def minimum(value, target):
        return value is not None and value >= target
    return dict(paired_quality_evidence=rc['structures'].get('small', {}).get('n', 0) >= g['minimum_pairs'],
                severe=len(rc['severe']) <= g['max_new_severe'], contours=len(rc['contours']) <= g['max_new_contours'],
                small_amp=minimum(rc['small_relative_hf_gain'], g['minimum_amp_gain']),
                precision=minimum(rc['repair_precision'], g['minimum_precision']),
                recall=minimum(rc['repair_recall'], g['minimum_recall']),
                wall=minimum(wall.get('coverage_delta'), -g['maximum_wall_coverage_loss']),
                pore_proxy=minimum(pore.get('mid_corr_delta'), -g['maximum_pore_mf_corr_loss']),
                polarity=bool(sign and sign['new_reversals'] == 0 and sign['phase_error_delta'] <= g['max_phase_error_delta']),
                time=p.get('p95_s', float('inf')) <= g['max_p95_s'],
                memory=0 < p.get('peak_working_set_bytes', 0) <= g['max_working_set_bytes'],
                complete=p.get('failures', 1) == 0)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('split', choices=('dev', 'validation', 'heldout'))
    ap.add_argument('locations', nargs='+')
    ap.add_argument('--label', required=True)
    ap.add_argument('--freeze-gates', action='store_true')
    args = ap.parse_args()
    root = args.root.resolve()
    directory = root / 'comparisons'
    directory.mkdir(exist_ok=True)
    gates_file = root / 'gates.json'
    gates = read_json(gates_file)['gates'] if gates_file.is_file() else GATES
    data, runs = merged_metrics(root, args.locations, args.split)
    output, flat = compare_views(root, data, runs, args.split, gates)
    output['meets_numeric_gates'] = {m: decide_gates(output, m, gates) for m in output['performance'] if m.startswith('V13-')}
    summary, csv = (directory / f'{args.label}-{args.split}.{ext}' for ext in ('json', 'csv'))
    write_json(summary, output)
    write_csv(csv, flat)
    if args.freeze_gates:
        if gates_file.exists() or args.split != 'dev' or not all(m in output['absolute'] for m in PRIMARY):
            raise ValueError('Gates can be set once with the completed pre-tuning development comparison')
        write_json(gates_file, dict(gates=GATES, baseline_summary=str(summary), baseline_summary_sha256=sha256(summary),
                                   frozen_at=timestamp(), pre_tuning=True,
                                   note='Family-wise severe and contour limits are strict; sources and anatomy are automated proxies.'))
    print(summary, output['views'], {m: v['n'] for m, v in output['performance'].items()}, flush=True)


if __name__ == '__main__':
    main()
