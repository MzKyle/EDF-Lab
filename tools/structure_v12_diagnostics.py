"""Measure source support, distortion routing and local edge continuity."""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from depthmap_diagnostics import write_csv
from detail_measure import gray
from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.records import experiment_lock, read_json, write_json
from rc_feature_dataset import _bands
from structure_v12_quality import native_baselines
from structure_v12_study import indices


def read_verified(path, digest, *, preserve_depth=False):
    path = Path(path)
    if sha256(path) != digest:
        raise ValueError(f'Changed diagnostic image: {path}')
    return read_image(path, preserve_depth=preserve_depth)


def map_image(run, name):
    value = read_verified(Path(run['output']).with_name(f'{name}.png'), run['files'][f'{name}.png']['sha256'],
                          preserve_depth=True)
    if value.ndim != 2:
        raise ValueError(f'Expected a one-channel diagnostic image: {name}')
    return value


def edge_continuity(source, output, inner):
    def gradient(image):
        luma = cv2.GaussianBlur(image, (0, 0), 1.38)
        return [cv2.Sobel(luma, -1, dx, dy, scale=.125)[inner] for dx, dy in ((1, 0), (0, 1))]

    ax, ay = gradient(source)
    bx, by = gradient(output)
    a, b = np.hypot(ax, ay), np.hypot(bx, by)
    foreground = a >= max(.75, float(np.percentile(a, 75)))
    if not foreground.any():
        return None
    orientation = (ax * bx + ay * by) / np.maximum(a * b, 1e-5)
    return float(((orientation >= .8) & (b >= .55 * a))[foreground].mean())


def evaluate(root, history, stacks):
    method = read_json(root / 'freeze.json')['options']['method']
    features = read_json(history / 'feature-dataset/views.json')
    rc = native_baselines(history.parent)
    old = history.parent / 'depthmap-20261203/diagnose'
    dest = root / 'evidence'
    dest.mkdir(exist_ok=True)
    all_rows = []
    for view, spec in features.items():
        path = dest / f'{view}-routing.json'
        if path.is_file():
            all_rows.extend(read_json(path)['rows'])
            continue
        _, stack = stacks[view]
        trial = read_json(root / 'diagnostics' / view / method / 'run.json')
        hybrid = read_json(old / view / 'hybrid/rep-1/run.json')
        baseline = read_verified(rc[view]['output'], rc[view]['files']['fused.png']['sha256'])
        fused = read_verified(trial['output'], trial['sha256'])
        evidence = {n: map_image(trial, f'structure-{n}') for n in (
            'conventional', 'high-source', 'mid-source', 'bright-source', 'dark-source', 'endpoint', 'risk',
            'high-weight', 'mid-weight', 'low-weight')}
        dh = map_image(hybrid, 'complex')
        groups = defaultdict(list)
        for key, case in spec['cases'].items():
            for point in case['probes']:
                groups[point['layer']].append((key, case['region'], point))
        rows = []
        for i, windows in groups.items():
            frame = stack.frames[i]
            plane = _load(frame.path, frame.expected_sha256)
            for key, kind, point in windows:
                roi = ROI(**point['camera'])
                raw, a, b = (gray(roi.crop(crop)) for crop in (plane, baseline, fused))
                h, h0, h1 = (_bands(crop)['high'] for crop in (raw, a, b))
                border = min(8, max(2, min(h.shape) // 5))
                inner = np.s_[border:-border, border:-border]
                eligible = np.abs(h[inner]) >= .5
                prior_error, post_error = abs(h[inner] - h0[inner]), abs(h[inner] - h1[inner])
                needs = (prior_error >= 1) & eligible
                risk = roi.crop(evidence['risk'])[inner]
                weights = {k: roi.crop(evidence[k])[inner] / 255 for k in ('high-weight', 'mid-weight', 'low-weight')}
                modified = ((roi.crop(baseline)[inner] != roi.crop(fused)[inner]).any(axis=2))
                candidates = np.stack([roi.crop(evidence[n])[inner] for n in (
                    'conventional', 'high-source', 'mid-source', 'bright-source', 'dark-source')])
                fields = dict(view=view, case=key, region=kind, probe=point['id'], split=spec['split'],
                              sn=frame.z, source_hash=frame.expected_sha256, pixels=int(eligible.size),
                              source_hf_rms=float(h[inner].std()), eligible=int(eligible.sum()), need=int(needs.sum()),
                              candidate_exact=float((candidates == i+1).any(axis=0).mean()),
                              candidate_pm1=float(((candidates > 0) & (abs(candidates.astype(int) - i - 1) <= 1))
                                                  .any(axis=0).mean()),
                              endpoint_fraction=float((roi.crop(evidence['endpoint'])[inner] > 0).mean()),
                              fixed_edge_continuity_rc=edge_continuity(raw, a, inner),
                              fixed_edge_continuity_new=edge_continuity(raw, b, inner),
                              **{k: float(v.mean()) for k, v in weights.items()})
                for name, p in (('V1.2-evidence', (risk >= 87) | (weights['high-weight'] >= .05) |
                                 (weights['mid-weight'] >= .05)), ('V1.2-applied', modified),
                                ('DH02-complex', roi.crop(dh)[inner] > 0)):
                    marked = p & eligible
                    n = int(marked.sum())
                    rows.append(dict(**fields, detector=name, marked=n, true_positive=int((marked & needs).sum()),
                                     marked_gain_sum=float((prior_error - post_error)[marked].sum())
                                     if name != 'DH02-complex' else None))
        write_json(path, {'rows': rows})
        all_rows.extend(rows)
        print('source diagnostics', view, len(rows), flush=True)
    write_csv(dest / 'routing.csv', all_rows)
    metrics = []
    # Some frozen reversal, dark and pale cases use the parent wall or
    # small category in the historical measurements. Keep targets visible
    # when aggregating a detector, without altering the paired structure sets.
    def category(row):
        return row['case'] if row['case'] in ('reversal', 'rim', 'pale', 'dark') else row['region']

    for method in sorted({r['detector'] for r in all_rows}):
        items = [r for r in all_rows if r['detector'] == method]
        for region in ('all', 'low-contrast', *sorted({category(r) for r in items})):
            selected = [r for r in items if region == 'all' or category(r) == region or
                        (region == 'low-contrast' and r['source_hf_rms'] < 1)]
            need = sum(r['need'] for r in selected)
            marks = sum(r['marked'] for r in selected)
            hit = sum(r['true_positive'] for r in selected)
            gains = [r['marked_gain_sum'] for r in selected if r['marked_gain_sum'] is not None]
            metrics.append(dict(detector=method, region=region, probes=len(selected), needs=need,
                                marked=marks, overlap=hit, precision=hit/marks if marks else None,
                                recall=hit/need if need else None, hf_error_improvement=sum(gains)/marks
                                if marks and gains else None))
    write_csv(dest / 'detection.csv', metrics)
    write_json(dest / 'detection.json', {'methods': metrics, 'proxy': 'RC07-native absolute band error >= 1, '
               'evaluated where frozen source band magnitude >= .5. Probe pixel observations can overlap.'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    args = parser.parse_args()
    root, history = args.output.resolve(), args.history.resolve()
    stacks, _ = indices(history, root)
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    with experiment_lock(root):
        evaluate(root, history, stacks)


if __name__ == '__main__':
    main()
