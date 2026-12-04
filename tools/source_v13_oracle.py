"""Source-plane interventions and actual candidate traces on fixed camera probes."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from depthmap_diagnostics import write_csv
from depthmap_screen import score, smooth_z
from detail_measure import gray
from source_v13_compare import median
from source_v13_metrics import CORE, PAD, RADIUS, cut, measure_patch
from source_v13_study import PANEL, frozen_baselines, frozen_inputs, fuse_view
from structure_v12_oracle import aligned
from pollen_edf.evaluation import ROI
from pollen_edf.images import read_image
from pollen_edf.records import experiment_lock, read_json, write_json


def reader(folder):
    cache = {}

    def read(name):
        if name not in cache:
            cache[name] = read_image(folder / f'{name}.png')
        return cache[name]

    return read


def depthmap_trace(maps, p, planes):
    x, y, wanted = p['x'], p['y'], p['zh']+1
    retained = np.array([cut(maps(f'retained-{i}'), x, y, RADIUS) for i in (1, 2, 3)])
    used = np.array([cut(maps(f'source-{i}'), x, y, RADIUS) for i in (1, 2, 3)])
    mass = np.array([cut(maps(f'weight-{i}'), x, y, RADIUS) for i in (1, 2, 3)]) / 65535.
    match = (retained == wanted).any(axis=0)
    weight = np.sum(mass * (used == wanted), axis=0)
    raw = cut(maps('raw-best'), x, y, RADIUS)
    optimum = cut(maps('depth-index'), x, y, RADIUS)
    response = np.array([score(gray(plane), 'noise', 13) for plane in planes], np.float32)
    response = smooth_z(response, 3)[:, PAD:-PAD, PAD:-PAD]
    actual = np.array([cut(maps(f'score-{i}'), x, y, RADIUS) for i in (1, 2, 3)]) / 256.
    normal = np.maximum(1e-5, response.max(axis=0))
    absolute_mass = (actual / normal)**4 * np.where(used == optimum, 2, 1)
    denominator = np.max(absolute_mass / np.maximum(mass, 1e-5) * (mass > 0), axis=0)
    unranked = (response[p['zh']] / normal)**4
    insert = np.where(weight == 0, unranked / np.maximum(1e-5, denominator + unranked), 0)
    image = cut(maps('fused'), x, y).astype(np.float32)
    forced = image.copy()
    alpha = np.zeros(image.shape[:2], np.float32)
    alpha[CORE] = insert
    alpha = cv2.GaussianBlur(alpha, (0, 0), 2.)
    forced += alpha[..., None] * (planes[p['zh']] - forced)
    return dict(retained=float(match.mean()), retained_pm1=float(((retained > 0) &
                (np.abs(retained.astype(np.int32) - wanted) <= 1)).any(axis=0).mean()),
                pruned=float((match & (weight == 0)).mean()), raw_top1=float((raw == wanted).mean()),
                optimized_top1=float((optimum == wanted).mean()), label_change=float((raw != optimum).mean()),
                actual_source_weight=float(weight.mean()), inserted_weight=float(insert.mean()),
                native=measure_patch(planes, image, p, profiles=False),
                force_insert=measure_patch(planes, forced, p, profiles=False),
                geometry_scope='fixed camera ROI; forced insertion estimates the original normalization from exported slot scores')


def source_trace(read, p, stage):
    layout = stage['source_guided']
    spacing = layout['grid_spacing']
    height, width = read('v13-confidence').shape
    x, y = min((p['x']+spacing//2)//spacing, width-1), min((p['y']+spacing//2)//spacing, height-1)
    options = {}
    for band, oracle in (('high', p['zh']+1), ('mid', p['zm']+1)):
        n = layout['top_k']
        rows = y + height*np.arange(n)
        raw = read(f'v13-{band}-raw')[rows, x].tolist()
        retained = read(f'v13-{band}-layers')[rows, x].tolist()
        mass = read(f'v13-{band}-weights')[rows, x].astype(float) / 65535.
        weight = float(sum(w for z, w in zip(retained, mass) if z == oracle))
        options[band] = dict(oracle=oracle, raw=raw, retained=retained, weights=mass.tolist(),
                             raw_exact=oracle in raw, raw_pm1=any(z and abs(z-oracle)<=1 for z in raw),
                             exact=oracle in retained, pm1=any(z and abs(z-oracle)<=1 for z in retained),
                             dropped=oracle in raw and oracle not in retained, retained_zero=oracle in retained and weight == 0,
                             source_weight=weight)
    return dict(**options, camera_anchor=[x*spacing, y*spacing], confidence=float(read('v13-confidence')[y, x]/255.),
                phase=bool(read('v13-phase-risk')[y, x]), endpoint=bool(read('v13-endpoint')[y, x]))


def intervention(p, planes, camera):
    z, mid = p['zh'], p['zm']
    source = planes[z]
    focus_phase = planes[p['z_phase']]
    rc = camera.astype(np.float32)
    patch = ROI(PAD, PAD, 2*RADIUS, 2*RADIUS)
    aligned_rc, info = aligned(source, camera, patch)
    mask = np.zeros(camera.shape[:2], dtype=np.float32)
    mask[CORE] = 1
    mask = np.minimum(1, 1.65*cv2.GaussianBlur(mask, (0, 0), 5))[..., None]
    def bands(image):
        a, b, c = [cv2.GaussianBlur(image.astype(np.float32), (0, 0), s) for s in (.58, 1.38, 2.45)]
        return a-b, b-c, c
    bh, bm, low = bands(camera)
    sh, sm, sl = bands(source)
    _, m2, _ = bands(planes[mid])
    _, _, dark = bands(focus_phase)
    mix = {'observed': camera, 'direct_source': source, 'constrained_registration': aligned_rc,
           'fixed_high': rc + .75*mask*(sh-bh), 'fixed_hf_mf': rc + .75*mask*(sh-bh+sm-bm),
           'independent_hf_mf': rc + .75*mask*(sh-bh+m2-bm),
           'fixed_all': rc + .75*mask*(sh-bh+sm-bm+sl-low),
           'low_phase_replacement': rc + .75*mask*(dark-low)}
    metrics = {name: measure_patch(planes, image, p, profiles=False) for name, image in mix.items()}
    return dict(peak_source_sn=z+1, independent_mid_sn=mid+1, dark_sn=p['z_phase']+1, registration=info,
                evidence=metrics, source_end=p['peak_at_endpoint'])


def collect(root, split, names, map_stage=None):
    output, ranked = [], []
    for stack in frozen_inputs(root, split).stacks:
        if stack.id not in names:
            continue
        base = root / ('heldout' if split == 'heldout' else 'baseline') / split / stack.id
        rc = read_image(Path(read_json(base / 'RC07-native/study-run.json')['output']))
        refs = root / 'probes' / split / stack.id
        probes = read_json(refs / 'probes.json')['probes']
        depth = {}
        native_diag = root / 'oracle-maps' / split / stack.id
        if native_diag.exists():
            for tag in ('DM04', 'DH02'):
                row = read_json(native_diag / tag / 'study-run.json')
                if row['status'] == 'success':
                    depth[tag] = reader(Path(row['output_dir']))
        source_maps = {}
        if map_stage:
            for trial in sorted((root / map_stage / split / stack.id).glob('*-maps/study-run.json')):
                row = read_json(trial)
                if row['status'] == 'success':
                    source_maps[row['method']] = (reader(Path(row['output_dir'])), row['stages'])
        with np.load(refs / 'source-patches.npz') as archive:
            for p in probes:
                if p['kind'] == 'quiet':
                    continue
                planes = archive[p['id']]
                row = dict(view=stack.id, probe=p['id'], kind=p['kind'], position=[p['x'], p['y']],
                           source_sha256=stack.frames[p['zh']].expected_sha256,
                           curve=p['high'], mid_curve=p['mid'], signed_curve=p['phase_curve'],
                           **intervention(p, planes, cut(rc, p['x'], p['y'])))
                row['baseline_traces'] = {tag: depthmap_trace(m, p, planes) for tag, m in depth.items()}
                row['source_traces'] = {tag: source_trace(read, p, stage) for tag, (read, stage) in source_maps.items()}
                ranked.extend(dict(view=stack.id, probe=p['id'], kind=p['kind'], recipe=tag, band=band,
                                   endpoint=trace['endpoint'], **trace[band]) for tag, trace in row['source_traces'].items()
                              for band in ('high', 'mid'))
                output.append(row)
    return output, ranked


def summarize(rows, traces):
    kinds = sorted({r['kind'] for r in rows})
    metrics = {}
    for kind in kinds:
        scoped = [r for r in rows if r['kind'] == kind]
        metrics[kind] = dict(probes=len(scoped), endpoints=sum(r['source_end'] for r in scoped),
                             independent_mid_count=sum(r['peak_source_sn'] != r['independent_mid_sn'] for r in scoped),
                             variants={tag: {key: median([r['evidence'][tag][key] for r in scoped
                                                        if r['evidence'][tag].get(key) is not None]) for key in (
                                 'high_error', 'high_corr', 'mid_error', 'phase_error', 'luma_mae')}
                                       for tag in scoped[0]['evidence']},
                             accepted_registration=sum(r['registration']['accepted'] for r in scoped))
    retrieval = {}
    for tag, band in sorted({(r['recipe'], r['band']) for r in traces}):
        scope = [r for r in traces if r['recipe'] == tag and r['band'] == band]
        retrieval.setdefault(tag, {})[band] = {k: float(np.mean([r[k] for r in scope])) for k in (
            'raw_exact', 'raw_pm1', 'exact', 'pm1', 'dropped', 'retained_zero', 'source_weight')}
        retrieval[tag][band]['n'] = len(scope)
        initially_found = [r for r in scope if r['raw_exact']]
        retrieval[tag][band]['lost_fraction_of_raw_hits'] = (float(np.mean([r['dropped'] for r in initially_found]))
                                                             if initially_found else None)
    return dict(kinds=metrics, retrieval=retrieval)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--split', default='dev', choices=('dev', 'validation', 'heldout'))
    ap.add_argument('--views', nargs='+', default=list(PANEL))
    ap.add_argument('--depthmap', action='store_true')
    ap.add_argument('--map-stage')
    ap.add_argument('--label', required=True)
    args = ap.parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    with experiment_lock(root):
        if args.depthmap:
            if args.split == 'heldout':
                ap.error('DepthMap oracle is scoped to dev/validation')
            for stack in frozen_inputs(root, args.split).stacks:
                if stack.id not in args.views:
                    continue
                for name, (engine, option) in frozen_baselines(('DM04', 'DH02')).items():
                    dest = root / 'oracle-maps' / args.split / stack.id / name
                    fuse_view(stack, dest, name, engine, replace(option, intermediate=True), None)
        rows, ranks = collect(root, args.split, set(args.views), args.map_stage)
        dest = root / 'oracle' / args.label
        dest.mkdir(parents=True, exist_ok=True)
        write_json(dest / 'oracle.json', dict(split=args.split, requested=args.views, probes=rows, **summarize(rows, ranks)))
        write_csv(dest / 'candidate-recall.csv', ranks)
        print(dest, len(rows), 'ROI interventions', len(ranks), 'candidate traces', flush=True)


if __name__ == '__main__':
    main()
