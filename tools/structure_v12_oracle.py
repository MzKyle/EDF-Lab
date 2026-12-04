"""Real-stack, source-locked interventions at historical failure probes."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from depthmap_diagnostics import write_csv
from depthmap_screen import score
from native_benchmark import read_trials
from detail_geometry import band_signal, translation, warp
from detail_measure import correlation, gray
from pollen_edf.dataset import load_dataset
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import ensure_separate_output
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_engine import rc_options, staged_stack
from pollen_edf.rc_focus import Prior, local_focus, padded, region_between, slices
from pollen_edf.rc_fusion import _power_weights
from pollen_edf.records import read_json, write_json
from rc_feature_dataset import _bands, _edge_stats, _profile
from v02_measure import png


DEV = {
    '20250423_000246_v004': {'reversal': ('target', 'anchor-0'), 'wall': ('anchor-13',)},
    '20250423_000246_v008': {'rim': ('target', 'anchor-13'), 'small': ('anchor-12',)},
    '20250423_000907_v009': {'small': ('anchor-8',)},
}
HISTORICAL = {
    '20250423_004157_v003': {'small': ('anchor-2',)},
    '20250423_004157_v014': {'small': ('anchor-7', 'anchor-17')},
    '20250423_004157_v005': {'pale': ('anchor-1',)},
    '20250423_004157_v012': {'small': ('anchor-1',)},
}


def pyramid(image):
    levels = [image.astype(np.float32)]
    for _ in range(3):
        levels.append(cv2.pyrDown(levels[-1]))
    return [a - cv2.pyrUp(b, dstsize=a.shape[1::-1]) for a, b in zip(levels, levels[1:])] + levels[-1:]


def merge(bands):
    value = bands[-1]
    for band in bands[-2::-1]:
        value = cv2.pyrUp(value, dstsize=band.shape[1::-1]) + band
    return value


def levels(weight):
    result = [weight]
    for _ in range(3):
        result.append(cv2.pyrDown(result[-1]))
    return result


def aligned(reference, source, target):
    """Estimate on the padded patch and verify on two halves outside the probe."""
    ref, moving = band_signal(reference), band_signal(source)
    dx, dy, response = translation(ref, moving)
    keep = np.ones(ref.shape, bool)
    keep[slices(target)] = False
    y = np.arange(ref.shape[0])[:, None]
    halves = [keep & (y < len(y) // 2), keep & (y >= len(y) // 2)]
    fixed = [correlation(ref[h], moving[h])[0] for h in halves]
    shifted = warp(moving, 1, dx, dy) if np.hypot(dx, dy) <= 2.5 else moving
    after = [correlation(ref[h], shifted[h])[0] for h in halves]
    accepted = response >= 0.24 and 0.10 <= np.hypot(dx, dy) <= 2.5 and min(after) > 0.4 and min(
        b - a for a, b in zip(fixed, after)) > 0.004
    row = dict(dx=dx, dy=dy, response=response, accepted=bool(accepted), fixed=fixed, aligned=after)
    if accepted:
        source = warp(source.astype(np.float32), 1, dx, dy)
    return source, row


def inspect_point(stack, images, size, prior, opt, base, folder, case_name, point, old_diagnostics):
    probe = ROI(**point['camera'])
    patch = padded(probe, size, 40, 8)
    target = region_between(probe, patch)
    roi = slices(target)
    count, locked = len(images), point['layer']
    crops = images[:, *slices(patch)].copy()
    source = crops[locked]
    ref = gray(source[roi])
    window = prior.at(patch)
    local = local_focus(images.__getitem__, prior, window, patch, count, opt)
    if local is None:
        coarse = np.stack([window.weight(i) for i in range(count)])
        tight = coarse
    else:
        coarse, tight = _power_weights(window, local, count, opt)
    old_weights = [levels(coarse[i]) for i in range(count)]
    for i in range(count):
        old_weights[i][:2] = levels(tight[i])[:2]

    bands = [pyramid(crop) for crop in crops]
    original = [sum(bands[i][k] * old_weights[i][k][..., None] for i in range(count)) for k in range(4)]
    rc = base[slices(patch)].astype(np.float32)
    smooth = np.zeros(source.shape[:2], np.float32)
    smooth[roi] = 1
    smooth = cv2.GaussianBlur(smooth, (0, 0), 5)
    smooth = np.minimum(1, 1.75 * smooth)
    transitions = levels(smooth)

    def replace_bands(candidate, fractions):
        delta = [(candidate[k] - original[k]) * (transitions[k] * fractions[k])[..., None]
                 for k in range(4)]
        return rc + merge(delta)

    # Lock a source for the diagnostic only. Each independent-band choice is
    # fit against the prescribed source in the probe interior, with original
    # camera coordinates and colour held constant.
    picks = []
    for k in range(4):
        grid = 2**k
        at = np.s_[target.y//grid:(target.y+target.height+grid-1)//grid,
                   target.x//grid:(target.x+target.width+grid-1)//grid]
        truth = bands[locked][k][at]
        error = [float(np.mean((layer[k][at] - truth)**2)) for layer in bands]
        # Low frequency retains the RC07 context for the split-band trial.
        # Fine bands independently select a source without access to the locked
        # plane itself, to measure how redundant its information is in Z.
        error[locked] = float('inf')
        picks.append(min(range(count), key=error.__getitem__))
    registered, geometry = zip(*(aligned(source, crop, target) for crop in crops))
    aligned_bands = [pyramid(crop) for crop in registered]
    aligned_mix = [sum(aligned_bands[i][k] * old_weights[i][k][..., None] for i in range(count))
                   for k in range(4)]
    variants = {
        'rc07-native': rc,
        'rc-weight-replay': merge(original),
        'direct-source': source,
        'locked-fine': replace_bands(bands[locked], (0.75, 0.75, 0, 0)),
        'locked-all': replace_bands(bands[locked], (0.75, 0.75, 0.75, 0.75)),
        'independent-bands': replace_bands([bands[i][k] for k, i in enumerate(picks)], (0.75, 0.65, 0.5, 0)),
        'registered-rc-weights': replace_bands(aligned_mix, (1, 1, 1, 1)),
        'registered-independent': replace_bands([aligned_bands[i][k] for k, i in enumerate(picks)],
                                                (0.75, 0.65, 0.5, 0)),
    }
    coverage = []
    curve = [score(gray(crop), 'noise', 13) for crop in crops]
    for method, diag in old_diagnostics.items():
        def read_maps(names):
            return [read_image(diag / f'{name}.png', preserve_depth=True)[slices(patch)] for name in names]

        retained = np.stack(read_maps([f'retained-{i}' for i in (1, 2, 3)]))
        actual = np.stack(read_maps([f'source-{i}' for i in (1, 2, 3)]))
        weights = np.stack(read_maps([f'weight-{i}' for i in (1, 2, 3)])).astype(np.float32) / 65535
        raw, optimized = read_maps(['raw-best', 'depth-index'])
        output = read_image(diag / 'fused.png')[slices(patch)].astype(np.float32)
        variants[method] = output
        exists = (retained == locked + 1).any(axis=0)
        weight = (weights * (actual == locked + 1)).sum(axis=0)
        values = np.stack(curve)
        zpad = np.pad(values, ((1, 1), (0, 0), (0, 0)), mode='edge')
        values = 0.25 * (zpad[:-2] + 2 * zpad[1:-1] + zpad[2:])
        relative = np.clip(values[locked] / np.maximum(values.max(axis=0), 1e-5), 0, 1)
        # An extra slot at its original scorer weight, without a selected-layer bonus.
        # Infer the absolute normalization from the best retained actual weight.
        actual_scores = np.stack(read_maps([f'score-{i}' for i in (1, 2, 3)])) / 256
        maximum = np.maximum(values.max(axis=0), 1e-5)
        merit = (actual_scores / maximum) ** 4
        merit *= np.where(actual == optimized[None], 2, 1)
        mass = np.max(merit / np.maximum(weights, 1e-5) * (weights > 0), axis=0)
        insert = np.where(weight > 0, 0, relative**4 / np.maximum(mass + relative**4, 1e-5))
        # Apply the counterfactual weight to the actual image, including DH02's
        # original local reconstruction. The replay is diagnostic, with its
        # inferred normalization recorded independently of the original mix.
        variants[f'{method}-force-candidate'] = output + (smooth * insert)[..., None] * (source - output)
        coverage.append(dict(method=method, retained_exact=float(exists[roi].mean()),
                             retained_pm1=float(((retained > 0) & (abs(retained.astype(int) - locked - 1) <= 1))
                                                .any(axis=0)[roi].mean()),
                             retained_but_pruned=float((exists & (weight == 0))[roi].mean()),
                             actual_weight=float(weight[roi].mean()), inserted_weight=float(insert[roi].mean()),
                             raw_exact=float((raw[roi] == locked + 1).mean()),
                             optimized_exact=float((optimized[roi] == locked + 1).mean()),
                             changed_by_optimization=float((optimized[roi] != raw[roi]).mean())))
    report = {'case': case_name, 'probe': point['id'], 'camera': point['camera'],
              'source_sn': stack.frames[locked].z, 'source_sha256': stack.frames[locked].expected_sha256,
              'independent_sns': [stack.frames[i].z for i in picks], 'coverage': coverage, 'methods': {}}
    output = folder / f'{case_name}-{point["id"]}'
    output.mkdir(exist_ok=True)
    curves = []
    for i, frame in enumerate(stack.frames):
        lum = gray(crops[i])
        native_bands = _bands(lum)
        phase = native_bands['mid'][roi]
        curves.append({'sn': frame.z, 'archive_z': frame.metadata.get('archive_z'),
                       'luma': float(lum[roi].mean()), 'near_white': float((lum[roi] >= 248).mean()),
                       'focus_noise': float(curve[i][roi].mean()),
                       'positive_dog': float(np.maximum(phase, 0).mean()),
                       'negative_dog': float(np.maximum(-phase, 0).mean()),
                       'rc_weight_hf': float(tight[i][roi].mean()), 'rc_weight_base': float(coarse[i][roi].mean()),
                       'rc_retained': float((local.scores[i][roi] > 0).mean()) if local else 0,
                       'rc_sml': float(local.scores[i][roi].mean()) if local else 0, **geometry[i]})
    write_csv(output / 'curves.csv', curves)
    border = min(6, max(2, min(ref.shape) // 5))
    inner = np.s_[border:-border, border:-border]
    old_ref = _bands(gray(source))
    prof = _profile(ref)
    png(output / 'reference.png', source)
    for method, candidate in variants.items():
        image = np.clip(np.rint(candidate), 0, 255).astype(np.uint8)
        png(output / f'{method}.png', image)
        g = gray(image)
        stats = {'mean': float(g[roi].mean()), 'mae': float(np.abs(g[roi] - ref).mean())}
        for band, value in _bands(g).items():
            corr, transfer = correlation(old_ref[band][roi][inner], value[roi][inner])
            stats.update({f'{band}_corr': float(corr), f'{band}_transfer': float(transfer),
                          f'{band}_error': float(abs(1 - transfer))})
        if prof is not None:
            stats['edge'] = _edge_stats(prof, g[roi])
        report['methods'][method] = stats
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('split', choices=('dev', 'holdout'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    artifacts = args.artifacts.resolve()
    root = args.output.resolve()
    history = artifacts / 'production-rc-20261201'
    prior_study = artifacts / 'depthmap-20261203'
    production = artifacts / 'production-native-v11-20261202'
    native = {r['view']: r for r in json.loads((production / 'soak-121/trials.json').read_text(encoding='utf-8'))}
    features = read_json(history / 'feature-dataset/views.json')
    opt = rc_options(read_json(history / 'freeze.json')['parameters'])
    plan = DEV if args.split == 'dev' else HISTORICAL
    dataset = load_dataset(history / 'inputs' / f'{args.split}.json')
    ensure_separate_output(root, dataset)
    if args.split == 'holdout' and not (root / 'freeze.json').is_file():
        raise ValueError('Freeze the development choice before opening the historical Oracle')
    dest = root / f'oracle-{args.split}'
    dest.mkdir(parents=True, exist_ok=True)
    rows = []
    for stack in dataset.stacks:
        if stack.id not in plan:
            continue
        out = dest / stack.id
        out.mkdir(exist_ok=True)
        if (out / 'oracle.json').is_file():
            rows.extend(read_json(out / 'oracle.json')['probes'])
            continue
        hashes = [f.expected_sha256 for f in stack.frames]
        rc = native.get(stack.id)
        if rc is None:
            rc, = (r for r in read_trials(prior_study / 'rc07-native') if r['view'] == stack.id)
        file = Path(rc['output'])
        if rc['input_sha256'] != hashes or sha256(file) != rc['files']['fused.png']['sha256']:
            raise ValueError(f'Native baseline provenance mismatch for {stack.id}')
        base = read_image(file)
        diagnostics = {}
        for label, run_name in (('DM04', 'native'), ('DH02', 'hybrid')):
            run = read_json(prior_study / 'diagnose' / stack.id / run_name / 'rep-1/run.json')
            if run['input_sha256'] != hashes:
                raise ValueError(f'Depth map source mismatch for {stack.id}')
            diag = Path(run['output']).parent
            for name, record in run['files'].items():
                if record.get('sha256') and sha256(diag / name) != record['sha256']:
                    raise ValueError(f'Diagnostic checksum mismatch for {diag / name}')
            diagnostics[label] = diag
        group = []
        with TemporaryDirectory(dir=out) as temp:
            with staged_stack(Path(temp), lambda i: _load(stack.frames[i].path, hashes[i]),
                              len(hashes), lambda _: None) as (images, size, _):
                prior = Prior.build(images.__getitem__, size, len(hashes), lambda _: None, analyze=True)
                for case, ids in plan[stack.id].items():
                    for point in features[stack.id]['cases'][case]['probes']:
                        if point['id'] in ids:
                            group.append({'view': stack.id, **inspect_point(
                                stack, images, size, prior, opt, base, out, case, point, diagnostics)})
        write_json(out / 'oracle.json', {'probes': group})
        rows.extend(group)
        print(stack.id, 'real Oracle probes', len(group), flush=True)
    write_json(dest / 'oracle.json', {'probes': rows})
    write_csv(dest / 'oracle.csv', [dict(view=r['view'], case=r['case'], probe=r['probe'],
                                       source_sn=r['source_sn'], method=name, **{k: v for k, v in m.items()
                                                                               if k != 'edge'})
                                   for r in rows for name, m in r['methods'].items()])


if __name__ == '__main__':
    main()
