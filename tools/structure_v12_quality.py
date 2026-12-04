"""Score V1.2 on fixed sources and seal the development choice before regression."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import yaml

from deconvolution_benchmark import study_references
from depthmap_diagnostics import write_csv
from depthmap_quality import GATE, measure_view
from detail_post import match
from native_benchmark import read_trials
from native_regression import verified_image
from pollen_edf.evaluation import ROI
from pollen_edf.images import sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json
from pollen_edf.structure_engine import StructureOptions
from rc_feature_dataset import FeatureMeasurement, features_for_view
from rc_selection import metric, paired, violations
from structure_v12_study import BASELINE, REPO, indices


LABELS = {'B00': 'Helicon-B8/4-matched', 'B01': 'Helicon-B5/4-matched', 'B02': 'Brightfield-Context',
          'B03': 'E08', 'B04': 'D05', 'B05': 'RC07-native',
          'B00-camera': 'Helicon-B8/4-camera', 'B01-camera': 'Helicon-B5/4-camera'}
REFS = (*LABELS.values(), 'DM04', 'DH02')


def native_baselines(artifacts):
    old = artifacts / 'production-native-v11-20261202'
    rows = read_trials(old / 'soak-121') + read_trials(artifacts / 'depthmap-20261203/rc07-native')
    refs = {}
    for r in rows:
        if r['status'] != 'success':
            continue
        previous = refs.setdefault(r['view'], r)
        if previous['files']['fused.png']['sha256'] != r['files']['fused.png']['sha256']:
            raise ValueError(f"Frozen RC07-native output disagreement: {r['view']}")
    return refs


def old_depthmap(artifacts, view):
    base = artifacts / 'depthmap-20261203/regress' / view
    return [(name, read_json(base / key / 'rep-1/run.json')) for name, key in
            (('DM04', 'native'), ('DH02', 'hybrid'))]


def coverage_case(root, artifacts, stack, rc, additional):
    lighting = artifacts / 'new-light-20261127'
    spec = features_for_view(artifacts / 'detail-preserve-20261130', lighting, 'coverage', stack,
                             REPO / 'configs/detail-preserve.yaml')
    rois = {name: ROI(**item['camera']) for name, item in spec.items()}
    windows = {name: [] for name in rois}
    for frame in stack.frames:
        plane = _load(frame.path, frame.expected_sha256)
        for name, roi in rois.items():
            windows[name].append(roi.crop(plane).copy())
    measures = {name: FeatureMeasurement(stack, case, rois[name], np.stack(windows.pop(name)))
                for name, case in spec.items()}
    inherited = study_references(lighting, 'coverage', stack)
    heli = inherited['E00']
    guide_info = inherited['E01']
    guide = verified_image(Path(guide_info['path']), guide_info['sha256'])
    anchors = read_json(lighting / 'coverage-lighting-metrics.json')[stack.id]['Helicon-B']['regions']
    trials = [('RC07-native', Path(rc['output']), rc['files']['fused.png']['sha256']),
              ('Helicon-B8/4-camera', Path(heli['path']), heli['sha256'])]
    b5 = root / 'references' / 'helicon-b5' / stack.id / 'run.json'
    if b5.is_file():
        run = read_json(b5)
        if run['status'] != 'success' or [f['sha256'] for f in run['inputs']] != [f.expected_sha256 for f in stack.frames]:
            raise ValueError(f'Invalid coverage Helicon B5/4 record: {b5}')
        trials.append(('Helicon-B5/4-camera', b5.with_name('fused.png'), run['png']['sha256']))
    for name, r in additional:
        if r['status'] != 'success' or r['input_sha256'] != [f.expected_sha256 for f in stack.frames]:
            raise ValueError(f'Invalid coverage trial: {stack.id}/{name}')
        trials.append((name, Path(r['output']), r['sha256']))
    cases = {name: {**item, 'methods': {}} for name, item in spec.items()}
    for name, path, digest in trials:
        image = verified_image(path, digest)
        for key, roi in rois.items():
            if roi.fits(*image.shape[1::-1]):
                cases[key]['methods'][name] = {'metrics': measures[key].evaluate(roi.crop(image)),
                                                'full_image': str(path), 'sha256': digest}
            if name.startswith('Helicon-'):
                saved = anchors.get(spec[key]['region'], {})
                dx, dy = [out - src for src, out in zip(saved.get('camera_xy', [0, 0]), saved.get('output_xy', [0, 0]))]
                at, ncc = match(roi.crop(guide), image, ROI(roi.x+dx, roi.y+dy, roi.width, roi.height))
                if ncc is not None and ncc >= .62 and at.fits(*image.shape[1::-1]):
                    cases[key]['methods'][name.replace('-camera', '-matched')] = {
                        'metrics': measures[key].evaluate(at.crop(image)), 'full_image': str(path), 'sha256': digest,
                        'provenance': {'match_ncc': ncc, 'offset': [at.x-roi.x, at.y-roi.y]},
                    }
    comparison = root / 'references' / 'restoration-rois' / stack.id / 'run.json'
    if comparison.is_file():
        record = read_json(comparison)
        if record['status'] != 'success' or record['input_sha256'] != [f.expected_sha256 for f in stack.frames]:
            raise ValueError(f'Wrong E08/D05 inputs in {comparison}')
        for key, item in record['cases'].items():
            if item['camera'] != spec[key]['camera']:
                raise ValueError(f'Wrong E08/D05 camera coordinates in {comparison}/{key}')
            for method, details in item['methods'].items():
                image = verified_image(Path(details['path']), details['sha256'])
                cases[key]['methods'][method] = {**details, 'metrics': measures[key].evaluate(image)}
    return {'view': stack.id, 'split': 'coverage', 'xy_group': '_'.join(map(str, stack.metadata['xy_tokens'])),
            'cases': cases, 'source_scope': 'pre-existing coverage-lighting source windows', 'helicon': heli,
            'restoration_roi_record': str(comparison) if comparison.is_file() else None}


def contour_events(profile):
    """Detect a second same-signed edge or prominent dark valley at source normals."""
    output, source = (np.asarray(profile[key], dtype=float) for key in ('output', 'source'))
    if len(source) < 16:
        return 0, 0
    contrast = float(np.percentile(source, 90) - np.percentile(source, 10))
    slope_floor = max(.75, .08 * contrast)
    valley_floor = max(1.5, .10 * contrast)
    smoothed = np.convolve(output, (1, 2, 1), mode='same') / 4
    slope = .5 * (smoothed[2:] - smoothed[:-2])
    edges = [i for i in range(3, len(slope) - 3) if slope[i] > slope_floor and
             slope[i] > slope[i - 1] and slope[i] >= slope[i + 1]]
    peaks = sorted(edges, key=lambda i: (-slope[i], i))
    dual = any(4 <= abs(i - j) <= 20 and np.min(slope[min(i, j):max(i, j)]) < .66 * min(slope[i], slope[j])
               for i in peaks for j in peaks if j > i)
    valleys = [i for i in range(5, len(smoothed) - 5) if smoothed[i] < smoothed[i - 1] and
              smoothed[i] <= smoothed[i + 1] and
              min(max(smoothed[i - 5:i]), max(smoothed[i + 1:i + 6])) - smoothed[i] >= valley_floor]
    return int(dual), len(valleys)


def extra_contours(records, name, reference):
    events = []
    for view, r in records.items():
        for case_id, case in r['cases'].items():
            if case['region'] not in ('wall', 'rim', 'pale'):
                continue
            m = case['methods']
            a = m.get(name, {}).get('metrics', {}).get('features', {})
            b = m.get(reference, {}).get('metrics', {}).get('features', {})
            for key, item in a.items():
                base = b.get(key, {}).get('profile')
                profile = item.get('profile')
                if not base or not profile:
                    continue
                src = contour_events({**profile, 'output': profile['source']})
                rc = contour_events(base)
                out = contour_events(profile)
                if any(x > max(y, z) for x, y, z in zip(out, src, rc)):
                    events.append({'roi': f'{view}/{case_id}/{key}', 'source': src, 'reference': rc, 'output': out})
    return events


def compare(records, name, ref):
    data = paired({k: (None, v) for k, v in records.items()}, name, ref, GATE)
    data['additional_profile_events'] = extra_contours(records, name, ref)
    data['violations'] = violations(data, GATE)
    return data


def select(records, methods):
    table = {}
    for name in methods:
        r = compare(records, name, 'RC07-native')
        gates = list(r['violations'])
        if r['additional_profile_events']:
            gates.append('new probe-normal double contour or dark valley')
        if metric(r, 'small_high_error', default=-1) < GATE['minimum_parent_gain']:
            gates.append('small-particle high-frequency amplitude')
        if metric(r, 'reversal_luma_error', default=-1) < GATE['reversal_min_gain_luma']:
            gates.append('reversal luma error')
        if metric(r, 'reversal_surround_corr', 'p10', -1) < -GATE['severe_correlation_loss']:
            gates.append('reversal surrounding wall')
        table[name] = {**r, 'promotion_failures': gates}

    def rank(name):
        r = table[name]
        return (not r['promotion_failures'], -len(r['new_double_edges']) - len(r['additional_profile_events']),
                -r['severe_roi_count'], metric(r, 'reversal_luma_error', default=0) >= GATE['reversal_min_gain_luma'],
                metric(r, 'small_high_error', default=-1), metric(r, 'small_high_aligned_corr', default=-1),
                metric(r, 'reversal_luma_error', default=0))

    return max(methods, key=rank), table


def flatten(records):
    windows, probes = [], []
    for r in records.values():
        for key, case in r['cases'].items():
            base = dict(view=r['view'], split=r['split'], xy_group=r['xy_group'], case=key, region=case['region'])
            for m, item in case['methods'].items():
                values = item['metrics']
                windows.append(dict(**base, method=m, **case['camera'], **{
                    k: values.get(k) for k in ('quiet_rms', 'near_white', 'local_dark_threshold_iou',
                                               'source_excursion_p95', 'mean_luma')},
                    rim_valleys=len(values['rim']['distinct_valleys']) if values.get('rim') else None,
                    sha256=item['sha256']))
                for point in case['probes']:
                    label = point['id']
                    v = values['features'].get(label, {})
                    if not v:
                        continue
                    profile = v.get('profile')
                    fields = {k: val for k, val in v.items() if k != 'profile'}
                    probes.append(dict(**base, method=m, **point['camera'], probe=label,
                                       source_sn=point['source_sn'], **fields,
                                       high_aligned_error=abs(v['high_aligned_transfer'] - 1)
                                       if 'high_aligned_transfer' in v else None,
                                       mid_aligned_error=abs(v['mid_aligned_transfer'] - 1)
                                       if 'mid_aligned_transfer' in v else None,
                                       profile_overshoot=profile['profile_overshoot'] if profile else None,
                                       contour_events=contour_events(profile) if profile else None))
    return windows, probes


def full_audit(stacks, native, root, method, dest):
    rows = []
    for view, (split, stack) in stacks.items():
        trial = read_json(root / view / method / 'run.json')
        base = native[view]
        digest = base['files']['fused.png']['sha256']
        image = verified_image(Path(trial['output']), trial['sha256'])
        reference = verified_image(Path(base['output']), digest)
        width, height = stack.metadata['source_size']
        if image.shape != reference.shape or image.shape != (height, width, 3):
            raise ValueError(f'Output grid differs for {view}')
        delta = cv2.absdiff(reference, image)
        changed = int(np.count_nonzero(delta.max(axis=2)))
        rows.append(dict(view=view, split=split, frames=len(stack.frames), width=width, height=height,
                         output_sha256=trial['sha256'], rc07_sha256=digest, changed_pixels=changed,
                         changed_fraction=changed/(width*height), max_channel_delta=int(delta.max()),
                         mean_abs_channel_delta=float(delta.mean()), elapsed_s=trial['end_to_end_s']))
    write_csv(dest / 'full-field.csv', rows)
    write_json(dest / 'full-field.json', {'views': rows, 'fields': len(rows), 'frame_count': sum(r['frames'] for r in rows),
               'exactly_equal': sum(r['changed_pixels'] == 0 for r in rows),
               'changed_pixels': sum(r['changed_pixels'] for r in rows)})


def run(args, root, history, stacks, hashes):
    dev = args.stage in ('dev', 'freeze')
    comparison = args.dev_directory if dev else 'regression'
    source = root / comparison
    environment = read_json(source / 'environment.json')
    methods = [c['method'] for c in environment['configurations']]
    if not dev:
        lock = read_json(root / 'freeze.json')
        if methods != [lock['options']['method']] or environment['engine']['identity_sha256'] != lock['engine']['identity_sha256']:
            raise ValueError('Regression trials do not match the frozen parameters')
    features_path = history / 'feature-dataset/views.json'
    features = read_json(features_path)
    native = native_baselines(history.parent)
    dest = root / f'{comparison}-quality'
    dest.mkdir(exist_ok=True)
    records = {}
    for view, (split, stack) in stacks.items():
        if dev and split != 'dev':
            continue
        output = dest / f'{view}.json'
        rows = [(name, read_json(source / view / name / 'run.json')) for name in methods]
        candidates = rows + old_depthmap(history.parent, view)
        if native[view]['input_sha256'] != [f.expected_sha256 for f in stack.frames]:
            raise ValueError(f'Frozen RC07-native inputs differ for {view}')
        if output.is_file():
            record = read_json(output)
        elif split == 'coverage':
            record = coverage_case(root, history.parent, stack, native[view], candidates)
        else:
            record = measure_view(root, history, stack, features[view], (), native[view], additional=candidates)
            for case in record['cases'].values():
                case['methods'] = {LABELS.get(k, k): v for k, v in case['methods'].items()}
        records[view] = record
        write_json(output, record)
        print(comparison, 'structure measurements', view, flush=True)

    windows, probes = flatten(records)
    write_csv(dest / 'windows.csv', windows)
    write_csv(dest / 'probes.csv', probes)
    groups = ('dev',) if dev else ('dev', 'holdout', 'coverage')
    comparisons = {split: {name: {ref: compare({v: r for v, r in records.items() if r['split'] == split}, name, ref)
                                    for ref in REFS} for name in methods} for split in groups}
    write_json(dest / 'comparisons.json', comparisons)
    if not dev:
        full_audit(stacks, native, source, methods[0], dest)
    if dev:
        winner, selection = select(records, methods)
        write_json(dest / 'selection.json', {'winner': winner, 'variants': selection})
        print('development winner', winner, selection[winner]['promotion_failures'], flush=True)
        if args.stage == 'freeze':
            path = root / 'freeze.json'
            config = next(c for c in environment['configurations'] if c['method'] == winner)
            StructureOptions(**config).validate(50)
            tracked = [REPO / f for f in ('native/src/engine.cpp', 'native/src/main.cpp', 'native/CMakeLists.txt',
                       'native/structure/focus.cpp', 'native/structure/fusion.cpp', 'native/structure/structure.hpp')]
            value = dict(baseline=BASELINE, engine=environment['engine'], options=config, inputs=hashes,
                         development=list(records), development_directory=comparison,
                         source_features_sha256=sha256(features_path), gate=GATE,
                         selection_sha256=sha256(dest / 'selection.json'),
                         source_sha256={p.relative_to(REPO).as_posix(): sha256(p) for p in tracked},
                         rule='Development only. Compare promotion gates, new contours, severe anchors, reversal, and small-particle gain.',
                         development_promotion_failures=selection[winner]['promotion_failures'])
            if path.exists() and any(read_json(path)[k] != v for k, v in value.items()):
                raise ValueError('Configuration was already frozen for this study directory')
            if not path.exists():
                write_json(path, {**value, 'frozen_at': timestamp()})
            (root / 'frozen-v12.yaml').write_text(yaml.safe_dump(config, sort_keys=False), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev', 'freeze', 'regression'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    parser.add_argument('--dev-directory', default='dev-r4')
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root, history = args.output.resolve(), args.history.resolve()
    stacks, hashes = indices(history, root)
    with experiment_lock(root):
        run(args, root, history, stacks, hashes)


if __name__ == '__main__':
    main()
