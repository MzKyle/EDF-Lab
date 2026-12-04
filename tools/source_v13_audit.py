"""Freeze real capture identities and audit input acquisition independently of EDF output."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
import hashlib
from pathlib import Path
import re

import cv2
import numpy as np

from pollen_edf.images import absolute_path, image_format, sha256
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json


RUN_INDEX = Path('continuous-recovery-20261204-131101/continuous-view-index.csv')
PRIMARY_SIZE = [4096, 3000]
LAYER = re.compile(r'layer-(\d+)\.jpe?g', re.I)
NEW_VIEW = re.compile(r'F(\d+)_X([-\d]+)_Y([-\d]+)')
UNKNOWN = dict(physical_particle_id=None, specimen_batch=None, z_step_um=None,
               pixel_size_um=None, objective_na=None, illumination_calibration=None)


def read_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def survey(root, history_root):
    index = root / RUN_INDEX
    primary = {absolute_path(row['raw_folder']): row for row in read_csv(index)}
    if sorted(int(row['scan_order']) for row in primary.values()) != list(range(1, 122)):
        raise ValueError('Expected the 121 coordinates of the recovery grid')
    raw = defaultdict(list)
    for path in root.rglob('*.jpg'):
        if (match := LAYER.fullmatch(path.name)):
            raw[absolute_path(path.parent)].append((int(match[1]), absolute_path(path)))
    for folder in sorted(raw.keys() | primary.keys(), key=lambda path: (path not in primary, str(path))):
        row = primary.get(folder)
        capture = folder.relative_to(absolute_path(root)).parts[0]
        manifest = folder / 'range-stack.json'
        planned_count = 50
        field, grid, stage = None, None, None
        if row:
            if absolute_path(row['frame_manifest']) != manifest:
                raise ValueError(f'Manifest mismatch: {folder}')
            field = int(row['scan_order'])
            grid = [int(row['row']), int(row['column'])]
            stage = [int(row['x_deg']), int(row['y_deg'])]
            planned_count = int(row['layers'])
        elif (match := NEW_VIEW.fullmatch(folder.name)):
            field, x, y = map(int, match.groups())
            stage = [x, y]
        meta = dict(**UNKNOWN, capture=capture, grid=grid, nominal_xy_stage_deg=stage,
                    field=field, folder=str(folder), primary=bool(row), planned_count=planned_count,
                    coordinate_verified_by='recovery scan index' if row else None)
        if manifest.is_file():
            data = read_json(manifest)
            meta['capture_manifest'] = str(manifest)
            meta['capture_manifest_sha256'] = sha256(manifest)
            meta['capture_settings'] = {key: data.get(key) for key in (
                'Mode', 'StartZ', 'EndZ', 'Reversed', 'SweepRpm', 'ExposureMs', 'Width', 'Height',
                'RequestedFrameCount', 'MissingFrames', 'CandidateCount', 'FrameNumberGaps',
                'FrameNumberResets', 'CoverageMissingFrames', 'Dropped', 'StopwatchFrequency')}
            ordered = data.get('Frames', [])
            meta['manifest_order_ok'] = [(int(r['Layer']), r['Original']) for r in ordered] == [
                (sn, path.name) for sn, path in sorted(raw[folder])]
            stamps = [r.get('Metadata', {}).get('DeviceTimestamp') for r in ordered]
            counter = [(r.get('FrameNumberEpoch'), r.get('Metadata', {}).get('Number')) for r in ordered]
            meta['device_timestamps_monotonic'] = bool(stamps) and all(t is not None for t in stamps) and all(
                a < b for a, b in zip(stamps, stamps[1:]))
            meta['frame_numbers_monotonic_with_epoch'] = bool(counter) and all(None not in n for n in counter) and all(
                a < b for a, b in zip(counter, counter[1:]))
        key = f'N{field:03}' if row else 'capture-' + hashlib.sha256(str(folder).encode()).hexdigest()[:12]
        yield key, meta, sorted(raw[folder])

    from structure_v12_study import indices

    history, _ = indices(history_root, history_root.parent / 'v13-audit-output-disjoint-check')
    for key, (split, stack) in history.items():
        yield key, {**UNKNOWN, 'capture': stack.metadata['capture'], 'field': None, 'grid': None,
                    'folder': str(stack.frames[0].path.parent), 'primary': False, 'historical': True,
                    'planned_count': 50, 'historical_split': split,
                    'expected_digests': {f.z: f.expected_sha256 for f in stack.frames}}, [
                        (f.z, f.path) for f in stack.frames]


def frame(target):
    sn, path = target
    record = dict(z=sn, path=str(path))
    try:
        data = path.read_bytes()
        record.update(bytes=len(data), sha256=hashlib.sha256(data).hexdigest())
        if image_format(data) != 'JPEG' or not data.endswith(b'\xff\xd9'):
            raise ValueError('JPEG signature or end marker missing')
        color = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_UNCHANGED)
        if color is None or color.ndim != 3 or color.shape[2] != 3 or color.dtype != np.uint8:
            raise ValueError('Expected a decodable 8-bit color JPEG')
        record['size'] = [color.shape[1], color.shape[0]]
        sample = color[::4, ::4]
        gray = cv2.cvtColor(sample, cv2.COLOR_BGR2GRAY)
        record.update(luma=float(gray.mean()), near_white=float(np.mean(np.max(sample, axis=2) >= 254)),
                      near_black=float(np.mean(np.max(sample, axis=2) <= 1)))
        thumb = cv2.cvtColor(cv2.resize(color, (512, 375), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        structure = cv2.GaussianBlur(thumb, (5, 5), 0.75).astype(np.float32)
        derivative = cv2.Laplacian(structure, -1)
        cell = cv2.resize(derivative**2, (16, 12), interpolation=cv2.INTER_AREA)
        y, x = np.unravel_index(cell.argmin(), cell.shape)
        cy, cx = int((y + 0.5) * color.shape[0] / 12), int((x + 0.5) * color.shape[1] / 16)
        quiet = cv2.cvtColor(color[max(0, cy-32):cy+32, max(0, cx-32):cx+32], cv2.COLOR_BGR2GRAY)
        lap = cv2.Laplacian(quiet, cv2.CV_32F)[2:-2, 2:-2]
        record['quiet_noise_dn_proxy'] = float(np.median(np.abs(lap - np.median(lap))) / (0.67449 * np.sqrt(20)))
        return record, thumb, cell
    except (OSError, ValueError, cv2.error) as error:
        record['error'] = str(error)
        return record, None, None


def geometry(items, ref):
    image = items[ref][1]
    points = cv2.goodFeaturesToTrack(image, 160, 0.012, 12, blockSize=7)
    if points is None or len(points) < 12:
        return []
    cv2.setRNGSeed(4813)
    size = items[ref][0]['size']
    scale = np.array([size[0] / image.shape[1], size[1] / image.shape[0]])
    measurements = []
    for record, thumb, _ in items:
        if thumb is None:
            continue
        moved, good, _ = cv2.calcOpticalFlowPyrLK(image, thumb, points, None, winSize=(21, 21), maxLevel=2)
        back, back_ok, _ = cv2.calcOpticalFlowPyrLK(thumb, image, moved, None, winSize=(21, 21), maxLevel=2)
        valid = (good[:, 0] != 0) & (back_ok[:, 0] != 0) & (np.linalg.norm(back-points, axis=2)[:, 0] < 0.7)
        if valid.sum() < 12:
            continue
        xy = points[valid, 0, :]
        matrix, inliers = cv2.estimateAffinePartial2D(xy, moved[valid, 0, :], method=cv2.RANSAC,
                                                      ransacReprojThreshold=0.8)
        if matrix is None or inliers.sum() < 12 or inliers.mean() < .50:
            continue
        if min(np.ptp(xy[inliers[:, 0] != 0], axis=0)) < min(image.shape) / 4:
            continue
        center = np.asarray([image.shape[1]/2, image.shape[0]/2])
        shift = (matrix[:, :2] @ center + matrix[:, 2] - center) * scale
        measurements.append(dict(z=record['z'], dx_px=float(shift[0]), dy_px=float(shift[1]),
                                 scale_percent=float(100 * (np.hypot(*matrix[:, 0]) - 1)),
                                 matches=int(inliers.sum()), rotation_deg=float(np.degrees(np.arctan2(matrix[1, 0], matrix[0, 0])))))
    return measurements


def audit_view(key, meta, items):
    frames = [row for row, _, _ in items]
    good = [item for item in items if item[1] is not None]
    counts = Counter(r['z'] for r in frames)
    digests = Counter(r['sha256'] for r in frames if 'sha256' in r)
    size_ok = all(r.get('size') == PRIMARY_SIZE for r in frames)
    missing = sorted(set(range(1, meta['planned_count'] + 1)) - counts.keys())
    unexpected = sorted(counts.keys() - set(range(1, meta['planned_count'] + 1)))
    duplicate = sorted(digest for digest, n in digests.items() if n > 1)
    order_ok = all(n == 1 for n in counts.values()) and meta.get('manifest_order_ok', True)
    focus = np.array([entry[2] for entry in good])
    qc = {}
    if len(good):
        sharpness = np.percentile(focus, 80, axis=(1, 2))
        reference = int(sharpness.argmax())
        z = np.array([entry[0]['z'] for entry in good])
        peaks = focus.argmax(axis=0)
        strong = (focus.max(axis=0) > 1.0) & (focus.max(axis=0) > 1.2 * np.median(focus, axis=0))
        near_end = (peaks <= 1) | (peaks >= len(good)-2)
        scale_shift = geometry(good, reference)
        qc = dict(peak_global_z=int(z[reference]), active_cells=int(strong.sum()),
                  endpoint_cell_fraction=float(np.mean(near_end[strong])) if strong.any() else None,
                  focus_curve=sharpness.tolist(), focus_curve_z=z.tolist(),
                  luma_span=float(np.ptp([r['luma'] for r, _, _ in good])),
                  near_white_peak=max(r['near_white'] for r, _, _ in good),
                  quiet_noise_dn_proxy=float(np.median([r['quiet_noise_dn_proxy'] for r, _, _ in good])),
                  geometry=scale_shift, geometry_valid=len(scale_shift),
                  xy_max_px=max((float(np.hypot(r['dx_px'], r['dy_px'])) for r in scale_shift), default=None),
                  scale_max_percent=max((abs(r['scale_percent']) for r in scale_shift), default=None))
    expected = meta.pop('expected_digests', {})
    known_hashes_ok = not expected or all(expected.get(r['z']) == r.get('sha256') for r in frames)
    eligible = (len(good) == len(frames) == meta['planned_count'] and not missing and not unexpected
                and not duplicate and size_ok and order_ok and known_hashes_ok)
    if meta['primary']:
        settings = meta.get('capture_settings', {})
        eligible = eligible and all(settings.get(key) == 0 for key in ('MissingFrames', 'CoverageMissingFrames'))
        eligible = eligible and meta.get('device_timestamps_monotonic', False)
        eligible = eligible and meta.get('frame_numbers_monotonic_with_epoch', False)
    return dict(view=key, **meta, frames=frames, eligible=eligible, size_ok=size_ok, missing=missing,
                unexpected_layers=unexpected, duplicate_sha256=duplicate, order_ok=order_ok,
                historical_hashes_ok=known_hashes_ok, acquisition=qc)


def split_for(row):
    if row <= 4:
        return 'dev'
    if 6 <= row <= 7:
        return 'validation'
    if 9 <= row <= 11:
        return 'heldout'
    return 'guard'


def freeze(root, records, index):
    views = {r['view']: r for r in records if r['primary']}
    groups = defaultdict(set)
    for view, row in views.items():
        for f in row['frames']:
            if row['eligible']:
                groups[f['sha256']].add(view)
    leaking = {view for keys in groups.values() if len({split_for(views[k]['grid'][0]) for k in keys}) > 1
               for view in keys}
    primary_coordinates = {tuple(r['nominal_xy_stage_deg']): r['view'] for r in views.values()}
    assignments = {}
    dataset_hashes = {}
    for name in ('dev', 'validation', 'heldout', 'guard'):
        selected = {v: r for v, r in views.items() if split_for(r['grid'][0]) == name}
        accepted = {v: r for v, r in selected.items() if r['eligible'] and v not in leaking}
        assignments[name] = dict(selected=sorted(selected), accepted=sorted(accepted))
        path = root / f'{name}.json'
        payload = dict(name=f'PollenEDF V1.3 real continuous grid {name}',
                       metadata=dict(provenance='REAL', scope='same-batch spatial block', split=name),
                       views={v: dict(source_size=PRIMARY_SIZE, grid=r['grid'], capture=r['capture'],
                                      physical_particle_id=None, specimen_batch=None) for v, r in accepted.items()},
                       frames=[dict(xy=v, z=f['z'], path=f['path'], sha256=f['sha256'])
                               for v, r in accepted.items() for f in r['frames']])
        write_json(path, payload)
        dataset_hashes[name] = sha256(path)
    write_json(root / 'split-freeze.json', dict(
        frozen_at=timestamp(), index=str(index), index_sha256=sha256(index), datasets_sha256=dataset_hashes,
        assignments=assignments, repeat_assignment={r['view']: primary_coordinates[tuple(r['nominal_xy_stage_deg'])]
            for r in records if not r['primary'] and r.get('nominal_xy_stage_deg') is not None
            and tuple(r['nominal_xy_stage_deg']) in primary_coordinates},
        cross_split_identical_frames=sorted(leaking),
        rule='Spatial rows 1–4 / 6–7 / 9–11 with guard rows 5 and 8; no verified particle IDs or independent specimen batch.',
        historical=[r['view'] for r in records if r.get('historical')]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--capture', type=Path, required=True)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    parser.add_argument('--workers', type=int, default=8, choices=range(1, 17))
    opt = parser.parse_args()
    root = opt.output.resolve()
    if root.is_relative_to(opt.capture.resolve()):
        raise ValueError('Audit output must be disjoint from capture')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root.mkdir(parents=True, exist_ok=True)
    with experiment_lock(root), ThreadPoolExecutor(opt.workers) as pool:
        journal = root / 'views'
        journal.mkdir(exist_ok=True)
        if (root / 'audit.json').exists():
            raise FileExistsError('Use a new output directory to audit another capture snapshot')
        records = []
        for key, meta, files in survey(opt.capture.resolve(), opt.history.resolve()):
            position = journal / f'{key}.json'
            if position.exists():
                row = read_json(position)
                if [r['path'] for r in row['frames']] != [str(p) for _, p in files]:
                    raise ValueError(f'Capture snapshot changed for {key}')
            else:
                row = audit_view(key, meta, list(pool.map(frame, files)))
                write_json(position, row)
            records.append(row)
            print(len(records), key, row['capture'], len(row['frames']), row['eligible'], flush=True)
        freeze(root, records, opt.capture.resolve() / RUN_INDEX)
        counts = Counter(r['capture'] for r in records)
        write_json(root / 'audit.json', dict(captures=counts, views=len(records), frames=sum(len(r['frames']) for r in records),
                                           per_view=[{k: v for k, v in r.items() if k != 'frames'} for r in records],
                                           frame_journal='views', time=timestamp()))


if __name__ == '__main__':
    main()
