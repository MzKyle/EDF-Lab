"""Audit the completed stepped repeat and verify its stage-feedback sequence."""
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import argparse

import cv2
import numpy as np

from source_v13_audit import UNKNOWN, audit_view, frame, read_csv
from pollen_edf.images import absolute_path, sha256
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json


def audit(root, capture):
    doc = capture / 'positions.csv'
    log = capture / 'scan.log'
    rows = read_csv(doc)
    groups = defaultdict(list)
    for row in rows:
        groups[int(row['field'])].append(row)
    text = log.read_text(encoding='utf-8-sig')
    if sorted(groups) != list(range(1, 122)) or len(rows) != 6050 or 'CAPTURE_COMPLETE' not in text:
        raise ValueError('Awaiting complete 121 × 50 stepped capture evidence')
    initial = {r['field']: r for r in read_json(root / 'audit/audit.json')['per_view'] if r['capture'] == capture.name}
    primary = {r['view']: r for r in read_json(root / 'audit/audit.json')['per_view'] if r['primary']}
    dest = root / 'stepped'
    dest.mkdir(exist_ok=True)
    records = []
    index = []
    with ThreadPoolExecutor(8) as workers:
        for view, entries in sorted(groups.items()):
            key = f'S{view:03}'
            folders = [absolute_path(capture / 'raw' / r['image']) for r in entries]
            if any(not p.is_relative_to(absolute_path(capture / 'raw')) for p in folders):
                raise ValueError('Acquisition CSV references a path outside its raw capture')
            targets = [(int(r['layer']), p) for p, r in zip(folders, entries)]
            if [z for z, _ in targets] != list(range(1, 51)):
                raise ValueError(f'Stepped acquisition CSV order changed: {key}')
            motion = np.array([[float(r[f'{axis}_{kind}_deg']) for axis in 'xyz']
                               for kind in ('target', 'feedback') for r in entries]).reshape(2, 50, 3)
            paired = [r['view'] for r in primary.values() if r['nominal_xy_stage_deg'] == motion[0, 0, :2].tolist()]
            if len(paired) != 1:
                raise ValueError(f'Stepped target does not match exactly one continuous grid coordinate: {key}')
            positions = dict(z_home_stage_deg=motion[0, 0, 2], z_end_stage_deg=motion[0, -1, 2],
                             z_step_stage_deg_median=float(np.median(np.diff(motion[0, :, 2]))),
                             feedback_z_monotonic=bool(np.all(np.diff(motion[1, :, 2]) > 0)),
                             max_abs_position_error_deg=np.abs(motion[0]-motion[1]).max(axis=0).tolist(),
                             z_feedback_deg=motion[1, :, 2].tolist())
            metadata = dict(**UNKNOWN, capture=capture.name, primary=False, planned_count=50, field=view,
                            nominal_xy_stage_deg=motion[0, 0, :2].tolist(), matched_primary=paired[0], **positions)
            old = initial.get(view)
            if old and old['eligible']:
                previous = read_json(root / 'audit/views' / f"{old['view']}.json")
                files = {f['path']: f for f in previous['frames']}
                reused = (len(files) == len(folders) and all(str(p) in files and files[str(p)]['sha256'] == sha256(p)
                                                             for p in folders))
            else:
                reused = False
            if reused:
                row = {**previous, **metadata, 'view': key, 'audit_reused_with_sha256': True}
            else:
                row = audit_view(key, metadata, list(workers.map(frame, targets)))
            write_json(dest / f'{key}.json', row)
            records.append({k: v for k, v in row.items() if k != 'frames'})
            if row['eligible']:
                index.extend(dict(xy=key, path=r['path'], z=r['z'], sha256=r['sha256']) for r in row['frames'])
            print(key, row['eligible'], 'verified frozen frame bytes' if reused else 'decoded', flush=True)
    write_json(dest / 'index.json', dict(name='Stepped 121-view repeat capture', frames=index,
               views={r['view']: dict(source_size=[4096, 3000], repeat_of=r['matched_primary']) for r in records if r['eligible']},
               metadata=dict(provenance='REAL', relationship='Repeated same stage FOV, physical identity unverified')))
    endpoints = defaultdict(int)
    for row in records:
        if row['eligible']:
            a = primary[row['matched_primary']]['acquisition']['peak_global_z'] in (1, 2, 49, 50)
            b = row['acquisition']['peak_global_z'] in (1, 2, 49, 50)
            endpoints['both' if a and b else 'continuous_only' if a else 'stepped_only' if b else 'neither'] += 1
    write_json(dest / 'audit.json', dict(frozen_at=timestamp(), position_csv=str(doc), position_sha256=sha256(doc),
               scan_log=str(log), scan_log_sha256=sha256(log), views=records, index_sha256=sha256(dest / 'index.json'),
               total=len(rows), paired_global_endpoints=dict(endpoints),
               final_w_feedback=[r for r in text.splitlines() if 'W_VERIFIED' in r]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('capture', type=Path)
    args = ap.parse_args()
    root, capture = args.root.resolve(), args.capture.resolve()
    if root.is_relative_to(capture):
        raise ValueError('The audit must be saved outside the read-only input')
    cv2.setNumThreads(1)
    with experiment_lock(root):
        audit(root, capture)


if __name__ == '__main__':
    main()
