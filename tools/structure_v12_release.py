"""Preserve the algorithm freeze across the RC07 tile-origin engineering fix."""

from __future__ import annotations

import argparse
from pathlib import Path
from shutil import copyfile, copytree

import cv2
import numpy as np

from depthmap_diagnostics import write_csv
from pollen_edf.images import read_image, sha256
from pollen_edf.records import read_json, timestamp, write_json
from pollen_edf.structure_engine import StructureEngine
from structure_v12_study import REPO


def bridge(before, after):
    original = read_json(before / 'freeze.json')
    if original['options']['tile_size'] != 192:
        raise ValueError('The reference base uses the 192 px RC07 lattice')
    new = StructureEngine().validate_environment()
    if original['engine']['identity_sha256'] == new.identity_sha256:
        raise ValueError('Build the engineering revision first')
    view = '20250423_000246_v004'
    legacy = next((before / 'rc07-parity-origin').glob('*/run.json'))
    base = before.parent / 'depthmap-20261203/rc07-native/002-t12-20250423_000246_v004/run.json'
    old = before / 'parity' / view / 't1-128/run.json'
    normal = before / 'regression' / view / original['options']['method'] / 'run.json'

    def difference(left, right):
        images = [read_image(Path(read_json(p)['output'])) for p in (left, right)]
        delta = cv2.absdiff(*images)
        y, x = np.nonzero(delta.max(axis=2))
        return {'changed': len(x), 'maximum': int(delta.max()), 'coordinates': list(zip(x.tolist(), y.tolist()))[:50]}

    rc_delta = difference(legacy, base)
    v12_delta = difference(old, normal)
    if rc_delta != v12_delta or rc_delta['changed'] == 0:
        raise ValueError('The original difference has not been reproduced on the pinned RC07 release')
    after.mkdir(exist_ok=False)
    for directory in (p for p in before.iterdir() if p.name in ('dev', 'dev-r2', 'dev-r3', 'dev-r4')):
        target = after / directory.name
        target.mkdir()
        for name in ('environment.json', 'performance.json', 'performance.csv'):
            copyfile(directory / name, target / name)
        copytree(directory.with_name(f'{directory.name}-quality'), target.with_name(f'{target.name}-quality'))
    copytree(before / 'oracle-dev', after / 'oracle-dev')
    copyfile(before / 'frozen-v12.yaml', after / 'frozen-v12.yaml')
    source_files = {file: sha256(REPO / file) for file in original['source_sha256']}
    initial = before / 'freeze.json'
    write_json(after / 'freeze.json', {**original, 'parent_freeze': str(initial),
               'parent_freeze_sha256': sha256(initial), 'previous_engine': original['engine'],
               'engine': new.record(), 'source_sha256': source_files, 'engineering_freeze_at': timestamp(),
               'engineering_change': 'Canonical RC07 camera windows. User Tile size controls structure repair scheduling.'})
    write_json(after / 'engineering.json', {'before': str(before), 'after': str(after),
               'rc07_difference': rc_delta, 'v12_difference': v12_delta,
               'prior_parity_record': str(old), 'rc07_reproduction_record': str(legacy),
               'frozen_parameters_change_count': 0})


def verify(before, after):
    evidence = read_json(after / 'engineering.json')
    first, last = (read_json(p / 'freeze.json') for p in (before, after))
    if first['options'] != last['options'] or last['parent_freeze_sha256'] != sha256(before / 'freeze.json'):
        raise ValueError('The engineering revision changed the algorithm freeze')
    name = last['options']['method']
    rows = []
    for run in sorted((after / 'regression').glob(f'*/{name}/run.json')):
        current = read_json(run)
        previous = read_json(before / 'regression' / current['view'] / name / 'run.json')
        if current['input_sha256'] != previous['input_sha256'] or current['sha256'] != previous['sha256']:
            raise ValueError(f"Engineering revision changed the frozen image for {current['view']}")
        rows.append({'view': current['view'], 'frames': current['frames'], 'sha256': current['sha256'],
                     'previous_engine': previous['engine'], 'validated_engine': current['engine']})
    if len(rows) != 40:
        raise ValueError('Need whole-field identity in all 40 fields')
    write_csv(after / 'engineering-parity.csv', rows)
    write_json(after / 'engineering.json', {**evidence, 'unchanged_default_fields': len(rows)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('action', choices=('bridge', 'verify'))
    p.add_argument('before', type=Path)
    p.add_argument('after', type=Path)
    args = p.parse_args()
    cv2.setNumThreads(1)
    (bridge if args.action == 'bridge' else verify)(args.before.resolve(), args.after.resolve())


if __name__ == '__main__':
    main()
