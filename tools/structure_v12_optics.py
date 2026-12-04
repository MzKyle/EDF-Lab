"""Measure geometric consistency on verified real source stacks in camera pixels."""

from __future__ import annotations

import argparse
from pathlib import Path
from threading import Event

import cv2
import numpy as np

from deconvolution_benchmark import thumbnail
from depthmap_diagnostics import write_csv
from detail_geometry import translation
from pollen_edf.helicon import helicon_run
from pollen_edf.pollen_worker import _load
from pollen_edf.records import experiment_lock, read_json, write_json
from structure_v12_oracle import DEV, HISTORICAL
from structure_v12_study import indices


def motion(reference, current):
    """Fit translation and isotropic magnification with disjoint patch votes."""
    height, width = reference.shape
    patches = []
    shifts, points = [], []
    for r in (1, 3, 5):
        for c in (1, 3, 5):
            x, y = c * width // 6, r * height // 6
            dx, dy = width // 8, height // 8
            at = np.s_[max(0, y-dy):min(height, y+dy), max(0, x-dx):min(width, x+dx)]
            left = reference[at]
            right = current[at]
            if min(left.std(), right.std()) < .7:
                continue
            ux, uy, strength = translation(left, right)
            # Coordinates are normalized relative to the camera center. The
            # fitting unit for displacements is the full-resolution pixel.
            dx, dy = 4 * ux, 4 * uy
            good = strength >= .30 and np.hypot(dx, dy) <= 16
            p = [4 * (x - width / 2), 4 * (y - height / 2)]
            patches.append(dict(center_px=p, dx_px=dx, dy_px=dy, phase_score=strength, pass_initial=bool(good)))
            if good:
                shifts.append([dx, dy])
                points.append(p)
    if len(points) < 4:
        return {'patches': patches, 'accepted': False}
    xy, moves = np.asarray(points), np.asarray(shifts)
    translation_only = np.median(moves, axis=0)

    def fit(pos, obs):
        design = np.zeros((2 * len(pos), 3))
        design[::2, 0] = design[1::2, 1] = 1
        design[:, 2] = pos.ravel()
        return np.linalg.lstsq(design, obs.ravel(), rcond=None)[0]

    first = fit(xy, moves)
    good = np.linalg.norm(moves - first[:2] - xy * first[2], axis=1) <= 2.5
    keys = np.flatnonzero(good)
    if len(keys) < 4 or np.ptp(xy[keys], axis=0).min() < min(width, height):
        return {'patches': patches, 'accepted': False, 'translation_only_px': translation_only.tolist()}
    refined = fit(xy[keys], moves[keys])
    errors = []
    for i in keys:
        train = keys[keys != i]
        a, b, scale = fit(xy[train], moves[train])
        errors.append(float(np.linalg.norm(moves[i] - [a, b] - scale * xy[i])))
    return dict(patches=patches, accepted=bool(np.median(errors) <= 1.6 and abs(refined[2]) <= .012),
                dx_px=float(refined[0]), dy_px=float(refined[1]), isotropic_scale=float(1+refined[2]),
                translation_only_px=translation_only.tolist(), leave_one_out_median_px=float(np.median(errors)),
                retained=len(keys))


def optics(root, stacks):
    dest = root / 'optics'
    dest.mkdir(exist_ok=True)
    rows = []
    for view in (*DEV, *HISTORICAL):
        _, stack = stacks[view]
        output = dest / f'{view}.json'
        if output.is_file():
            rows.extend(read_json(output)['frames'])
            continue
        frames, clip = [], []
        for f in stack.frames:
            image = _load(f.path, f.expected_sha256)
            frames.append(thumbnail(image))
            sub = cv2.cvtColor(image[::6, ::6], cv2.COLOR_BGR2GRAY)
            clip.append((float((sub >= 248).mean()), float((sub >= 253).mean())))
        data = []
        anchor = len(frames) // 2
        for i, (f, image) in enumerate(zip(stack.frames, frames)):
            adjacent = motion(frames[i-1], image) if i else None
            center = motion(frames[anchor], image)
            data.append(dict(view=view, sn=f.z, archive_z=f.metadata.get('archive_z'), z_um=f.z_um,
                             center_sn=stack.frames[anchor].z, source_sha256=f.expected_sha256,
                             near_white_248=clip[i][0], near_white_253=clip[i][1],
                             adjacent=adjacent, center=center))
        write_json(output, {'frames': data})
        rows.extend(data)
        print('optical geometry', view, len(data), flush=True)
    write_csv(dest / 'motion.csv', [dict(**{k: v for k, v in item.items() if k not in ('center', 'adjacent')},
                   basis=basis, **{k: v for k, v in item[basis].items() if k != 'patches'})
                   for item in rows for basis in ('center', 'adjacent') if item[basis]])


def coverage_helicon(root, stacks, executable):
    for view, (split, stack) in stacks.items():
        if split != 'coverage':
            continue
        out = root / 'references' / 'helicon-b5' / view
        if (out / 'run.json').is_file():
            record = read_json(out / 'run.json')
        else:
            helicon_run(executable, stack, out, Event(), radius=5)
            record = read_json(out / 'run.json')
        if (record['settings'] != 'Method B / radius 5 / smoothing 4 / TIFF compression 1' or
                record['status'] != 'success'):
            raise ValueError(f'Invalid Helicon B5/4 coverage run: {out}')
        print('Helicon B5/4', view, f'{record["elapsed_s"]:.3f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    parser.add_argument('--helicon-coverage', type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root = args.output.resolve()
    stacks, _ = indices(args.history.resolve(), root)
    if not (root / 'freeze.json').is_file():
        raise ValueError('Freeze development before opening historical coverage or geometry results')
    with experiment_lock(root):
        if args.helicon_coverage:
            coverage_helicon(root, stacks, args.helicon_coverage.resolve(strict=True))
        else:
            optics(root, stacks)


if __name__ == '__main__':
    main()
