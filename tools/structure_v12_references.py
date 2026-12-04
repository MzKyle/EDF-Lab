"""Extend frozen E08 and D05 to the 18 pre-existing coverage probe sets."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import yaml

from deconvolution_benchmark import prefuse, quantize, thumbnail
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_preserve import DetailOptions
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import trials_for
from pollen_edf.images import sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_engine import RCOptions, staged_stack
from pollen_edf.rc_focus import padded, region_between, slices
from pollen_edf.records import experiment_lock, read_json, write_json
from rc_baselines import reproduced_d04
from rc_feature_dataset import features_for_view
from structure_v12_study import REPO, indices
from v02_measure import png


def geometry(load, size, count, settings):
    target = thumbnail(load(count // 2))
    window = cv2.createHanningWindow(target.shape[1::-1], cv2.CV_32F)
    target *= window
    rows = []
    for i in range(count):
        (dx, dy), response = cv2.phaseCorrelate(target, thumbnail(load(i)) * window)
        dx, dy = dx * size[0] / target.shape[1], dy * size[1] / target.shape[0]
        finite = np.isfinite([dx, dy, response]).all()
        accepted = finite and response >= settings['minimum_response'] and np.hypot(dx, dy) <= settings['max_shift_px']
        rows.append({'observed': [dx, dy] if finite else None, 'response': response if finite else None,
                     'applied': [dx, dy] if accepted else [0, 0]})
    return rows


def references(root, history, stacks):
    archive = history.parent
    deconv = archive / 'deconvolution-20261128'
    detail = archive / 'detail-preserve-20261130'
    lighting = archive / 'new-light-20261127'
    lock_e08 = deconv / 'development-lock.json'
    lock_d05 = detail / 'detail-lock-refined.json'
    source_index = lighting / 'coverage-lighting-rois.json'
    config_e08 = read_json(deconv / 'study.json')['config']
    settings = read_json(lock_e08)['parameters']
    select = trials_for([config_e08['pollen_preset']], overrides={'threads': config_e08['threads']})[0].options
    d04 = DetailOptions(**read_json(lock_d05)['params'])
    config_rc = yaml.safe_load((REPO / 'configs/production-rc.yaml').read_text(encoding='utf-8'))
    wiener = RCOptions(mode='base', **config_rc['wiener'])
    locks = {str(p): sha256(p) for p in (lock_e08, lock_d05, source_index, REPO / 'configs/production-rc.yaml')}
    for view, (split, stack) in stacks.items():
        if split != 'coverage':
            continue
        destination = root / 'references' / 'restoration-rois' / view
        manifest = destination / 'run.json'
        if manifest.is_file():
            continue
        destination.mkdir(parents=True, exist_ok=True)
        spec = features_for_view(detail, lighting, split, stack, REPO / 'configs/detail-preserve.yaml')
        hashes = [f.expected_sha256 for f in stack.frames]
        before = perf_counter()
        cases = {}
        with TemporaryDirectory(dir=destination) as temp:
            work = Path(temp)
            with staged_stack(work, lambda i: _load(stack.frames[i].path, hashes[i]), len(hashes), lambda _: None
                              ) as (images, size, ingestion):
                load = images.__getitem__
                shifts = geometry(load, size, len(hashes), config_e08['registration'])
                prior = LegacyPrior.build(load, size, len(hashes), lambda _: None)
                for name, value in spec.items():
                    camera = ROI(**value['camera'])
                    context = padded(camera, size, 128, 8)
                    core = region_between(camera, context)
                    source = slices(context)
                    started = perf_counter()
                    e08, _, evidence = prefuse(lambda i: load(i)[source], (context.width, context.height), stack,
                                                select, shifts, config_e08, (context.x, context.y), ['E08'],
                                                settings, work / f'{name}-restored')['E08']
                    elapsed_e08 = perf_counter() - started
                    started = perf_counter()
                    _, d05 = reproduced_d04(camera, load, size, len(hashes), d04, prior, wiener)
                    elapsed_d05 = perf_counter() - started
                    methods = {}
                    for method, image, runtime in (('E08', quantize(core.crop(e08)), elapsed_e08),
                                                   ('D05', d05, elapsed_d05)):
                        path = destination / f'{name}-{method}.png'
                        png(path, image)
                        methods[method] = {'path': str(path), 'sha256': sha256(path), 'elapsed_s': runtime,
                                           'scope': 'frozen padded ROI with original camera sampling'}
                    cases[name] = {'camera': value['camera'], 'methods': methods, 'e08_options': evidence}
        write_json(manifest, {'view': view, 'input_sha256': hashes, 'cases': cases, 'locks': locks, 'alignment': shifts,
                              'ingestion': ingestion, 'wall_s': perf_counter() - before, 'status': 'success'})
        print(view, 'E08/D05 real coverage ROIs', f'{perf_counter() - before:.3f}s', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root, history = args.output.resolve(), args.history.resolve()
    stacks, _ = indices(history, root)
    if not (root / 'freeze.json').is_file():
        raise ValueError('Freeze V1.2 before opening the coverage comparators')
    with experiment_lock(root):
        references(root, history, stacks)


if __name__ == '__main__':
    main()
