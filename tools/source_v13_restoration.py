"""Apply the old E08 and D05 recipes to frozen new-data ROIs with native-size context."""
from pathlib import Path
import argparse
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import yaml

from deconvolution_benchmark import prefuse, quantize
from rc_baselines import reproduced_d04
from source_v13_metrics import RANGE, measure_patch
from source_v13_study import REPO, frozen_inputs
from structure_v12_references import geometry
from pollen_edf.detail_hybrid import LegacyPrior
from pollen_edf.detail_preserve import DetailOptions
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import trials_for
from pollen_edf.helicon import write_png
from pollen_edf.images import sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.rc_engine import RCOptions, staged_stack
from pollen_edf.rc_focus import padded, region_between, slices
from pollen_edf.records import experiment_lock, read_json, write_json


def recipe(root, splits, views):
    deconv = REPO / 'artifacts/deconvolution-20261128'
    detail = REPO / 'artifacts/detail-preserve-20261130'
    config = read_json(deconv / 'study.json')['config']
    lock_e08 = deconv / 'development-lock.json'
    lock_d05 = detail / 'detail-lock-refined.json'
    config_rc = REPO / 'configs/production-rc.yaml'
    settings = read_json(lock_e08)['parameters']
    selected = trials_for([config['pollen_preset']], overrides={'threads': config['threads']})[0].options
    d04 = DetailOptions(**read_json(lock_d05)['params'])
    wiener = RCOptions(mode='base', **yaml.safe_load(config_rc.read_text(encoding='utf-8'))['wiener'])
    hashes = {str(p): sha256(p) for p in (deconv / 'study.json', lock_e08, lock_d05, config_rc)}
    for split in splits:
        for stack in frozen_inputs(root, split).stacks:
            if stack.id not in views:
                continue
            folder = root / 'restoration' / split / stack.id
            if (folder / 'run.json').is_file():
                continue
            folder.mkdir(parents=True, exist_ok=True)
            astack = root / 'probes' / split / stack.id
            refs = read_json(astack / 'probes.json')
            probes = [next((row for row in refs['probes'] if row['kind'] == kind), None)
                      for kind in ('small', 'wall-like', 'phase', 'low-contrast')]
            frames = [f.expected_sha256 for f in stack.frames]
            def decode(z):
                return _load(stack.frames[z].path, frames[z])
            cases = {}
            with TemporaryDirectory(dir=folder) as tmp, np.load(astack / 'source-patches.npz') as sources:
                work = Path(tmp)
                with staged_stack(work, decode, len(frames), lambda _: None) as (images, size, ingestion):
                    load = images.__getitem__
                    shifts = geometry(load, size, len(frames), config['registration'])
                    prior = LegacyPrior.build(load, size, len(frames), lambda _: None)
                    for p in filter(None, probes):
                        name = p['id']
                        camera = ROI(p['x']-RANGE, p['y']-RANGE, 2*RANGE, 2*RANGE)
                        context = padded(camera, size, 128, 8)
                        area = slices(context)
                        core = region_between(camera, context)
                        start = perf_counter()
                        e08, _, evidence = prefuse(lambda i: load(i)[area], (context.width, context.height),
                                                   stack, selected, shifts, config, (context.x, context.y),
                                                   ['E08'], settings, work / name)['E08']
                        e08_seconds = perf_counter()-start
                        start = perf_counter()
                        _, d05 = reproduced_d04(camera, load, size, len(frames), d04, prior, wiener)
                        methods = {}
                        for tag, image, elapsed in (('E08', quantize(core.crop(e08)), e08_seconds),
                                                    ('D05', d05, perf_counter()-start)):
                            dest = folder / f'{name}-{tag}.png'
                            methods[tag] = dict(path=str(dest), file=write_png(dest, image), wall_s=elapsed,
                                                metrics=measure_patch(sources[name], image, p))
                        cases[name] = dict(camera=[camera.x, camera.y, camera.width, camera.height],
                                           kind=p['kind'], e08_replay=evidence, methods=methods)
            write_json(folder / 'run.json', dict(view=stack.id, split=split, input_sha256=frames, cases=cases,
                       ingestion=ingestion, config_sha256=hashes, alignment=shifts, scope='padded original-resolution ROIs'))
            print(stack.id, 'E08 and D05 source-ROI runs', len(cases), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('--views', nargs='+', default=['N014', 'N033', 'N063'])
    args = ap.parse_args()
    cv2.setNumThreads(1)
    root = args.root.resolve()
    with experiment_lock(root):
        recipe(root, ('dev', 'validation'), set(args.views))


if __name__ == '__main__':
    main()
