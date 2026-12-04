"""Run or resume V1.3 study panels with immutable source and executable identities."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import perf_counter

import cv2
import yaml

from native_benchmark import latency
from source_v13_metrics import METRIC_REVISION, evaluate, references
from pollen_edf.config import ENGINE_PIN
from pollen_edf.dataset import load_dataset
from pollen_edf.depthmap_engine import DepthMapEngine, depth_config, DepthMapOptions
from pollen_edf.engine import EngineOptions, FocusStackEngine, FusionRequest
from pollen_edf.experiments import ensure_separate_output, machine_information
from pollen_edf.helicon import helicon_run
from pollen_edf.images import absolute_path, sha256
from pollen_edf.native_engine import NativeEngine, NativeOptions
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json
from pollen_edf.structure_engine import StructureEngine, StructureOptions


REPO = Path(__file__).resolve().parents[1]
PANEL = ('N003', 'N008', 'N014', 'N020', 'N027', 'N033', 'N038', 'N044',
         'N058', 'N063', 'N068', 'N074')
HELICON = {'Helicon-A': ('A', 8, 4), 'Helicon-B8-4': ('B', 8, 4), 'Helicon-B5-4': ('B', 5, 4),
           'Helicon-C': ('C', 8, 4)}
PRIMARY = ('RC07-native', 'V1.2', 'Helicon-B8-4')
ALL_BASELINES = (*PRIMARY, 'Helicon-A', 'Helicon-B5-4', 'Helicon-C', 'focus-stack', 'DM04', 'DH02')


def frozen_inputs(root, split):
    index = root / 'audit' / f'{split}.json'
    lock = read_json(root / 'audit/split-freeze.json')
    if sha256(index) != lock['datasets_sha256'][split]:
        raise ValueError(f'Frozen split changed: {index}')
    if split == 'heldout':
        candidate = read_json(root / 'candidate-freeze.json')
        if candidate['dataset_freeze_sha256'] != sha256(root / 'audit/split-freeze.json'):
            raise ValueError('Candidate used another frozen split')
        if candidate['gates_sha256'] != sha256(root / 'gates.json'):
            raise ValueError('Frozen gates changed before holdout scoring')
    dataset = load_dataset(index)
    relocation = root / 'input-relocation.json'
    if relocation.is_file():
        moved = read_json(relocation)
        if moved['split_freeze_sha256'] != sha256(root / 'audit/split-freeze.json'):
            raise ValueError('Relocated paths refer to another frozen acquisition')
        transfers = moved['frames']
        copies = []

        def relocated(frame):
            row = transfers.get(str(frame.path))
            if row is None:
                return frame
            if row['sha256'] != frame.expected_sha256:
                raise ValueError(f'Relocated file identity changed: {frame.path}')
            path = absolute_path(row['copy'])
            copies.append(path.parent)
            return replace(frame, path=path)

        stacks = tuple(replace(s, frames=tuple(relocated(f) for f in s.frames)) for s in dataset.stacks)
        dataset = replace(dataset, stacks=stacks, protected_roots=tuple(dict.fromkeys((*dataset.protected_roots, *copies))))
    ensure_separate_output(root, dataset)
    return dataset


def frozen_baselines(methods):
    selected = {}
    if 'RC07-native' in methods:
        engine = NativeEngine(REPO / 'artifacts/production-native-v11-20261202/release/bin/pollen-edf-native.exe')
        evidence = read_json(REPO / 'docs/reports/production-native-v11/assets/reference-freeze.json')
        selected['RC07-native'] = engine, NativeOptions(), evidence['engine_identities']['native-final']
    if 'V1.2' in methods:
        engine = StructureEngine(REPO / 'artifacts/structure-v12-20261204/final/release/pollen-edf-structure.exe')
        opt = StructureOptions(**yaml.safe_load((REPO / 'configs/structure-v12/frozen.yaml').read_text(encoding='utf-8')))
        expected = read_json(REPO / 'docs/reports/2026-12-04-structure-v12/assets/freeze.json')['engine']
        selected['V1.2'] = engine, opt, expected['identity_sha256']
    if 'focus-stack' in methods:
        exe = REPO / ENGINE_PIN['installed_path']
        selected['focus-stack'] = (FocusStackEngine(exe), EngineOptions(crop='keep-size', acceleration='cpu', threads=12),
                                   ENGINE_PIN['binary_sha256'])
    for tag, recipe in (('DM04', 'native'), ('DH02', 'hybrid')):
        if tag in methods:
            config = REPO / f'docs/reports/2026-12-03-depthmap/assets/{recipe}.yaml'
            # The old executable was superseded. This exact rebuild matched both modes on all 40 fields.
            rebuilt = read_json(config.with_name('verification.json'))['rebuild']
            engine = DepthMapEngine(REPO / 'build/depthmap-source-verify/bin/pollen-edf-depthmap.exe')
            selected[tag] = engine, DepthMapOptions(**depth_config(config)), rebuilt['identity_sha256']
    for name, (engine, _, digest) in selected.items():
        actual = engine.get_capabilities().identity_sha256
        if actual != digest:
            raise ValueError(f'{name} expected frozen engine {digest}, found {actual}')
    return {name: (entry[0], entry[1]) for name, entry in selected.items()}


def fuse_view(stack, directory, method, engine, options, helicon):
    cap = None if method in HELICON else engine.get_capabilities()
    digest = sha256(helicon) if cap is None else cap.identity_sha256
    params = asdict(options) if options is not None else list(HELICON[method])
    hashes = [p.expected_sha256 for p in stack.frames]
    manifest = directory / 'study-run.json'
    spec = dict(view=stack.id, method=method, engine_sha256=digest, options=params, input_sha256=hashes)
    if manifest.is_file():
        old = read_json(manifest)
        if any(old[k] != v for k, v in spec.items()):
            raise ValueError(f'Changed trial options, engine or inputs: {manifest}')
        if old['status'] == 'success':
            if sha256(Path(old['output'])) != old['sha256']:
                raise ValueError(f'Changed output: {old["output"]}')
            return old
    directory.mkdir(parents=True, exist_ok=True)
    attempt = directory / f'attempt-{len(list(directory.glob("attempt-*")))+1:02}'
    position, started = timestamp(), perf_counter()
    try:
        if method in HELICON:
            letter, radius, smooth = HELICON[method]
            helicon_run(helicon, stack, attempt, Event(), method=letter, radius=radius, smoothing=smooth)
            info = read_json(attempt / 'run.json')
            output, image = attempt / 'fused.png', info['png']
            evidence = {'invocation': info['command'], 'version': info['version'],
                        'parameters': info['settings'], 'registration': 'application auto-adjust preferences',
                        'crop_origin': None, 'registration_log': str(attempt / 'application.log')}
            status, error, rss = 'success', '', info['peak_rss_bytes']
        else:
            req = FusionRequest(tuple(f.path for f in stack.frames), attempt, options, 180, Event(), None, tuple(hashes))
            result = engine.fuse(req)
            status, error, rss = result.status, result.diagnostic, result.peak_rss_bytes
            output, image = result.output, result.files.get('fused.png', {})
            evidence = {'capabilities': cap.record(), 'invocation': result.command, 'acceleration': result.acceleration}
    except (OSError, ValueError, RuntimeError) as problem:
        status, rss, output, image, evidence, error = 'failed', None, None, {}, {}, str(problem)
    elapsed = perf_counter() - started
    size = [image.get('width'), image.get('height')] if image else None
    if status == 'success' and method not in HELICON and size != stack.metadata['source_size']:
        status, error = 'failed', f'{method} produced {size} instead of camera dimensions'
    detail = attempt / 'stages.json'
    data = dict(**spec, status=status, error=error, output=str(output) if output else None, source_size=size,
                source_paths=[str(f.path) for f in stack.frames],
                sha256=image.get('sha256'), evidence=evidence, output_dir=str(attempt), started=position,
                finished=timestamp(), end_to_end_s=elapsed, peak_tree_rss=rss,
                stages=read_json(detail) if detail.is_file() else {})
    write_json(attempt / 'study-run.json', data)
    write_json(manifest, data)
    print(stack.id, method, status, f'{elapsed:.3f}s', error, flush=True)
    return data


def measure_view(root, split, stack, run, label, dest):
    folder = root / 'probes' / split / stack.id
    refs = references(stack, read_json(root / 'audit/views' / f'{stack.id}.json'), folder)
    path = Path(run['output_dir']) / 'metrics.json'
    if path.is_file():
        old = read_json(path)
        if (old['patches_sha256'] == refs['patches_sha256'] and old['output_sha256'] == run['sha256']
                and old.get('metric_revision') == METRIC_REVISION):
            return old
        preserved = path.with_name(f"metrics-rev-{old.get('metric_revision', 1):02}.json")
        if not preserved.is_file():
            write_json(preserved, old)
    camera = None
    if label in HELICON or label == 'focus-stack':
        baseline = dest / split / stack.id / 'RC07-native/study-run.json'
        if not baseline.is_file():
            baseline = root / 'baseline' / split / stack.id / 'RC07-native/study-run.json'
        if not baseline.is_file():
            raise ValueError(f'RC07 camera-grid output must precede {label} for geometry matching')
        camera = Path(read_json(baseline)['output'])
    rows, geometry = evaluate(folder, refs, Path(run['output']), geometry_camera=camera)
    saved = dict(view=stack.id, method=label, output_sha256=run['sha256'], patches_sha256=refs['patches_sha256'],
                 metric_revision=METRIC_REVISION, geometry=geometry, probes=rows)
    write_json(path, saved)
    return saved


def record_panel(root, dest, methods, splits, views, helicon, executable):
    base_names = [name for name in methods if name in ALL_BASELINES]
    configs = frozen_baselines(base_names)
    v13_names = set(methods) - set(ALL_BASELINES)
    if v13_names:
        from pollen_edf.source_engine import SourceEngine, SourceOptions

        heldout = 'heldout' in splits
        lock = read_json(root / 'candidate-freeze.json') if heldout else None
        backend = SourceEngine(executable or (Path(lock['engine']['executable']) if lock else None))
        cap = backend.get_capabilities()
        if lock:
            if (cap.identity_sha256 != lock['engine']['identity_sha256'] or
                    v13_names - {lock['name'], lock['name'] + '-maps'}):
                raise ValueError('Heldout requires the one frozen candidate executable and recipe')
            for name in v13_names:
                option = SourceOptions(**lock['options'])
                configs[name] = backend, replace(option, intermediate=name.endswith('-maps'))
        else:
            for name in v13_names:
                if name.endswith('-maps'):
                    option = study_configs()[name.removesuffix('-maps')]
                    configs[name] = backend, replace(SourceOptions(**option), intermediate=True)
                else:
                    configs[name] = backend, SourceOptions(**study_configs()[name])
    if any(method in HELICON for method in methods) and (helicon is None or not helicon.is_file()):
        raise ValueError('Supply the installed Helicon Focus executable for commercial reference runs')
    dest.mkdir(parents=True, exist_ok=True)
    environment = dest / 'environment.json'
    if not environment.exists():
        write_json(environment, {'time': timestamp(), 'machine': machine_information(),
                                 'cache_policy': 'serial, fresh worker per view, no OS cache reset'})
    tried = []
    for split in splits:
        for stack in frozen_inputs(root, split).stacks:
            if views and stack.id not in views:
                continue
            for name in methods:
                engine, option = configs.get(name, (None, None))
                run = fuse_view(stack, dest / split / stack.id / name, name, engine, option, helicon)
                if run['status'] == 'success':
                    measure_view(root, split, stack, run, name, dest)
                tried.append(run)
    report = {name: latency([r['end_to_end_s'] for r in tried if r['method'] == name and r['status'] == 'success'])
              for name in methods}
    write_json(dest / ('summary-' + '-'.join(splits) + '-' + timestamp().replace(':', '').replace('+', '_') + '.json'),
               dict(trials=report, failures=[r for r in tried if r['status'] != 'success']))


def study_configs():
    path = REPO / 'configs/source-v13/ablation.yaml'
    config = yaml.safe_load(path.read_text(encoding='utf-8'))
    return {name: {**config['common'], **values} for name, values in config['variants'].items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('phase')
    parser.add_argument('--splits', nargs='+', default=['dev', 'validation'], choices=('dev', 'validation', 'heldout'))
    parser.add_argument('--methods', nargs='+', default=list(ALL_BASELINES))
    parser.add_argument('--panel', action='store_true')
    parser.add_argument('--views', nargs='+')
    parser.add_argument('--helicon', type=Path, default=Path('D:/Helicon Focus 8/_HeliconFocus.exe'))
    parser.add_argument('--executable', type=Path)
    args = parser.parse_args()
    if Path(args.phase).name != args.phase or args.phase in ('.', '..', 'audit', 'probes'):
        parser.error('Choose a distinct study subdirectory name')
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root = args.root.resolve()
    with experiment_lock(root):
        record_panel(root, root / args.phase, args.methods, args.splits,
                     set(args.views or (PANEL if args.panel else [])), args.helicon, args.executable)


if __name__ == '__main__':
    main()
