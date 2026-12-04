"""Run serial V1.2 ablations and frozen real-view validation."""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from threading import Event
from time import perf_counter

from depthmap_diagnostics import write_csv
from native_benchmark import latency
from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import ensure_separate_output, machine_information
from pollen_edf.images import sha256
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json
from pollen_edf.structure_engine import METHODS, StructureEngine, StructureOptions


REPO = Path(__file__).resolve().parents[1]
SPLITS = ('dev', 'holdout', 'coverage')
BASELINE = '98d7fc9568afc6dd707b9bd65c9430da131b47c9'


def indices(history, root):
    path = REPO / 'docs/reports/2026-12-01-production-rc/assets/raw-audit.json'
    expected = read_json(path)['input_indices_sha256']
    datasets = {}
    for split in SPLITS:
        index = history / 'inputs' / f'{split}.json'
        if sha256(index) != expected[split]:
            raise ValueError(f'Changed frozen input index {index}')
        datasets[split] = load_dataset(index)
        ensure_separate_output(root, datasets[split])
    stacks = {s.id: (split, s) for split, d in datasets.items() for s in d.stacks}
    if len(stacks) != 40 or sum(len(s.frames) for _, s in stacks.values()) != 1979:
        raise ValueError('Expected all 40 real fields and 1979 frozen frame identities')
    for _, stack in stacks.values():
        if any(not f.expected_sha256 or f.path.suffix.lower() not in ('.jpeg', '.jpg') for f in stack.frames):
            raise ValueError('A real JPEG source or SHA-256 is missing')
    return stacks, expected


def locked_options(root, engine_hash):
    lock = read_json(root / 'freeze.json')
    if lock['engine']['identity_sha256'] != engine_hash:
        raise ValueError('The current executable differs from the frozen engine')
    return StructureOptions(**lock['options'])


def run_view(backend, parent, split, stack, options, stage):
    position = parent / 'run.json'
    hashes = [f.expected_sha256 for f in stack.frames]
    engine = backend.get_capabilities().identity_sha256
    if position.is_file():
        prior = read_json(position)
        if prior['status'] == 'success':
            if (prior['options'] != asdict(options) or prior['engine'] != engine or prior['input_sha256'] != hashes
                    or sha256(Path(prior['output'])) != prior['sha256']):
                raise ValueError(f'Existing trial differs from requested inputs or options: {position}')
            return prior
    parent.mkdir(exist_ok=True, parents=True)
    destination = parent / f'attempt-{len(list(parent.glob("attempt-*"))) + 1:03d}'
    request = FusionRequest(tuple(f.path for f in stack.frames), destination, options, 240, Event(), None, tuple(hashes))
    start = perf_counter()
    result = backend.fuse(request)
    elapsed = perf_counter() - start
    image = result.files.get('fused.png', {})
    status = result.status
    error = result.diagnostic
    if status == 'success' and [image['width'], image['height']] != stack.metadata['source_size']:
        status, error = 'failed', 'Native output resolution differs from the frozen camera grid'
    row = dict(view=stack.id, split=split, stage=stage, name=options.method, frames=len(hashes),
               input_sha256=hashes, options=asdict(options), engine=engine, status=status, error=error,
               log=str(result.log), output=str(result.output), sha256=image.get('sha256'), files=result.files,
               stages=read_json(destination / 'stages.json') if result.output else {},
               end_to_end_s=elapsed, peak_tree_rss=result.peak_rss_bytes, finished=timestamp())
    write_json(destination / 'run.json', row)
    write_json(position, row)
    print(stage, stack.id, options.method, status, f'{elapsed:.3f}s', flush=True)
    if status != 'success':
        raise RuntimeError(error)
    return row


def profile(rows, dest):
    table = []
    for r in rows:
        s = r['stages']
        table.append(dict(view=r['view'], split=r['split'], method=r['name'], frames=r['frames'],
                          threads=r['options']['threads'], tile=r['options']['tile_size'],
                          diagnostics=r['options']['intermediate'], output=r['output'], sha256=r['sha256'],
                          end_to_end_s=r['end_to_end_s'], peak_tree_rss=r['peak_tree_rss'],
                          peak_working_set=s['peak_rss_bytes'], cpu_s=s['cpu_seconds'], cpu_cores=s['mean_cpu_cores'],
                          ingestion_s=s['ingestion_wall_seconds'], rc_coarse_s=s['selection_wall_seconds'],
                          rc_tile_s=s['tile_wall_seconds'], estimated_bytes=s['memory_estimate_bytes'],
                          input_workers=s['input_workers'], tile_workers=s['tile_workers'],
                          **{k: v for k, v in s['structure'].items() if k != 'method'},
                          **{f'rc_{k}_s': v for k, v in s['task_seconds'].items()}))
    write_csv(dest / 'performance.csv', table)
    write_json(dest / 'performance.json', {
        'all': len(rows), 'methods': {method: latency([r['end_to_end_s'] for r in rows
                                                     if r['frames'] == 50 and r['name'] == method])
                                       for method in sorted({r['name'] for r in rows})},
    })


def run(args, stacks, hashes, engine, root):
    stage = args.stage
    caps = engine.validate_environment()
    if stage == 'dev':
        configs = [StructureOptions(method=name) for name in METHODS]
        ids = [v for v, (split, _) in stacks.items() if split == 'dev']
    else:
        opt = locked_options(root, caps.identity_sha256)
        ids = list(stacks)
        if stage == 'diagnostics':
            opt = replace(opt, intermediate=True)
            ids = [v for v, (split, _) in stacks.items() if split != 'coverage']
        if stage == 'parity':
            ids = ['20250423_000246_v004', '20250423_000246_v008']
            configs = [replace(opt, threads=t, tile_size=tile, intermediate=True) for t, tile in ((1, 128), (8, 320))]
        else:
            configs = [opt]

    dest = root / (args.dev_directory if stage == 'dev' else stage)
    dest.mkdir(exist_ok=True)
    environment = dest / 'environment.json'
    identity = dict(engine=caps.record(), indices=hashes, configurations=[asdict(c) for c in configs], views=ids)
    if environment.exists():
        old = read_json(environment)
        if (old['engine']['identity_sha256'] != caps.identity_sha256 or
                any(old[k] != identity[k] for k in ('indices', 'configurations', 'views'))):
            raise ValueError(f'Configuration changed for {stage}. Use a separate study directory.')
    else:
        write_json(environment, {**identity, 'machine': machine_information(), 'started': timestamp(),
                                 'cache': 'fresh worker; Windows file cache unmanaged; views serial'})

    rows = []
    for view in ids:
        split, stack = stacks[view]
        for options in configs:
            key = f't{options.threads}-{options.tile_size}' if stage == 'parity' else options.method
            row = run_view(engine, dest / view / key, split, stack, options, stage)
            if stage in ('diagnostics', 'parity'):
                baseline = read_json(root / 'regression' / view / options.method / 'run.json')
                if row['sha256'] != baseline['sha256']:
                    raise ValueError(f'Diagnostic or thread/tile result differs at {view}/{key}')
                if stage == 'parity':
                    reference = read_json(root / 'diagnostics' / view / options.method / 'run.json')
                    if row['files'] != reference['files']:
                        for name, record in row['files'].items():
                            if name.endswith('.png') and record != reference['files'][name]:
                                raise ValueError(f'Map does not match at {view}/{key}/{name}')
            rows.append(row)
    profile(rows, dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('dev', 'regression', 'diagnostics', 'parity'))
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    parser.add_argument('--executable', type=Path)
    parser.add_argument('--dev-directory', default='dev')
    args = parser.parse_args()
    root = args.output.resolve()
    stacks, hashes = indices(args.history.resolve(), root)
    root.mkdir(exist_ok=True, parents=True)
    with experiment_lock(root):
        run(args, stacks, hashes, StructureEngine(args.executable), root)


if __name__ == '__main__':
    main()
