"""Freeze a V1.3 candidate and run held-back historical, engineering and soak checks."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
import os
from pathlib import Path
import shutil
import subprocess
import sys
from threading import Event
from time import perf_counter

import cv2
import numpy as np
import psutil
import yaml

from depthmap_diagnostics import write_csv
from native_benchmark import latency
from rc_feature_dataset import FeatureMeasurement
from source_v13_compare import trial_rows
from source_v13_study import REPO, frozen_baselines, frozen_inputs, fuse_view, study_configs
from structure_v12_quality import compare, native_baselines
from structure_v12_soak import complete, process_record
from structure_v12_study import indices
from pollen_edf.engine import FusionRequest
from pollen_edf.evaluation import ROI
from pollen_edf.experiments import machine_information
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.process_runner import WindowsJob
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json, write_text
from pollen_edf.source_engine import SourceEngine, SourceOptions


def freeze(root, engine, args):
    path = root / 'candidate-freeze.json'
    if path.exists():
        raise FileExistsError('Use a new study and a new holdout to refreeze a different candidate')
    source = root / 'comparisons' / f'{args.label}-validation.json'
    values = read_json(source)
    gate_file = root / 'gates.json'
    candidates = values['meets_numeric_gates']
    filtered = sorted(set(candidates) & set(args.methods or candidates))
    if not filtered:
        raise ValueError('Freeze requires paired validation runs and a named recipe')
    def rank(name):
        metrics = values['paired']['RC07-native'][name]
        failures = candidates[name]
        phase = values['paired']['V1.2'][name]['structures'].get('phase', {})
        return (all(failures.values()), -len(metrics['contours']), -len(metrics['severe']),
                metrics['small_relative_hf_gain'] if metrics['small_relative_hf_gain'] is not None else -1,
                metrics['repair_recall'] or 0., -phase.get('phase_error_delta', 0.), -values['performance'][name]['p95_s'])
    winner = max(filtered, key=rank)
    options = SourceOptions(**study_configs()[winner])
    caps = engine.get_capabilities()
    validated = [r for r in trial_rows(root / args.trials, 'validation') if r['method'] == winner]
    if not validated or any(r['engine_sha256'] != caps.identity_sha256 or r['options'] != asdict(options) for r in validated):
        raise ValueError('Candidate code or parameters differ from the actual validation runs')
    # Preserve an executable independent of CMake rebuilds or future experiments.
    release = root / 'release'
    release.mkdir(exist_ok=True)
    product = release / 'pollen-edf-source.exe'
    if product.exists() and sha256(product) != caps.identity_sha256:
        raise ValueError('An unrelated executable is already present in the study release folder')
    if not product.exists():
        shutil.copyfile(engine.executable, product)
    locked = SourceEngine(product).get_capabilities()
    code = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=REPO, text=True).strip()
    tracked = sorted([*(REPO / 'native/src').glob('*.*'), *(REPO / 'native/source').glob('*.*'),
                      *(REPO / 'native/structure').glob('*.*'), REPO / 'native/CMakeLists.txt',
                      REPO / 'native/include/pollen_edf_native.h',
                      *REPO.glob('tools/source_v13_*.py'), REPO / 'src/pollen_edf/source_engine.py'])
    config = release / 'frozen.yaml'
    write_text(config, yaml.safe_dump(asdict(options), sort_keys=False))
    write_json(path, dict(name=winner, options=asdict(options), frozen_at=timestamp(), engine=locked.record(),
                          yaml=str(config), yaml_sha256=sha256(config), baseline_commit=code,
                          source_sha256={p.relative_to(REPO).as_posix(): sha256(p) for p in tracked},
                          dataset_freeze_sha256=sha256(root / 'audit/split-freeze.json'), gates_sha256=sha256(gate_file),
                          validation=str(source), validation_sha256=sha256(source), validation_runs=args.trials,
                          validation_gates=candidates[winner], candidate_rank={k: rank(k) for k in filtered},
                          rule='Validation only. All gates, contour and severe counts, then small HF, recall, phase, and P95.'))
    print('frozen', winner, locked.identity_sha256, [k for k, v in candidates[winner].items() if not v], flush=True)


def locked_engine(root, helicon=None):
    record = read_json(root / 'candidate-freeze.json')
    engine = SourceEngine(Path(record['engine']['executable']), helicon_fallback=helicon)
    if engine.get_capabilities().identity_sha256 != record['engine']['identity_sha256']:
        raise ValueError('Experimental release executable changed')
    return record, engine, SourceOptions(**record['options'])


def history(root, args):
    lock, engine, options = locked_engine(root)
    states, expected = indices(args.history.resolve(), root)
    originals = native_baselines(args.history.parent)
    prior = args.history.parent / 'structure-v12-20261204/final/regression-quality'
    dest = root / 'historical'
    out, performance = {}, []
    with ThreadPoolExecutor(4) as pool:
        for name, (split, stack) in states.items():
            start = perf_counter()
            run = fuse_view(stack, dest / name, lock['name'], engine, options, None)
            if run['status'] != 'success':
                continue
            image_path = Path(run['output'])
            reference = originals[name]
            hashes = [f.expected_sha256 for f in stack.frames]
            if hashes != reference['input_sha256'] or hashes != run['input_sha256']:
                raise ValueError(f'Historical RC07 source mismatch at {name}')
            rc_path = Path(reference['output'])
            if sha256(rc_path) != reference['files']['fused.png']['sha256']:
                raise ValueError(f'Historical RC07 output hash mismatch at {name}')
            record = read_json(prior / f'{name}.json')
            rois = {kind: ROI(**case['camera']) for kind, case in record['cases'].items()}
            def frame_crops(frame):
                color = _load(frame.path, frame.expected_sha256)
                return {kind: roi.crop(color).copy() for kind, roi in rois.items()}
            patches = list(pool.map(frame_crops, stack.frames))
            image, rc = read_image(image_path), read_image(rc_path)
            magnitude = cv2.absdiff(image, rc)
            for kind, case in record['cases'].items():
                roi = rois[kind]
                spec = {**case, 'case_id': kind, 'overview_sn': case['probes'][0]['layer']+1 if case['probes'] else 1}
                measurement = FeatureMeasurement(stack, spec, roi, np.stack([f[kind] for f in patches]))
                case['methods'][lock['name']] = {'metrics': measurement.evaluate(roi.crop(image)),
                                                  'full_image': str(image_path), 'sha256': run['sha256']}
            performance.append(dict(view=name, split=split, frames=len(hashes), output=str(image_path),
                                    sha256=run['sha256'], pixel_changes=int(np.any(magnitude, axis=2).sum()),
                                    max_pixel_delta=int(magnitude.max()), full_shape=list(image.shape[:2][::-1]),
                                    elapsed_s=run['end_to_end_s'], rss=run['stages']['peak_rss_bytes']))
            out[name] = record
            write_json(dest / name / 'quality.json', record)
            print(f'{name} historical source probes {perf_counter()-start:.2f}s', flush=True)
    write_csv(dest / 'full-field.csv', performance)
    values = compare(out, lock['name'], 'RC07-native')
    write_json(dest / 'summary.json', dict(requested=len(states), completed=len(out), source_indices=expected,
                                          comparison=values, performance=latency([r['elapsed_s'] for r in performance if r['frames']==50])))


def request_for(stack, directory, options, timeout=180, cancel=None):
    return FusionRequest(tuple(f.path for f in stack.frames), directory, options, timeout, cancel or Event(),
                         None, tuple(f.expected_sha256 for f in stack.frames))


def engineering(root, args):
    lock, engine, options = locked_engine(root)
    stacks = {s.id: s for s in frozen_inputs(root, 'dev').stacks}
    selected = [stacks[v] for v in ('N014', 'N033')]
    dest = root / 'engineering'
    dest.mkdir(exist_ok=True)
    parity = []
    for stack in selected:
        hashes = []
        diagnostics = []
        for threads, tile, maps in ((12, 192, False), (12, 192, True), (8, 320, True), (1, 128, True), (16, 256, False)):
            param = replace(options, threads=threads, tile_size=tile, intermediate=maps)
            key = f'{stack.id}-t{threads}-{tile}-m{int(maps)}'
            run = fuse_view(stack, dest / key, lock['name'], engine, param, None)
            if run['status'] == 'success':
                hashes.append(run['sha256'])
                if maps:
                    debug = Path(run['output_dir'])
                    diagnostics.append({name: sha256(debug / name) for name in param.output_names()
                                        if name.endswith('.png')})
            parity.append({'view': stack.id, 'key': key, 'sha256': run['sha256'], 'status': run['status'],
                           'threads': threads, 'tile': tile, 'maps': maps, 'wall_s': run['end_to_end_s']})
        parity.append({'view': stack.id, 'variant': 'all-matched', 'success': len(hashes) == 5 and len(set(hashes)) == 1
                       and len(diagnostics) == 3 and all(d == diagnostics[0] for d in diagnostics)})
    stack = selected[0]
    attempt = dest / f'failure-cases-{len(list(dest.glob("failure-cases-*")))+1:02}'
    attempt.mkdir()
    empty = request_for(stack, attempt / 'running-cancel', options)
    def progress(info):
        if 'decode' in info:
            empty.cancel.set()
    bad = attempt / 'SYNTHETIC_BAD.jpg'
    bad.write_bytes(b'\xff\xd8\xff damaged test fixture \xff\xd9')
    malformed = replace(empty, output_dir=attempt / 'decode', inputs=(bad, *empty.inputs[1:]),
                        input_hashes=(sha256(bad), *empty.input_hashes[1:]), cancel=Event())
    failed = engine.fuse(malformed)
    incorrect = engine.fuse(replace(empty, output_dir=attempt / 'bad-sha', input_hashes=('0'*64, *empty.input_hashes[1:]),
                                    cancel=Event()))
    stopped = engine.fuse(replace(empty, progress=progress))
    timed = engine.fuse(replace(empty, output_dir=attempt / 'deadline', timeout_s=.0001, cancel=Event()))
    cases = {tag: dict(status=r.status, output=str(r.output) if r.output else None,
                       expected=expected, log=str(r.log), passed=r.status == expected and not r.output,
                       diagnostic=r.diagnostic) for tag, (r, expected) in {
                'malformed': (failed, 'failed'), 'hash': (incorrect, 'failed'), 'active_cancel': (stopped, 'cancelled'),
                'timeout': (timed, 'timed_out')}.items()}
    if args.helicon.is_file():
        _, fallback, _ = locked_engine(root, args.helicon)
        test = fallback.fuse(replace(empty, output_dir=attempt / 'fallback', timeout_s=.0001, cancel=Event()))
        cases['helicon'] = dict(status=test.status, fallback=test.fallback, log=str(test.log),
                                passed=bool(test.status == 'timed_out' and test.fallback and test.fallback['status']=='success'))
    write_json(dest / 'summary.json', dict(candidate=lock['name'], parity=parity, cases=cases))


def soak(root, args):
    lock, engine, options = locked_engine(root)
    batch = [s for split in ('dev', 'validation', 'heldout', 'guard') for s in frozen_inputs(root, split).stacks]
    batch.sort(key=lambda stack: stack.id)
    if len(batch) != 121 or any(len(s.frames) != 50 for s in batch):
        raise ValueError('Continuous stability proof requires 121 accepted 50-layer stacks')
    dest = root / 'soak'
    dest.mkdir(exist_ok=True)
    run = dest / f'attempt-{len(list(dest.glob("attempt-*")))+1:02}'
    run.mkdir()
    rows, failure, started = [], '', timestamp()
    with ThreadPoolExecutor(1) as pipe:
        job, proc = WindowsJob(), None
        try:
            for stack in batch:
                order = len(rows)+1
                part = run / f'{order:03d}-{stack.id}'
                output = part / 'output'
                output.mkdir(parents=True)
                spec = part / 'request.txt'
                begin = perf_counter()
                write_text(spec, '\n'.join((*options.request_header(output),
                           *(f'{f.expected_sha256}\t{f.path}' for f in stack.frames), '')))
                if proc is None:
                    proc = subprocess.Popen([str(engine.executable), '--session'], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
                    job.assign(proc.pid)
                    process = psutil.Process(proc.pid)
                    write_json(run / 'environment.json', dict(machine=machine_information(), engine=lock['engine'],
                               started=started, pid=proc.pid, requested=121, cache='one worker process, serial views'))
                proc.stdin.write((str(spec)+'\n').encode('utf-8'))
                proc.stdin.flush()
                pipe.submit(complete, proc.stdout, part / 'execution.log').result(timeout=180)
                image = engine._verify_files(output, options.output_names())['fused.png']
                elapsed = perf_counter()-begin
                if (image['width'], image['height']) != (4096, 3000):
                    raise ValueError(f'Invalid dimensions at {stack.id}')
                gold = next((path for path in (root / 'heldout/heldout' / stack.id / lock['name'] / 'study-run.json',
                                root / lock['validation_runs'] / 'validation' / stack.id / lock['name'] / 'study-run.json',
                                root / 'round2/dev' / stack.id / lock['name'] / 'study-run.json') if path.is_file()), None)
                record = read_json(gold) if gold else {}
                matching_run = (record.get('status') == 'success' and record.get('options') == asdict(options)
                                and record.get('engine_sha256') == lock['engine']['identity_sha256'])
                matched = image['sha256'] == record['sha256'] if matching_run else None
                if matched is False:
                    raise ValueError(f'Standalone image hash mismatch at {stack.id}')
                stages = read_json(output / 'stages.json')
                item = dict(trial=order, view=stack.id, pid=proc.pid, status='success', end_to_end_s=elapsed,
                            standalone_match=matched, sha256=image['sha256'], peak_working_set=stages['peak_rss_bytes'],
                            cpu_s=stages['cpu_seconds'], mean_cpu_cores=stages['mean_cpu_cores'], **process_record(process))
                rows.append(item)
                write_json(part / 'run.json', item)
                print('soak', order, '/ 121', stack.id, f'{elapsed:.3f}s', flush=True)
        except (OSError, ValueError, RuntimeError, TimeoutError, psutil.Error) as error:
            failure = str(error) or type(error).__name__
        finally:
            if proc:
                try:
                    proc.stdin.close()
                    proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    proc.kill()
                    proc.wait(timeout=10)
                proc.stdout.close()
            job.close()
    write_csv(run / 'trials.csv', rows)
    write_json(dest / 'summary.json', dict(started=started, finished=timestamp(), attempt=str(run), requested=121,
        success=len(rows), latency=latency([r['end_to_end_s'] for r in rows]), compared=sum(r['standalone_match'] is True for r in rows),
        peak_working_set=max((r['peak_working_set'] for r in rows), default=0), failure=failure))
    if len(rows) != 121:
        raise RuntimeError(f'Continuous run stopped after {len(rows)} views: {failure}')


def acceptance(root):
    lock, _, _ = locked_engine(root)
    name = lock['name']
    held = read_json(root / 'comparisons/heldout-heldout.json')
    gates = read_json(root / 'gates.json')['gates']
    checks = {**held['meets_numeric_gates'].get(name, {})}
    primary = read_json(root / 'audit/split-freeze.json')['assignments']['heldout']
    history = read_json(root / 'historical/summary.json')
    old_compare = history['comparison']
    session = read_json(root / 'soak/summary.json')
    engineering = read_json(root / 'engineering/summary.json')
    oracle_path = root / 'oracle/heldout-frozen/oracle.json'
    retrieval = read_json(oracle_path)['retrieval'].get(name+'-maps', {}) if oracle_path.is_file() else {}
    checks.update(spatial_holdout_33=(held['performance'].get(name,{}).get('n') == len(primary['accepted']) == 33),
                  top_k_recall=bool(retrieval and all(p['raw_exact'] >= gates['minimum_top_k'] for p in retrieval.values())),
                  top_k_neighbor_recall=bool(retrieval and all(p['raw_pm1'] >= gates['minimum_top_k_pm1'] for p in retrieval.values())),
                  retained_source_recall=bool(retrieval and all(p['exact'] >= gates['minimum_top_k'] for p in retrieval.values())),
                  history_no_new_severe=(history['completed']==40 and old_compare['severe_roi_count']==0 and
                                        not old_compare['additional_profile_events'] and not old_compare['new_double_edges']),
                  soak_121=(session['success']==gates['required_soak_success']),
                  soak_p95=(session['latency'].get('p95_s', float('inf')) <= gates['max_p95_s']),
                  soak_memory=(0 < session['peak_working_set'] <= gates['max_working_set_bytes']),
                  native_resolution=all(r['source_size']==[4096,3000] and r['status']=='success' for r in
                                       trial_rows(root / 'heldout','heldout') if r['method']==name),
                  deterministic=all(p['success'] for p in engineering['parity'] if p.get('variant')=='all-matched'),
                  recovery=all(p['passed'] for p in engineering['cases'].values()),
                  independently_collected_batch=False, target_industrial_pc=False)
    write_json(root / 'acceptance.json', dict(candidate=name, engine_sha256=lock['engine']['identity_sha256'],
               checks=checks, retrieved=retrieval, promote=bool(checks and all(checks.values())), evaluated=timestamp(),
               known_limitations=['The new captures are spatial holdout from a shared specimen/grid.',
                                  'The runs took place on the development machine.']))


def qa(root):
    lock, engine, _ = locked_engine(root)
    dest = root / 'qa'
    dest.mkdir(exist_ok=True)
    env = {**os.environ, 'POLLEN_EDF_SOURCE_EXE': str(engine.executable), 'QT_QPA_PLATFORM': 'offscreen'}
    parent = [sys.executable, '-X', 'utf8', '-m']
    def run(name, args):
        command = [*parent, *args]
        proc = subprocess.run(command, cwd=REPO, env=env, check=False, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, timeout=300)
        log = dest / name
        log.write_bytes(proc.stdout)
        if proc.returncode:
            raise RuntimeError(f'QA command failed with {proc.returncode}: {log}')
        return proc.stdout.decode('utf-8', 'replace'), str(log)
    _, tests = run('pytest.txt', ['pytest', '-q'])
    _, pinned = run('pytest-pinned.txt', ['pytest', '-q', '-m', 'native'])
    _, doctor = run('doctor.json', ['pollen_edf', 'doctor', '--backend', 'pollen-source', '--json'])
    stdout, cli = run('cli-fuse.log', ['pollen_edf', 'benchmark', '--input', str(root / 'audit/dev.json'),
                        '--view', 'N014', '--backend', 'pollen-source', '--source-config', lock['yaml'],
                        '--intermediate', '--output', str(dest / 'cli')])
    result = Path(stdout.strip().splitlines()[-1])
    manifest = result / 'manifest.json'
    row = read_json(manifest)
    task, = row['tasks']
    original, = task['attempts']
    _, resume = run('cli-resume.log', ['pollen_edf', 'benchmark', '--resume', str(result)])
    after, = read_json(manifest)['tasks']
    checks = dict(pinned_focus_stack=True, completed=row['status']=='completed', preserved_resume=len(after['attempts'])==1,
                  same_binary=row['engine']['identity_sha256']==lock['engine']['identity_sha256'],
                  valid_original_resolution=[original['files']['fused.png'][k] for k in ('width','height')]==[4096,3000])
    if not all(checks.values()):
        raise ValueError(f'CLI or manifest verification failed: {checks}')
    base = frozen_baselines(('focus-stack', 'RC07-native', 'V1.2'))
    evidence = {name: backend.get_capabilities().record() for name, (backend, _) in base.items()}
    write_json(dest / 'verification.json', {'checks': checks, 'full_pytest': tests, 'pinned_pytest': pinned,
               'cli_log':cli, 'resume_log':resume, 'doctor':doctor, 'manifest':str(manifest),
               'manifest_sha256':sha256(manifest), 'cli_diagnostics': list(original['files']),
               'cli_wall_s':original['end_to_end_s'], 'frozen_external_baselines':evidence,
               'focus_stack_cli_source':'https://github.com/PetteriAimonen/focus-stack/blob/0cd289e224fe24aead5b146faeaa46950775f346/src/main.cc'})


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('phase', choices=('freeze', 'history', 'engineering', 'soak', 'acceptance', 'qa'))
    ap.add_argument('--label', default='selection')
    ap.add_argument('--trials', default='selection')
    ap.add_argument('--methods', nargs='+')
    ap.add_argument('--executable', type=Path)
    ap.add_argument('--helicon', type=Path, default=Path('D:/Helicon Focus 8/_HeliconFocus.exe'))
    ap.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    args = ap.parse_args()
    cv2.setNumThreads(1)
    cv2.ocl.setUseOpenCL(False)
    root = args.root.resolve()
    with experiment_lock(root):
        if args.phase == 'freeze':
            freeze(root, SourceEngine(args.executable), args)
        elif args.phase == 'acceptance':
            acceptance(root)
        elif args.phase == 'qa':
            qa(root)
        else:
            {'history': history, 'engineering': engineering, 'soak': soak}[args.phase](root, args)


if __name__ == '__main__':
    main()
