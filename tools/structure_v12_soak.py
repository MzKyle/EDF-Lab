"""Replay the frozen standard real stacks in one V1.2 CPU process."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess
from time import perf_counter

import psutil

from depthmap_diagnostics import write_csv
from native_benchmark import latency
from pollen_edf.experiments import machine_information
from pollen_edf.process_runner import WindowsJob
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json
from pollen_edf.structure_engine import StructureEngine
from structure_v12_study import indices, locked_options


def process_record(process):
    memory = process.memory_info()
    return dict(rss_bytes=memory.rss, private_bytes=memory.private, handles=process.num_handles(),
                threads=process.num_threads())


def complete(stream, logfile):
    with logfile.open('wb') as log:
        for line in stream:
            log.write(line)
            if line.startswith(b'REQUEST_COMPLETE '):
                status = int(line.split()[1])
                if status == 0:
                    return
                raise RuntimeError(f'Native session returned {status}')
    raise RuntimeError('Native session closed before request completion')


def run(engine, root, stacks, count):
    caps = engine.validate_environment()
    opt = locked_options(root, caps.identity_sha256)
    batch = [stack for _, stack in stacks.values() if len(stack.frames) == 50]
    runs = {stack.id: read_json(root / 'regression' / stack.id / opt.method / 'run.json') for stack in batch}
    dest = root / 'soak'
    dest.mkdir(exist_ok=False)
    started = timestamp()
    machine = machine_information()
    rows, failure = [], ''
    with ThreadPoolExecutor(1) as reader:
        job = WindowsJob()
        proc = None
        try:
            for i in range(count):
                stack = batch[i % len(batch)]
                gold = runs[stack.id]
                request = dest / f'{i+1:03d}-{stack.id}'
                output = request / 'output'
                output.mkdir(parents=True)
                spec = request / 'request.txt'
                spec.write_text('\n'.join((*opt.request_header(output),
                                           *(f'{f.expected_sha256}\t{f.path}' for f in stack.frames), '')),
                                encoding='utf-8', newline='\n')
                start = perf_counter()
                if proc is None:
                    proc = subprocess.Popen([str(engine.executable), '--session'], stdin=subprocess.PIPE,
                                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                            creationflags=subprocess.CREATE_NO_WINDOW)
                    job.assign(proc.pid)
                    process = psutil.Process(proc.pid)
                proc.stdin.write((str(spec) + '\n').encode('utf-8'))
                proc.stdin.flush()
                future = reader.submit(complete, proc.stdout, request / 'execution.log')
                future.result(timeout=180)
                files = engine._verify_files(output, opt.output_names())
                wall = perf_counter() - start
                if i == 0:
                    write_json(dest / 'environment.json', dict(engine=caps.record(), started=started, machine=machine,
                               pid=process.pid, fields=len(batch), requested=count,
                               cache='single worker, serial views, no OS cache reset'))
                image = files['fused.png']
                if image['sha256'] != gold['sha256'] or (image['width'], image['height']) != (4096, 3000):
                    raise ValueError(f'Session output differs from frozen standalone run at view {stack.id}')
                row = dict(trial=i+1, view=stack.id, round=1+i//len(batch), pid=process.pid, frames=50,
                           end_to_end_s=wall, sha256=image['sha256'], run_dir=request.name, status='success',
                           peak_working_set=read_json(output / 'stages.json')['peak_rss_bytes'],
                           **process_record(process))
                write_json(request / 'run.json', row)
                rows.append(row)
                print(f'{i+1:03d}/{count} {stack.id} {wall:.3f}s', flush=True)
        except (OSError, ValueError, RuntimeError, TimeoutError, psutil.Error) as error:
            failure = str(error) or type(error).__name__
        finally:
            if proc:
                try:
                    proc.stdin.close()
                    proc.wait(timeout=3)
                except (OSError, subprocess.TimeoutExpired):
                    if proc.poll() is None:
                        proc.kill()
                    proc.wait(timeout=10)
                proc.stdout.close()
            job.close()
    if rows:
        write_csv(dest / 'trials.csv', rows)
    values = [r['end_to_end_s'] for r in rows]
    write_json(dest / 'summary.json', dict(started=started, completed=timestamp(), requested=count, success=len(rows),
               unique_views=len({r['view'] for r in rows}), all=latency(values), after_first=latency(values[1:]),
               first_s=values[0] if values else None, final_resources=rows[-1] if rows else None, failure=failure))
    if len(rows) != count:
        raise RuntimeError(f'Soak incomplete after {len(rows)} successful replays: {failure}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    parser.add_argument('--executable', type=Path)
    parser.add_argument('--count', type=int, default=121)
    args = parser.parse_args()
    if args.count < 1:
        parser.error('Trial count must be positive')
    root = args.output.resolve()
    stacks, _ = indices(args.history.resolve(), root)
    with experiment_lock(root):
        run(StructureEngine(args.executable), root, stacks, args.count)


if __name__ == '__main__':
    main()
