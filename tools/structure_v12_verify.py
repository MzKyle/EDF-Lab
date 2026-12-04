"""Recheck the pinned external CLI and exercise the V1.2 workbench entry points."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

from pollen_edf.config import ENGINE_PIN, load_settings
from pollen_edf.engine import FocusStackEngine
from pollen_edf.images import sha256
from pollen_edf.native_engine import NativeEngine
from pollen_edf.records import read_json, write_json
from pollen_edf.structure_engine import STRUCTURE_PRESET, StructureEngine
from structure_v12_study import REPO


def command(args, log, expected=0):
    cmd = [sys.executable, '-X', 'utf8', *map(str, args)]
    proc = subprocess.run(cmd, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, check=False)
    log.write_bytes(proc.stdout)
    result = {'command': cmd, 'exit_code': proc.returncode, 'log': str(log), 'sha256': sha256(log)}
    if proc.returncode != expected:
        raise RuntimeError(f'Expected exit {expected} for {args}, got {proc.returncode}. See {log}')
    return result


def manifest(path):
    file, = path.glob('experiment_*/manifest.json')
    task, = read_json(file)['tasks']
    result = task['attempts'][-1]
    return {'manifest': str(file), 'manifest_sha256': sha256(file), 'preset': task['preset'],
            'status': result['status'], 'files': result.get('files'), 'fallback': result.get('fallback'),
            'end_to_end_s': result.get('end_to_end_s')}


def run(root, history, helicon):
    qa = root / 'qa'
    qa.mkdir(exist_ok=True)
    pinned = FocusStackEngine(load_settings().engine).validate_environment()
    source = history.parent / 'production-native-v11-20261202/focus-stack-pinned-main.cc'
    past = read_json(REPO / 'docs/reports/production-native-v11/assets/focus-stack.json')
    options = sorted(set(re.findall(r'"\s+(--[\w-]+)', source.read_text(encoding='utf-8'))))
    if sha256(source) != past['upstream_source_sha256'] or set(options) != pinned.options or \
            pinned.binary_sha256 != ENGINE_PIN['binary_sha256']:
        raise ValueError('Pinned focus-stack source, file or actual help differs')
    (qa / 'focus-stack-help.txt').write_text(pinned.help_text, encoding='utf-8')
    release = history.parent / 'production-native-v11-20261202/release/bin/pollen-edf-native.exe'
    native = NativeEngine(release).validate_environment()
    expect = read_json(REPO / 'docs/reports/production-native-v11/assets/engine-lock.json')['binary']
    if native.dll_sha256 != expect['dll_sha256'] or native.exe_sha256 != expect['exe_sha256']:
        raise ValueError('RC07-native production baseline changed')
    structure = StructureEngine().validate_environment()
    lock = read_json(root / 'freeze.json')
    if structure.identity_sha256 != lock['engine']['identity_sha256']:
        raise ValueError('The workbench uses a different V1.2 executable')
    base = dict(focus_stack={'version': pinned.version, 'commit': past['commit'], 'binary_sha256': pinned.binary_sha256,
                             'source_sha256': sha256(source), 'options': options,
                             'help_sha256': hashlib.sha256(pinned.help_text.encode()).hexdigest()},
                rc07_native=native.record(), v12=structure.record())
    write_json(qa / 'verification.json', base)
    args = ['-m', 'pollen_edf', 'fuse', '--input', history / 'inputs/dev.json', '--view', '20250423_000246_v008',
            '--preset', STRUCTURE_PRESET, '--structure-config', root / 'frozen-v12.yaml']
    if not (qa / 'lab' / 'completed.json').is_file():
        lab = qa / 'lab'
        if not list(lab.glob('experiment_*/manifest.json')):
            command([*args, '--output', lab, '--intermediate'], qa / 'lab.txt')
        result = manifest(lab)
        expected = read_json(root / 'regression/20250423_000246_v008' / lock['options']['method'] / 'run.json')
        if result['status'] != 'success' or result['files']['fused.png']['sha256'] != expected['sha256']:
            raise ValueError('V1.2 workbench output differs from the frozen trial')
        write_json(lab / 'completed.json', result)
    base['cli'] = read_json(qa / 'lab/completed.json')
    if helicon:
        fallback = qa / 'fallback.yaml'
        fallback.write_text(json.dumps({'helicon_fallback': str(helicon)}), encoding='utf-8')
        if not list((qa / 'fallback').glob('experiment_*/manifest.json')):
            command([*args, '--config', fallback, '--timeout', '0.001', '--output', qa / 'fallback'],
                    qa / 'fallback.txt', expected=1)
        result = manifest(qa / 'fallback')
        if result['status'] != 'timed_out' or (result.get('fallback') or {}).get('status') != 'success':
            raise ValueError('Expected a verified Helicon B fallback after the forced timeout')
        base['forced_timeout'] = result
    write_json(qa / 'verification.json', base)
    base['pytest'] = command(['-m', 'pytest', '-q'], qa / 'pytest.txt')
    base['pytest_pinned'] = command(['-m', 'pytest', '-q', '-m', 'native'], qa / 'pytest-pinned.txt')
    write_json(qa / 'verification.json', base)
    print((qa / 'pytest.txt').read_text(encoding='utf-8'), end='', flush=True)
    print((qa / 'pytest-pinned.txt').read_text(encoding='utf-8'), end='', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--history', type=Path, default=Path('artifacts/production-rc-20261201'))
    parser.add_argument('--helicon', type=Path)
    args = parser.parse_args()
    run(args.output.resolve(), args.history.resolve(), args.helicon.resolve(strict=True) if args.helicon else None)


if __name__ == '__main__':
    main()
