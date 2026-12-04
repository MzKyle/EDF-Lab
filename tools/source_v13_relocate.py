"""Copy relocated source bytes into the lab and verify them against the frozen index."""
import argparse
import hashlib
from pathlib import Path

from pollen_edf.images import absolute_path, sha256
from pollen_edf.records import experiment_lock, read_json, timestamp, write_json


def restore(root, destination, pairs):
    split = root / 'audit/split-freeze.json'
    held = root / 'audit/heldout.json'
    lock = read_json(root / 'candidate-freeze.json')
    if sha256(held) != read_json(split)['datasets_sha256']['heldout']:
        raise ValueError('Frozen held-back input index changed')
    mapping = [(absolute_path(old), absolute_path(new)) for old,new in pairs]
    if any(destination.is_relative_to(path) for pair in mapping for path in pair):
        raise ValueError('Lab copies must be kept outside the original and relocated capture folders')
    recovered = {}
    statuses = {}
    payload = read_json(held)
    for f in payload['frames']:
        original = absolute_path(f['path'])
        moved = next(((old, current) for old,current in mapping if original.is_relative_to(old)), None)
        if moved is None:
            continue
        old, current = moved
        source = current / original.relative_to(old)
        copy = destination / f['xy'] / original.name
        copy.parent.mkdir(parents=True, exist_ok=True)
        raw = source.read_bytes()
        if hashlib.sha256(raw).hexdigest() != f['sha256']:
            raise ValueError(f'Recovered input does not match the frozen frame: {original}')
        if not copy.exists():
            with copy.open('xb') as writer:
                writer.write(raw)
        if sha256(copy) != f['sha256']:
            raise ValueError(f'Lab copy does not match frozen bytes: {copy}')
        statuses[f['xy']] = statuses.get(f['xy'], 0)+1
        recovered[str(original)] = dict(copy=str(copy), sha256=f['sha256'])
    if not recovered or any(value != 50 for value in statuses.values()):
        raise ValueError('Relocation must cover complete eligible stacks')
    main = 'tools/source_v13_study.py'
    write_json(root / 'input-relocation.json', dict(executed=timestamp(), original_index=str(held),
               split_freeze_sha256=sha256(split), preserved_engine_sha256=lock['engine']['identity_sha256'],
               views=statuses, frames=recovered,
               reason='Two capture folders left their original location after the audit. Copies verified against every frozen frame digest.',
               orchestration_fix=dict(file=main, previous=lock['source_sha256'][main], current=sha256(Path(main)),
                                      purpose='Log external errors and verify copied-input path overrides.')))
    print(len(recovered), 'frozen SHA-256 identities verified in', len(statuses), 'complete lab input copies')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root', type=Path)
    ap.add_argument('destination', type=Path)
    ap.add_argument('--folder', nargs=2, action='append', required=True, metavar=('ORIGINAL', 'CURRENT'))
    args = ap.parse_args()
    root, dest = args.root.resolve(), args.destination.resolve()
    with experiment_lock(root):
        restore(root, dest, args.folder)


if __name__ == '__main__':
    main()
