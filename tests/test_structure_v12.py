from dataclasses import replace
import os
from threading import Event

import pytest

from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import trials_for
from pollen_edf.images import sha256
from pollen_edf.records import read_json
from pollen_edf.structure_engine import (STRUCTURE_BACKEND, STRUCTURE_PRESET, StructureEngine, StructureOptions,
                                         structure_config)
from pollen_edf.synthetic import generate


def test_structure_preset_and_config(tmp_path):
    conf = tmp_path / 'experiment.yaml'
    conf.write_text('method: phase-soft\nthreads: 4\nintermediate: true\n', encoding='utf-8')
    trial, = trials_for([STRUCTURE_PRESET], overrides=structure_config(conf))
    assert trial.backend == STRUCTURE_BACKEND
    assert trial.options.method == 'phase-soft'
    assert 'structure-low-weight.png' in trial.options.output_names()
    conf.write_text('method: DM04\n', encoding='utf-8')
    with pytest.raises(ValueError):
        structure_config(conf)


@pytest.mark.native_v12
def test_structure_release_odd_size_determinism_and_failed_paths(tmp_path):
    engine = StructureEngine()
    if os.name != 'nt' or not engine.executable.is_file():
        pytest.skip('Build pollen-edf-structure Windows Release to run this integration test.')
    data = generate(tmp_path / 'SYNTHETIC 粉', width=195, height=137, views=1, layers=13)
    stack, = load_dataset(data / 'dataset.json').stacks
    paths = tuple(f.path for f in stack.frames)
    hashes = tuple(sha256(p) for p in paths)
    opt = StructureOptions(method='phase', threads=1, tile_size=128, intermediate=True)
    request = FusionRequest(paths, tmp_path / 'first', opt, 30, Event(), None, hashes)
    first = engine.fuse(request)
    assert first.status == 'success', first.diagnostic
    assert first.depth.name == 'focus-index.png'
    assert first.confidence.name == 'focus-confidence.png'
    another = engine.fuse(replace(request, output_dir=tmp_path / 'other',
                                  options=replace(opt, threads=4, tile_size=320)))
    assert another.status == 'success', another.diagnostic
    assert set(another.files) == set(opt.output_names())
    assert {k: v for k, v in first.files.items() if k.endswith('.png')} == {
        k: v for k, v in another.files.items() if k.endswith('.png')}
    stages = read_json(request.output_dir / 'stages.json')
    assert stages['source_size'] == [195, 137] and not stages['opencl']
    assert stages['structure']['tile_anchor_visits'] > 0
    assert engine.fuse(replace(request, output_dir=tmp_path / 'hash',
                               input_hashes=(*hashes[:-1], '0' * 64))).status == 'failed'
    assert engine.fuse(replace(request, output_dir=tmp_path / 'timeout', timeout_s=1e-6)).status == 'timed_out'
    stop = Event()
    stop.set()
    assert engine.fuse(replace(request, output_dir=tmp_path / 'cancel', cancel=stop)).status == 'cancelled'
