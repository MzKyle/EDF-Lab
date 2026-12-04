from dataclasses import replace
import os
from threading import Event

import pytest

from pollen_edf.dataset import load_dataset
from pollen_edf.engine import FusionRequest
from pollen_edf.experiments import trials_for
from pollen_edf.images import sha256
from pollen_edf.records import read_json
from pollen_edf.source_engine import SOURCE_BACKEND, SOURCE_PRESET, SourceEngine, SourceOptions, source_config
from pollen_edf.synthetic import generate


def test_source_preset_and_yaml(tmp_path):
    config = tmp_path / 'source.yaml'
    config.write_text('top_k: 9\npower: 6\nindependent: false', encoding='utf-8')
    trial, = trials_for([SOURCE_PRESET], overrides=source_config(config))
    assert trial.backend == SOURCE_BACKEND
    assert trial.options.top_k == 9 and trial.options.power == 6 and not trial.options.independent
    for bad in ('top_k: 4', 'power: true', 'guard: 1', 'unknown: 1'):
        config.write_text(bad, encoding='utf-8')
        with pytest.raises(ValueError):
            source_config(config)


@pytest.mark.native_v13
def test_source_output_maps_and_parity(tmp_path):
    engine = SourceEngine()
    if os.name != 'nt' or not engine.executable.is_file():
        pytest.skip('Build pollen-edf-source Windows Release for this integration test.')
    data = generate(tmp_path / 'SYNTHETIC_V13', width=195, height=137, views=1, layers=13)
    stack, = load_dataset(data / 'dataset.json').stacks
    paths = tuple(f.path for f in stack.frames)
    hashes = tuple(sha256(path) for path in paths)
    options = SourceOptions(threads=1, tile_size=128, top_k=7, intermediate=True,
                            verify_bands=True, recover_phase=True)
    request = FusionRequest(paths, tmp_path / 'first', options, 30, Event(), None, hashes)
    first = engine.fuse(request)
    assert first.status == 'success', first.diagnostic
    assert first.depth.name == 'focus-index.png' and first.confidence.name == 'focus-confidence.png'
    packed = first.files['v13-high-weights.png']
    assert packed['width'] == 13 and packed['height'] == 63
    assert first.files['v13-phase-layer.png']['height'] == 9
    assert set(first.files) == set(options.output_names())
    different_tiles = engine.fuse(replace(request, output_dir=tmp_path / 'tiles',
                                         options=replace(options, threads=4, tile_size=320)))
    assert different_tiles.status == 'success', different_tiles.diagnostic
    assert all(first.files[k] == different_tiles.files[k] for k in first.files if k.endswith('.png'))
    no_maps = engine.fuse(replace(request, output_dir=tmp_path / 'without-maps',
                                  options=replace(options, intermediate=False)))
    assert no_maps.status == 'success', no_maps.diagnostic
    assert no_maps.files['fused.png'] == first.files['fused.png']
    stats = read_json(request.output_dir / 'stages.json')
    assert stats['source_size'] == [195, 137] and not stats['opencl']
    assert stats['source_guided']['tested_planes'] > 0
    failed = engine.fuse(replace(request, output_dir=tmp_path / 'bad-hash',
                                 input_hashes=(*hashes[:-1], '0' * 64)))
    assert failed.status == 'failed' and failed.output is None
