"""Bounded in-view tile scheduling for the frozen native fusion operator."""
from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from time import perf_counter

import numpy as np

from .detail_preserve import assemble_tile, responses, tile_regions


def fuse_parallel(load, size, dtype, options, checkpoint, *, diagnostics, legacy, workers, transformer=None):
    """Keep at most one tile per worker resident and write completed cores in grid order."""
    begin = perf_counter()
    w, h = size
    color = np.empty((h, w, 3), dtype)
    maps = {}
    halo, grid = options.halo(), 2**options.levels
    stages = {"tile_size": options.tile_size, "halo_px": halo, "grid_px": grid, "tile_workers": workers,
              "tiles": 0, "tile_read_seconds": 0.0, "tile_bytes_read": 0, "score_scale": 1}
    if legacy:
        stages["brightfield_prior_score_scale"] = legacy.score_scale

    def render(core, outer):
        start = perf_counter()
        frames = load(outer)
        read_s = perf_counter() - start
        analyze = frames if frames.dtype == np.uint8 else frames.astype(np.float32) * (255 / 65535)
        selected = responses(analyze, options, optical=diagnostics)
        transform = transformer(outer) if transformer else None
        image, markers, _ = assemble_tile(frames, selected, options, diagnostics=diagnostics,
                                          prior=legacy.at(outer) if legacy else None, transform=transform)
        y, x = core.y - outer.y, core.x - outer.x
        at = np.s_[y:y+core.height, x:x+core.width]
        return core, image[at].copy(), {k: v[at].copy() for k, v in markers.items()}, read_s, frames.nbytes

    def collect(job):
        core, patch, markers, read_s, read_bytes = job.result()
        checkpoint(f"native tile x={core.x} y={core.y} ({core.width}x{core.height})")
        area = np.s_[core.y:core.y+core.height, core.x:core.x+core.width]
        color[area] = patch
        for name, marker in markers.items():
            if name not in maps:
                maps[name] = np.empty((h, w), marker.dtype)
            maps[name][area] = marker
        stages["tiles"] += 1
        stages["tile_read_seconds"] += read_s
        stages["tile_bytes_read"] += read_bytes

    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="native-tile") as pool:
        pending = deque()
        for core, outer in tile_regions(size, options.tile_size, halo, grid):
            if len(pending) >= workers:
                collect(pending.popleft())
            pending.append(pool.submit(render, core, outer))
        while pending:
            collect(pending.popleft())
    stages["compute_seconds"] = perf_counter() - begin
    return color, maps, stages
