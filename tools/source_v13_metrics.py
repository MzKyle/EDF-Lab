"""Native-pixel source probes and paired structure proxies for the V1.3 study."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from detail_measure import correlation, gray
from rc_feature_dataset import _bands, _edge_stats, _profile
from structure_v12_quality import contour_events
from pollen_edf.images import read_image, sha256
from pollen_edf.pollen_worker import _load
from pollen_edf.records import read_json, write_json


RADIUS = 20
PAD = 24
RANGE = RADIUS + PAD
CORE = np.s_[PAD:-PAD, PAD:-PAD]
GRID_INNER = np.s_[PAD+3:-PAD-3, PAD+3:-PAD-3]
SIGMA = (0.58, 1.38, 2.45)
METRIC_REVISION = 2
yy, xx = np.ogrid[-RADIUS:RADIUS, -RADIUS:RADIUS]
RR = np.hypot(xx, yy)
CENTER = RR <= 4
ANNULUS = (RR >= 9) & (RR <= 14)


def cut(image, x, y, radius=RANGE):
    return image[y-radius:y+radius, x-radius:x+radius]


def decoded(stack, i):
    frame = stack.frames[i]
    return _load(frame.path, frame.expected_sha256)


def seeds(stack, acquisition):
    width, height = stack.metadata['source_size']
    center = acquisition.get('peak_global_z', len(stack.frames)//2) - 1
    indices = sorted({max(0, min(len(stack.frames)-1, center + d)) for d in (-14, -6, 0, 6, 14)})
    points = []
    for i in indices:
        image = cv2.cvtColor(decoded(stack, i), cv2.COLOR_BGR2GRAY)
        small = cv2.resize(image, None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        for zone in np.array_split(np.arange(small.shape[0]), 3):
            offset = int(zone[0])
            area = small[offset:int(zone[-1])+1]
            points_at = cv2.goodFeaturesToTrack(area, 6, .008, 54, blockSize=5)
            if points_at is not None:
                points.extend((round(float(x)/4)*8, round((float(y)+offset)/4)*8) for x, y in points_at[:, 0])
        # Isotropic peaks supply compact candidates that a strong outer wall can otherwise crowd out.
        sm = cv2.GaussianBlur(small, (9, 9), 1.4).astype(np.float32)
        dog = np.abs(sm - cv2.GaussianBlur(small, (25, 25), 3.8))
        for gy in range(3):
            for gx in range(4):
                y0, y1 = gy * dog.shape[0]//3, (gy+1)*dog.shape[0]//3
                x0, x1 = gx * dog.shape[1]//4, (gx+1)*dog.shape[1]//4
                patch = dog[y0:y1, x0:x1]
                iy, ix = np.unravel_index(patch.argmax(), patch.shape)
                points.append((round((x0 + ix)/4)*8, round((y0 + iy)/4)*8))
    points.extend((round(x/8)*8, round(y/8)*8) for x in np.linspace(width/9, width*8/9, 8)
                  for y in np.linspace(height/7, height*6/7, 6))
    selected = []
    for x, y in points:
        if not (RANGE+4 <= x < width-RANGE-4 and RANGE+4 <= y < height-RANGE-4):
            continue
        if all((x-px)**2 + (y-py)**2 >= 64**2 for px, py in selected):
            selected.append((x, y))
    return selected


def frame_crops(stack, layer, positions):
    image = decoded(stack, layer)
    return np.stack([cut(image, x, y) for x, y in positions])


def merit(bands):
    matrix = bands[:, PAD+4:-PAD-4, PAD+4:-PAD-4].reshape(len(bands), -1)
    matrix = matrix - matrix.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(matrix**2, axis=1))
    dots = np.mean(matrix[:-1]*matrix[1:], axis=1) / np.maximum(.001, rms[:-1]*rms[1:])
    shoulder = np.maximum(np.r_[dots[0], dots], np.r_[dots, dots[-1]])
    score = rms * np.clip(shoulder, 0, 1)**1.3
    return score, rms, shoulder


def characterize(patches, x, y):
    luminance = np.array([gray(p) for p in patches])
    levels = [np.array([cv2.GaussianBlur(img, (0, 0), sigma) for img in luminance]) for sigma in SIGMA]
    high, hrms, support = merit(levels[0] - levels[1])
    mid, mrms, _ = merit(levels[1] - levels[2])
    zh, zm = int(high.argmax()), int(mid.argmax())
    src = luminance[zh][CORE]
    contrast = float(np.ptp(np.percentile(src, (10, 90))))
    phase = (luminance[:, PAD:-PAD, PAD:-PAD][:, CENTER].mean(axis=1) -
             np.median(luminance[:, PAD:-PAD, PAD:-PAD][:, ANNULUS], axis=1))
    z_phase, z_bright = int(phase.argmin()), int(phase.argmax())
    dark_support = int(np.sum(phase[max(0, z_phase-2):z_phase+3] <= min(-2, .55*phase[z_phase])))
    mask = (levels[1][zh] - levels[2][zh])[CORE]
    edge = _profile(src)
    small = float(np.percentile(np.abs(mask)[RR <= 8], 92) / max(.30, np.std(mask[RR >= 11])))
    stable = high[zh] >= .25 and support[zh] >= .52
    return dict(x=x, y=y, zh=zh, zm=zm, stable=bool(stable), contrast=contrast,
                high=high.tolist(), mid=mid.tolist(), hf_rms=hrms.tolist(), mf_rms=mrms.tolist(),
                axial_correlation=support.tolist(), phase_curve=phase.tolist(), z_phase=z_phase, z_bright=z_bright,
                dark_support=dark_support, peak_at_endpoint=bool(zh < 2 or zh >= len(high)-2),
                edge_contrast=float(np.ptp(edge['source'])) if edge else 0., compactness=small,
                center_dark=float(-phase[zh]), source_strength=float(high[zh]))


def select_probes(entries):
    good = [p for p in entries if p['stable']]
    groups = (
        ('phase', 2, [p for p in good if p['dark_support'] >= 2 and p['phase_curve'][p['z_phase']] < -7
                       and p['phase_curve'][p['z_bright']] > 4 and abs(p['z_phase']-p['z_bright']) >= 3],
         lambda p: float(np.ptp(p['phase_curve']))),
        ('small', 5, [p for p in good if p['compactness'] > 2.1 and p['edge_contrast'] < 65],
         lambda p: p['compactness'] * min(p['source_strength'], 2.5)),
        ('wall-like', 3, [p for p in good if p['edge_contrast'] > 12], lambda p: p['edge_contrast']),
        ('low-contrast', 3, [p for p in good if p['contrast'] < 11], lambda p: p['source_strength']),
        ('pore-like', 2, [p for p in good if p['center_dark'] > 5 and p['compactness'] > 1.5],
         lambda p: p['center_dark'] * p['compactness']),
        ('texture', 3, good, lambda p: p['source_strength']),
        ('quiet', 2, [p for p in entries if p['contrast'] < 9], lambda p: -p['source_strength']),
    )
    results, seen = [], set()
    for kind, count, pool, score in groups:
        i = 0
        for p in sorted(pool, key=score, reverse=True):
            key = p['x'], p['y']
            if key not in seen:
                seen.add(key)
                i += 1
                results.append({**p, 'kind': kind, 'id': f'{kind}-{i:02}'})
                if i == count:
                    break
    return results


def references(stack, audit, folder):
    index = folder / 'probes.json'
    source_file = folder / 'source-patches.npz'
    if index.is_file():
        data = read_json(index)
        if data['patches_sha256'] != sha256(source_file):
            raise ValueError(f'Changed structure reference patches: {source_file}')
        return data
    folder.mkdir(parents=True, exist_ok=True)
    positions = seeds(stack, audit['acquisition'])
    with ThreadPoolExecutor(max_workers=4) as pool:
        frames = np.stack(list(pool.map(lambda i: frame_crops(stack, i, positions), range(len(stack.frames)))))
    entries = [characterize(frames[:, i], x, y) for i, (x, y) in enumerate(positions)]
    probes = select_probes(entries)
    slot = {position: i for i, position in enumerate(positions)}
    np.savez_compressed(source_file, **{p['id']: frames[:, slot[(p['x'], p['y'])]] for p in probes})
    record = dict(view=stack.id, definitions='Source-only focus peaks with adjacent-frame signed coherence; morphology unannotated.',
                  coordinate_convention='x/y are zero-based camera px; zh/zm/z_phase are 0-based ordered source slots.',
                  candidate_windows=len(positions), source_hashes=[f.expected_sha256 for f in stack.frames],
                  probes=probes, patches_sha256=sha256(source_file))
    write_json(index, record)
    return record


def reference_geometry(camera, output):
    """Estimate a comparison transform from full-frame features, then verify each crop locally."""
    scale = .5
    images = [cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), None, fx=scale, fy=scale,
                         interpolation=cv2.INTER_AREA) for image in (camera, output)]
    finder = cv2.SIFT_create(nfeatures=1800, contrastThreshold=.009)
    (first, a), (second, b) = (finder.detectAndCompute(image, None) for image in images)
    fallback = [[1., 0., (output.shape[1]-camera.shape[1])/2], [0., 1., (output.shape[0]-camera.shape[0])/2]]
    if a is not None and b is not None and len(b) >= 2:
        matches = cv2.BFMatcher().knnMatch(a, b, k=2)
        good = [row[0] for row in matches if len(row) == 2 and row[0].distance < .73 * row[1].distance]
        if len(good) >= 14:
            src = np.array([first[m.queryIdx].pt for m in good], np.float32) / scale
            dst = np.array([second[m.trainIdx].pt for m in good], np.float32) / scale
            cv2.setRNGSeed(925)
            matrix, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=3.)
            if matrix is not None:
                accepted = mask[:, 0] != 0
                if accepted.sum() >= 12 and min(np.ptp(src[accepted], axis=0)) >= 160 and (
                        .97 < np.hypot(*matrix[:, 0]) < 1.03 and abs(matrix[0, 1]) < .025):
                    return dict(matrix=matrix.tolist(), trusted=True, inliers=int(accepted.sum()),
                                camera_size=list(camera.shape[1::-1][:2]), output_size=list(output.shape[1::-1][:2]))
    return dict(matrix=fallback, trusted=False, inliers=0, camera_size=[camera.shape[1], camera.shape[0]],
                output_size=[output.shape[1], output.shape[0]])


def match_output(image, source, x, y, geometry):
    fixed = cut(image, x, y)
    if geometry is None:
        return fixed, (0, 0), None
    ox, oy = (int(round(v)) for v in np.asarray(geometry['matrix']) @ [x, y, 1])
    search = 17 if geometry['trusted'] else 48
    r = RANGE + search
    if (ox-r < 0 or oy-r < 0 or oy+r > image.shape[0] or ox+r > image.shape[1]):
        return None, None, None
    patch = cut(image, ox, oy, r)
    # Match structure lightly blurred at the same scale. Preserve native pixels when cutting the match.
    template = cv2.GaussianBlur(gray(source), (13, 13), 2.5)[CORE]
    area = cv2.GaussianBlur(gray(patch), (13, 13), 2.5)
    if template.std() < .55:
        return None, None, None
    span = r - RADIUS
    score = cv2.matchTemplate(area, template, cv2.TM_CCOEFF_NORMED)[PAD:-PAD, PAD:-PAD]
    _, peak, _, (dx, dy) = cv2.minMaxLoc(score)
    dx, dy = dx + PAD - span, dy + PAD - span
    if peak < (.72 if geometry['trusted'] else .85) or abs(dx) >= search or abs(dy) >= search:
        return None, None, float(peak)
    if not geometry['trusted']:
        at_x, at_y = dx + search, dy + search
        score[max(0, at_y-6):at_y+7, max(0, at_x-6):at_x+7] = -1
        if peak - score.max() < .06:
            return None, None, float(peak)
    return cut(image, ox+dx, oy+dy), (ox+dx-x, oy+dy-y), float(peak)


def measure_patch(sources, observation, probe, profiles=True):
    zh, zm = probe['zh'], probe['zm']
    luma = gray(observation)
    h, m = gray(sources[zh]), gray(sources[zm])
    bands = _bands(luma)
    ref = {'high': _bands(h)['high'], 'mid': _bands(m)['mid']}
    values = {}
    for key in ('high', 'mid'):
        signal, measured = ref[key][GRID_INNER], bands[key][GRID_INNER]
        corr, transfer = correlation(signal, measured)
        values.update({f'{key}_corr': corr, f'{key}_transfer': transfer, f'{key}_error': abs(transfer - 1),
                       f'{key}_rms': float(signal.std()), f'{key}_signed_agreement': float(
                           np.mean(np.sign(signal[np.abs(signal) > .3]) == np.sign(measured[np.abs(signal) > .3])))
                       if np.any(np.abs(signal) > .3) else None})
    src, out = h[CORE], luma[CORE]
    values['luma_mae'] = float(np.abs(src-out).mean())
    values['mean_luma_delta'] = float(out.mean()-src.mean())
    values['noise_rms'] = float(bands['high'][GRID_INNER].std())
    if probe['kind'] == 'phase':
        signed = float(out[CENTER].mean() - np.median(out[ANNULUS]))
        values.update(phase_response=signed, phase_error=abs(signed-probe['phase_curve'][probe['z_phase']]),
                      reversed=bool(signed > 2))
    if probe['kind'] in ('small', 'pore-like', 'wall-like', 'low-contrast'):
        a, b = ref['mid'][GRID_INNER], bands['mid'][GRID_INNER]
        sign = -1 if np.abs(a.min()) > a.max() else 1
        limit = max(.35, float(np.percentile(sign*a, 84)))
        am, bm = sign*a >= limit, sign*b >= limit
        values['shape_iou'] = float((am & bm).sum() / max(1, (am | bm).sum()))
    if profiles and probe['kind'] in ('wall-like', 'pore-like') and (profile := _profile(src)):
        values['profile'] = normal = _edge_stats(profile, out)
        baseline_events = contour_events({**normal, 'output': normal['source']})
        observed_events = contour_events(normal)
        values['normal_events'] = [max(0, a-b) for a, b in zip(observed_events, baseline_events)]
        dx = cv2.Sobel(src, -1, 1, 0, scale=.125)
        dy = cv2.Sobel(src, -1, 0, 1, scale=.125)
        mx = cv2.Sobel(out, -1, 1, 0, scale=.125)
        my = cv2.Sobel(out, -1, 0, 1, scale=.125)
        norm = dx*dx + dy*dy
        edge = norm >= max(1, float(np.percentile(norm, 88)))
        values['source_gradient_coverage'] = float(np.mean((mx*dx + my*dy)[edge] >= .5 * norm[edge]))
    return values


def evaluate(folder, probes, image_path: Path, geometry_camera: Path | None = None):
    image = read_image(image_path)
    geometry = reference_geometry(read_image(geometry_camera), image) if geometry_camera is not None else None
    results = {}
    with np.load(folder / 'source-patches.npz') as archive:
        for p in probes['probes']:
            sources = archive[p['id']]
            x, y = p['x'], p['y']
            target = sources[p['z_phase'] if p['kind'] == 'phase' else p['zh']]
            patch, shift, score = match_output(image, target, x, y, geometry)
            fixed = cut(image, x, y)
            camera = measure_patch(sources, fixed, p) if fixed.shape[:2] == (2*RANGE, 2*RANGE) else None
            if patch is None or patch.shape[:2] != (2*RANGE, 2*RANGE):
                results[p['id']] = {'matched': False, 'score': score, 'camera': camera}
            else:
                metrics = measure_patch(sources, patch, p) if shift != (0, 0) else camera
                results[p['id']] = {'matched': True, 'shift': shift, 'score': score, **metrics,
                                    **({'camera': camera} if geometry is not None else {})}
    return results, geometry
