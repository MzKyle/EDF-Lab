"""Local frequency and depth refinements of the Brightfield camera-domain result."""
from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np

from .deconvolution import luma
from .detail_hybrid import HybridWeights
from .detail_preserve import DetailOptions, responses
from .evaluation import ROI
from .focus_native import focus_peaks, gaussian
from .pollen_algorithm import _gaussian_pyramid
from .rc_focus import LocalFocus, local_focus, padded, slices


@dataclass
class Refinement:
    color: np.ndarray
    maps: dict[str, np.ndarray]
    stage: dict


def _plane(array: np.ndarray, labels: np.ndarray) -> np.ndarray:
    return np.take_along_axis(array, labels[None], axis=0)[0]


def _normalize(weights: np.ndarray) -> np.ndarray:
    total = weights.sum(axis=0, dtype=np.float32)
    return np.divide(weights, total, out=weights, where=total > 0)


def _power_weights(window, local: LocalFocus, count: int, options) -> tuple[np.ndarray, np.ndarray]:
    agreement = np.clip((3 - np.abs(local.winner - window.label)) / 2, 0, 1).astype(np.float32)
    trust = local.reliability * agreement
    if options.endpoint_guard:
        label = window.label.astype(np.int32)
        support = np.minimum.reduce([label, count - 1 - label, local.winner, count - 1 - local.winner])
        trust *= np.clip((support - options.endpoint_guard + 1) / 2, 0, 1)
    enabled = local.active & (trust >= options.minimum_trust)
    base = np.stack([window.weight(i) for i in range(count)])
    if options.compact_fixed_weights and not options.adaptive_power:
        # Both numerator and denominator need only be recomputed at changed pixels.
        target = base.copy()
        selected = np.power(base[:, enabled], np.float32(options.power))
        target[:, enabled] = _normalize(selected)
        return base, target
    if options.adaptive_power:
        p = 1 + (options.power - 1) * gaussian(trust, 1.0) * (agreement > 0)
    else:
        p = np.float32(options.power)
    p = np.where(enabled, p, np.float32(1))
    target = _normalize(np.power(base, p))
    np.copyto(target, base, where=p[None] == 1)
    return base, target


def _patch_weights(window, local: LocalFocus, count: int, side: int,
                   guide: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Overlap half-stride centred patches and veto proposals across local edges."""
    step = side // 2
    h, w = guide.shape
    rows, cols = np.mgrid[:h, :w].astype(np.float32) / step
    guide_smooth = gaussian(guide, 1.0)
    anchor_guide = cv2.remap(guide_smooth[::step, ::step].copy(), cols, rows, cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_REPLICATE)
    travel = np.exp(-np.abs(guide_smooth - anchor_guide) / 12)
    anchor_scores = np.stack([cv2.boxFilter(plane, -1, (side, side))[::step, ::step]
                              for plane in local.scores])
    peak = anchor_scores.max(axis=0)
    proposal = np.maximum(anchor_scores - 0.76 * peak, 0)
    _normalize(proposal)
    target = np.empty_like(local.scores)
    for i, plane in enumerate(proposal):
        support = np.clip(local.scores[i] / np.maximum(0.72 * local.peak, 1e-6), 0, 1)
        target[i] = support * cv2.remap(plane, cols, rows, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    base = np.stack([window.weight(i) for i in range(count)])
    has_proposal = target.max(axis=0) > 0
    _normalize(target)
    mix = travel * local.reliability * has_proposal
    return base, base + mix * (target - base)


def _fine_delta(load, roi: ROI, change: np.ndarray) -> np.ndarray:
    """Reconstruct Laplacian levels 0 and 1 with the actual weight differences."""
    first = np.zeros((roi.height, roi.width, 3), np.float32)
    second = np.zeros(((roi.height + 1) // 2, (roi.width + 1) // 2, 3), np.float32)
    for i, weight in enumerate(change):
        if not np.any(weight):
            continue
        g0, g1, g2 = _gaussian_pyramid(load(i)[slices(roi)].astype(np.float32), 2)
        first += (g0 - cv2.pyrUp(g1, dstsize=g0.shape[1::-1])) * weight[..., None]
        second += (g1 - cv2.pyrUp(g2, dstsize=g1.shape[1::-1])) * cv2.pyrDown(weight)[..., None]
    return first + cv2.pyrUp(second, dstsize=first.shape[1::-1])


def _inject(load, roi: ROI, base: np.ndarray, local: LocalFocus, options) -> tuple[np.ndarray, np.ndarray]:
    guide = luma(base)
    fine = gaussian(guide, 0.58) - gaussian(guide, 1.38)
    broad = gaussian(guide, 2.45)
    target = np.zeros_like(fine)
    locally_supported = np.zeros_like(fine)
    footprint = np.ones((5, 5), np.uint8)
    lows, highs = guide.copy(), guide.copy()
    for i in np.unique(local.winner[local.reliability >= options.minimum_trust]):
        support = local.winner == i
        source = luma(load(int(i))[slices(roi)].astype(np.float32))
        raw = gaussian(source, 0.58) - gaussian(source, 1.38)
        raw_broad = gaussian(source, 2.45)
        # The DC match is a local offset and therefore contributes no band-pass signal.
        offset = gaussian(guide - source, 8.0)
        structural_error = np.abs(raw_broad + offset - broad)
        covariance = gaussian(raw * fine, 2.1)
        energy = gaussian(raw * raw, 2.1) * gaussian(fine * fine, 2.1)
        sign = covariance / np.sqrt(np.maximum(energy, 1e-6))
        trust = np.clip((sign - 0.12) / 0.55, 0, 1) * np.clip((10 - structural_error) / 8, 0, 1)
        trust *= (source > 2) & (source < options.near_white)
        target[support] = raw[support]
        locally_supported[support] = trust[support]
        lows[support] = cv2.erode(source, footprint)[support] + offset[support] - options.noise
        highs[support] = cv2.dilate(source, footprint)[support] + offset[support] + options.noise
    mix = options.inject_alpha * locally_supported * local.reliability
    mix[local.reliability < options.minimum_trust] = 0
    change = mix * (target - fine)
    low = np.minimum(0, lows - guide)
    high = np.maximum(0, highs - guide)
    change = np.clip(change, np.maximum(low, -options.inject_limit), np.minimum(high, options.inject_limit))
    return np.clip(change, -base.min(axis=2), 255 - base.max(axis=2)), mix


def _depth_labels(local: LocalFocus, guide: np.ndarray, penalty: float, sweeps: int) -> np.ndarray:
    h, w = guide.shape
    labels = local.winner.copy()
    parity = (np.arange(h)[:, None] + np.arange(w)) & 1
    neighbours = (np.s_[:h, 1:w+1], np.s_[1:h+1, :w], np.s_[1:h+1, 2:w+2], np.s_[2:h+2, 1:w+1])
    pad_guide = np.pad(guide, 1, mode="edge")
    edge = [penalty * np.exp(-np.abs(pad_guide[at] - guide) / 12) for at in neighbours]

    def cost(candidate, adjacent):
        evidence = _plane(local.scores, candidate)
        result = 1 - evidence / np.maximum(local.peak, 1e-6)
        for influence, neighbor in zip(edge, adjacent):
            result += influence * np.minimum(np.abs(neighbor - candidate) * 0.5, 1)
        return result

    for _ in range(sweeps):
        for turn in (0, 1):
            pad = np.pad(labels, 1, mode="edge")
            adjacent = [pad[at] for at in neighbours]
            optimum = cost(labels, adjacent)
            can_change = local.active & (parity == turn) & (local.reliability > 0)
            for proposal in adjacent:
                merit = cost(proposal, adjacent)
                accept = can_change & (_plane(local.scores, proposal) > 0) & (merit < optimum - 1e-6)
                labels[accept] = proposal[accept]
                optimum[accept] = merit[accept]
    return labels


def _pick_pixels(load, roi: ROI, base: np.ndarray, labels: np.ndarray, local: LocalFocus,
                 trust: float) -> tuple[np.ndarray, np.ndarray]:
    supported = (local.reliability >= trust) & (_plane(local.scores, labels) >= 0.75 * local.peak)
    # A one-pixel transition on each side of a genuine axial jump.
    floating = labels.astype(np.float32)
    kernel = np.ones((3, 3), np.uint8)
    jump = cv2.dilate(floating, kernel) - cv2.erode(floating, kernel) > 2
    mix = supported.astype(np.float32) * np.where(jump, 0.48, 1)
    out = base.copy()
    for i in np.unique(labels[supported]):
        where = supported & (labels == i)
        source = load(int(i))[slices(roi)]
        out[where] += mix[where, None] * (source[where] - base[where])
    return out, mix


def _reversal(load, prior, roi: ROI, base: np.ndarray, count: int,
              options) -> tuple[np.ndarray, dict, int]:
    scan = prior.scan
    white = scan.at(scan.white, roi)
    dark = scan.at(scan.dark, roi)
    possible = (white >= options.near_white) & (dark <= options.reversal_dark)
    if not possible.any() or count < 3:
        return base, {}, 0
    x, y, w, h = cv2.boundingRect(possible.astype(np.uint8))
    work = padded(ROI(x, y, w, h), (roi.width, roi.height), 44, grid=1)
    view = ROI(roi.x + work.x, roi.y + work.y, work.width, work.height)
    at = slices(work)
    frames = np.stack([load(i)[slices(view)] for i in range(count)])
    settings = DetailOptions(operator="sml", reliability="reversal", near_white=options.near_white,
                             glare_contrast=options.reversal_contrast, glare_mix=options.reversal_mix,
                             detail_mix=0)
    data = responses(frames, settings)
    if float(data.reversal.max()) < options.reversal_threshold:
        return base, {"reversal-evidence": (at, data.reversal)}, work.width * work.height * count
    peaks = focus_peaks(data.score, options.noise, width=False)
    hybrid = HybridWeights(prior.at(view), data, peaks, settings)
    dark_total = np.zeros_like(base[at])
    for i, frame in enumerate(frames):
        dark_total += frame * hybrid.dark_weights[i][..., None]
    local = base[at]
    dark_total = np.divide(dark_total, hybrid.dark_sum[..., None], out=local.copy(),
                           where=hybrid.dark_sum[..., None] > 1e-6)
    delta = dark_total - local
    sign = luma(delta)
    guide = gaussian(luma(local), 1.0)
    magnitude = np.abs(cv2.Sobel(guide, -1, 1, 0, scale=0.125)) + np.abs(cv2.Sobel(guide, -1, 0, 1, scale=0.125))
    border = (magnitude > options.reversal_edge) & (data.reversal < 0.15)
    support = ((data.reversal >= options.reversal_threshold) & (sign < -3) & ~border).astype(np.uint8)
    strength = hybrid.glare
    high_support = support
    mid_support = cv2.erode(support, np.ones((3, 3), np.uint8))
    low_support = cv2.erode(support, np.ones((5, 5), np.uint8))
    if not options.reversal_low:
        low_support.fill(0)
    def taper(mask, width):
        inside = np.clip(cv2.distanceTransform(mask, cv2.DIST_L2, 3) / width, 0, 1)
        if width > 2:
            inside = inside**2 * (3 - 2 * inside)
        return strength * mask * inside

    high = taper(high_support, 2)
    mid = taper(mid_support, max(2, options.reversal_feather * 0.5))
    low = taper(low_support, options.reversal_feather)
    med, slow = gaussian(delta, 1.2), gaussian(delta, 3.2)
    out = base.copy()
    out[at] += ((delta - med) * high[..., None] + (med - slow) * mid[..., None]
                + slow * low[..., None])
    maps = {"reversal-evidence": (at, data.reversal), "reversal-high": (at, high),
            "reversal-mid": (at, mid), "reversal-low": (at, low)}
    return out, maps, work.width * work.height * count


def refine(load, prior, base: np.ndarray, roi: ROI, core: ROI, count: int, options,
           *, diagnostics: bool, local: LocalFocus | None = None) -> Refinement:
    """Apply all enabled changes once, on a padded camera region with a fixed grid."""
    work = base.astype(np.float32)
    window = prior.at(roi)
    started = perf_counter()
    mode = options.mode
    uses_detail = mode != "base" and (mode != "power" or options.power > 1)
    if local is None and uses_detail:
        local = local_focus(load, prior, window, roi, count, options)
    analysis_seconds = perf_counter() - started
    start = perf_counter()
    weight_seconds = 0.0
    strongest = window.label
    support = np.zeros(work.shape[:2], np.float32)
    if local is not None and uses_detail:
        if mode in {"power", "patch"}:
            before, weights = (_power_weights(window, local, count, options) if mode == "power" else
                               _patch_weights(window, local, count, options.patch_size, luma(work)))
            delta_weights = weights - before
            support = np.clip(np.sum(np.abs(delta_weights), axis=0) * 0.5, 0, 1)
            if diagnostics:
                strongest = weights.argmax(axis=0)
            weight_seconds = perf_counter() - start
            work += _fine_delta(load, roi, delta_weights)
        elif mode == "inject":
            strongest = local.winner
            delta, support = _inject(load, roi, work, local, options)
            work += delta[..., None]
        elif mode == "labels":
            strongest = _depth_labels(local, luma(work), options.depth_penalty, options.depth_sweeps)
            weight_seconds = perf_counter() - start
            work, support = _pick_pixels(load, roi, work, strongest, local, options.minimum_trust)
    fusion_seconds = perf_counter() - start - weight_seconds
    start = perf_counter()
    optical = {}
    reversal_pixels = 0
    if options.reversal:
        work, optical, reversal_pixels = _reversal(load, prior, roi, work, count, options)
    reversal_seconds = perf_counter() - start
    at = slices(core)
    maps = {}
    if diagnostics:
        maps.update({"focus-index": (window.label[at] + 1).astype(np.uint16),
                     "focus-confidence": np.uint8(np.rint(window.confidence[at] * 255)),
                     "detail-source": (strongest[at] + 1).astype(np.uint16),
                     "detail-weight": np.uint8(np.rint(support[at] * 255)),
                     "native-support": np.uint8(local.active[at]) * 255 if local else np.zeros(support[at].shape, np.uint8)})
        for name in ("reversal-evidence", "reversal-high", "reversal-mid", "reversal-low"):
            plane = np.zeros(work.shape[:2], np.float32)
            if name in optical:
                target, values = optical[name]
                plane[target] = values
            value = np.clip(plane[at], 0, 1)
            maps[name] = np.uint8(np.where(value > 0, np.maximum(1, np.rint(value * 255)), 0))
    pixels = int(np.count_nonzero(local.active[at])) if uses_detail and local is not None else 0
    walls = {"local_analysis_seconds": analysis_seconds, "weight_seconds": weight_seconds,
             "local_fusion_seconds": fusion_seconds, "reversal_seconds": reversal_seconds,
             "eligible_native_pixels": pixels, "modified_detail_pixels": int(np.count_nonzero(support[at])),
             "native_scored_pixel_planes": local.pixel_planes if uses_detail and local is not None else 0,
             "reversal_scored_pixel_planes": reversal_pixels}
    return Refinement(np.clip(np.rint(work[at]), 0, 255).astype(np.uint8), maps, walls)
