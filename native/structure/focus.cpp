#include "structure.hpp"

namespace pollen::structure {
namespace {

float unit(float value) { return std::clamp(value, 0.f, 1.f); }

struct Patch {
    std::array<float, 16> h{}, m{};
    float hh = 0, mm = 0;
    float center = 0, near = 0, surround = 0;
};

// Signed differences of a center sample and two symmetric spatial lowpasses.
// Pool both polarities across the patch before comparing gradient structure.
Patch sample(const cv::Mat &image, cv::Point a, int radius, bool details) {
    const bool interior = a.x >= 10 && a.y >= 10 && a.x + 10 < image.cols && a.y + 10 < image.rows;
    const auto at = [&](int x, int y) {
        if (interior)
            return float(image.ptr<uchar>(a.y + y)[a.x + x]);
        return float(image.ptr<uchar>(std::clamp(a.y + y, 0, image.rows - 1))[
            std::clamp(a.x + x, 0, image.cols - 1)]);
    };
    const auto cross = [&](int x, int y, int d) {
        return .25f * (at(x - d, y) + at(x + d, y) + at(x, y - d) + at(x, y + d));
    };
    Patch p;
    p.center = .4f * at(0, 0) + .6f * cross(0, 0, 2);
    p.near = cross(0, 0, 5);
    p.surround = .5f * cross(0, 0, radius) + .125f *
        (at(-radius, -radius) + at(radius, -radius) + at(-radius, radius) + at(radius, radius));
    if (details) {
        int j = 0;
        for (int y = -6; y <= 6; y += 4) {
            for (int x = -6; x <= 6; x += 4) {
                const float value = at(x, y), fine = .6f * value + .4f * cross(x, y, 1);
                const float middle = .35f * value + .65f * cross(x, y, 2);
                const float broad = .2f * middle + .8f * cross(x, y, 4);
                p.h[j] = fine - middle;
                p.m[j] = middle - broad;
                p.hh += p.h[j] * p.h[j];
                p.mm += p.m[j] * p.m[j];
                ++j;
            }
        }
    }
    return p;
}

struct Merit {
    float regular = 0, high = 0, mid = 0, bright = 0, dark = 0;
};

Merit evaluate(const Patch &p, const Patch &ref, bool details) {
    Merit m;
    // Positive and negative branches use the same contrast normalization;
    // neither branch gets a score merely from its absolute brightness.
    const float background = 12.f + .14f * p.surround;
    const float wide = p.center - p.surround, narrow = p.center - p.near;
    m.bright = std::max(0.f, wide) / background;
    m.dark = std::max(0.f, -wide) / background * unit((-narrow + 3.f) / 14.f);
    if (!details)
        return m;

    const float rms_h = std::sqrt(p.hh / 16), rms_m = std::sqrt(p.mm / 16);
    m.regular = (rms_m + .65f * rms_h) / background;
    float cross_h = 0, cross_m = 0;
    for (size_t j = 0; j < p.h.size(); ++j) {
        cross_h += p.h[j] * ref.h[j];
        cross_m += p.m[j] * ref.m[j];
    }
    const float corr_h = cross_h / std::sqrt(std::max(1.f, p.hh * ref.hh));
    const float corr_m = cross_m / std::sqrt(std::max(1.f, p.mm * ref.mm));
    const float gain_h = std::sqrt(p.hh / std::max(4.f, ref.hh));
    const float gain_m = std::sqrt(p.mm / std::max(9.f, ref.mm));
    const float usable = unit((p.center - 4) / 12) * unit((250 - p.center) / 13);
    // Reject phase changes, shifted edges and low-support responses before
    // considering amplitude. The two bands retain independent axial peaks.
    const float agreement = unit((corr_m - .37f) / .52f);
    m.high = std::min(unit((corr_h - .28f) / .61f), agreement) * usable *
        unit((gain_h - 1.01f) / .39f) * unit((5.2f - gain_h) / 1.2f) * unit((rms_h - .26f) / .55f);
    m.mid = std::min(unit((corr_h - .30f) / .58f), agreement) * usable *
        unit((gain_m - 1.03f) / .39f) * unit((4.1f - gain_m) / .95f) * unit((rms_m - .48f) / .84f);
    return m;
}

void rank(Candidate &best, int z, float prev, float value, float next, float floor, bool edge = false) {
    if (value < floor || value <= prev || value < next)
        return;
    // Require actual shoulder evidence. Endpoints are recorded by the
    // conventional branch and are never promoted as replacement texture.
    const float shoulder = edge ? std::max(prev, next) : std::min(prev, next);
    const float trust = unit(shoulder / std::max(value, 1e-6f));
    const float merit = value * (.55f + .45f * trust);
    if (merit > best.strength)
        best = {z, merit, trust};
}

} // namespace

Evidence analyze(const std::vector<Plane> &stack, const cv::Mat &base, const Coarse &coarse,
                 cv::Point a, Stats &stats, bool phase) {
    ++stats.anchors;
    const Patch ref = sample(base, a, 9, true);
    const int sy = a.y * coarse.grid.height / coarse.full.height;
    const int sx = a.x * coarse.grid.width / coarse.full.width;
    const int primary = coarse.labels.ptr<uint16_t>(sy)[sx];
    const int secondary = coarse.remote.ptr<uint16_t>(sy)[sx];
    const bool compete = coarse.credible.ptr<uchar>(sy)[sx] != 0;
    const bool uncertain = coarse.confidence.ptr<float>(sy)[sx] < .46f || ref.hh < 32.f;
    const int n = int(stack.size());
    const bool texture = ref.hh >= 1.05f && ref.mm >= 3.1f;
    const bool phase_scan = phase && ref.center >= 142.f && n >= 9;
    Evidence e;
    if (!texture && !phase_scan)
        return e;

    Merit previous, current;
    const auto measure = [&](int i) {
        const bool local = texture &&
            (uncertain || std::abs(i - primary) <= 5 || (compete && std::abs(i - secondary) <= 3));
        if (!local && !phase_scan)
            return Merit{};
        ++stats.tested_planes;
        const Patch p = sample(stack[i].gray, a, 9, local);
        Merit m = evaluate(p, ref, local);
        if (!phase_scan) {
            m.bright = m.dark = 0;
        } else {
            m.bright *= unit((p.center - 224.f) / 20.f);
            m.dark *= unit((ref.center - p.center - 19.f) / 43.f);
        }
        return m;
    };
    current = measure(0);
    // Three axial observations, with saturation and truncated peaks kept
    // visible as evidence. No score volume and no fixed peak separation.
    for (int z = 0; z < n; ++z) {
        const Merit next = z + 1 < n ? measure(z + 1) : Merit{};
        const bool edge = z == 0 || z + 1 == n;
        rank(e.conventional, z, previous.regular, current.regular, next.regular, .02f, edge);
        // A clipped bright phase can have steep falloff on one side. Its
        // opposite phase must still pass the two-sided test below.
        rank(e.bright, z, previous.bright, current.bright, next.bright, .10f, true);
        if (z >= 2 && z + 2 < n) {
            rank(e.high, z, previous.high, current.high, next.high, .035f);
            rank(e.mid, z, previous.mid, current.mid, next.mid, .051f);
            rank(e.dark, z, previous.dark, current.dark, next.dark, .18f);
        }
        previous = current;
        current = next;
    }
    const auto near_endpoint = [n](int i) { return i >= 0 && (i < 2 || i >= n - 2); };
    e.endpoint = near_endpoint(primary) || near_endpoint(e.conventional.layer);
    if (e.endpoint) {
        ++stats.endpoint_anchors;
        e.high = e.mid = {};
    }
    if (e.bright.layer >= 0 && e.dark.layer >= 0 && !near_endpoint(e.bright.layer) &&
        std::abs(e.bright.layer - e.dark.layer) >= 3 && e.bright.trust >= .30f && e.dark.trust >= .30f) {
        e.phase_risk = unit(e.bright.strength / .30f) * unit(e.dark.strength / .42f) *
            unit((e.dark.trust - .18f) / .44f);
    }
    return e;
}

} // namespace pollen::structure
