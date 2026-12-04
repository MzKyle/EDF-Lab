#include "structure.hpp"
#include "../src/workers.hpp"
#include <opencv2/imgproc.hpp>

namespace pollen::structure {

namespace {
constexpr std::array<const char *, 5> names = {"detail", "bands", "phase-fine", "phase", "phase-soft"};
float unit(float value) { return std::clamp(value, 0.f, 1.f); }

float luma(const cv::Vec3f &color) { return color[0] * .114f + color[1] * .587f + color[2] * .299f; }

float taper(int distance) {
    const float v = 1.f - float(std::abs(distance)) / spacing;
    return v * v * (3.f - 2.f * v);
}

struct Bands {
    cv::Mat image, fine, middle, low;
    void prepare(const cv::Mat &color, cv::Rect patch, bool fine_band) {
        color(patch).convertTo(image, CV_32F);
        if (fine_band)
            cv::GaussianBlur(image, fine, {5, 5}, .58);
        cv::GaussianBlur(image, middle, {11, 11}, 1.38);
        cv::GaussianBlur(image, low, {17, 17}, 2.45);
    }
};

struct Agreement {
    float trust = 0, loss = 0;
};

Agreement aligned_band(const Bands &base, const Bands &source, cv::Rect support, bool high) {
    const auto &av = high ? base.fine : base.middle, &al = high ? base.middle : base.low;
    const auto &bv = high ? source.fine : source.middle, &bl = high ? source.middle : source.low;
    float aa = 0, ab = 0, bb = 0;
    for (int y = support.y; y < support.br().y; ++y) {
        for (int x = support.x; x < support.br().x; ++x) {
            const float a = luma(av.ptr<cv::Vec3f>(y)[x] - al.ptr<cv::Vec3f>(y)[x]);
            const float b = luma(bv.ptr<cv::Vec3f>(y)[x] - bl.ptr<cv::Vec3f>(y)[x]);
            aa += a * a;
            bb += b * b;
            ab += a * b;
        }
    }
    const float cosine = ab / std::sqrt(std::max(aa * bb, .001f));
    const float minimum = high ? .76f : .87f;
    return {unit((cosine - minimum) / (1.f - minimum)), unit(1.f - ab / std::max(bb, .001f))};
}

float gradient_agreement(const cv::Mat &ref, const cv::Mat &other, cv::Point p) {
    float aa = 0, ab = 0, bb = 0;
    const auto difference = [&](const cv::Mat &image, int x, int y, int dx, int dy) {
        const auto read = [&](int px, int py) {
            return int(image.ptr<uchar>(std::clamp(py, 0, image.rows - 1))[std::clamp(px, 0, image.cols - 1)]);
        };
        return float(read(x + dx, y + dy) - read(x - dx, y - dy));
    };
    for (int y = p.y - 6; y <= p.y + 6; y += 3) {
        for (int x = p.x - 6; x <= p.x + 6; x += 3) {
            for (auto direction : {cv::Point(2, 0), cv::Point(0, 2)}) {
                const float a = difference(ref, x, y, direction.x, direction.y);
                const float b = difference(other, x, y, direction.x, direction.y);
                aa += a * a;
                bb += b * b;
                ab += a * b;
            }
        }
    }
    return ab / std::sqrt(std::max(aa * bb, 1.f));
}

uint16_t index(Candidate c) { return uint16_t(c.layer + 1); }

void write_evidence(Maps &maps, cv::Rect at, const Evidence &e) {
    maps.conventional(at).setTo(index(e.conventional));
    maps.high(at).setTo(index(e.high));
    maps.mid(at).setTo(index(e.mid));
    maps.bright(at).setTo(index(e.bright));
    maps.dark(at).setTo(index(e.dark));
    maps.endpoint(at).setTo(e.endpoint ? 255 : 0);
    maps.risk(at).setTo(cvRound(255 * e.phase_risk));
}

struct RenderPatch {
    Bands base, first, second;

    void add(const std::vector<Plane> &stack, const cv::Mat &reference, cv::Rect core, cv::Point anchor,
             const Evidence &e, Method method, cv::Mat &delta, cv::Mat &slow, cv::Mat &mass, Stats &stats) {
        constexpr int reach = spacing - 1, filter = 8;
        const cv::Rect footprint(anchor.x - reach, anchor.y - reach, 2 * reach + 1, 2 * reach + 1);
        const cv::Rect pixel_area = footprint & core;
        if (pixel_area.empty())
            return;
        const cv::Rect patch = cv::Rect(footprint.x - filter, footprint.y - filter,
                                      footprint.width + 2 * filter, footprint.height + 2 * filter) &
            cv::Rect(cv::Point(), reference.size());
        bool phase = e.phase_risk >= (method == Method::phase_soft ? .47f : .34f) && !e.endpoint;
        if (phase) {
            const int z = e.dark.layer;
            const auto &gray = stack[z].gray;
            const float agree = std::min(gradient_agreement(gray, stack[z - 1].gray, anchor),
                                         gradient_agreement(gray, stack[z + 1].gray, anchor));
            if (agree < .78f) {
                ++stats.geometry_vetoes;
                phase = false;
            }
        }
        const bool use_high = e.high.strength >= .055f && e.high.trust >= .10f;
        const bool use_mid = method != Method::detail && e.mid.strength >= .066f && e.mid.trust >= .15f;
        if (!phase && !use_high && !use_mid)
            return;

        base.prepare(reference, patch, !phase && use_high);
        float high = 0, mid = 0, low = 0;
        const Bands *high_src = &first, *mid_src = &second;
        if (phase) {
            first.prepare(stack[e.dark.layer].color, patch, false);
            mid_src = &first;
            high = .73f * unit(.55f + .50f * e.phase_risk);
            mid = high;
            if (method == Method::phase || method == Method::phase_soft)
                low = (method == Method::phase ? 1.f : .76f) * unit(.55f + .50f * e.phase_risk);
            ++stats.phase_anchors;
        } else {
            const cv::Rect check = (footprint & patch) - patch.tl();
            if (use_high) {
                first.prepare(stack[e.high.layer].color, patch, true);
                const auto agreement = aligned_band(base, first, check, true);
                high = .98f * std::sqrt(agreement.trust) * unit((agreement.loss - .035f) / .11f) *
                    unit(.68f + e.high.strength);
            }
            if (use_mid) {
                if (use_high && e.high.layer == e.mid.layer)
                    mid_src = &first;
                else
                    second.prepare(stack[e.mid.layer].color, patch, false);
                const auto agreement = aligned_band(base, *mid_src, check, false);
                mid = .75f * std::sqrt(agreement.trust) * unit((agreement.loss - .055f) / .14f) *
                    unit(.68f + e.mid.strength);
            }
            if (high <= .015f && mid <= .015f) {
                ++stats.geometry_vetoes;
                return;
            }
            ++stats.detail_anchors;
        }

        for (int y = pixel_area.y; y < pixel_area.br().y; ++y) {
            auto *d = delta.ptr<cv::Vec3f>(y - core.y);
            auto *s = slow.empty() ? nullptr : slow.ptr<cv::Vec3f>(y - core.y);
            auto *w = mass.empty() ? nullptr : mass.ptr<cv::Vec3f>(y - core.y);
            for (int x = pixel_area.x; x < pixel_area.br().x; ++x) {
                const cv::Point p(x - patch.x, y - patch.y);
                const auto value = base.image.at<cv::Vec3f>(p);
                const auto bmid = base.middle.at<cv::Vec3f>(p), blow = base.low.at<cv::Vec3f>(p);
                float support = taper(x - anchor.x) * taper(y - anchor.y);
                cv::Vec3f change{};
                if (phase) {
                    const auto low_change = first.low.at<cv::Vec3f>(p) - blow;
                    // Apply the phase correction through the same spatial
                    // footprint in every band. Its confidence falls smoothly
                    // as the observed low-frequency phase discrepancy closes.
                    support *= unit((-luma(low_change) - 5.f) / 27.f);
                    if (s)
                        s[x - core.x] += (support * low) * low_change;
                }
                if (high > 0) {
                    const auto &src = *high_src;
                    const auto a = phase ? value : base.fine.at<cv::Vec3f>(p);
                    const auto b = phase ? src.image.at<cv::Vec3f>(p) : src.fine.at<cv::Vec3f>(p);
                    const auto residual = b - src.middle.at<cv::Vec3f>(p) - (a - bmid);
                    change += high * residual;
                }
                if (mid > 0) {
                    const auto &src = *mid_src;
                    const auto residual = src.middle.at<cv::Vec3f>(p) - src.low.at<cv::Vec3f>(p) - (bmid - blow);
                    change += mid * residual;
                }
                if (!phase) {
                    // Agreement controls the reconstruction. Limit residuals
                    // at strong edges without boosting the RC07 signal.
                    const float limit = 3.8f;
                    const float peak = std::max({std::abs(change[0]), std::abs(change[1]), std::abs(change[2]), limit});
                    support *= limit / peak;
                }
                d[x - core.x] += support * change;
                if (w)
                    w[x - core.x] += support * cv::Vec3f(high, mid, low);
            }
        }
    }
};

void render(const std::vector<Plane> &stack, const Coarse &coarse, const cv::Mat &reference,
            const cv::Mat &gray, cv::Rect core, Method method, cv::Mat &output, Maps *maps, Stats &stats) {
    constexpr int low_radius = 22;
    const bool lowpass = method == Method::phase || method == Method::phase_soft;
    const auto work = lowpass ? padded(core, reference.size(), low_radius, 1) : core;
    cv::Mat delta = cv::Mat::zeros(work.size(), CV_32FC3), mass, slow;
    if (lowpass)
        slow = cv::Mat::zeros(work.size(), CV_32FC3);
    if (maps)
        mass = cv::Mat::zeros(work.size(), CV_32FC3);
    RenderPatch renderer;
    const int left = work.x / spacing * spacing, top = work.y / spacing * spacing;
    const int end_x = std::min(reference.cols, work.br().x + spacing - 1);
    const int end_y = std::min(reference.rows, work.br().y + spacing - 1);
    const bool phase = method == Method::phase || method == Method::phase_soft || method == Method::phase_fine;
    for (int y = std::max(0, top - spacing); y < end_y; y += spacing) {
        for (int x = std::max(0, left - spacing); x < end_x; x += spacing) {
            if (x + spacing <= work.x || y + spacing <= work.y || x - spacing + 1 >= work.br().x ||
                y - spacing + 1 >= work.br().y)
                continue;
            Evidence evidence;
            {
                Timer timer{stats.focus};
                evidence = analyze(stack, gray, coarse, {x, y}, stats, phase);
            }
            if (maps) {
                const auto box = cv::Rect(x - spacing / 2, y - spacing / 2, spacing, spacing) & core;
                // The final Voronoi cell extends to the actual camera edge.
                cv::Rect at = box;
                if (x + spacing >= reference.cols && box.width && core.br().x == reference.cols)
                    at.width = core.br().x - at.x;
                if (y + spacing >= reference.rows && box.height && core.br().y == reference.rows)
                    at.height = core.br().y - at.y;
                if (!at.empty())
                    write_evidence(*maps, at, evidence);
            }
            Timer timer{stats.reconstruction};
            renderer.add(stack, reference, work, {x, y}, evidence, method, delta, slow, mass, stats);
        }
    }
    cv::Mat low_mass;
    if (lowpass) {
        // Feather the entire low-frequency correction with camera-domain
        // support. Individual candidate footprints must not become edges.
        constexpr int width = 2 * low_radius + 1;
        const double sigma = method == Method::phase ? 6.8 : 5.8;
        cv::GaussianBlur(slow, slow, {width, width}, sigma);
        if (maps) {
            cv::extractChannel(mass, low_mass, 2);
            cv::GaussianBlur(low_mass, low_mass, {width, width}, sigma);
        }
    }
    const auto origin = core.tl() - work.tl();
    for (int y = 0; y < core.height; ++y) {
        const auto *src = reference.ptr<cv::Vec3b>(y + core.y) + core.x;
        auto *dst = output.ptr<cv::Vec3b>(y + core.y) + core.x;
        const auto *change = delta.ptr<cv::Vec3f>(y + origin.y) + origin.x;
        const auto *lower = lowpass ? slow.ptr<cv::Vec3f>(y + origin.y) + origin.x : nullptr;
        for (int x = 0; x < core.width; ++x) {
            auto value = cv::Vec3f(src[x]) + change[x];
            if (lower)
                value += lower[x];
            dst[x] = cv::Vec3b(value);
            stats.changed += dst[x] != src[x];
            if (maps) {
                const auto w = mass.ptr<cv::Vec3f>(y + origin.y)[x + origin.x];
                maps->high_weight.ptr<uchar>(y + core.y)[x + core.x] = cv::saturate_cast<uchar>(255 * w[0]);
                maps->mid_weight.ptr<uchar>(y + core.y)[x + core.x] = cv::saturate_cast<uchar>(255 * w[1]);
                const float low = low_mass.empty() ? 0 : low_mass.ptr<float>(y + origin.y)[x + origin.x];
                maps->phase_weight.ptr<uchar>(y + core.y)[x + core.x] = cv::saturate_cast<uchar>(255 * low);
            }
        }
    }
}
} // namespace

Method method_from_string(std::string_view name) {
    const auto at = std::find(names.begin(), names.end(), name);
    if (at == names.end())
        throw std::invalid_argument("Unknown V1.2 method");
    return Method(at - names.begin());
}

const char *method_name(Method method) { return names.at(size_t(method)); }

void Maps::create(cv::Size size) {
    for (auto *m : {&conventional, &high, &mid, &bright, &dark})
        *m = cv::Mat::zeros(size, CV_16U);
    for (auto *m : {&endpoint, &risk, &high_weight, &mid_weight, &phase_weight})
        *m = cv::Mat::zeros(size, CV_8U);
}

Stats &Stats::operator+=(const Stats &other) {
    focus += other.focus;
    reconstruction += other.reconstruction;
    anchors += other.anchors;
    detail_anchors += other.detail_anchors;
    phase_anchors += other.phase_anchors;
    endpoint_anchors += other.endpoint_anchors;
    geometry_vetoes += other.geometry_vetoes;
    tested_planes += other.tested_planes;
    changed += other.changed;
    return *this;
}

void apply(const std::vector<Plane> &stack, const Coarse &coarse, const std::vector<Tile> &tiles,
           Workers &pool, size_t workers, Method method, cv::Mat &output, Maps *maps, Stats &stats) {
    Timer timer{stats.wall};
    cv::Mat gray, repaired(output.size(), CV_8UC3);
    cv::cvtColor(output, gray, cv::COLOR_BGR2GRAY);
    if (maps)
        maps->create(output.size());
    std::vector<Stats> counts(workers);
    pool.run(tiles.size(), workers, [&](size_t i, size_t worker) {
        render(stack, coarse, output, gray, tiles[i].core, method, repaired, maps, counts[worker]);
    });
    for (const auto &count : counts)
        stats += count;
    stats.tiles = tiles.size();
    output = std::move(repaired);
}

} // namespace pollen::structure
