#include "source.hpp"
#include "../src/workers.hpp"

#include <opencv2/imgproc.hpp>

namespace pollen::source {
namespace {

constexpr int samples = 16;
constexpr int radius = spacing;
constexpr int filter_halo = 8;

float unit(float x) { return std::clamp(x, 0.f, 1.f); }

struct Response {
    std::array<float, samples> value{};
    float energy = 0;
};

struct Patch {
    Response high, mid;
    float phase = 0, center = 0;
};

// The focus survey samples real gradients at two spatial supports. The later
// reconstruction uses Gaussian bands on the original, unsampled color patches.
Patch sample(const cv::Mat &image, int x, int y) {
    const auto bounds = image.size();
    const bool interior = x >= 14 && y >= 14 && x + 14 < bounds.width && y + 14 < bounds.height;
    const auto at = [&](int dx, int dy) -> float {
        if (interior)
            return image.ptr<uchar>(y + dy)[x + dx];
        return image.ptr<uchar>(std::clamp(y + dy, 0, bounds.height - 1))[
            std::clamp(x + dx, 0, bounds.width - 1)];
    };
    const auto cross = [&](int dx, int dy, int step) {
        return .25f * (at(dx - step, dy) + at(dx + step, dy) + at(dx, dy - step) + at(dx, dy + step));
    };
    Patch p;
    int i = 0;
    for (int dy : {-9, -3, 3, 9}) {
        for (int dx : {-9, -3, 3, 9}) {
            const float g = at(dx, dy);
            const float fine = .6f*g + .4f*cross(dx, dy, 1);
            const float mid = .34f*g + .66f*cross(dx, dy, 2);
            const float broad = .24f*mid + .76f*cross(dx, dy, 4);
            const float h = fine - mid, m = mid - broad;
            p.high.value[i] = h;
            p.mid.value[i] = m;
            p.high.energy += h*h;
            p.mid.energy += m*m;
            ++i;
        }
    }
    p.center = .40f*at(0, 0) + .60f*cross(0, 0, 2);
    p.phase = p.center - .6f*cross(0, 0, 9) - .4f*cross(0, 0, 12);
    return p;
}

struct Match { float corr = 0, transfer = 0; };

Match match(const Response &reference, const Response &other) {
    float dot = 0;
    for (int i = 0; i < samples; ++i)
        dot += reference.value[i] * other.value[i];
    return {dot / std::sqrt(std::max(.25f, reference.energy * other.energy)),
            dot / std::max(.25f, reference.energy)};
}

struct Slot {
    int z = -1;
    float score = 0, weight = 0;
};

using Ranked = std::array<Slot, max_candidates>;

void insert(Ranked &ranks, int count, Slot slot) {
    if (slot.score <= ranks[count - 1].score)
        return;
    for (int i = 0; i < count; ++i) {
        if (slot.score > ranks[i].score)
            std::swap(slot, ranks[i]);
    }
}

struct Axial {
    Patch patch;
    bool measured = false;
};

struct Choice {
    std::array<Slot, max_blend> high{}, mid{};
    float high_alpha = 0, mid_alpha = 0, confidence = 0;
    int phase_layer = -1;
    float phase_alpha = 0;
    bool phase_risk = false, endpoint = false;
};

const Response &signal(const Patch &p, bool high) { return high ? p.high : p.mid; }

float shoulder(const std::vector<Axial> &axis, int z, bool hf) {
    const auto &center = axis[z].patch;
    float supported = 0;
    for (int other : {z - 1, z + 1}) {
        if (other >= 0 && other < int(axis.size()) && axis[other].measured) {
            const auto adjacent = match(signal(center, hf), signal(axis[other].patch, hf));
            supported = std::max(supported, unit(adjacent.corr) * unit(adjacent.transfer));
        }
    }
    return supported;
}

void ranks(const std::vector<Axial> &axis, const Patch &base, const Options &opt, bool hf,
           Ranked &raw, Ranked &accepted) {
    float noise = 0;
    if (opt.small) {
        float minimum = float(samples * 16);
        for (const auto &plane : axis) {
            if (plane.measured)
                minimum = std::min(minimum, signal(plane.patch, hf).energy);
        }
        noise = std::min(hf ? .53f : .93f, .84f * std::sqrt(minimum/samples));
    }
    const float floor = opt.small ? std::max(hf ? .23f : .46f, noise) : (hf ? .52f : .82f);
    const auto &reference = signal(base, hf);
    const int n = int(axis.size());
    for (int z = 0; z < n; ++z) {
        if (!axis[z].measured)
            continue;
        const auto &local = axis[z].patch;
        const auto &measure = signal(local, hf);
        const float rms = std::sqrt(measure.energy / samples);
        const float consensus = shoulder(axis, z, hf);
        const float merit = rms * (.50f + .50f*consensus) / (14.f + .14f*local.center);
        insert(raw, int(opt.top_k), {z, merit, 0});
        if (rms < floor || consensus < (opt.small ? .26f : .36f) || local.center > 249.f || local.center < 5.f)
            continue;
        const auto signed_match = match(measure, reference);
        const auto middle = match(local.mid, base.mid);
        const float corr_min = opt.guard ? .69f : .57f;
        const float mid_min = opt.guard ? .79f : .66f;
        if (signed_match.corr < corr_min || middle.corr < mid_min || signed_match.transfer < .24f)
            continue;
        if (opt.guard && base.phase * local.phase < -32.f)
            continue;
        // Preserve strong axial shoulders as competing evidence. Even the
        // strongest isolated response cannot create a source contribution.
        const float strength = merit * (.58f + .42f*signed_match.corr) * (.55f + .45f*consensus);
        insert(accepted, int(opt.top_k), {z, strength, 0});
    }
}

float blend(const std::vector<Axial> &axis, const Patch &base, const Ranked &ranks, bool hf,
            const Options &opt, float confidence, std::array<Slot, max_blend> &chosen) {
    if (ranks[0].z < 0)
        return 0;
    const auto reference = signal(base, hf);
    const float power = opt.adaptive ? 2.f + 6.f * confidence : float(opt.power);
    Response source;
    float total = 0;
    for (uint32_t i = 0, kept = 0; i < opt.top_k && kept < max_blend; ++i) {
        auto s = ranks[i];
        if (s.z < 0 || s.score < .51f*ranks[0].score)
            break;
        const auto value = signal(axis[s.z].patch, hf);
        if (i && match(signal(axis[ranks[0].z].patch, hf), value).corr < (opt.guard ? .78f : .60f))
            continue;
        s.weight = std::pow(s.score / ranks[0].score, power);
        total += s.weight;
        for (int j = 0; j < samples; ++j)
            source.value[j] += s.weight * value.value[j];
        chosen[kept++] = s;
    }
    for (auto &value : source.value) {
        value /= total;
        source.energy += value * value;
    }
    const auto fit = match(source, reference);
    const float agreement = unit((fit.corr - (opt.guard ? .63f : .49f)) / .32f);
    const float missing = unit((1.f - fit.transfer - (opt.guard ? .075f : .045f)) / .25f);
    const float strength = (hf ? .92f : .78f) * std::sqrt(agreement) * missing;
    for (auto &slot : chosen)
        slot.weight /= total;
    return opt.verify_bands ? std::max(strength, (hf ? .73f : .57f)*agreement) : strength;
}

void store(cv::Mat &image, int x, int y, int h, const Ranked &ranks, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i)
        image.ptr<uint16_t>(y + h*i)[x] = uint16_t(ranks[i].z + 1);
}

Choice analyze(const std::vector<Plane> &stack, const cv::Mat &reference, const Coarse &coarse,
               cv::Point at, cv::Point cell, cv::Size grid, const Options &opt, std::vector<Axial> &axis,
               Maps *maps, Stats &stats) {
    const auto base = sample(reference, at.x, at.y);
    Choice result;
    const int cx = at.x * coarse.grid.width / coarse.full.width;
    const int cy = at.y * coarse.grid.height / coarse.full.height;
    const int primary = coarse.labels.ptr<uint16_t>(cy)[cx];
    const int alternate = coarse.remote.ptr<uint16_t>(cy)[cx];
    const bool credible = coarse.credible.ptr<uchar>(cy)[cx] != 0;
    const float confidence = coarse.confidence.ptr<float>(cy)[cx];
    const int n = int(stack.size());
    const float minimum = opt.small ? .8f : 3.2f;
    if (base.mid.energy < minimum && !maps)
        return result;
    const int local = opt.expanded && confidence < .56f ? 12 : 5;
    const bool full = opt.expanded && (confidence < .31f || base.high.energy < 12.f);
    float dark = 0, bright = 0;
    for (int z = 0; z < n; ++z) {
        auto &entry = axis[z];
        entry.measured = full || std::abs(z - primary) <= local ||
                         (credible && std::abs(z - alternate) <= (opt.expanded ? 8 : 3));
        if (!entry.measured)
            continue;
        entry.patch = sample(stack[z].gray, at.x, at.y);
        dark = std::min(dark, entry.patch.phase);
        bright = std::max(bright, entry.patch.phase);
        ++stats.tested;
    }
    Ranked high{}, mid{}, raw_h{}, raw_m{};
    ranks(axis, base, opt, true, raw_h, high);
    ranks(axis, base, opt, false, raw_m, mid);
    const auto edge = [n](int z) { return z >= 0 && (z < 2 || z >= n - 2); };
    result.endpoint = edge(primary) || edge(raw_h[0].z) || edge(raw_m[0].z);
    result.phase_risk = dark < -8 && bright > 7 && bright - dark > 21;
    const bool protected_area = opt.guard && (result.endpoint || result.phase_risk || base.center > 244.f);
    // Keep the V1.2 phase result and leave out-of-focus endpoints unchanged.
    const bool revise = !protected_area && base.mid.energy >= minimum && base.high.energy >= .42f;
    const float shoulder_confidence = high[0].z < 0 ? 0.f : shoulder(axis, high[0].z, true);
    result.confidence = unit(.50f*confidence + .50f*shoulder_confidence);
    if (revise) {
        result.high_alpha = blend(axis, base, high, true, opt, result.confidence, result.high);
        result.mid_alpha = blend(axis, base, opt.independent ? mid : high, false, opt, result.confidence, result.mid);
    }
    if (opt.recover_phase && result.phase_risk && !result.endpoint && base.phase > 6.f && n >= 7) {
        float strongest = 0.f;
        for (int z = 2; z < n-2; ++z) {
            if (!axis[z-1].measured || !axis[z].measured || !axis[z+1].measured)
                continue;
            const auto &candidate = axis[z].patch;
            const auto &before = axis[z-1].patch;
            const auto &after = axis[z+1].patch;
            if (candidate.phase > -12.f || candidate.center < 15.f || candidate.center > 217.f ||
                before.phase > .50f*candidate.phase || after.phase > .50f*candidate.phase)
                continue;
            const float cohesion = std::min(match(candidate.mid, before.mid).corr, match(candidate.mid, after.mid).corr);
            const float score = -candidate.phase * unit((cohesion-.77f)/.19f);
            if (score > strongest) {
                strongest = score;
                result.phase_layer = z;
            }
        }
        result.phase_alpha = .57f * unit((strongest - 8.f) / 24.f);
        stats.phase_anchors += result.phase_alpha > .015f;
    }
    stats.protected_anchors += protected_area;
    stats.active += result.high_alpha > .015f || result.mid_alpha > .015f;
    if (maps) {
        const int x = cell.x, y = cell.y, h = grid.height;
        store(maps->high_raw, x, y, h, raw_h, opt.top_k);
        store(maps->mid_raw, x, y, h, raw_m, opt.top_k);
        store(maps->high_layers, x, y, h, high, opt.top_k);
        store(maps->mid_layers, x, y, h, opt.independent ? mid : high, opt.top_k);
        // The actual entries can skip a competing retained slot. Store
        // weights in retained-rank order so a zero denotes an unused layer.
        auto save = [&](cv::Mat &destination, const Ranked &ranks, const auto &slots, float alpha) {
            for (uint32_t i = 0; i < opt.top_k; ++i) {
                float weight = 0;
                for (const auto &slot : slots) {
                    if (slot.z == ranks[i].z && slot.z >= 0)
                        weight = slot.weight;
                }
                destination.ptr<uint16_t>(y + h*i)[x] = alpha > .015f ?
                    cv::saturate_cast<uint16_t>(65535 * alpha * weight) : 0;
            }
        };
        save(maps->high_weights, high, result.high, result.high_alpha);
        save(maps->mid_weights, opt.independent ? mid : high, result.mid, result.mid_alpha);
        maps->confidence.ptr<uchar>(y)[x] = cv::saturate_cast<uchar>(255 * result.confidence);
        maps->endpoint.ptr<uchar>(y)[x] = result.endpoint ? 255 : 0;
        maps->phase.ptr<uchar>(y)[x] = result.phase_risk ? 255 : 0;
        if (opt.recover_phase) {
            maps->phase_layer.ptr<uint16_t>(y)[x] = result.phase_alpha > .015f ? uint16_t(result.phase_layer+1) : 0;
            maps->phase_weight.ptr<uint16_t>(y)[x] = 0;
        }
    }
    return result;
}

struct Bands {
    cv::Mat sample, fine, middle, broad;
    void prepare(const cv::Mat &plane, cv::Rect roi, bool hf, bool mf) {
        plane(roi).convertTo(sample, CV_32F);
        if (hf)
            cv::GaussianBlur(sample, fine, {5, 5}, .58);
        cv::GaussianBlur(sample, middle, {11, 11}, 1.38);
        if (mf)
            cv::GaussianBlur(sample, broad, {17, 17}, 2.45);
    }
};

void accumulate(cv::Mat &patch, const cv::Mat &upper, const cv::Mat &lower, cv::Rect area, float weight) {
    for (int y = 0; y < area.height; ++y) {
        auto *out = patch.ptr<cv::Vec3f>(y);
        const auto *a = upper.ptr<cv::Vec3f>(area.y + y) + area.x;
        const auto *b = lower.ptr<cv::Vec3f>(area.y + y) + area.x;
        for (int x = 0; x < area.width; ++x)
            out[x] += weight * (a[x] - b[x]);
    }
}

float luminance(const cv::Vec3f &v) { return .114f*v[0] + .587f*v[1] + .299f*v[2]; }

float native_band_support(const cv::Mat &delta, const cv::Mat &upper, const cv::Mat &lower, cv::Rect box,
                          cv::Point center, float alpha, bool guard) {
    float dot = 0.f, base_energy = 0.f, source_energy = 0.f;
    for (int y = 0; y < box.height; y += 2) {
        const auto *a = upper.ptr<cv::Vec3f>(box.y+y) + box.x;
        const auto *b = lower.ptr<cv::Vec3f>(box.y+y) + box.x;
        const auto *d = delta.ptr<cv::Vec3f>(y);
        for (int x = 0; x < box.width; x += 2) {
            const int distance = std::max(std::abs(y-center.y), std::abs(x-center.x));
            const float influence = unit(1.f - float(distance)/radius);
            const float current = luminance(a[x] - b[x]);
            const float target = current + luminance(d[x])/alpha;
            dot += influence * current * target;
            base_energy += influence * current * current;
            source_energy += influence * target * target;
        }
    }
    const float corr = dot/std::sqrt(std::max(.1f, base_energy*source_energy));
    const float projected = dot/std::max(.1f, source_energy);
    const float min_corr = guard ? .80f : .69f;
    const float onset = guard ? .055f : .032f;
    return unit((corr-min_corr)/.13f)*unit((1.f-projected-onset)/.17f)*unit((projected-.23f)/.22f);
}

struct Renderer {
    Bands base, source;
    cv::Mat patch, high_change, mid_change;

    void add(const std::vector<Plane> &stack, const cv::Mat &reference, cv::Rect core, cv::Point point,
             const Choice &choice, const Options &options, Maps *maps, cv::Mat &delta) {
        const bool hf = choice.high_alpha > .015f, mf = choice.mid_alpha > .015f;
        const bool phase = choice.phase_alpha > .015f;
        if (!hf && !mf && !phase)
            return;
        const auto range = cv::Rect(point.x - radius + 1, point.y - radius + 1, 2*radius - 1, 2*radius - 1);
        const auto write = range & core;
        if (write.empty())
            return;
        // Filter against the same camera patch for every tile touching this anchor.
        const auto camera = range & cv::Rect({}, reference.size());
        const auto roi = padded(camera, reference.size(), filter_halo, 1);
        const auto domain = options.verify_bands ? camera : write;
        const auto local = domain - roi.tl();
        auto zero = [&](cv::Mat &buffer) {
            buffer.create(domain.size(), CV_32FC3);
            buffer.setTo(cv::Scalar::all(0));
        };
        zero(patch);
        cv::Mat &high = options.verify_bands ? high_change : patch;
        cv::Mat &mid = options.verify_bands ? mid_change : patch;
        if (options.verify_bands && hf)
            zero(high);
        if (options.verify_bands && mf)
            zero(mid);
        base.prepare(reference, roi, hf, mf || phase);
        if (hf)
            accumulate(high, base.fine, base.middle, local, -choice.high_alpha);
        if (mf)
            accumulate(mid, base.middle, base.broad, local, -choice.mid_alpha);
        std::array<int, 2*max_blend> ids{};
        int written = 0;
        const auto render = [&](const Slot &slot) {
            if (slot.z < 0 || std::find(ids.begin(), ids.begin() + written, slot.z) != ids.begin() + written)
                return;
            ids[written++] = slot.z;
            float h = 0, m = 0;
            for (int i = 0; i < max_blend; ++i) {
                if (hf && choice.high[i].z == slot.z)
                    h = choice.high[i].weight * choice.high_alpha;
                if (mf && choice.mid[i].z == slot.z)
                    m = choice.mid[i].weight * choice.mid_alpha;
            }
            source.prepare(stack[slot.z].color, roi, h > 0, m > 0);
            if (h > 0)
                accumulate(high, source.fine, source.middle, local, h);
            if (m > 0)
                accumulate(mid, source.middle, source.broad, local, m);
        };
        if (hf)
            for (const auto &slot : choice.high) render(slot);
        if (mf)
            for (const auto &slot : choice.mid) render(slot);
        float verified_high = 1.f, verified_mid = 1.f;
        if (options.verify_bands) {
            const auto center = point - domain.tl();
            if (hf) {
                verified_high = native_band_support(high, base.fine, base.middle, local, center,
                                                    choice.high_alpha, options.guard);
                cv::scaleAdd(high, verified_high, patch, patch);
            }
            if (mf) {
                verified_mid = native_band_support(mid, base.middle, base.broad, local, center,
                                                   choice.mid_alpha, options.guard);
                cv::scaleAdd(mid, verified_mid, patch, patch);
            }
        }
        const float limit = options.guard ? 7.f : 11.f;
        if (maps && write.contains(point)) {
            const auto center = patch.at<cv::Vec3f>(point - domain.tl());
            const float scale = limit / std::max({limit, std::abs(center[0]), std::abs(center[1]), std::abs(center[2])});
            const int gx = point.x / spacing, gy = point.y / spacing;
            for (uint32_t i = 0; i < options.top_k; ++i) {
                const int y = gy + maps->confidence.rows*i;
                auto &h = maps->high_weights.ptr<uint16_t>(y)[gx];
                auto &m = maps->mid_weights.ptr<uint16_t>(y)[gx];
                h = cv::saturate_cast<uint16_t>(verified_high * scale * h);
                m = cv::saturate_cast<uint16_t>(verified_mid * scale * m);
            }
        }
        if (phase)
            source.prepare(stack[choice.phase_layer].color, roi, false, true);
        for (int y = 0; y < write.height; ++y) {
            const int yy = write.y+y;
            const auto *values = patch.ptr<cv::Vec3f>(yy-domain.y) + write.x-domain.x;
            auto *out = delta.ptr<cv::Vec3f>(write.y - core.y + y) + write.x - core.x;
            const float wy = 1.f - float(std::abs(yy - point.y)) / radius;
            for (int x = 0; x < write.width; ++x) {
                const int xx = write.x+x;
                const auto change = values[x];
                const float wx = 1.f - float(std::abs(xx - point.x)) / radius;
                const float peak = std::max({limit, std::abs(change[0]), std::abs(change[1]), std::abs(change[2])});
                out[x] += (wx * wy * limit / peak) * change;
                if (phase) {
                    const auto pos = cv::Point(xx, yy) - roi.tl();
                    const auto difference = source.broad.at<cv::Vec3f>(pos) - base.broad.at<cv::Vec3f>(pos);
                    const float luma = luminance(difference);
                    const float spatial = wx*wy;
                    const float weight = spatial*spatial * choice.phase_alpha * unit((-luma-6.f)/24.f) *
                                         (24.f/std::max(24.f, std::abs(luma)));
                    out[x] += weight * difference;
                    if (maps && xx == point.x && yy == point.y)
                        maps->phase_weight.ptr<uint16_t>(yy/spacing)[xx/spacing] = cv::saturate_cast<uint16_t>(65535*weight);
                }
            }
        }
    }
};

void create_maps(Maps &maps, cv::Size grid, cv::Size size, const Options &options) {
    const cv::Size packed{grid.width, grid.height * int(options.top_k)};
    for (auto *mat : {&maps.high_raw, &maps.mid_raw, &maps.high_layers, &maps.mid_layers,
                      &maps.high_weights, &maps.mid_weights})
        mat->create(packed, CV_16U);
    for (auto *mat : {&maps.confidence, &maps.phase, &maps.endpoint})
        mat->create(grid, CV_8U);
    maps.repair.create(size, CV_8U);
    if (options.recover_phase) {
        maps.phase_layer.create(grid, CV_16U);
        maps.phase_weight.create(grid, CV_16U);
    }
}

} // namespace

uint64_t resident_bytes(cv::Size size, bool diagnostics, uint32_t k) {
    const auto cells = area({ceil_div(size.width, spacing), ceil_div(size.height, spacing)});
    return area(size) * (4 + diagnostics) + cells * (sizeof(Choice) + (diagnostics ? 12 * k + 7 : 0));
}

uint64_t scratch_bytes(size_t planes, int tile_size) {
    return planes * sizeof(Axial) + uint64_t(tile_size) * tile_size * 12 + 384 * 1024;
}

void apply(const std::vector<Plane> &stack, const Coarse &coarse, const std::vector<Tile> &tiles,
           Workers &pool, size_t workers, const Options &options, cv::Mat &output, Maps *maps, Stats &stats) {
    const cv::Size size = output.size();
    const cv::Size grid{ceil_div(size.width, spacing), ceil_div(size.height, spacing)};
    cv::Mat gray, edited(size, CV_8UC3);
    cv::cvtColor(output, gray, cv::COLOR_BGR2GRAY);
    if (maps)
        create_maps(*maps, grid, size, options);
    std::vector<Choice> choices(area(grid));
    std::vector<Stats> local(workers);
    {
        Timer timer{stats.selection_wall};
        std::vector<std::vector<Axial>> samples_at(workers, std::vector<Axial>(stack.size()));
        pool.run(grid.height, workers, [&](size_t y, size_t worker) {
            for (int x = 0; x < grid.width; ++x) {
                const cv::Point point(x * spacing, int(y) * spacing);
                choices[y * grid.width + x] = analyze(stack, gray, coarse, point, {x, int(y)}, grid,
                    options, samples_at[worker], maps, local[worker]);
            }
        });
    }
    {
        Timer timer{stats.reconstruction_wall};
        pool.run(tiles.size(), workers, [&](size_t index, size_t worker) {
            const auto core = tiles[index].core;
            cv::Mat delta = cv::Mat::zeros(core.size(), CV_32FC3);
            Renderer renderer;
            const auto grid_limit = grid - cv::Size(1, 1);
            for (int gy = std::max(0, core.y / spacing - 1);
                 gy <= std::min(grid_limit.height, core.br().y / spacing + 1); ++gy) {
                for (int gx = std::max(0, core.x / spacing - 1);
                     gx <= std::min(grid_limit.width, core.br().x / spacing + 1); ++gx)
                    renderer.add(stack, output, core, {gx * spacing, gy * spacing}, choices[gy * grid.width + gx],
                                 options, maps, delta);
            }
            for (int y = 0; y < core.height; ++y) {
                const auto *old = output.ptr<cv::Vec3b>(core.y + y) + core.x;
                const auto *correction = delta.ptr<cv::Vec3f>(y);
                auto *now = edited.ptr<cv::Vec3b>(core.y + y) + core.x;
                auto *repair = maps ? maps->repair.ptr<uchar>(core.y + y) + core.x : nullptr;
                for (int x = 0; x < core.width; ++x) {
                    now[x] = cv::Vec3b(cv::Vec3f(old[x]) + correction[x]);
                    const bool changed = now[x] != old[x];
                    local[worker].changed += changed;
                    if (repair)
                        repair[x] = changed ? 255 : 0;
                }
            }
        });
    }
    for (const auto &item : local) {
        stats.tested += item.tested;
        stats.active += item.active;
        stats.changed += item.changed;
        stats.protected_anchors += item.protected_anchors;
        stats.phase_anchors += item.phase_anchors;
    }
    output = std::move(edited);
}

} // namespace pollen::source
