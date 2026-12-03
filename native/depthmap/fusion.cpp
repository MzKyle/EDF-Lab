#include "depthmap.hpp"
#include <opencv2/imgproc.hpp>

namespace depthmap {
Maps::Maps(cv::Size size, const Options &o) : image(size, CV_8UC3) {
    if (!o.diagnostic)
        return;
    for (auto m : {&raw, &depth, &competitor})
        m->create(size, CV_16U);
    for (auto m : {&confidence, &ratio, &width, &jump, &switched, &complex})
        m->create(size, CV_8U);
    for (int j = 0; j < o.k; ++j)
        retained.emplace_back(cv::Mat::zeros(size, CV_16U));
    const int slots = o.method == "DM03" ? 3 : o.k;
    for (int j = 0; j < slots; ++j) {
        indices.emplace_back(cv::Mat::zeros(size, CV_16U));
        scores.emplace_back(cv::Mat::zeros(size, CV_16U));
        weights.emplace_back(cv::Mat::zeros(size, CV_16U));
    }
}

namespace {
float clamp01(float a) { return std::clamp(a, 0.f, 1.f); }

cv::Mat context(const cv::Mat &labels, const cv::Mat &guide, const cv::Mat &trust, const std::string &mode) {
    cv::Mat depth, target;
    labels.convertTo(depth, CV_32F);
    if (mode == "none")
        return depth;
    if (mode == "median") {
        cv::medianBlur(depth, target, 5);
    } else if (mode == "confidence") {
        cv::Mat weight = trust + 0.02f, numerator, denominator;
        cv::blur(depth.mul(weight), numerator, {5, 5});
        cv::blur(weight, denominator, {5, 5});
        target = numerator / denominator;
    } else if (mode == "guided") {
        cv::Mat g, mean, d, gd, gg, a, b;
        guide.convertTo(g, CV_32F);
        cv::blur(g, mean, {5, 5});
        cv::blur(depth, d, {5, 5});
        cv::blur(g.mul(depth), gd, {5, 5});
        cv::blur(g.mul(g), gg, {5, 5});
        a = (gd - mean.mul(d)) / (gg - mean.mul(mean) + 36.);
        b = d - a.mul(mean);
        cv::blur(a, a, {5, 5});
        cv::blur(b, b, {5, 5});
        target = a.mul(g) + b;
    } else {
        // Bilateral neighbourhood. Candidate mode also discounts unreliable neighbours.
        target.create(depth.size(), CV_32F);
        static const auto edge = [] {
            std::array<float, 256> a{};
            for (int i = 0; i < 256; ++i)
                a[i] = std::exp(-i / 9.f);
            return a;
        }();
        for (int y = 0; y < depth.rows; ++y)
            for (int x = 0; x < depth.cols; ++x) {
                float sum = 0, mass = 0;
                for (int yy = std::max(y - 2, 0); yy <= std::min(y + 2, depth.rows - 1); ++yy)
                    for (int xx = std::max(x - 2, 0); xx <= std::min(x + 2, depth.cols - 1); ++xx) {
                        float w = edge[std::abs(guide.at<uchar>(yy, xx) - guide.at<uchar>(y, x))];
                        if (mode == "candidate")
                            w *= 0.05f + trust.at<float>(yy, xx);
                        sum += w * depth.at<float>(yy, xx);
                        mass += w;
                    }
                target.at<float>(y, x) = sum / mass;
            }
    }
    return target;
}

struct Mix {
    int count = 0;
    std::array<int, 5> z{};
    std::array<float, 5> w{}, s{};
    void add(int index, float score, float weight) {
        z[count] = index;
        s[count] = score;
        w[count] = weight;
        ++count;
    }
    void normalize() {
        float sum = 0;
        for (int j = 0; j < count; ++j)
            sum += w[j];
        for (int j = 0; j < count; ++j)
            w[j] /= sum;
    }
};

// Binomial 3x3 samples at camera spacings 1 and 2. Only called at routed
// pixels for retained sources. Replication at the true camera boundary.
cv::Vec3f lowpass(const cv::Mat &image, int y, int x, int step) {
    cv::Vec3f sum{};
    for (int j = -1; j <= 1; ++j) {
        const auto *row = image.ptr<cv::Vec3b>(std::clamp(y + j * step, 0, image.rows - 1));
        for (int i = -1; i <= 1; ++i)
            sum += cv::Vec3f(row[std::clamp(x + i * step, 0, image.cols - 1)]) *
                   float((j == 0 ? 2 : 1) * (i == 0 ? 2 : 1));
    }
    return sum * (1.f / 16);
}
} // namespace

void reconstruct(const std::vector<Plane> &stack, cv::Rect core, cv::Rect work, const Options &o,
                 const Candidates &c, Maps &out, Stats &stats) {
    const int n = int(stack.size());
    const auto &raw = c.layers.indices[0], &best = c.layers.scores[0];
    cv::Mat selected = raw.clone(), trust(raw.size(), CV_32F), guide(raw.size(), CV_8U),
            ratio(raw.size(), CV_32F);
    const bool hard = o.method == "DM01", direct = hard || o.method == "DM02";
    const bool hybrid = o.method == "DH01" || o.method == "DH02";
    const Rank &bank = o.method == "DM04" ? c.layers : c.peaks;
    cv::Mat jump;
    if (!hard || o.diagnostic) {
        Timer t{stats.refine};
        for (int y = 0; y < raw.rows; ++y)
            for (int x = 0; x < raw.cols; ++x) {
                const int z = raw.at<uint16_t>(y, x);
                float peak = best.at<float>(y, x);
                float rival = clamp01(c.peaks.scores[1].at<float>(y, x) / std::max(peak, 0.00001f));
                ratio.at<float>(y, x) = rival;
                guide.at<uchar>(y, x) = stack[z].gray.at<uchar>(work.y + y, work.x + x);
                float confidence = peak / (peak + 0.65f) * (1 - 0.80f * rival);
                confidence *= 0.6f + 0.4f * clamp01(c.shoulder.at<float>(y, x));
                if (c.width.at<uchar>(y, x) == 5)
                    confidence *= 0.86f;
                if (z < 2 || z >= n - 2)
                    confidence *= 0.45f;
                if (guide.at<uchar>(y, x) >= 248)
                    confidence *= 0.55f;
                trust.at<float>(y, x) = confidence;
            }
        if (!hard && o.refinement != "none") {
            auto target = context(raw, guide, trust, o.refinement);
            for (int y = 0; y < raw.rows; ++y)
                for (int x = 0; x < raw.cols; ++x) {
                    const float conf = trust.at<float>(y, x), peak = best.at<float>(y, x);
                    if (conf >= 0.62f || peak <= 0)
                        continue;
                    const float prior = target.at<float>(y, x);
                    float optimum = 2;
                    const int limit = std::min(o.k, int(bank.scores.size()));
                    for (int j = 0; j < limit; ++j) {
                        const float s = bank.scores[j].at<float>(y, x);
                        if (s < 0.55f * peak)
                            break;
                        int index = bank.indices[j].at<uint16_t>(y, x);
                        float cost =
                            1 - s / peak + (1 - conf) * 0.52f * std::min(1.f, std::abs(index - prior) / 5);
                        if (cost < optimum) {
                            optimum = cost;
                            selected.at<uint16_t>(y, x) = uint16_t(index);
                        }
                    }
                }
        }
        cv::Mat upper, lower;
        cv::dilate(selected, upper, cv::Mat());
        cv::erode(selected, lower, cv::Mat());
        jump = (upper - lower) > 2;
    }
    struct FinePixel {
        int y, x;
        Mix mix;
    };
    std::vector<FinePixel> fine;
    {
        Timer t{stats.sparse};
        for (int gy = core.y; gy < core.br().y; ++gy)
            for (int gx = core.x; gx < core.br().x; ++gx) {
                const int y = gy - work.y, x = gx - work.x, z = selected.at<uint16_t>(y, x);
                const float peak = best.at<float>(y, x);
                const bool jump_here = !jump.empty() && jump.at<uchar>(y, x);
                const float conf = (!hard || o.diagnostic) ? trust.at<float>(y, x) : 1;
                const bool reversal = hybrid && c.high.at<uchar>(y, x) >= 248 && c.low.at<uchar>(y, x) < 185;
                Mix mix;
                if (direct || (conf >= 0.62f && !jump_here && !reversal) || peak < 0.00001f) {
                    float score = peak;
                    if (z != raw.at<uint16_t>(y, x)) {
                        for (int j = 0; j < o.k; ++j)
                            if (bank.indices[j].at<uint16_t>(y, x) == z)
                                score = bank.scores[j].at<float>(y, x);
                    }
                    mix.add(z, score, 1);
                } else if (o.method == "DM03") {
                    // Neighbour coefficients are geometric interpolation weights.
                    // Only the selected peak has a retained measured focus score.
                    for (int i = std::max(0, z - 1); i <= std::min(n - 1, z + 1); ++i)
                        mix.add(i, i == z && z == raw.at<uint16_t>(y, x) ? peak : -1, i == z ? 4.f : 1.f);
                    mix.normalize();
                } else {
                    for (int j = 0; j < o.k; ++j) {
                        float s = bank.scores[j].at<float>(y, x);
                        if (s < 0.40f * peak)
                            break;
                        int i = bank.indices[j].at<uint16_t>(y, x);
                        float rel = s / peak, weight = rel * rel;
                        weight *= weight;
                        if (i == z)
                            weight *= 2.f;
                        if (reversal) {
                            int g = stack[i].gray.at<uchar>(gy, gx);
                            weight *= 1.f + 4.f * clamp01((228 - g) / 50.f) * rel;
                        }
                        mix.add(i, s, weight);
                    }
                    if (!mix.count)
                        mix.add(z, peak, 1);
                    mix.normalize();
                }
                const float risk =
                    !direct && mix.count > 1
                        ? (0.30f * ratio.at<float>(y, x) + 0.24f * jump_here + 0.28f * reversal +
                           0.12f * (z < 2 || z >= n - 2) + 0.20f * (1 - conf))
                        : 0;
                const bool complex =
                    mix.count > 1 &&
                    (o.method == "DM06" || (o.method == "DH02" && risk >= o.risk && peak >= 0.35f));
                if (complex) {
                    ++stats.complex;
                    fine.push_back({gy, gx, mix});
                } else if (mix.count > 1)
                    ++stats.mixed;
                else
                    ++stats.direct;
                stats.sources += mix.count;
                cv::Vec3f color{};
                for (int j = 0; j < mix.count; ++j)
                    color += cv::Vec3f(stack[mix.z[j]].color.at<cv::Vec3b>(gy, gx)) * mix.w[j];
                out.image.at<cv::Vec3b>(gy, gx) = color;
                if (o.diagnostic) {
                    for (int j = 0; j < o.k; ++j) {
                        const Rank &retained = hard ? c.layers : bank;
                        if (j < int(retained.scores.size()) && retained.scores[j].at<float>(y, x) >= 0)
                            out.retained[j].at<uint16_t>(gy, gx) = retained.indices[j].at<uint16_t>(y, x) + 1;
                    }
                    out.raw.at<uint16_t>(gy, gx) = raw.at<uint16_t>(y, x) + 1;
                    out.depth.at<uint16_t>(gy, gx) = uint16_t(z + 1);
                    out.width.at<uchar>(gy, gx) = c.width.at<uchar>(y, x);
                    out.confidence.at<uchar>(gy, gx) = cv::saturate_cast<uchar>(255 * conf);
                    out.ratio.at<uchar>(gy, gx) = cv::saturate_cast<uchar>(255 * ratio.at<float>(y, x));
                    out.competitor.at<uint16_t>(gy, gx) =
                        c.peaks.scores[1].at<float>(y, x) < 0 ? 0 : c.peaks.indices[1].at<uint16_t>(y, x) + 1;
                    out.jump.at<uchar>(gy, gx) = jump_here ? 255 : 0;
                    out.switched.at<uchar>(gy, gx) = z != raw.at<uint16_t>(y, x) ? 255 : 0;
                    out.complex.at<uchar>(gy, gx) = complex ? 255 : 0;
                    for (int j = 0; j < mix.count; ++j) {
                        out.indices[j].at<uint16_t>(gy, gx) = uint16_t(mix.z[j] + 1);
                        out.weights[j].at<uint16_t>(gy, gx) = cv::saturate_cast<uint16_t>(65535 * mix.w[j]);
                        out.scores[j].at<uint16_t>(gy, gx) = cv::saturate_cast<uint16_t>(256 * mix.s[j]);
                    }
                }
            }
    }
    Timer t{stats.fine};
    for (const auto &pixel : fine) {
        const auto &m = pixel.mix;
        cv::Vec3f low{}, mid{}, high{}, lo(255, 255, 255), hi{};
        float mid_sum = 0, high_sum = 0;
        for (int j = 0; j < m.count; ++j) {
            const auto &image = stack[m.z[j]].color;
            cv::Vec3f g0 = image.at<cv::Vec3b>(pixel.y, pixel.x), g1 = lowpass(image, pixel.y, pixel.x, 1);
            cv::Vec3f g2 = lowpass(image, pixel.y, pixel.x, 2);
            float w = m.w[j], wm = w * w, wh = wm * wm;
            low += g2 * w;
            mid += (g1 - g2) * wm;
            high += (g0 - g1) * wh;
            mid_sum += wm;
            high_sum += wh;
            for (int ch = 0; ch < 3; ++ch) {
                lo[ch] = std::min(lo[ch], g0[ch]);
                hi[ch] = std::max(hi[ch], g0[ch]);
            }
        }
        cv::Vec3f value = low + mid / mid_sum + high / high_sum;
        for (int ch = 0; ch < 3; ++ch)
            value[ch] = std::clamp(value[ch], lo[ch], hi[ch]);
        out.image.at<cv::Vec3b>(pixel.y, pixel.x) = value;
        stats.fine_samples += 18 * m.count;
    }
}
} // namespace depthmap
