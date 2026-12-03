#include "depthmap.hpp"
#include <opencv2/imgproc.hpp>

namespace depthmap {
cv::Rect expand(cv::Rect b, cv::Size size, int halo) {
    return cv::Rect(b.x - halo, b.y - halo, b.width + 2 * halo, b.height + 2 * halo) &
           cv::Rect(cv::Point(), size);
}

Rank::Rank(int k, cv::Size size) {
    for (int j = 0; j < k; ++j) {
        scores.emplace_back(size, CV_32F, cv::Scalar(-1));
        indices.emplace_back(size, CV_16U, cv::Scalar(0));
    }
}

Candidates::Candidates(const Options &o, cv::Size size)
    : layers(o.method == "DM04" ? o.k : 1, size),
      peaks(o.method == "DM01" && !o.diagnostic ? 0 : std::max(2, o.k), size),
      width(size, CV_8U, cv::Scalar(1)), shoulder(size, CV_32F, cv::Scalar(0)),
      low(size, CV_8U, cv::Scalar(255)), high(size, CV_8U, cv::Scalar(0)) {}

namespace {
struct Filter {
    cv::Mat gray, fine, mid, broad, x, y, energy, pooled;
    void run(const cv::Mat &input, cv::Rect inner, const Options &o, cv::Mat &out) {
        input.convertTo(gray, CV_32F);
        cv::Size window(o.window, o.window);
        if (o.scorer == "variance") {
            cv::blur(gray, mid, window);
            cv::multiply(gray, gray, x);
            cv::blur(x, y, window);
            cv::max(y - mid.mul(mid), 0., energy);
            cv::sqrt(energy, pooled);
        } else {
            cv::GaussianBlur(gray, fine, {3, 3}, 0.58);
            if (o.scorer == "ml" || o.scorer == "sml") {
                static const cv::Mat dx(cv::Matx<float, 1, 3>(1.f, -2.f, 1.f));
                static const cv::Mat dy = dx.t();
                cv::filter2D(fine, x, -1, dx);
                cv::filter2D(fine, y, -1, dy);
                energy = cv::abs(x) + cv::abs(y);
            } else if (o.scorer == "tenengrad") {
                cv::Sobel(fine, x, -1, 1, 0, 3, 0.125);
                cv::Sobel(fine, y, -1, 0, 1, 3, 0.125);
                energy = x.mul(x) + y.mul(y);
            } else {
                cv::GaussianBlur(gray, mid, {7, 7}, 1.38);
                cv::absdiff(fine, mid, energy);
                if (o.scorer != "dog") {
                    cv::GaussianBlur(gray, broad, {13, 13}, 2.45);
                    cv::absdiff(mid, broad, y);
                    cv::addWeighted(energy, 0.75, y, 0.25, 0., energy);
                    if (o.scorer == "noise") {
                        cv::absdiff(gray, fine, x);
                        cv::max(energy - 0.35 * x, 0., energy);
                    }
                }
            }
            if (o.scorer == "ml") {
                energy(inner).copyTo(out);
                return;
            }
            cv::blur(energy, pooled, window);
            if (o.scorer == "tenengrad")
                cv::sqrt(pooled, pooled);
        }
        pooled(inner).copyTo(out);
    }
};

// Axially adjacent local maxima within two planes represent one peak.
// Ordered arrivals make the last retained near peak the only possible duplicate.
struct Row {
    int k;
    std::array<float *, 5> scores{};
    std::array<uint16_t *, 5> indices{};
    Row(Rank &rank, int y) : k(int(rank.scores.size())) {
        for (int j = 0; j < k; ++j) {
            scores[j] = rank.scores[j].ptr<float>(y);
            indices[j] = rank.indices[j].ptr<uint16_t>(y);
        }
    }
    void insert(int x, float value, int z, bool separated) const {
        if (!k || value <= scores[k - 1][x])
            return;
        int last = k - 1;
        if (separated) {
            for (int j = 0; j < k && scores[j][x] >= 0; ++j) {
                if (z - indices[j][x] < 3) {
                    if (value <= scores[j][x])
                        return;
                    last = j;
                    break;
                }
            }
        }
        while (last > 0 && value > scores[last - 1][x]) {
            scores[last][x] = scores[last - 1][x];
            indices[last][x] = indices[last - 1][x];
            --last;
        }
        scores[last][x] = value;
        indices[last][x] = uint16_t(z);
    }
};
} // namespace

Candidates analyze(const std::vector<Plane> &stack, cv::Rect work, const Options &o, Stats &stats) {
    const int n = int(stack.size()), radius = o.axial / 2;
    const auto outer = expand(work, stack[0].gray.size(), 6 + o.window / 2);
    const cv::Rect inner(work.tl() - outer.tl(), work.size());
    Candidates c(o, work.size());
    Filter filter;
    std::array<cv::Mat, 5> raw, smoothed;
    int last_raw = -1, last_smooth = -1;
    const bool simple = o.method == "DM01" && !o.diagnostic;
    auto value = [&](auto &buffer, int z) -> cv::Mat & { return buffer[std::clamp(z, 0, n - 1) % 5]; };
    for (int z = 0; z < n; ++z) {
        {
            Timer timer{stats.score};
            while (last_smooth < std::min(z + (simple ? 0 : 2), n - 1)) {
                int s = ++last_smooth;
                while (last_raw < std::min(n - 1, s + radius)) {
                    int i = ++last_raw;
                    filter.run(stack[i].gray(outer), inner, o, raw[i % 5]);
                    if (!simple) {
                        cv::min(c.low, stack[i].gray(work), c.low);
                        cv::max(c.high, stack[i].gray(work), c.high);
                    }
                }
                cv::Mat &result = smoothed[s % 5];
                if (radius == 0)
                    value(raw, s).copyTo(result);
                else if (radius == 1)
                    result = (value(raw, s - 1) + 2 * value(raw, s) + value(raw, s + 1)) * 0.25;
                else
                    result = (value(raw, s - 2) + 4 * value(raw, s - 1) + 6 * value(raw, s) +
                              4 * value(raw, s + 1) + value(raw, s + 2)) *
                             (1. / 16);
            }
        }
        Timer timer{stats.update};
        const cv::Mat &score = value(smoothed, z);
        if (simple) {
            cv::Mat use = score > c.layers.scores[0];
            score.copyTo(c.layers.scores[0], use);
            c.layers.indices[0].setTo(z, use);
            continue;
        }
        for (int y = 0; y < work.height; ++y) {
            Row layers(c.layers, y), peaks(c.peaks, y);
            const float *s = score.ptr<float>(y), *l = value(smoothed, z - 1).ptr<float>(y);
            const float *r = value(smoothed, z + 1).ptr<float>(y);
            const float *ll = value(smoothed, z - 2).ptr<float>(y),
                        *rr = value(smoothed, z + 2).ptr<float>(y);
            auto *width = c.width.ptr<uchar>(y);
            auto *shoulder = c.shoulder.ptr<float>(y);
            for (int x = 0; x < work.width; ++x) {
                float v = s[x];
                if (v > layers.scores[0][x]) {
                    const float cut = 0.78f * v;
                    bool a = z > 0 && l[x] >= cut, b = z + 1 < n && r[x] >= cut;
                    width[x] =
                        uchar(1 + a + b + (a && z > 1 && ll[x] >= cut) + (b && z + 2 < n && rr[x] >= cut));
                    shoulder[x] = std::min(l[x], r[x]) / std::max(v, 0.00001f);
                }
                layers.insert(x, v, z, false);
                if ((z == 0 || v > l[x]) && (z == n - 1 || v >= r[x]))
                    peaks.insert(x, v, z, true);
            }
        }
    }
    stats.scored += area(outer.size()) * n;
    return c;
}
} // namespace depthmap
