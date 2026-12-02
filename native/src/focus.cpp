#include "pipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <cstring>
#include <numeric>

namespace pollen {
namespace {
constexpr int texture_floor = 5;
constexpr int focus_radius = 3;
constexpr int near_white = 249;
constexpr float noise = 0.42f;
constexpr float minimum_trust = 0.18f;
constexpr int endpoint_guard = 4;
constexpr float competition_floor = 0.35f;
using Half = cv::float16_t;

double quantile15(const cv::Mat &score) {
    std::vector<float> samples;
    samples.reserve(area({ceil_div(score.cols, 5), ceil_div(score.rows, 5)}));
    for (int y = 0; y < score.rows; y += 5) {
        const float *row = score.ptr<float>(y);
        for (int x = 0; x < score.cols; x += 5)
            samples.push_back(row[x]);
    }
    const double index = 0.15 * double(samples.size() - 1);
    auto nth = samples.begin() + static_cast<ptrdiff_t>(index);
    std::nth_element(samples.begin(), nth, samples.end());
    if (nth + 1 == samples.end())
        return *nth;
    return double(*nth) + (index - std::floor(index)) *
        (double(*std::min_element(nth + 1, samples.end())) - *nth);
}

float score_at(const Coarse &data, int i, int y, int x) {
    return float(data.weights[i].ptr<Half>(y)[x]);
}

void smooth_volume(Coarse &data, cv::Range rows) {
    const int count = int(data.weights.size()), cols = data.grid.width;
    std::vector<float> previous(size_t(rows.size()) * cols);
    for (int y = rows.start; y < rows.end; ++y) {
        const auto *row = data.weights[0].ptr<Half>(y);
        float *last = previous.data() + size_t(y - rows.start) * cols;
        for (int x = 0; x < cols; ++x)
            last[x] = float(row[x]);
    }
    for (int i = 0; i < count; ++i) {
        for (int y = rows.start; y < rows.end; ++y) {
            auto *current = data.weights[i].ptr<Half>(y);
            const auto *following = data.weights[std::min(i + 1, count - 1)].ptr<Half>(y);
            float *last = previous.data() + size_t(y - rows.start) * cols;
            for (int x = 0; x < cols; ++x) {
                const float value = float(current[x]);
                current[x] = Half(0.20f * last[x] + 0.60f * value + 0.20f * float(following[x]));
                last[x] = value;
            }
        }
    }
}

uint16_t refine_label(const Coarse &data, const cv::Mat &primary, int y, int x) {
    const uint16_t label = primary.ptr<uint16_t>(y)[x];
    const float current = score_at(data, label, y, x);
    const float floor = float(Half(0.015f));
    if (data.confidence.ptr<float>(y)[x] >= 0.60f || current <= floor)
        return label;
    const cv::Point positions[] = {
        {x, std::max(0, y - 1)}, {std::max(0, x - 1), y},
        {std::min(data.grid.width - 1, x + 1), y}, {x, std::min(data.grid.height - 1, y + 1)}
    };
    uint16_t best = label;
    float merit = 1.0f;
    for (const auto p : positions) {
        const uint16_t other = primary.ptr<uint16_t>(p.y)[p.x];
        if (other == label)
            continue;
        // The RC vote divides two half-precision arrays before applying its threshold.
        const float relative = float(Half(score_at(data, other, y, x) / current));
        if (relative < float(Half(0.82f)))
            continue;
        const float contrast = std::abs(data.guide.ptr<float>(p.y)[p.x] - data.guide.ptr<float>(y)[x]);
        const float edge = std::exp(-contrast / 12.0f);
        const float candidate = relative + 0.23f * edge * data.confidence.ptr<float>(p.y)[p.x];
        if (candidate > merit) {
            best = other;
            merit = candidate;
        }
    }
    return best;
}

void scan_structure(const std::vector<Plane> &stack, cv::Rect work, cv::Mat &strength, cv::Mat &label) {
    const int left = work.x / 2 * 2, top = work.y / 2 * 2;
    const int right = ceil_div(work.x + work.width, 2) * 2;
    const int bottom = ceil_div(work.y + work.height, 2) * 2;
    const int cols = (right - left) / 2, rows = (bottom - top) / 2;
    strength = cv::Mat::zeros(rows, cols, CV_8U);
    label = cv::Mat::zeros(rows, cols, CV_16U);
    for (int i = 0; i < int(stack.size()); ++i) {
        const cv::Mat &gray = stack[i].gray;
        for (int y = 0; y < rows; ++y) {
            const int sy = top + 2 * y;
            const auto *a = gray.ptr<uint8_t>(sy) + left;
            const auto *b = gray.ptr<uint8_t>(std::min(sy + 1, gray.rows - 1)) + left;
            auto *maxima = strength.ptr<uint8_t>(y);
            auto *winner = label.ptr<uint16_t>(y);
            const int pairs = std::min(cols, (gray.cols - left) / 2);
            for (int x = 0; x < pairs; ++x) {
                const int j = x * 2;
                const auto hi = std::max(std::max(a[j], a[j + 1]), std::max(b[j], b[j + 1]));
                const auto lo = std::min(std::min(a[j], a[j + 1]), std::min(b[j], b[j + 1]));
                const auto value = uint8_t(hi - lo);
                if (value > maxima[x]) {
                    maxima[x] = value;
                    winner[x] = uint16_t(i);
                }
            }
            if (pairs < cols) {
                const auto value = uint8_t(std::abs(int(a[pairs * 2]) - b[pairs * 2]));
                if (value > maxima[pairs]) {
                    maxima[pairs] = value;
                    winner[pairs] = uint16_t(i);
                }
            }
        }
    }
}

cv::Mat sml(const cv::Mat &gray) {
    cv::Mat blurred, response;
    gray.convertTo(blurred, CV_32F);
    cv::GaussianBlur(blurred, blurred, {5, 5}, 0.58, 0, cv::BORDER_REFLECT_101);
    response.create(gray.size(), CV_32F);
    for (int y = 0; y < gray.rows; ++y) {
        const auto *top = blurred.ptr<float>(cv::borderInterpolate(y - 1, gray.rows, cv::BORDER_REFLECT_101));
        const auto *mid = blurred.ptr<float>(y);
        const auto *end = blurred.ptr<float>(cv::borderInterpolate(y + 1, gray.rows, cv::BORDER_REFLECT_101));
        float *out = response.ptr<float>(y);
        const auto value = [&](int x, int left, int right) {
            const float doubled = 2.0f * mid[x];
            return std::abs((mid[left] - doubled) + mid[right]) + std::abs((top[x] - doubled) + end[x]);
        };
        out[0] = value(0, std::min(1, gray.cols - 1), std::min(1, gray.cols - 1));
        for (int x = 1; x < gray.cols - 1; ++x)
            out[x] = value(x, x - 1, x + 1);
        if (gray.cols > 1)
            out[gray.cols - 1] = value(gray.cols - 1, gray.cols - 2, gray.cols - 2);
    }
    cv::GaussianBlur(response, response, {11, 11}, 1.5, 0, cv::BORDER_REFLECT_101);
    return response;
}

uint64_t mask_range(int low, int high, int count) {
    low = std::max(0, low);
    high = std::min(high, count - 1);
    return (~uint64_t(0) >> (63 - high)) & (~uint64_t(0) << low);
}

float sample(const cv::Mat &image, const AxisSample &x, const AxisSample &y) {
    const auto *a = image.ptr<float>(y.low), *b = image.ptr<float>(y.high);
    const float top = a[x.low] * (1 - x.fraction) + a[x.high] * x.fraction;
    const float bottom = b[x.low] * (1 - x.fraction) + b[x.high] * x.fraction;
    return top * (1 - y.fraction) + bottom * y.fraction;
}
} // namespace

Coarse::Coarse(cv::Size size, int count) : full(size) {
    constexpr double bytes = 192.0 * 1024 * 1024;
    scale = std::max(2, int(std::ceil(std::sqrt(count * area(size) * 2 / bytes))));
    grid = {ceil_div(size.width, scale), ceil_div(size.height, scale)};
    while (count * area(grid) * 2 > bytes) {
        ++scale;
        grid = {ceil_div(size.width, scale), ceil_div(size.height, scale)};
    }
    weights.reserve(count);
    for (int i = 0; i < count; ++i)
        weights.emplace_back(grid, CV_16F);
    guide = cv::Mat::zeros(grid, CV_32F);
    labels.create(grid, CV_16U);
    confidence.create(grid, CV_32F);
    total.create(grid, CV_32F);
    remote.create(grid, CV_16U);
    credible.create(grid, CV_8U);
}

void score_coarse(const cv::Mat &gray, Coarse &coarse, int plane, cv::Mat &guide) {
    cv::Mat small, fine, medium, broad, a, b, score;
    cv::resize(gray, small, coarse.grid, 0, 0, cv::INTER_AREA);
    small.convertTo(small, CV_32F);
    cv::GaussianBlur(small, fine, {}, 0.58);
    cv::GaussianBlur(small, medium, {}, 1.15);
    cv::GaussianBlur(small, broad, {}, 2.45);
    a = fine - medium;
    b = medium - broad;
    cv::multiply(a, a, a);
    cv::multiply(b, b, b);
    cv::GaussianBlur(a, a, {}, 1.25);
    cv::GaussianBlur(b, b, {}, 1.25);
    cv::sqrt(a, a);
    cv::sqrt(b, b);
    score.create(coarse.grid, CV_32F);
    for (int y = 0; y < small.rows; ++y)
        for (int x = 0; x < small.cols; ++x)
            score.ptr<float>(y)[x] = std::max(a.ptr<float>(y)[x] - 0.16f * b.ptr<float>(y)[x], 0.0f);
    const float floor = float(0.85 * quantile15(score));
    cv::subtract(score, cv::Scalar(floor), score);
    cv::max(score, 0, score);
    cv::GaussianBlur(score, broad, {}, 24.0 / coarse.scale);
    cv::addWeighted(score, 0.38, broad, 0.62, 0, score);
    score.convertTo(coarse.weights[plane], CV_16F);
    cv::GaussianBlur(small, small, {}, 0.85);
    cv::max(guide, small, guide);
}

void rank_coarse(Coarse &data, cv::Range rows, cv::Mat &strongest) {
    const int count = int(data.weights.size());
    smooth_volume(data, rows);
    std::vector<int> order(count);
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [count](int a, int b) {
        return std::abs(a - count / 2) < std::abs(b - count / 2);
    });
    cv::Mat distant = cv::Mat::zeros(rows.size(), data.grid.width, CV_32F);
    strongest.rowRange(rows).setTo(-1.0f);
    for (const int i : order) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto *values = data.weights[i].ptr<Half>(y);
            auto *label = data.labels.ptr<uint16_t>(y);
            auto *best = strongest.ptr<float>(y);
            for (int x = 0; x < data.grid.width; ++x) {
                const float value = float(values[x]);
                if (value > best[x]) {
                    best[x] = value;
                    label[x] = uint16_t(i);
                }
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto *values = data.weights[i].ptr<Half>(y);
            const auto *label = data.labels.ptr<uint16_t>(y);
            auto *far = distant.ptr<float>(y - rows.start);
            for (int x = 0; x < data.grid.width; ++x) {
                if (std::abs(int(label[x]) - i) > 2)
                    far[x] = std::max(far[x], float(values[x]));
            }
        }
    }
    for (int y = rows.start; y < rows.end; ++y) {
        const auto *best = strongest.ptr<float>(y), *far = distant.ptr<float>(y - rows.start);
        const auto *label = data.labels.ptr<uint16_t>(y);
        auto *confidence = data.confidence.ptr<float>(y);
        for (int x = 0; x < data.grid.width; ++x) {
            const float margin = std::clamp((best[x] - far[x]) / (best[x] + 0.12f), 0.0f, 1.0f);
            confidence[x] = best[x] / (best[x] + 0.35f) * (0.30f + 0.70f * margin);
            if (label[x] == 0 || label[x] == count - 1)
                confidence[x] *= 0.80f;
        }
    }
}

void weight_coarse(Coarse &data, cv::Range rows, const cv::Mat &strongest, const cv::Mat &primary) {
    const int count = int(data.weights.size()), cols = data.grid.width;
    std::vector<float> axial(count);
    for (int i = 0; i < count; ++i) {
        const float distance = float(i) / 4;
        axial[i] = 0.24f + 0.76f * std::exp(-0.5f * distance * distance);
    }
    cv::Mat limit = strongest.rowRange(rows) * 0.58f;
    cv::Mat span(rows.size(), cols, CV_32F);
    cv::Mat distant = cv::Mat::zeros(rows.size(), cols, CV_32F);
    data.total.rowRange(rows).setTo(0);
    for (int y = rows.start; y < rows.end; ++y) {
        const auto *best = strongest.ptr<float>(y);
        auto *denominator = span.ptr<float>(y - rows.start);
        auto *labels = data.labels.ptr<uint16_t>(y);
        for (int x = 0; x < cols; ++x) {
            labels[x] = refine_label(data, primary, y, x);
            denominator[x] = 0.42f * best[x] + 0.015f;
        }
    }
    primary.rowRange(rows).copyTo(data.remote.rowRange(rows));
    for (int i = 0; i < count; ++i) {
        for (int y = rows.start; y < rows.end; ++y) {
            const auto *threshold = limit.ptr<float>(y - rows.start);
            const auto *denominator = span.ptr<float>(y - rows.start);
            const auto *labels = data.labels.ptr<uint16_t>(y);
            auto *values = data.weights[i].ptr<Half>(y);
            auto *sum = data.total.ptr<float>(y), *far = distant.ptr<float>(y - rows.start);
            auto *other = data.remote.ptr<uint16_t>(y);
            for (int x = 0; x < cols; ++x) {
                const int distance = std::abs(i - int(labels[x]));
                const float relative = std::max(float(values[x]) - threshold[x], 0.0f) / denominator[x];
                values[x] = Half(relative * relative * axial[distance] + 0.0003f);
                const float weight = float(values[x]);
                sum[x] += weight;
                if (distance > 3 && weight > far[x]) {
                    far[x] = weight;
                    other[x] = uint16_t(i);
                }
            }
        }
    }
    for (int y = rows.start; y < rows.end; ++y) {
        const auto *labels = data.labels.ptr<uint16_t>(y);
        const auto *far = distant.ptr<float>(y - rows.start);
        auto *credible = data.credible.ptr<uint8_t>(y);
        for (int x = 0; x < cols; ++x)
            credible[x] = far[x] / std::max(score_at(data, labels[x], y, x), 1e-6f) >= competition_floor;
    }
}

std::vector<AxisSample> interpolation(int origin, int length, int reduced, int full, bool opencv) {
    const double scale = double(reduced) / full;
    std::vector<AxisSample> axis(length);
    for (int i = 0; i < length; ++i) {
        double position = (origin + i + 0.5) * scale - 0.5;
        if (opencv)
            position = float(position);
        position = std::clamp(position, 0.0, double(reduced - 1));
        const int lower = int(position);
        axis[i] = {lower, std::min(lower + 1, reduced - 1), float(position - lower)};
    }
    return axis;
}

cv::Mat fine_mask(const std::vector<Plane> &stack, const Coarse &coarse, const Tile &tile,
                  Diagnostics *diagnostics, TaskStats &stats) {
    const auto view = tile.focus;
    const auto core = tile.core - view.tl();
    const int cols = view.width, rows = view.height, count = int(stack.size());
    const size_t pixels = size_t(view.area());
    cv::Mat cue, layer;
    {
        Timer timer{stats.times[POLLEN_STRUCTURE]};
        scan_structure(stack, view, cue, layer);
    }
    Timer timer{stats.times[POLLEN_FINE_SCORE]};
    cv::Mat1b enabled(rows, cols, uint8_t(0)), active(rows, cols);
    cv::Mat1w primary(rows, cols), texture(rows, cols), remote(rows, cols);
    cv::Mat1b credible(rows, cols);
    const double scale_x = double(coarse.grid.width) / coarse.full.width;
    const double scale_y = double(coarse.grid.height) / coarse.full.height;
    std::vector<uint64_t> candidates(count <= 64 ? pixels : 0);
    for (int y = 0; y < rows; ++y) {
        const int sy = int((view.y + y) * scale_y);
        for (int x = 0; x < cols; ++x) {
            const int sx = int((view.x + x) * scale_x);
            const int ty = (y + (view.y & 1)) / 2, tx = (x + (view.x & 1)) / 2;
            const bool use = cue.ptr<uint8_t>(ty)[tx] >= texture_floor;
            const int a = coarse.labels.ptr<uint16_t>(sy)[sx], b = layer.ptr<uint16_t>(ty)[tx];
            const int c = coarse.remote.ptr<uint16_t>(sy)[sx];
            const bool compete = coarse.credible.ptr<uint8_t>(sy)[sx] != 0;
            active(y, x) = use;
            primary(y, x) = uint16_t(a);
            texture(y, x) = uint16_t(b);
            remote(y, x) = uint16_t(c);
            credible(y, x) = compete;
            if (count <= 64 && use) {
                auto permitted = mask_range(a - focus_radius, a + focus_radius, count) |
                                 mask_range(b - 1, b + 1, count);
                if (compete)
                    permitted |= mask_range(c - 1, c + 1, count);
                candidates[size_t(y) * cols + x] = permitted;
            }
        }
    }
    const int eligible = cv::countNonZero(active);
    stats.eligible += cv::countNonZero(active(core));
    if (diagnostics) {
        auto cols_at = interpolation(view.x, cols, coarse.grid.width, coarse.full.width, false);
        auto rows_at = interpolation(view.y, rows, coarse.grid.height, coarse.full.height, false);
        for (int y = core.y; y < core.br().y; ++y) {
            const int cy = view.y + y;
            auto *labels = diagnostics->labels.ptr<uint16_t>(cy);
            auto *confidence = diagnostics->confidence.ptr<uint8_t>(cy);
            auto *support = diagnostics->active.ptr<uint8_t>(cy);
            for (int x = core.x; x < core.br().x; ++x) {
                const int cx = view.x + x;
                labels[cx] = primary(y, x) + 1;
                confidence[cx] = uint8_t(cvRound(255 * sample(coarse.confidence, cols_at[x], rows_at[y])));
                support[cx] = uint8_t(active(y, x) * 255);
            }
        }
    }
    if (eligible == 0)
        return enabled;

    // Each worker reuses its score volume between tiles. Adjacent layers in Z
    // are distinct until persistence has consumed their original values.
    thread_local std::vector<float> volume;
    volume.resize(pixels * count);
    std::fill(volume.begin(), volume.end(), 0);
    cv::Mat1b allow(rows, cols);
    for (int i = 0; i < count; ++i) {
        if (count <= 64) {
            const uint64_t bit = uint64_t(1) << i;
            for (size_t j = 0; j < pixels; ++j)
                allow.data[j] = (candidates[j] & bit) != 0;
        } else {
            for (int y = 0; y < rows; ++y) {
                for (int x = 0; x < cols; ++x) {
                    allow(y, x) = active(y, x) && (std::abs(i - primary(y, x)) <= focus_radius ||
                        std::abs(i - texture(y, x)) <= 1 ||
                        (credible(y, x) && std::abs(i - remote(y, x)) <= 1));
                }
            }
        }
        const auto bounds = cv::boundingRect(allow);
        if (bounds.empty())
            continue;
        const auto box = padded(bounds + view.tl(), coarse.full, 8, 1);
        stats.scored += box.area();
        const auto score = sml(stack[i].gray(box));
        for (int y = bounds.y; y < bounds.br().y; ++y) {
            const auto *source = stack[i].color.ptr<cv::Vec3b>(view.y + y) + view.x;
            const auto *values = score.ptr<float>(view.y + y - box.y);
            float *target = volume.data() + size_t(i) * pixels + size_t(y) * cols;
            for (int x = bounds.x; x < bounds.br().x; ++x) {
                const auto color = source[x];
                if (allow(y, x) && std::min({color[0], color[1], color[2]}) < near_white)
                    target[x] = values[view.x + x - box.x];
            }
        }
    }
    std::vector<float> previous(volume.begin(), volume.begin() + pixels), peak(pixels), far(pixels);
    std::vector<uint16_t> winner(pixels);
    for (int i = 0; i < count; ++i) {
        float *current = volume.data() + size_t(i) * pixels;
        const float *following = volume.data() + size_t(std::min(i + 1, count - 1)) * pixels;
        for (size_t j = 0; j < pixels; ++j) {
            const float raw = current[j];
            const float value = raw > 0 ? (0.20f * previous[j] + 0.60f * raw + 0.20f * following[j]) : 0;
            previous[j] = raw;
            current[j] = value;
            if (value > peak[j]) {
                peak[j] = value;
                winner[j] = uint16_t(i);
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        const float *row = volume.data() + size_t(i) * pixels;
        for (size_t j = 0; j < pixels; ++j) {
            if (std::abs(int(winner[j]) - i) > 2)
                far[j] = std::max(far[j], row[j]);
        }
    }
    for (int y = 0; y < rows; ++y) {
        for (int x = 0; x < cols; ++x) {
            const size_t j = size_t(y) * cols + x;
            const int i = winner[j], a = primary(y, x);
            const int endpoint = std::min({i, count - 1 - i, a, count - 1 - a});
            if (endpoint < endpoint_guard || !active(y, x) || peak[j] <= noise || std::abs(i - a) > 2)
                continue;
            int adjacent = 0;
            for (int k = i - 2; k <= i + 2; ++k)
                adjacent += k != i && volume[size_t(k) * pixels + j] >= 0.78f * peak[j];
            const float signal = std::min((peak[j] - noise) / (3 * noise), 1.0f);
            const float margin = std::clamp(1.0f - far[j] / std::max(peak[j], 1e-6f), 0.0f, 1.0f);
            const float agreement = std::abs(i - a) == 2 ? 0.5f : 1.0f;
            const float trust = signal * (0.35f + 0.65f * margin) * (1.0f - 0.10f * adjacent) * agreement;
            enabled(y, x) = (endpoint == endpoint_guard ? trust * 0.5f : trust) >= minimum_trust;
        }
    }
    return enabled;
}
} // namespace pollen
