#include "pipeline.hpp"

#include <opencv2/imgproc.hpp>
#include <memory>

namespace pollen {
namespace {
using Pyramid = std::array<cv::Mat, 4>;

struct WeightGrid {
    std::vector<AxisSample> cols, rows;
    cv::Rect domain;
    cv::Mat horizontal;

    WeightGrid(const Coarse &coarse, cv::Rect view, bool opencv)
        : cols(interpolation(view.x, view.width, coarse.grid.width, coarse.full.width, opencv)),
          rows(interpolation(view.y, view.height, coarse.grid.height, coarse.full.height, opencv)) {
        domain = {cols.front().low, rows.front().low, cols.back().high - cols.front().low + 1,
                  rows.back().high - rows.front().low + 1};
        for (auto &x : cols) {
            x.low -= domain.x;
            x.high -= domain.x;
        }
        for (auto &y : rows) {
            y.low -= domain.y;
            y.high -= domain.y;
        }
    }

    void sample(const cv::Mat &weight, cv::Rect input, cv::Mat &full) {
        const int xs = domain.x - input.x, ys = domain.y - input.y;
        horizontal.create(domain.height, int(cols.size()), CV_32F);
        full.create(int(rows.size()), int(cols.size()), CV_32F);
        for (int sy = 0; sy < domain.height; ++sy) {
            const auto *source = weight.ptr<float>(sy + ys) + xs;
            auto *out = horizontal.ptr<float>(sy);
            for (size_t x = 0; x < cols.size(); ++x) {
                const auto at = cols[x];
                out[x] = source[at.low] * (1 - at.fraction) + source[at.high] * at.fraction;
            }
        }
        for (size_t y = 0; y < rows.size(); ++y) {
            const auto at = rows[y];
            const auto *top = horizontal.ptr<float>(at.low), *bottom = horizontal.ptr<float>(at.high);
            auto *out = full.ptr<float>(int(y));
            for (size_t x = 0; x < cols.size(); ++x)
                out[x] = top[x] * (1 - at.fraction) + bottom[x] * at.fraction;
        }
    }
};

void normalize_coarse(const cv::Mat &src, const cv::Mat &total, cv::Rect domain, cv::Mat &plane) {
    plane.create(domain.size(), CV_32F);
    for (int y = 0; y < domain.height; ++y) {
        const auto *values = src.ptr<cv::float16_t>(domain.y + y) + domain.x;
        const auto *sum = total.ptr<float>(domain.y + y) + domain.x;
        auto *out = plane.ptr<float>(y);
        for (int x = 0; x < domain.width; ++x)
            out[x] = float(values[x]) / sum[x];
    }
}

void add_row(cv::Vec3f *__restrict out, const cv::Vec3f *__restrict color, const cv::Vec3f *__restrict below,
             const float *__restrict weight, int start, int end) {
    for (int x = start; x < end; ++x)
        for (int c = 0; c < 3; ++c)
            out[x][c] += (color[x][c] - below[x][c]) * weight[x];
}

void add_shared_row(cv::Vec3f *__restrict out, const cv::Vec3f *__restrict color, const cv::Vec3f *__restrict below,
                    const float *__restrict weight, cv::Vec3f *__restrict delta,
                    const float *__restrict correction, int cols) {
    for (int x = 0; x < cols; ++x) {
        for (int c = 0; c < 3; ++c) {
            const float band = color[x][c] - below[x][c];
            out[x][c] += band * weight[x];
            delta[x][c] += band * correction[x];
        }
    }
}

void add_band(cv::Mat &acc, const cv::Mat &image, const cv::Mat &up, const cv::Mat &weight,
              cv::Mat *delta = nullptr, const cv::Mat &correction = {}, cv::Rect support = {}) {
    for (int y = 0; y < acc.rows; ++y) {
        auto *out = acc.ptr<cv::Vec3f>(y);
        const auto *color = image.ptr<cv::Vec3f>(y);
        const auto *below = up.ptr<cv::Vec3f>(y);
        const auto *w = weight.ptr<float>(y);
        if (delta && y >= support.y && y < support.br().y) {
            const int x = support.x, row = y - support.y;
            add_row(out, color, below, w, 0, x);
            add_shared_row(out + x, color + x, below + x, w + x, delta->ptr<cv::Vec3f>(row),
                           correction.ptr<float>(row), support.width);
            add_row(out, color, below, w, support.br().x, acc.cols);
        } else {
            add_row(out, color, below, w, 0, acc.cols);
        }
    }
}

void add_lowpass(cv::Mat &acc, const cv::Mat &image, const cv::Mat &weight) {
    for (int y = 0; y < acc.rows; ++y) {
        auto *__restrict out = acc.ptr<cv::Vec3f>(y);
        const auto *__restrict color = image.ptr<cv::Vec3f>(y);
        const auto *__restrict w = weight.ptr<float>(y);
        for (int x = 0; x < acc.cols; ++x) {
            for (int c = 0; c < 3; ++c)
                out[x][c] += color[x][c] * w[x];
        }
    }
}

cv::Mat merge(Pyramid &pyramid, int levels) {
    cv::Mat result = pyramid[levels], expanded;
    for (int i = levels; i-- > 0;) {
        cv::pyrUp(result, expanded, pyramid[i].size());
        cv::add(expanded, pyramid[i], pyramid[i]);
        result = pyramid[i];
    }
    return result;
}

void add_power(cv::Mat &total, const cv::Mat &base, const cv::Mat &mask) {
    for (int y = 0; y < total.rows; ++y) {
        auto *sum = total.ptr<float>(y);
        const auto *weights = base.ptr<float>(y);
        const auto *enabled = mask.ptr<uint8_t>(y);
        for (int x = 0; x < total.cols; ++x) {
            const float square = weights[x] * weights[x];
            sum[x] += enabled[x] ? square * square : 0;
        }
    }
}

void delta_weights(cv::Mat &weight, const cv::Mat &sum, const cv::Mat &mask, cv::Mat &mass) {
    for (int y = 0; y < weight.rows; ++y) {
        auto *out = weight.ptr<float>(y);
        const auto *total = sum.ptr<float>(y);
        const auto *enabled = mask.ptr<uint8_t>(y);
        auto *magnitude = mass.empty() ? nullptr : mass.ptr<float>(y);
        for (int x = 0; x < weight.cols; ++x) {
            const float square = out[x] * out[x];
            out[x] = enabled[x] ? (square * square / total[x] - out[x]) : 0;
        }
        if (magnitude) {
            for (int x = 0; x < weight.cols; ++x)
                magnitude[x] += std::abs(out[x]);
        }
    }
}
} // namespace

cv::Rect padded(cv::Rect core, cv::Size size, int halo, int grid) {
    const int x = std::max(0, core.x - halo) / grid * grid;
    const int y = std::max(0, core.y - halo) / grid * grid;
    const int right = std::min(size.width, ceil_div(core.br().x + halo, grid) * grid);
    const int bottom = std::min(size.height, ceil_div(core.br().y + halo, grid) * grid);
    return {x, y, right - x, bottom - y};
}

void fuse_tile(const std::vector<Plane> &stack, const Coarse &coarse, const Tile &tile, int levels,
               cv::Mat &output, Diagnostics *diagnostics, TaskStats &stats) {
    const cv::Mat enabled = fine_mask(stack, coarse, tile, diagnostics, stats);
    const auto core = tile.core - tile.outer.tl();
    const auto focus = tile.focus - tile.outer.tl();
    const auto fine_core = tile.core - tile.focus.tl();
    const bool detail = cv::countNonZero(enabled) > 0;
    stats.modified += cv::countNonZero(enabled(fine_core));
    const int used_levels = std::max(detail ? 2 : 0, levels);
    WeightGrid base_grid(coarse, tile.outer, true);
    std::unique_ptr<WeightGrid> fine_grid;
    cv::Mat fine_weight, denominator, detail_mass, delta0, delta1;
    cv::Rect coarse_domain = base_grid.domain;
    const cv::Rect reduced_focus(focus.x / 2, focus.y / 2, ceil_div(focus.width, 2), ceil_div(focus.height, 2));
    if (detail) {
        fine_grid = std::make_unique<WeightGrid>(coarse, tile.focus, false);
        coarse_domain |= fine_grid->domain;
        denominator = cv::Mat::zeros(focus.size(), CV_32F);
        delta0 = cv::Mat::zeros(fine_core.size(), CV_32FC3);
        delta1 = cv::Mat::zeros(reduced_focus.size(), CV_32FC3);
        if (diagnostics)
            detail_mass = cv::Mat::zeros(focus.size(), CV_32F);
    }
    std::vector<cv::Mat> normalized(stack.size());
    {
        Timer timer{stats.times[POLLEN_FINE_WEIGHTS]};
        for (size_t i = 0; i < stack.size(); ++i) {
            normalize_coarse(coarse.weights[i], coarse.total, coarse_domain, normalized[i]);
            if (detail) {
                fine_grid->sample(normalized[i], coarse_domain, fine_weight);
                add_power(denominator, fine_weight, enabled);
            }
        }
    }

    // Preserve RC07's two accumulations: its Brightfield base was clipped
    // and rounded before the two finest bands supplied an additive correction.
    Pyramid base, gaussian, weight;
    cv::Mat up, small_delta;
    for (int i = 0; i <= levels; ++i) {
        cv::Size size(ceil_div(tile.outer.width, 1 << i), ceil_div(tile.outer.height, 1 << i));
        base[i] = cv::Mat::zeros(size, CV_32FC3);
    }
    for (size_t i = 0; i < stack.size(); ++i) {
        {
            Timer timer{stats.times[POLLEN_FINE_WEIGHTS]};
            base_grid.sample(normalized[i], coarse_domain, weight[0]);
            if (detail) {
                fine_grid->sample(normalized[i], coarse_domain, fine_weight);
                delta_weights(fine_weight, denominator, enabled, detail_mass);
            }
        }
        {
            Timer timer{stats.times[POLLEN_PYRAMID]};
            stack[i].color(tile.outer).convertTo(gaussian[0], CV_32F);
            for (int j = 1; j <= used_levels; ++j)
                cv::pyrDown(gaussian[j - 1], gaussian[j]);
            for (int j = 1; j <= levels; ++j)
                cv::pyrDown(weight[j - 1], weight[j]);
            if (detail)
                cv::pyrDown(fine_weight, small_delta);
        }
        for (int j = 0; j <= used_levels; ++j) {
            if (j < levels || (detail && j < 2)) {
                Timer timer{stats.times[POLLEN_PYRAMID]};
                cv::pyrUp(gaussian[j + 1], up, gaussian[j].size());
            }
            Timer timer{stats.times[POLLEN_ACCUMULATE]};
            if (j < levels) {
                if (detail && j == 0)
                    add_band(base[j], gaussian[j], up, weight[j], &delta0, fine_weight(fine_core), core);
                else if (detail && j == 1)
                    add_band(base[j], gaussian[j], up, weight[j], &delta1, small_delta, reduced_focus);
                else
                    add_band(base[j], gaussian[j], up, weight[j]);
            } else {
                if (j == levels)
                    add_lowpass(base[j], gaussian[j], weight[j]);
                if (detail && j == 0)
                    add_band(delta0, gaussian[0](core), up(core), fine_weight(fine_core));
                if (detail && j == 1)
                    add_band(delta1, gaussian[1](reduced_focus), up(reduced_focus), small_delta);
            }
        }
    }
    Timer timer{stats.times[POLLEN_RECONSTRUCT]};
    auto brightfield = merge(base, levels)(core);
    if (detail)
        cv::pyrUp(delta1, up, focus.size());
    for (int y = 0; y < core.height; ++y) {
        const auto *original = brightfield.ptr<cv::Vec3f>(y);
        auto *dst = output.ptr<cv::Vec3b>(tile.core.y + y) + tile.core.x;
        const auto *diff = detail ? delta0.ptr<cv::Vec3f>(y) : nullptr;
        const auto *expand = detail ? up.ptr<cv::Vec3f>(fine_core.y + y) + fine_core.x : nullptr;
        for (int x = 0; x < core.width; ++x) {
            for (int c = 0; c < 3; ++c) {
                float value = float(cvRound(std::clamp(original[x][c], 0.0f, 255.0f)));
                if (detail)
                    value += diff[x][c] + expand[x][c];
                dst[x][c] = uint8_t(std::clamp(cvRound(value), 0, 255));
            }
        }
        if (diagnostics && detail) {
            const auto *mass = detail_mass.ptr<float>(fine_core.y + y) + fine_core.x;
            auto *map = diagnostics->detail.ptr<uint8_t>(tile.core.y + y) + tile.core.x;
            for (int x = 0; x < core.width; ++x)
                map[x] = uint8_t(cvRound(std::min(1.0f, 0.5f * mass[x]) * 255));
        }
    }
}
} // namespace pollen
