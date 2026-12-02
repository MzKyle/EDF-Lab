#pragma once

#include "pollen_edf_native.h"

#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <filesystem>
#include <stdexcept>
#include <vector>

namespace pollen {

using Time = std::chrono::steady_clock;
inline double seconds(Time::time_point begin) {
    return std::chrono::duration<double>(Time::now() - begin).count();
}

using Times = std::array<double, POLLEN_STAGE_COUNT>;

struct Timer {
    double &destination;
    Time::time_point start = Time::now();
    ~Timer() { destination += seconds(start); }
};

inline uint64_t area(cv::Size size) {
    return uint64_t(size.width) * size.height;
}

inline int ceil_div(int n, int d) { return (n + d - 1) / d; }

struct Plane {
    cv::Mat color, gray;
};

struct Coarse {
    cv::Size full, grid;
    int scale;
    std::vector<cv::Mat> weights; // CV_16F score volume, then unnormalized focal weights.
    cv::Mat guide, labels, confidence, total, remote, credible;
    Coarse(cv::Size size, int count);
};

struct Tile {
    cv::Rect core, outer, focus;
};

struct TaskStats {
    Times times{};
    uint64_t input_bytes = 0, scored = 0, eligible = 0, modified = 0;
};

struct Diagnostics {
    cv::Mat labels, confidence, detail, active;
};

Plane decode_frame(const PollenEdfFrameV1 &input, uint64_t pixel_limit, TaskStats &stats);
void save_png(const std::filesystem::path &path, const cv::Mat &image, Times &times);
void score_coarse(const cv::Mat &gray, Coarse &coarse, int plane, cv::Mat &guide);
void rank_coarse(Coarse &coarse, cv::Range rows, cv::Mat &strongest);
void weight_coarse(Coarse &coarse, cv::Range rows, const cv::Mat &strongest, const cv::Mat &primary);

struct AxisSample {
    int low, high;
    float fraction;
};

std::vector<AxisSample> interpolation(int origin, int length, int reduced, int full, bool opencv);
cv::Mat fine_mask(const std::vector<Plane> &stack, const Coarse &coarse, const Tile &tile,
                  Diagnostics *diagnostics, TaskStats &stats);
void fuse_tile(const std::vector<Plane> &stack, const Coarse &coarse, const Tile &tile, int levels,
               cv::Mat &output, Diagnostics *diagnostics, TaskStats &stats);
cv::Rect padded(cv::Rect core, cv::Size size, int halo, int grid);

} // namespace pollen
