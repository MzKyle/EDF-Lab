#pragma once

#include "../src/pipeline.hpp"
#include <string_view>

namespace pollen {
class Workers;

namespace structure {

enum class Method { detail, bands, phase_fine, phase, phase_soft };
Method method_from_string(std::string_view name);
const char *method_name(Method method);

struct Stats {
    double wall = 0, focus = 0, reconstruction = 0;
    size_t tiles = 0;
    uint64_t anchors = 0, detail_anchors = 0, phase_anchors = 0, endpoint_anchors = 0;
    uint64_t geometry_vetoes = 0, tested_planes = 0, changed = 0;
    Stats &operator+=(const Stats &other);
};

struct Maps {
    cv::Mat conventional, high, mid, bright, dark, endpoint, risk, high_weight, mid_weight, phase_weight;
    void create(cv::Size size);
};

constexpr int spacing = 8;
constexpr uint64_t diagnostic_bytes = 15;

struct Candidate {
    int layer = -1;
    float strength = 0, trust = 0;
};

struct Evidence {
    Candidate conventional, high, mid, bright, dark;
    bool endpoint = false;
    float phase_risk = 0;
};

Evidence analyze(const std::vector<Plane> &stack, const cv::Mat &base, const Coarse &coarse,
                 cv::Point anchor, Stats &stats, bool phase);
void apply(const std::vector<Plane> &stack, const Coarse &coarse, const std::vector<Tile> &tiles,
           Workers &pool, size_t workers, Method method, cv::Mat &output, Maps *maps, Stats &stats);

int fuse_v12(const PollenEdfRequestV1 *request, PollenEdfResultV1 *result, Method method,
             Stats &stats, char *error, size_t capacity);

} // namespace structure
} // namespace pollen
