#pragma once

#include "../src/pipeline.hpp"

namespace pollen {
class Workers;

namespace source {

constexpr int spacing = 16;
constexpr int max_candidates = 9;
constexpr int max_blend = 3;

struct Options {
    uint32_t top_k = 5, power = 4;
    bool expanded = true, adaptive = true, independent = true, small = true, guard = true;
    bool verify_bands = false, recover_phase = false;
};

struct Stats {
    double phase_wall = 0, selection_wall = 0, reconstruction_wall = 0;
    uint64_t tested = 0, active = 0, changed = 0, protected_anchors = 0, phase_anchors = 0;
};

struct Maps {
    cv::Mat high_raw, mid_raw, high_layers, mid_layers, high_weights, mid_weights;
    cv::Mat confidence, phase, endpoint, repair, phase_layer, phase_weight;
};

uint64_t resident_bytes(cv::Size size, bool diagnostics, uint32_t k);
uint64_t scratch_bytes(size_t planes, int tile_size);
void apply(const std::vector<Plane> &stack, const Coarse &coarse, const std::vector<Tile> &tiles,
           Workers &pool, size_t workers, const Options &options, cv::Mat &output, Maps *maps, Stats &stats);
int fuse_v13(const PollenEdfRequestV1 *request, PollenEdfResultV1 *result, const Options &options,
             Stats &stats, char *error, size_t capacity);

} // namespace source
} // namespace pollen
