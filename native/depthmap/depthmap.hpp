#pragma once

#include "../src/pipeline.hpp"
#include <string>

namespace depthmap {
using namespace pollen;

struct Options {
    std::string method, scorer, refinement;
    int k, window, axial, threads, tile;
    float risk;
    bool diagnostic;
};

struct Stats {
    double score = 0, update = 0, refine = 0, sparse = 0, fine = 0;
    uint64_t scored = 0, direct = 0, mixed = 0, complex = 0, sources = 0, fine_samples = 0;
};

struct Rank {
    std::vector<cv::Mat> scores, indices;
    Rank(int k, cv::Size size);
};

struct Candidates {
    Rank layers, peaks;
    cv::Mat width, shoulder, low, high;
    Candidates(const Options &o, cv::Size size);
};

struct Maps {
    cv::Mat image, raw, depth, confidence, competitor, ratio, width, jump, switched, complex;
    std::vector<cv::Mat> retained, indices, scores, weights;
    Maps(cv::Size size, const Options &options);
};

cv::Rect expand(cv::Rect box, cv::Size limit, int halo);
Candidates analyze(const std::vector<Plane> &stack, cv::Rect work, const Options &o, Stats &stats);
void reconstruct(const std::vector<Plane> &stack, cv::Rect core, cv::Rect work, const Options &o,
                 const Candidates &candidates, Maps &out, Stats &stats);
} // namespace depthmap
