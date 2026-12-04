#include "pollen_edf_native.h"
#ifdef POLLEN_STRUCTURE_V12
#include "../structure/structure.hpp"
#endif
#ifdef POLLEN_SOURCE_V13
#include "../source/source.hpp"
#endif

#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {
namespace fs = std::filesystem;

std::string line(std::istream &input) {
    std::string value;
    if (!std::getline(input, value))
        throw std::invalid_argument("Unexpected end of request");
    if (!value.empty() && value.back() == '\r')
        value.pop_back();
    if (value.find('\0') != std::string::npos)
        throw std::invalid_argument("NUL in request");
    return value;
}

template<class T> T number(std::istream &input) {
    const auto text = line(input);
    T value{};
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != text.data() + text.size())
        throw std::invalid_argument("Request option must be an unsigned integer");
    return value;
}

int __cdecl progress(void *, const char *phase) {
    std::cout << phase << std::endl;
    return 0;
}

#ifdef POLLEN_SOURCE_V13
bool flag(std::istream &input) {
    const auto value = number<uint32_t>(input);
    if (value > 1)
        throw std::invalid_argument("V1.3 flags must be 0 or 1");
    return value != 0;
}

pollen::source::Options read_options(std::istream &input, bool refinement) {
    pollen::source::Options opt;
    opt.top_k = number<uint32_t>(input);
    opt.power = number<uint32_t>(input);
    if (opt.top_k < 3 || opt.top_k > pollen::source::max_candidates || opt.top_k % 2 != 1 ||
        (opt.power != 1 && opt.power != 2 && opt.power != 4 && opt.power != 6 && opt.power != 8))
        throw std::invalid_argument("V1.3 top K must be 3, 5, 7 or 9 and power must be 1, 2, 4, 6 or 8");
    opt.expanded = flag(input);
    opt.adaptive = flag(input);
    opt.independent = flag(input);
    opt.small = flag(input);
    opt.guard = flag(input);
    if (refinement) {
        opt.verify_bands = flag(input);
        opt.recover_phase = flag(input);
    }
    return opt;
}
#endif

void stats(const fs::path &output, const PollenEdfResultV1 &data, uint32_t count, uint32_t extent
#ifdef POLLEN_SOURCE_V13
           , const pollen::source::Options &options, const pollen::source::Stats &source
#elif defined(POLLEN_STRUCTURE_V12)
           , pollen::structure::Method method, const pollen::structure::Stats &structure
#endif
) {
    static constexpr std::array<const char *, POLLEN_STAGE_COUNT> names = {
        "read", "hash", "decode", "grayscale", "coarse_score", "coarse_selection",
        "coarse_weights", "structure_scan", "native_score", "weight_interpolation_normalization",
        "pyramid_build", "band_accumulation", "reconstruction", "output_encode", "output_write"
    };
    std::ofstream stream(output, std::ios::binary);
    stream << std::setprecision(10)
        << "{\n  \"source_size\": [" << data.width << ", " << data.height << "],"
        << "\n  \"score_grid\": [" << data.coarse_width << ", " << data.coarse_height << "],"
        << "\n  \"decoded_frames\": " << count << ','
        << "\n  \"tile_size\": " << extent << ','
        << "\n  \"tiles\": " << data.tiles << ','
        << "\n  \"opencl\": false,"
        << "\n  \"input_workers\": " << data.input_workers << ','
        << "\n  \"tile_workers\": " << data.tile_workers << ','
        << "\n  \"peak_rss_bytes\": " << data.peak_rss_bytes << ','
        << "\n  \"rss_after_bytes\": " << data.rss_after_bytes << ','
        << "\n  \"memory_estimate_bytes\": " << data.estimated_memory << ','
        << "\n  \"input_bytes\": " << data.input_bytes << ','
        << "\n  \"native_scored_pixel_planes\": " << data.native_scored_pixel_planes << ','
        << "\n  \"native_scored_pixel_plane_fraction\": "
        << data.native_scored_pixel_planes / (double(data.width) * data.height * count) << ','
        << "\n  \"eligible_native_pixels\": " << data.eligible_native_pixels << ','
        << "\n  \"enabled_detail_pixels\": " << data.modified_detail_pixels << ','
        << "\n  \"worker_seconds\": " << data.worker_seconds << ','
        << "\n  \"cpu_seconds\": " << data.cpu_seconds << ','
        << "\n  \"mean_cpu_cores\": " << data.cpu_seconds / data.worker_seconds << ','
        << "\n  \"ingestion_wall_seconds\": " << data.ingestion_wall_seconds << ','
        << "\n  \"selection_wall_seconds\": " << data.selection_wall_seconds << ','
        << "\n  \"tile_wall_seconds\": " << data.tile_wall_seconds << ','
        << "\n  \"temporary_stack_bytes\": 0,"
        << "\n  \"task_seconds\": {";
    for (size_t i = 0; i < names.size(); ++i) {
        if (i)
            stream << ',';
        stream << "\n    \"" << names[i] << "\": " << data.phase_seconds[i];
    }
    stream << "\n  }";
#ifdef POLLEN_SOURCE_V13
    stream << ",\n  \"source_guided\": {"
           << "\n    \"phase_wall_s\": " << source.phase_wall << ','
           << "\n    \"selection_wall_s\": " << source.selection_wall << ','
           << "\n    \"reconstruction_wall_s\": " << source.reconstruction_wall << ','
           << "\n    \"grid_spacing\": " << pollen::source::spacing << ','
           << "\n    \"top_k\": " << options.top_k << ','
           << "\n    \"tested_planes\": " << source.tested << ','
           << "\n    \"active_anchors\": " << source.active << ','
           << "\n    \"protected_anchors\": " << source.protected_anchors << ','
           << "\n    \"phase_anchors\": " << source.phase_anchors << ','
           << "\n    \"changed_pixels\": " << source.changed << "\n  }";
#elif defined(POLLEN_STRUCTURE_V12)
    stream << ",\n  \"structure\": {"
           << "\n    \"method\": \"" << pollen::structure::method_name(method) << "\","
           << "\n    \"baseline_tile_size\": 192,"
           << "\n    \"structure_tiles\": " << structure.tiles << ','
           << "\n    \"wall_s\": " << structure.wall << ','
           << "\n    \"focus_task_s\": " << structure.focus << ','
           << "\n    \"reconstruction_task_s\": " << structure.reconstruction << ','
           << "\n    \"tile_anchor_visits\": " << structure.anchors << ','
           << "\n    \"detail_anchor_visits\": " << structure.detail_anchors << ','
           << "\n    \"phase_anchor_visits\": " << structure.phase_anchors << ','
           << "\n    \"endpoint_anchor_visits\": " << structure.endpoint_anchors << ','
           << "\n    \"geometry_veto_visits\": " << structure.geometry_vetoes << ','
           << "\n    \"tested_plane_anchor_visits\": " << structure.tested_planes << ','
           << "\n    \"changed_pixels\": " << structure.changed << "\n  }";
#endif
    stream << "\n}\n";
    stream.close();
    if (!stream)
        throw std::runtime_error("Could not save stages.json");
}

int run(const fs::path &spec) {
    std::ifstream input(spec, std::ios::binary);
#ifdef POLLEN_SOURCE_V13
    const auto protocol = line(input);
    const bool refinement = protocol == "POLLEN_SOURCE_V13_R2";
    if (protocol != "POLLEN_SOURCE_V13" && !refinement)
        throw std::invalid_argument("Unknown request format");
#else
#ifdef POLLEN_STRUCTURE_V12
    const std::string_view protocol = "POLLEN_STRUCTURE_V12";
#else
    const std::string_view protocol = "POLLEN_EDF_V1";
#endif
    if (line(input) != protocol)
        throw std::invalid_argument("Unknown request format");
#endif
    PollenEdfRequestV1 request{};
    request.struct_size = sizeof(request);
    request.abi_version = POLLEN_EDF_ABI_V1;
    request.threads = number<uint32_t>(input);
    request.tile_size = number<uint32_t>(input);
    request.memory_budget = number<uint64_t>(input);
    request.diagnostics = number<uint32_t>(input);
    const auto output = line(input);
#ifdef POLLEN_SOURCE_V13
    const auto options = read_options(input, refinement);
#elif defined(POLLEN_STRUCTURE_V12)
    const auto method = pollen::structure::method_from_string(line(input));
#endif
    request.output_dir_utf8 = output.c_str();
    request.progress = progress;
    std::vector<std::string> paths, hashes;
    while (input.peek() != EOF) {
        const auto entry = line(input);
        const auto separator = entry.find('\t');
        if (separator == std::string::npos || paths.size() == 65535)
            throw std::invalid_argument("Expected hash and path separated by a tab, up to 65535 frames");
        hashes.push_back(entry.substr(0, separator));
        paths.push_back(entry.substr(separator + 1));
    }
    std::vector<PollenEdfFrameV1> frames;
    frames.reserve(paths.size());
    for (size_t i = 0; i < paths.size(); ++i)
        frames.push_back({paths[i].c_str(), hashes[i].empty() ? nullptr : hashes[i].c_str()});
    request.frames = frames.data();
    request.frame_count = uint32_t(frames.size());
    PollenEdfResultV1 result{};
    result.struct_size = sizeof(result);
    std::array<char, 4096> error{};
#ifdef POLLEN_SOURCE_V13
    pollen::source::Stats source;
    const auto status = pollen::source::fuse_v13(&request, &result, options, source, error.data(), error.size());
#elif defined(POLLEN_STRUCTURE_V12)
    pollen::structure::Stats structure;
    const auto status = pollen::structure::fuse_v12(&request, &result, method, structure, error.data(), error.size());
#else
    std::cout << pollen_edf_build_info() << std::endl;
    const auto status = pollen_edf_fuse_v1(&request, &result, error.data(), error.size());
#endif
    if (status != POLLEN_EDF_OK) {
        std::cerr << error.data() << '\n';
        return status;
    }
    stats(fs::u8path(output) / "stages.json", result, request.frame_count, request.tile_size
#ifdef POLLEN_SOURCE_V13
          , options, source
#elif defined(POLLEN_STRUCTURE_V12)
          , method, structure
#endif
    );
    return 0;
}
} // namespace

int wmain(int argc, wchar_t **argv) {
    try {
        if (argc == 2 && std::wstring(argv[1]) == L"--version") {
#ifdef POLLEN_SOURCE_V13
            std::cout << "PollenEDF-Source 1.3.0 / OpenCV " << CV_VERSION << " / CPU\n";
#elif defined(POLLEN_STRUCTURE_V12)
            std::cout << "PollenEDF-Structure 1.2.0 / OpenCV " << CV_VERSION << " / CPU\n";
#else
            std::cout << pollen_edf_build_info() << "\nABI " << pollen_edf_abi_version() << '\n';
#endif
            return 0;
        }
        if (argc == 3 && std::wstring(argv[1]) == L"--request")
            return run(argv[2]);
#ifdef POLLEN_STRUCTURE_V12
        if (argc == 2 && std::wstring(argv[1]) == L"--session") {
            std::string spec;
            while (std::getline(std::cin, spec)) {
                if (!spec.empty() && spec.back() == '\r')
                    spec.pop_back();
                if (spec.empty())
                    break;
                const int status = run(fs::u8path(spec));
                std::cout << "REQUEST_COMPLETE " << status << std::endl;
                if (status != 0)
                    return status;
            }
            return 0;
        }
#ifdef POLLEN_SOURCE_V13
        std::cout << "Usage: pollen-edf-source --request PATH | --session | --version | --help\n"
                  << "POLLEN_SOURCE_V13 UTF-8 lines: threads, tile size, memory bytes, diagnostics, output,\n"
                  << "top K, power, expanded, adaptive, independent, small, guard, SHA256<TAB>path ...\n"
                  << "POLLEN_SOURCE_V13_R2 adds verify bands and recover phase flags before the inputs.\n";
#else
        std::cout << "Usage: pollen-edf-structure --request PATH | --session | --version | --help\n"
                  << "POLLEN_STRUCTURE_V12 UTF-8 lines: threads, tile size, memory bytes, diagnostics, output,\n"
                  << "method (detail, bands, phase-fine, phase, phase-soft), SHA256<TAB>path ...\n";
#endif
#else
        std::cout << "Usage: pollen-edf-native --request PATH | --version | --help\n"
                  << "UTF-8 request: POLLEN_EDF_V1, threads, tile size, memory bytes (0=auto),\n"
                  << "diagnostics (0 or 1), output directory, and ordered SHA256<TAB>path entries.\n"
                  << "Use one item per line and an empty hash field for an unverified input.\n";
#endif
        return argc == 2 && std::wstring(argv[1]) == L"--help" ? 0 : POLLEN_EDF_INVALID;
    } catch (const std::exception &exception) {
        std::cerr << exception.what() << '\n';
        return POLLEN_EDF_FAILED;
    }
}
