#include "pollen_edf_native.h"

#include <array>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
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

void stats(const fs::path &output, const PollenEdfResultV1 &data, uint32_t count, uint32_t extent) {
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
    stream << "\n  }\n}\n";
    stream.close();
    if (!stream)
        throw std::runtime_error("Could not save stages.json");
}

int run(const fs::path &spec) {
    std::ifstream input(spec, std::ios::binary);
    if (line(input) != "POLLEN_EDF_V1")
        throw std::invalid_argument("Unknown request format");
    PollenEdfRequestV1 request{};
    request.struct_size = sizeof(request);
    request.abi_version = POLLEN_EDF_ABI_V1;
    request.threads = number<uint32_t>(input);
    request.tile_size = number<uint32_t>(input);
    request.memory_budget = number<uint64_t>(input);
    request.diagnostics = number<uint32_t>(input);
    const auto output = line(input);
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
    std::cout << pollen_edf_build_info() << std::endl;
    const auto status = pollen_edf_fuse_v1(&request, &result, error.data(), error.size());
    if (status != POLLEN_EDF_OK) {
        std::cerr << error.data() << '\n';
        return status;
    }
    stats(fs::u8path(output) / "stages.json", result, request.frame_count, request.tile_size);
    return 0;
}
} // namespace

int wmain(int argc, wchar_t **argv) {
    try {
        if (argc == 2 && std::wstring(argv[1]) == L"--version") {
            std::cout << pollen_edf_build_info() << "\nABI " << pollen_edf_abi_version() << '\n';
            return 0;
        }
        if (argc == 3 && std::wstring(argv[1]) == L"--request")
            return run(argv[2]);
        std::cout << "Usage: pollen-edf-native --request PATH | --version | --help\n"
                  << "UTF-8 request: POLLEN_EDF_V1, threads, tile size, memory bytes (0=auto),\n"
                  << "diagnostics (0 or 1), output directory, and ordered SHA256<TAB>path entries.\n"
                  << "Use one item per line and an empty hash field for an unverified input.\n";
        return argc == 2 && std::wstring(argv[1]) == L"--help" ? 0 : POLLEN_EDF_INVALID;
    } catch (const std::exception &exception) {
        std::cerr << exception.what() << '\n';
        return POLLEN_EDF_FAILED;
    }
}
