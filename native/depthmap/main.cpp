#include "depthmap.hpp"
#include "../src/workers.hpp"
#include <opencv2/core/ocl.hpp>
#include <charconv>
#include <fstream>
#include <iomanip>
#include <iostream>

namespace depthmap {
namespace fs = std::filesystem;
namespace {
std::string line(std::istream &in) {
    std::string s;
    if (!std::getline(in, s))
        throw std::invalid_argument("Incomplete depth map request");
    if (!s.empty() && s.back() == '\r')
        s.pop_back();
    if (s.empty() || s.find('\0') != s.npos)
        throw std::invalid_argument("Empty or invalid request field");
    return s;
}
uint64_t number(std::istream &in, uint64_t lo, uint64_t hi) {
    auto s = line(in);
    uint64_t value = 0;
    auto parsed = std::from_chars(s.data(), s.data() + s.size(), value);
    if (parsed.ec != std::errc() || parsed.ptr != s.data() + s.size() || value < lo || value > hi)
        throw std::invalid_argument("Integer option out of range: " + s);
    return value;
}
std::string choice(std::istream &in, std::initializer_list<const char *> allowed) {
    auto s = line(in);
    if (std::find(allowed.begin(), allowed.end(), s) == allowed.end())
        throw std::invalid_argument("Unknown option: " + s);
    return s;
}
double startup() {
    FILETIME now, created, exited, kernel, user;
    GetSystemTimePreciseAsFileTime(&now);
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        return 0;
    auto ticks = [](FILETIME t) { return (uint64_t(t.dwHighDateTime) << 32) | t.dwLowDateTime; };
    return double(ticks(now) - ticks(created)) * 1e-7;
}

void run(const fs::path &file, double launch) {
    const auto start = Time::now();
    std::ifstream in(file, std::ios::binary);
    if (line(in) != "POLLEN_DEPTHMAP_V1")
        throw std::invalid_argument("Unknown request format");
    Options o{};
    o.threads = int(number(in, 1, 128));
    o.tile = int(number(in, 128, 768));
    if (o.tile % 32)
        throw std::invalid_argument("Tile size must be a multiple of 32");
    const auto budget = memory_budget(number(in, 0, UINT64_MAX));
    o.diagnostic = bool(number(in, 0, 1));
    fs::path output = fs::u8path(line(in));
    o.method = choice(in, {"DM01", "DM02", "DM03", "DM04", "DM05", "DM06", "DH01", "DH02"});
    o.scorer = choice(in, {"ml", "sml", "tenengrad", "dog", "variance", "multiscale", "noise"});
    o.refinement = choice(in, {"none", "median", "confidence", "guided", "edge", "candidate"});
    o.k = int(number(in, 1, 5));
    o.window = int(number(in, 1, 31));
    o.axial = int(number(in, 1, 5));
    o.risk = float(number(in, 0, 100)) / 100;
    const int repeats = int(number(in, 1, 20));
    if (o.k == 4 || !(o.window % 2) || !(o.axial % 2))
        throw std::invalid_argument("Unsupported K or filter width");
    std::vector<std::string> paths, hashes;
    while (in.peek() != EOF) {
        auto entry = line(in);
        auto tab = entry.find('\t');
        if (tab == entry.npos || tab + 1 == entry.size() || paths.size() >= 65535)
            throw std::invalid_argument("Expected SHA256<TAB>path");
        auto digest = entry.substr(0, tab);
        if (!digest.empty() &&
            (digest.size() != 64 || digest.find_first_not_of("0123456789abcdefABCDEF") != digest.npos))
            throw std::invalid_argument("Malformed SHA256");
        paths.push_back(entry.substr(tab + 1));
        hashes.push_back(digest);
    }
    const int n = int(paths.size());
    if (n < 2 || !fs::is_directory(output) || !fs::is_empty(output))
        throw std::invalid_argument("Need two or more frames and an empty output directory");
    cv::setNumThreads(1);
    cv::ocl::setUseOpenCL(false);
    std::cout << "Verifying and decoding " << n << " frames" << std::endl;
    const auto ingestion_start = Time::now();
    constexpr uint64_t MiB = 1ull << 20;
    if (budget < 160 * MiB)
        throw std::invalid_argument("Memory budget below 160 MiB");
    std::vector<Plane> stack(n);
    std::vector<TaskStats> input(n);
    auto decode = [&](int i, uint64_t max_pixels) {
        stack[i] = decode_frame({paths[i].c_str(), hashes[i].empty() ? nullptr : hashes[i].c_str()},
                                max_pixels, input[i]);
    };
    decode(0, std::min(32 * MiB, (budget - 96 * MiB) / 16));
    cv::Size size = stack[0].color.size();
    uint64_t pixels = area(size);
    int slots = o.method == "DM03" ? 3 : o.k;
    uint64_t resident = 64 * MiB + pixels * (4ull * n + 3 + (o.diagnostic ? 12 + 6 * slots + 2 * o.k : 0));
    uint64_t decoder = 96 * MiB + pixels * 8;
    uint64_t scratch =
        4 * MiB + area({std::min(size.width, o.tile + 64), std::min(size.height, o.tile + 64)}) * 256;
    if (budget <= resident || budget - resident < std::max(scratch, decoder))
        throw std::invalid_argument("Decoded stack and worker buffers exceed the memory budget");
    std::vector<cv::Rect> tiles;
    for (int y = 0; y < size.height; y += o.tile)
        for (int x = 0; x < size.width; x += o.tile)
            tiles.emplace_back(x, y, std::min(o.tile, size.width - x), std::min(o.tile, size.height - y));
    int dec = int(std::min<uint64_t>({uint64_t(n - 1), uint64_t(o.threads), (budget - resident) / decoder}));
    int workers = int(std::min<uint64_t>({tiles.size(), uint64_t(o.threads), (budget - resident) / scratch}));
    Workers pool(std::max(dec, workers));
    pool.run(n - 1, dec, [&](size_t j, size_t) {
        decode(int(j + 1), pixels);
        if (stack[j + 1].color.size() != size)
            throw std::invalid_argument("Frame dimensions differ");
    });
    const double ingestion = seconds(ingestion_start);
    Times io{};
    for (const auto &s : input)
        for (int j = 0; j < POLLEN_STAGE_COUNT; ++j)
            io[j] += s.times[j];
    Maps maps(size, o);
    std::vector<Stats> tasks;
    std::vector<double> compute;
    for (int r = 0; r < repeats; ++r) {
        std::cout << "Focus analysis and reconstruction " << r + 1 << "/" << repeats << " (" << tiles.size()
                  << " tiles)" << std::endl;
        tasks.assign(tiles.size(), {});
        const auto begin = Time::now();
        pool.run(tiles.size(), workers, [&](size_t i, size_t) {
            auto core = tiles[i];
            auto work = expand(core, size, o.method == "DM01" && !o.diagnostic ? 0 : 5);
            auto candidates = analyze(stack, work, o, tasks[i]);
            reconstruct(stack, core, work, o, candidates, maps, tasks[i]);
        });
        compute.push_back(seconds(begin));
    }
    Stats sum{};
    for (const auto &t : tasks) {
        sum.score += t.score;
        sum.update += t.update;
        sum.refine += t.refine;
        sum.sparse += t.sparse;
        sum.fine += t.fine;
        sum.scored += t.scored;
        sum.direct += t.direct;
        sum.mixed += t.mixed;
        sum.complex += t.complex;
        sum.sources += t.sources;
        sum.fine_samples += t.fine_samples;
    }
    std::cout << "Encoding and flushing output" << std::endl;
    const auto pending = output / ".depthmap-pending";
    if (!fs::create_directory(pending))
        throw std::runtime_error("Output is busy");
    std::vector<fs::path> published;
    try {
        auto save = [&](std::string name, const cv::Mat &m) { save_png(pending / (name + ".png"), m, io); };
        save("fused", maps.image);
        if (o.diagnostic) {
            save("raw-best", maps.raw);
            save("depth-index", maps.depth);
            save("confidence", maps.confidence);
            save("competitor", maps.competitor);
            save("competition", maps.ratio);
            save("peak-width", maps.width);
            save("discontinuity", maps.jump);
            save("switched", maps.switched);
            save("complex", maps.complex);
            for (int j = 0; j < o.k; ++j)
                save("retained-" + std::to_string(j + 1), maps.retained[j]);
            for (int j = 0; j < slots; ++j) {
                auto id = std::to_string(j + 1);
                save("source-" + id, maps.indices[j]);
                save("score-" + id, maps.scores[j]);
                save("weight-" + id, maps.weights[j]);
            }
        }
        std::ofstream f(pending / "stages.json");
        f << std::setprecision(10) << "{\n";
        auto field = [&](const char *key, auto val) { f << "  \"" << key << "\": " << val << ",\n"; };
        field("process_start_s", launch);
        field("width", size.width);
        field("height", size.height);
        field("frames", n);
        field("input_workers", dec);
        field("tile_workers", workers);
        field("ingestion_wall_s", ingestion);
        field("read_task_s", io[POLLEN_READ]);
        field("hash_task_s", io[POLLEN_HASH]);
        field("decode_task_s", io[POLLEN_DECODE]);
        field("gray_task_s", io[POLLEN_GRAYSCALE]);
        field("score_task_s", sum.score);
        field("candidate_task_s", sum.update);
        field("refine_task_s", sum.refine);
        field("sparse_task_s", sum.sparse);
        field("fine_task_s", sum.fine);
        field("encode_s", io[POLLEN_ENCODE]);
        field("flush_write_s", io[POLLEN_WRITE]);
        field("worker_wall_s", seconds(start));
        field("process_cpu_s", cpu_seconds());
        field("peak_working_set", memory_counters().PeakWorkingSetSize);
        field("stack_temp_bytes", 0);
        field("score_pixel_planes", sum.scored);
        field("direct_pixels", sum.direct);
        field("sparse_pixels", sum.mixed);
        field("complex_pixels", sum.complex);
        field("contributing_sources", sum.sources);
        field("multiscale_taps", sum.fine_samples);
        f << "  \"opencl\": false, \"compute_wall_s\": [";
        for (size_t j = 0; j < compute.size(); ++j)
            f << (j ? ", " : "") << compute[j];
        f << "]\n}\n";
        f.close();
        if (!f)
            throw std::runtime_error("Could not write stages.json");
        std::vector<fs::path> files;
        for (const auto &entry : fs::directory_iterator(pending))
            files.push_back(entry.path());
        for (const auto &path : files) {
            auto dst = output / path.filename();
            fs::rename(path, dst);
            published.push_back(dst);
        }
        fs::remove(pending);
    } catch (...) {
        std::error_code ec;
        for (const auto &path : published)
            fs::remove(path, ec);
        fs::remove_all(pending, ec);
        throw;
    }
}
} // namespace
} // namespace depthmap

int wmain(int argc, wchar_t **argv) {
    auto launch = depthmap::startup();
    try {
#ifdef POLLEN_DEPTHMAP_BENCH
        if (argc == 2 && std::wstring(argv[1]) == L"--session") {
            std::string request;
            while (std::getline(std::cin, request)) {
                if (request.empty())
                    break;
                if (request.back() == '\r')
                    request.pop_back();
                depthmap::run(std::filesystem::u8path(request), launch);
                std::cout << "REQUEST_COMPLETE" << std::endl;
                launch = 0;
            }
            return 0;
        }
#endif
        if (argc == 3 && std::wstring(argv[1]) == L"--request") {
            depthmap::run(argv[2], launch);
            return 0;
        }
        if (argc == 2 && std::wstring(argv[1]) == L"--version") {
            std::cout << "PollenEDF-DepthMap 1.1.0 / OpenCV " << CV_VERSION << " / CPU\n";
            return 0;
        }
        std::cout << "pollen-edf-depthmap --request PATH | --version | --help\n"
                  << "POLLEN_DEPTHMAP_V1 UTF-8 lines: threads, tile, memory bytes, diagnostics, output,\n"
                  << "method, scorer, refinement, K, window, axial, risk percent, compute repeats, "
                     "SHA256<TAB>path ...\n";
        return argc == 2 && std::wstring(argv[1]) == L"--help" ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
