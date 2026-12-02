#include "pipeline.hpp"

#include <windows.h>
#include <psapi.h>
#include <opencv2/core/ocl.hpp>

#include <atomic>
#include <condition_variable>
#include <cstring>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>

namespace pollen {
namespace {
namespace fs = std::filesystem;
constexpr uint64_t mib = 1024ull * 1024;
constexpr uint64_t auto_budget = 5 * 1024 * mib;

struct Cancelled : std::exception {};

class Workers {
public:
    explicit Workers(size_t count) {
        threads_.reserve(count);
        try {
            for (size_t id = 0; id < count; ++id)
                threads_.emplace_back([this, id] { consume(id); });
        } catch (...) {
            stop();
            throw;
        }
    }
    ~Workers() { stop(); }

    void run(size_t tasks, size_t limit, std::function<void(size_t, size_t)> worker) {
        std::unique_lock<std::mutex> lock(lock_);
        worker_ = std::move(worker);
        failure_ = nullptr;
        next_ = 0;
        tasks_ = tasks;
        limit_ = limit;
        remaining_ = threads_.size();
        ++generation_;
        ready_.notify_all();
        finished_.wait(lock, [this] { return remaining_ == 0; });
        worker_ = nullptr;
        if (failure_)
            std::rethrow_exception(failure_);
    }

private:
    void stop() {
        {
            std::lock_guard<std::mutex> lock(lock_);
            stopped_ = true;
        }
        ready_.notify_all();
        for (auto &thread : threads_)
            thread.join();
    }

    void consume(size_t id) {
        size_t seen = 0;
        for (;;) {
            std::unique_lock<std::mutex> lock(lock_);
            ready_.wait(lock, [&] { return stopped_ || generation_ != seen; });
            if (stopped_)
                return;
            seen = generation_;
            lock.unlock();
            try {
                if (id < limit_) {
                    for (size_t index = next_++; index < tasks_; index = next_++)
                        worker_(index, id);
                }
            } catch (...) {
                lock.lock();
                if (!failure_)
                    failure_ = std::current_exception();
                next_ = tasks_;
                lock.unlock();
            }
            lock.lock();
            if (--remaining_ == 0)
                finished_.notify_one();
        }
    }

    std::vector<std::thread> threads_;
    std::mutex lock_;
    std::condition_variable ready_, finished_;
    std::atomic<size_t> next_{0};
    std::function<void(size_t, size_t)> worker_;
    std::exception_ptr failure_;
    size_t generation_ = 0, remaining_ = 0, tasks_ = 0, limit_ = 0;
    bool stopped_ = false;
};

double cpu_seconds() {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        return 0.0;
    const auto seconds_for = [](const FILETIME &f) {
        return double((uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-7;
    };
    return seconds_for(kernel) + seconds_for(user);
}

uint64_t memory_budget(uint64_t limit) {
    if (limit)
        return limit;
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory))
        return auto_budget;
    return std::min(auto_budget, memory.ullAvailPhys / 4 * 3);
}

PROCESS_MEMORY_COUNTERS memory_counters() {
    PROCESS_MEMORY_COUNTERS memory{};
    GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory));
    return memory;
}

void checkpoint(const PollenEdfRequestV1 &request, const char *phase) {
    if (request.progress && request.progress(request.user, phase))
        throw Cancelled();
}

void accumulate(PollenEdfResultV1 &result, const TaskStats &stats) {
    for (size_t i = 0; i < stats.times.size(); ++i)
        result.phase_seconds[i] += stats.times[i];
    result.input_bytes += stats.input_bytes;
    result.native_scored_pixel_planes += stats.scored;
    result.eligible_native_pixels += stats.eligible;
    result.modified_detail_pixels += stats.modified;
}

int level_count(cv::Size size) {
    int levels = 0;
    for (int d = std::min(size.width, size.height); d >= 4 && levels < 3; d /= 2)
        ++levels;
    return levels;
}

std::vector<Tile> partition(cv::Size size, int tile_size, int levels) {
    std::vector<Tile> tiles;
    // Three reductions and expansions need less than 32 camera pixels of
    // support. Start each window on the same decimation phase as the image.
    const int halo = levels == 3 ? 32 : 16;
    for (int y = 0; y < size.height; y += tile_size) {
        for (int x = 0; x < size.width; x += tile_size) {
            const cv::Rect core(x, y, std::min(tile_size, size.width - x), std::min(tile_size, size.height - y));
            tiles.push_back({core, padded(core, size, halo, 8), padded(core, size, 8, 8)});
        }
    }
    return tiles;
}

class Outputs {
public:
    Outputs(fs::path directory, Times &times) : root_(std::move(directory)), times_(times) {}
    ~Outputs() {
        if (!committed_) {
            for (const auto &file : files_) {
                std::error_code error;
                fs::remove(file, error);
            }
        }
    }
    void write(const char *name, const cv::Mat &image) {
        const fs::path final_file = root_ / name;
        const fs::path temp = final_file.wstring() + L".part";
        files_.push_back(temp);
        save_png(temp, image, times_);
        fs::rename(temp, final_file);
        files_.back() = final_file;
    }
    void commit() { committed_ = true; }

private:
    fs::path root_;
    Times &times_;
    std::vector<fs::path> files_;
    bool committed_ = false;
};

void fuse(const PollenEdfRequestV1 &request, PollenEdfResultV1 &result, const fs::path &root) {
    static std::once_flag settings;
    std::call_once(settings, [] {
        cv::setNumThreads(1);
        cv::ocl::setUseOpenCL(false);
    });
    const auto start = Time::now();
    const double cpu_started = cpu_seconds();
    auto phase = start;
    checkpoint(request, "read / hash / decode / coarse score");
    const auto count = request.frame_count;
    const auto budget = memory_budget(request.memory_budget);
    if (budget < 160 * mib)
        throw std::invalid_argument("Memory budget is below 160 MiB");
    std::vector<Plane> stack(count);
    TaskStats initial;
    const auto first_limit = std::min<uint64_t>(32 * mib, (budget - 96 * mib) / 16);
    stack[0] = decode_frame(request.frames[0], first_limit, initial);
    const cv::Size size = stack[0].color.size();
    const uint64_t pixels = area(size);
    if (pixels > (32ull << 20) || size.width > 16384 || size.height > 16384)
        throw std::invalid_argument("Image dimensions exceed the Native v1 limits");
    if (pixels * count * 4 > budget)
        throw std::invalid_argument("Decoded stack exceeds the memory budget");
    const int tile_size = int(request.tile_size), levels = level_count(size);
    const auto tiles = partition(size, tile_size, levels);
    Coarse coarse(size, int(count));
    const uint64_t grid_pixels = area(coarse.grid);
    const uint64_t resident = 64 * mib + pixels * (count * 4 + (request.diagnostics ? 10 : 5)) +
        grid_pixels * (count * 2 + 32);
    const uint64_t input_scratch = 96 * mib + pixels * 8 + grid_pixels * 44;
    const uint64_t work_area = area({std::min(size.width, tile_size + 64), std::min(size.height, tile_size + 64)});
    const uint64_t tile_scratch = 4 * mib + work_area * (128 + count * 5);
    if (budget <= resident || budget - resident < std::max(input_scratch, tile_scratch))
        throw std::invalid_argument("Memory budget is too small for one worker");
    const auto input_workers = std::min<uint64_t>({request.threads, count, (budget - resident) / input_scratch});
    const auto tile_workers = std::min<uint64_t>({request.threads, tiles.size(), (budget - resident) / tile_scratch});
    result.input_workers = uint32_t(input_workers);
    result.tile_workers = uint32_t(tile_workers);
    result.estimated_memory = resident + std::max(input_scratch * input_workers, tile_scratch * tile_workers);
    result.width = size.width;
    result.height = size.height;
    result.coarse_width = coarse.grid.width;
    result.coarse_height = coarse.grid.height;
    result.tiles = uint32_t(tiles.size());

    cv::Mat output(size, CV_8UC3);
    Diagnostics maps;
    if (request.diagnostics) {
        maps.labels.create(size, CV_16U);
        maps.confidence.create(size, CV_8U);
        maps.detail = cv::Mat::zeros(size, CV_8U);
        maps.active.create(size, CV_8U);
    }
    {
        Workers pool(size_t(std::max(input_workers, tile_workers)));
        std::vector<TaskStats> totals(size_t(std::max(input_workers, tile_workers)));
        std::vector<cv::Mat> guides(input_workers);
        pool.run(count, input_workers, [&](size_t i, size_t worker) {
            auto &stats = totals[worker];
            if (i != 0)
                stack[i] = decode_frame(request.frames[i], pixels, stats);
            if (stack[i].color.size() != size)
                throw std::invalid_argument("All inputs must have the same dimensions");
            Timer timer{stats.times[POLLEN_COARSE_SCORE]};
            if (guides[worker].empty())
                guides[worker] = cv::Mat::zeros(coarse.grid, CV_32F);
            score_coarse(stack[i].gray, coarse, int(i), guides[worker]);
        });
        for (const auto &guide : guides) {
            if (!guide.empty())
                cv::max(guide, coarse.guide, coarse.guide);
        }
        guides.clear();
        result.ingestion_wall_seconds = seconds(phase);

        checkpoint(request, "coarse focus selection and weights");
        phase = Time::now();
        {
            cv::Mat strongest(coarse.grid, CV_32F);
            constexpr int strip = 24;
            const int strips = ceil_div(coarse.grid.height, strip);
            const auto rows_for = [&](int i) { return cv::Range(i * strip, std::min((i + 1) * strip, coarse.grid.height)); };
            pool.run(strips, tile_workers, [&](size_t i, size_t worker) {
                Timer timer{totals[worker].times[POLLEN_COARSE_SELECTION]};
                rank_coarse(coarse, rows_for(int(i)), strongest);
            });
            const cv::Mat primary = coarse.labels.clone();
            pool.run(strips, tile_workers, [&](size_t i, size_t worker) {
                Timer timer{totals[worker].times[POLLEN_COARSE_WEIGHTS]};
                weight_coarse(coarse, rows_for(int(i)), strongest, primary);
            });
        }
        result.selection_wall_seconds = seconds(phase);

        checkpoint(request, "native focus, shared pyramids and fusion");
        phase = Time::now();
        pool.run(tiles.size(), tile_workers, [&](size_t i, size_t worker) {
            fuse_tile(stack, coarse, tiles[i], levels, output, request.diagnostics ? &maps : nullptr, totals[worker]);
        });
        result.tile_wall_seconds = seconds(phase);
        for (const auto &stats : totals)
            accumulate(result, stats);
    }
    accumulate(result, initial);
    stack.clear();
    coarse.weights.clear();

    checkpoint(request, "encode and write");
    Times io{};
    Outputs files(root, io);
    files.write("fused.png", output);
    if (request.diagnostics) {
        files.write("focus-index.png", maps.labels);
        files.write("focus-confidence.png", maps.confidence);
        files.write("detail-weight.png", maps.detail);
        files.write("native-support.png", maps.active);
    }
    files.commit();
    result.phase_seconds[POLLEN_ENCODE] = io[POLLEN_ENCODE];
    result.phase_seconds[POLLEN_WRITE] = io[POLLEN_WRITE];
    result.worker_seconds = seconds(start);
    result.cpu_seconds = cpu_seconds() - cpu_started;
}

void validate(const PollenEdfRequestV1 *r, const PollenEdfResultV1 *result) {
    if (!r || !result || r->struct_size != sizeof(*r) || result->struct_size != sizeof(*result) ||
        r->abi_version != POLLEN_EDF_ABI_V1 || r->reserved != 0)
        throw std::invalid_argument("Expected PollenEDF ABI v1 request and result structs");
    if (!r->frames || r->frame_count < 2 || r->frame_count > 65535 || !r->output_dir_utf8 || !*r->output_dir_utf8 ||
        r->threads < 1 || r->threads > 128 || r->tile_size < 128 || r->tile_size > 768 || r->tile_size % 32 ||
        r->diagnostics > 1)
        throw std::invalid_argument("Invalid frames, output directory, thread count, tile size or diagnostic flag");
    for (uint32_t i = 0; i < r->frame_count; ++i) {
        const auto &frame = r->frames[i];
        const char *hash = frame.sha256_hex;
        if (!frame.path_utf8 || !*frame.path_utf8 ||
            (hash && (std::strlen(hash) != 64 || std::strspn(hash, "0123456789ABCDEFabcdef") != 64)))
            throw std::invalid_argument("Every frame needs a path and an optional 64-digit SHA-256");
    }
}
} // namespace
} // namespace pollen

uint32_t __cdecl pollen_edf_abi_version() { return POLLEN_EDF_ABI_V1; }

const char *__cdecl pollen_edf_build_info() {
    try {
        static const std::string info = std::string("PollenEDF-Native 1.1.0 | OpenCV ") + CV_VERSION +
            " | CPU " + cv::getCPUFeaturesLine();
        return info.c_str();
    } catch (...) {
        return "PollenEDF-Native 1.1.0";
    }
}

int __cdecl pollen_edf_fuse_v1(const PollenEdfRequestV1 *request, PollenEdfResultV1 *result,
                             char *error, size_t capacity) {
    const auto fail = [&](PollenEdfStatus code, const char *message) {
        if (error && capacity) {
            const size_t bytes = std::min(capacity - 1, std::strlen(message));
            std::memcpy(error, message, bytes);
            error[bytes] = '\0';
        }
        return int(code);
    };
    try {
        static std::atomic_flag active = ATOMIC_FLAG_INIT;
        if (active.test_and_set(std::memory_order_acquire))
            return fail(POLLEN_EDF_BUSY, "A view is already running in this DLL");
        struct Release {
            std::atomic_flag &flag;
            ~Release() { flag.clear(std::memory_order_release); }
        } release{active};
        pollen::validate(request, result);
        *result = {};
        result->struct_size = sizeof(*result);
        const auto root = std::filesystem::u8path(request->output_dir_utf8);
        if (!std::filesystem::is_directory(root) || !std::filesystem::is_empty(root))
            return fail(POLLEN_EDF_INVALID, "Use an existing empty output directory");
        pollen::fuse(*request, *result, root);
        const auto memory = pollen::memory_counters();
        result->peak_rss_bytes = memory.PeakWorkingSetSize;
        result->rss_after_bytes = memory.WorkingSetSize;
        return fail(POLLEN_EDF_OK, "");
    } catch (const pollen::Cancelled &) {
        return fail(POLLEN_EDF_CANCELLED, "Fusion cancelled at a phase boundary");
    } catch (const std::invalid_argument &exception) {
        return fail(POLLEN_EDF_INVALID, exception.what());
    } catch (const std::exception &exception) {
        return fail(POLLEN_EDF_FAILED, exception.what());
    } catch (...) {
        return fail(POLLEN_EDF_FAILED, "Unknown native fusion error");
    }
}
