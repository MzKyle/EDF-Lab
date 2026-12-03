#pragma once

#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace pollen {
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

inline double cpu_seconds() {
    FILETIME created{}, exited{}, kernel{}, user{};
    if (!GetProcessTimes(GetCurrentProcess(), &created, &exited, &kernel, &user))
        return 0.0;
    const auto seconds_for = [](const FILETIME &f) {
        return double((uint64_t(f.dwHighDateTime) << 32) | f.dwLowDateTime) * 1e-7;
    };
    return seconds_for(kernel) + seconds_for(user);
}

inline uint64_t memory_budget(uint64_t limit) {
    if (limit)
        return limit;
    MEMORYSTATUSEX memory{};
    memory.dwLength = sizeof(memory);
    if (!GlobalMemoryStatusEx(&memory))
        return 5ull << 30;
    return std::min<uint64_t>(5ull << 30, memory.ullAvailPhys / 4 * 3);
}

inline PROCESS_MEMORY_COUNTERS memory_counters() {
    PROCESS_MEMORY_COUNTERS memory{};
    GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory));
    return memory;
}

} // namespace pollen
