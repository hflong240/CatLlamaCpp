#pragma once

#include "ggml.h"

#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

namespace llama_moe_io {

// The fallback stream is shared by workers, including the unlocked prefetch path.
// Locking just fread (as the CRT does) leaves the seek/read pair racy.
inline bool read_at(FILE * fp, uint64_t off, void * dst, size_t bytes) {
    if (!fp || off > INT64_MAX) { return false; }
#ifdef _WIN32
    if (_fseeki64(fp, (int64_t) off, SEEK_SET) != 0) { return false; }
#else
    if (fseeko(fp, (int64_t) off, SEEK_SET) != 0) { return false; }
#endif
    return fread(dst, 1, bytes, fp) == bytes;
}

inline bool read_shared(FILE * fp, uint64_t off, void * dst, size_t bytes) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    return read_at(fp, off, dst, bytes);
}

// Own the path as well as the stream: layer caches can be rebuilt between jobs.
class reader {
    struct closer {
        void operator()(FILE * fp) const { fclose(fp); }
    };
    std::unordered_map<std::string, std::unique_ptr<FILE, closer>> files;

public:
    bool read(const std::string & path, FILE * fallback, uint64_t off, void * dst, size_t bytes) {
        if (!path.empty()) {
            auto & fp = files[path];
            if (!fp) { fp.reset(ggml_fopen(path.c_str(), "rb")); }
            if (fp && read_at(fp.get(), off, dst, bytes)) { return true; }
        }
        return read_shared(fallback, off, dst, bytes);
    }

    void clear() { files.clear(); }
};

// One dispatcher per pool. The compute and prefetch pools may run concurrently.
class pool {
    using task = std::function<void(int, reader &)>;

    std::mutex mutex;
    std::condition_variable ready;
    std::condition_variable done;
    std::vector<std::thread> workers;
    task work;
    size_t generation = 0;
    int active = 0;
    int pending = 0;
    bool stopping = false;
    const bool cache_files;

    void worker(int tid, size_t last) {
        reader files;
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock, [&] { return stopping || generation != last; });
            if (stopping) { return; }
            last = generation;
            if (tid >= active) { continue; }
            lock.unlock();
            work(tid, files);
            if (!cache_files) { files.clear(); }
            lock.lock();
            if (--pending == 0) { done.notify_one(); }
        }
    }

public:
    explicit pool(bool keep_files) : cache_files(keep_files) {}
    ~pool() { shutdown(); }

    void start(int n, task fn) {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] { return pending == 0; });
        while ((int) workers.size() < n) {
            workers.emplace_back(&pool::worker, this, (int) workers.size(), generation);
        }
        work = std::move(fn);
        pending = active = n;
        ++generation;
        lock.unlock();
        ready.notify_all();
    }

    void wait() {
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock, [&] { return pending == 0; });
        work = nullptr;
    }

    void run(int n, task fn) {
        start(n, std::move(fn));
        wait();
    }

    // Joining also closes every private stream, including on a subsequent model reload.
    void shutdown() {
        wait();
        {
            std::lock_guard<std::mutex> lock(mutex);
            stopping = true;
        }
        ready.notify_all();
        for (auto & th : workers) { th.join(); }
        workers.clear();
        stopping = false;
    }
};

} // namespace llama_moe_io
