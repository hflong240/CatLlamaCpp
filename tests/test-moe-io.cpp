#include "../src/llama-moe-io.h"

#include <array>
#include <chrono>
#include <cstdio>

static constexpr int n_workers = 8;
static constexpr int n_rows = 257;
using row = std::array<uint32_t, 64>;

static row make_row(int file, int index) {
    row r;
    for (size_t i = 0; i < r.size(); ++i) {
        r[i] = (uint32_t) ((file * n_rows + index) * r.size() + i);
    }
    return r;
}

static void write_rows(const std::string & path, int file) {
    FILE * fp = ggml_fopen(path.c_str(), "wb");
    GGML_ASSERT(fp);
    for (int i = 0; i < n_rows; ++i) {
        const row r = make_row(file, i);
        GGML_ASSERT(fwrite(r.data(), 1, sizeof(r), fp) == sizeof(r));
    }
    GGML_ASSERT(fclose(fp) == 0);
}

int main() {
    const std::string prefix = "test-moe-io-" +
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    const std::string paths[] = {prefix + "-0", prefix + "-1"};
    for (const bool cache : {false, true}) {
        write_rows(paths[0], 0);
        write_rows(paths[1], 1);
        FILE * shared = ggml_fopen(paths[0].c_str(), "rb");
        GGML_ASSERT(shared);

        llama_moe_io::pool pool(cache);
        std::array<std::thread::id, n_workers> ids;
        // Reuse the same string storage for different shards and vary the active set.
        std::string path = paths[0];
        for (int batch = 0; batch < 128; ++batch) {
            const int file = batch % 2;
            path.back() = paths[file].back();
            const int nt = n_workers - batch % n_workers;
            pool.run(nt, [&](int tid, llama_moe_io::reader & files) {
                if (batch == 0) { ids[tid] = std::this_thread::get_id(); }
                GGML_ASSERT(ids[tid] == std::this_thread::get_id());
                const int index = (tid * 71 + batch * 13) % n_rows;
                row r;
                GGML_ASSERT(files.read(path, nullptr, index * sizeof(r), r.data(), sizeof(r)));
                GGML_ASSERT(r == make_row(file, index));
            });
        }

        // Force all lanes through the same fallback stream, as on private-open failure.
        const std::string missing = prefix + "-missing";
        pool.start(n_workers, [&](int tid, llama_moe_io::reader & files) {
            row r;
            for (int i = 0; i < 1024; ++i) {
                const int index = (i * 13 + tid * 37) % n_rows;
                GGML_ASSERT(files.read(i == 0 ? missing : "", shared, index * sizeof(r), r.data(), sizeof(r)));
                GGML_ASSERT(r == make_row(0, index));
            }
            GGML_ASSERT(!files.read("", shared, n_rows * sizeof(r) - 1, r.data(), sizeof(r)));
            GGML_ASSERT(!files.read(missing, nullptr, 0, r.data(), sizeof(r)));
        });
        pool.wait();
        GGML_ASSERT(fclose(shared) == 0);
        pool.shutdown();
        for (const auto & p : paths) { GGML_ASSERT(std::remove(p.c_str()) == 0); }

        // Reopening a replacement at the same path must not see the old file.
        write_rows(paths[0], 2);
        pool.run(n_workers, [&](int, llama_moe_io::reader & files) {
            row r;
            GGML_ASSERT(files.read(paths[0], nullptr, 0, r.data(), sizeof(r)));
            GGML_ASSERT(r == make_row(2, 0));
        });
        pool.shutdown();
        GGML_ASSERT(std::remove(paths[0].c_str()) == 0);
    }
}
