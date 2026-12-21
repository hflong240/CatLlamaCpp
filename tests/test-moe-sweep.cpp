#include "ggml-cpp.h"

#include <algorithm>
#include <cstdio>
#include <random>
#include <vector>

// Identical experts in different cache slots must give the same sweep output.
static bool check_slots(ggml_backend_t backend, int m) {
    const int k = 5120, n = 36, used = 6, cap = 16;
    ggml_context_ptr ctx(ggml_init({ 1024*1024, nullptr, true }));
    auto * w = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_Q4_0, k, m, cap + used);
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, 1, n);
    auto * ids = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, used, n);
    auto * y = ggml_mul_mat_id(ctx.get(), w, x, ids);
    y->op_params[0] = cap;
    auto * gf = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::mt19937 rng(42);
    auto random_value = [&] { return float(int(rng() % 2001) - 1000) * 0.001f; };
    std::vector<float> data(k*m);
    std::generate(data.begin(), data.end(), random_value);
    std::vector<uint8_t> weights(w->nb[2]);
    GGML_ASSERT(ggml_quantize_chunk(w->type, data.data(), weights.data(), 0, m, k, nullptr) == weights.size());
    ggml_backend_buffer_clear(buf.get(), 0);
    for (int slot = 0; slot < cap; ++slot) {
        ggml_backend_tensor_set(w, weights.data(), slot*w->nb[2], weights.size());
    }
    std::generate_n(data.begin(), k*n, random_value);
    ggml_backend_tensor_set(x, data.data(), 0, ggml_nbytes(x));

    std::vector<int32_t> indices(n*used);
    std::vector<float> ref, out(ggml_nelements(y));
    for (int shift : {0, 7}) {
        for (int i = 0; i < n*used; ++i) {
            indices[i] = i % used == 0 ? (i/used + shift) % cap : cap + i % used;
        }
        ggml_backend_tensor_set(ids, indices.data(), 0, ggml_nbytes(ids));
        GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(y, out.data(), 0, ggml_nbytes(y));
        if (shift == 0) {
            ref = out;
            GGML_ASSERT(std::any_of(ref.begin(), ref.end(), [](float v) { return v != 0; }));
        } else if (ref != out) {
            fprintf(stderr, "MoE sweep depends on expert slot, m = %d\n", m);
            return false;
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name("CUDA0", nullptr));
    if (!backend) { return 77; }
    const bool ok = check_slots(backend.get(), 2304) && check_slots(backend.get(), 512);
    ggml_quantize_free();
    return ok ? 0 : 1;
}
