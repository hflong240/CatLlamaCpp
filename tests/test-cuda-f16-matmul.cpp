#include "ggml-cpp.h"

#include <cstdio>
#include <vector>

// An F32 activation can exceed F16 even when the projection fits. The product
// is exact in F32 and also exposes accidental TF32 rounding (32992 vs 33000).
static bool check_projection(ggml_backend_t backend, int n, int batches) {
    constexpr int k = 256, m = 64;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, true }));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, k, m);
    auto * x = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, k, n, batches);
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    ggml_mul_mat_set_prec(y, GGML_PREC_F32);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    std::vector<ggml_fp16_t> weights(k * m, ggml_fp32_to_fp16(0.0f));
    std::vector<float> input(k * n * batches, 0.0f);
    std::vector<float> output(m * n * batches);
    for (int i = 0; i < m; ++i) {
        weights[i * k] = ggml_fp32_to_fp16(0.5f);
    }
    for (int j = 0; j < n * batches; ++j) {
        input[j * k] = (j % 2 ? -1.0f : 1.0f) * (66000.0f + 2.0f * j);
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(y, output.data(), 0, ggml_nbytes(y));
    for (int j = 0; j < n * batches; ++j) {
        const float expected = 0.5f * input[j * k];
        for (int i = 0; i < m; ++i) {
            if (output[j * m + i] != expected) {
                fprintf(stderr, "n=%d batches=%d row=%d col=%d: expected %g, got %g\n",
                        n, batches, i, j, expected, output[j * m + i]);
                return false;
            }
        }
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name("CUDA0", nullptr));
    if (!backend) {
        return 77;
    }
    // Exercise the vector, small-matrix and cuBLAS paths, including broadcast weights.
    for (int n = 1; n <= 17; ++n) {
        if (!check_projection(backend.get(), n, 1) || !check_projection(backend.get(), n, 2)) {
            return 1;
        }
    }
    return 0;
}
