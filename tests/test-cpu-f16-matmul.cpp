#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cstdio>

// Pixtral SwiGLU activations can exceed F16 even when the projected result fits.
static bool check_matmul(int k, int n, bool strided) {
    constexpr int m = 16;
    ggml_context_ptr ctx(ggml_init({ 1024 * 1024, nullptr, false }));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, k, m);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k + int(strided), n);
    ggml_set_zero(w);
    ggml_set_zero(x);
    if (strided) {
        x = ggml_view_2d(ctx.get(), x, k, n, x->nb[1], 0);
    }
    for (int i = 0; i < m; ++i) {
        ggml_set_f32_nd(w, 0, i, 0, 0, 0.5f);
        ggml_set_f32_nd(w, k - 1, i, 0, 0, float(i));
    }
    for (int j = 0; j < n; ++j) {
        ggml_set_f32_nd(x, 0, j, 0, 0, j % 2 ? -66000.0f : 66000.0f);
        ggml_set_f32_nd(x, k - 1, j, 0, 0, float(j + 1));
    }
    auto * y = ggml_mul_mat(ctx.get(), w, x);
    auto * graph = ggml_new_graph_custom(ctx.get(), 16, false);
    ggml_build_forward_expand(graph, y);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx.get(), graph, 2) == GGML_STATUS_SUCCESS);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            const float expected = (j % 2 ? -33000.0f : 33000.0f) + float(i * (j + 1));
            const float actual = ggml_get_f32_nd(y, i, j, 0, 0);
            if (actual != expected) {
                fprintf(stderr, "F16 x F32 k=%d n=%d strided=%d: expected %g, got %g\n", k, n, strided, expected, actual);
                return false;
            }
        }
    }
    return true;
}

int main() {
    ggml_cpu_init();
    // Batched SGEMM, single-column dot with a scalar tail, and a padded input view.
    return check_matmul(128, 12, false) && check_matmul(67, 1, false) && check_matmul(83, 5, true) ? 0 : 1;
}
