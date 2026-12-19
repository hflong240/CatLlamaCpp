#pragma once

#include "common.cuh"

bool ggml_cuda_try_mmq_few(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * y, ggml_tensor * dst);
