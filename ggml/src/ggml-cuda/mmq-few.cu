#include "mmq-few.cuh"
#include "cp-async.cuh"
#include "mmq.cuh"
#include "quantize.cuh"

#include <type_traits>

// Dense Blackwell subset of ggml-org/llama.cpp b13489 mmq-few.cu and quantize.cu.
// One warp loads 16 or 32 rows of weights into its cp.async ring, splitting K across four warps.
#if !defined(GGML_USE_MUSA) && !defined(GGML_USE_HIP) && !defined(GGML_CUDA_FORCE_CUBLAS)

using namespace ggml_cuda_mma;

static constexpr int MMQ_FEW_NCOLS     = 8;
static constexpr int MMQ_FEW_Q8_1_INT4 = 4*WARP_SIZE + 4*4;
static constexpr int MMQ_FEW_MAX_NCG = 3;  // max. number of column groups
static constexpr int MMQ_FEW_NROWS   = 16; // src0 rows of one MMA tile
static constexpr int MMQ_FEW_NWARPS  = 4;

static constexpr __host__ __device__ int mmq_few_unit_size(ggml_type type) {
    return type == GGML_TYPE_NVFP4 ? QK_K/QK_NVFP4*sizeof(block_nvfp4) :
           type == GGML_TYPE_Q4_K  ? sizeof(block_q4_K) : sizeof(block_q5_K);
}

// Q4_K and Q5_K also need the src1 sums for their mins.
static constexpr __host__ __device__ mmq_q8_1_ds_layout mmq_few_ds_layout(const ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K ? MMQ_Q8_1_DS_LAYOUT_DS4 : MMQ_Q8_1_DS_LAYOUT_D4;
}

static constexpr __host__ __device__ int mmq_few_nunits_stage(int ncg, int nmt) {
    return ncg > 2 || nmt > 1 ? 1 : 2;
}

struct alignas(4) mmq_i8x4 { int8_t x, y, z, w; };

// Store four values in MMA fragment order, followed by per-subblock scales and optional sums.
template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ void quantize_mmq_few_store(const float4 xi, int4 * yg, const int iu, const int g) {
    // the 32 values of a sub-block are held by 8 threads
    float amax = fmaxf(fmaxf(fabsf(xi.x), fabsf(xi.y)), fmaxf(fabsf(xi.z), fabsf(xi.w)));
    amax = warp_reduce_max<8>(amax);

    const float d_inv = amax == 0.0f ? 0.0f : 127.0f / amax;
    mmq_i8x4 q;
    q.x = roundf(xi.x*d_inv);
    q.y = roundf(xi.y*d_inv);
    q.z = roundf(xi.z*d_inv);
    q.w = roundf(xi.w*d_inv);
    const float d = amax == 0.0f ? 0.0f : 1.0f / d_inv;

    [[maybe_unused]] float sum = 0.0f;
    if constexpr (ds_layout != MMQ_Q8_1_DS_LAYOUT_D4) {
        sum = d*warp_reduce_sum<8>(float(q.x + q.y + q.z + q.w));
    }

    const int s = iu / QK8_1; // sub-block
    const int k = iu % QK8_1; // first value in sub-block

    ggml_cuda_memcpy_1<4>((int *) (yg + (s/2)*WARP_SIZE + 4*g + (k % 16)/4) + 2*(s % 2) + k/16, &q);
    if (k == 0) {
        int4 * ds = yg + 4*WARP_SIZE + 4*(g/2) + s/2;
        if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
            ((float *) ds)[2*(s % 2) + g % 2] = d;
        } else {
            ((half2 *) ds)[2*(s % 2) + g % 2] = make_half2(d, sum);
        }
    }
}

// Each thread quantizes 4 values of one column, see quantize.cuh for the layouts.
// nvfp4_order: the 4 values of a thread are 2m, 2m + 8, 2m + 1, 2m + 9 of 16 values, the values of 2 bytes of block_nvfp4.
template <mmq_q8_1_ds_layout ds_layout, bool nvfp4_order>
static __global__ void quantize_mmq_few_q8_1(const float * x, int4 * vy, const int64_t ne00, const int64_t s01, const int ne1) {
    const int64_t i0 = ((int64_t)blockDim.x*blockIdx.y + threadIdx.x)*4;
    if (i0 >= ne00) {
        return;
    }
    float4 xi = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if ((int) blockIdx.x < ne1) {
        const float * xc = x + blockIdx.x*s01;
        if constexpr (nvfp4_order) {
            const int64_t i16 = i0 - i0 % 16 + 2*((i0 % 16)/4);
            const float2 lo = *(const float2 *) (xc + i16);
            const float2 hi = *(const float2 *) (xc + i16 + 8);
            xi = make_float4(lo.x, hi.x, lo.y, hi.y);
        } else {
            xi = *(const float4 *) (xc + i0);
        }
    }
    const int g = blockIdx.x % MMQ_FEW_NCOLS;
    int4 * yg = vy + ((i0/QK_K)*(gridDim.x/MMQ_FEW_NCOLS) + blockIdx.x/MMQ_FEW_NCOLS)*MMQ_FEW_Q8_1_INT4;
    quantize_mmq_few_store<ds_layout>(xi, yg, i0 % QK_K, g);
}

#if defined(CP_ASYNC_AVAILABLE)

// The src1 fragments of a lane for one unit of 256 values, see quantize.cuh.
struct mmq_few_y_frag {
    int4 qs[4];
    int4 ds[4];
};

static __device__ __forceinline__ void mmq_few_load_y(mmq_few_y_frag & yf, const int4 * y) {
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.qs[j] = y[j*WARP_SIZE + threadIdx.x];
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        yf.ds[j] = y[4*WARP_SIZE + 4*(threadIdx.x % 4) + j];
    }
}


static __device__ __forceinline__ int2 mmq_few_get_b(const mmq_few_y_frag & yf, const int s) {
    const int4 q = yf.qs[s/2];
    return s % 2 == 0 ? make_int2(q.x, q.y) : make_int2(q.z, q.w);
}

template <mmq_q8_1_ds_layout ds_layout>
static __device__ __forceinline__ float2 mmq_few_get_d(const mmq_few_y_frag & yf, const int s) {
    if constexpr (ds_layout == MMQ_Q8_1_DS_LAYOUT_D4) {
        const float * d = (const float *) &yf.ds[s/2];
        return make_float2(d[2*(s % 2) + 0], d[2*(s % 2) + 1]);
    } else {
        const half2 * ds = (const half2 *) &yf.ds[s/2];
        return make_float2(__low2float(ds[2*(s % 2) + 0]), __low2float(ds[2*(s % 2) + 1]));
    }
}

static __device__ __forceinline__ float2 mmq_few_get_sum(const mmq_few_y_frag & yf, const int s) {
    const half2 * ds = (const half2 *) &yf.ds[s/2];
    return make_float2(__high2float(ds[2*(s % 2) + 0]), __high2float(ds[2*(s % 2) + 1]));
}

// C.x[0], C.x[1]: row g, columns 2t and 2t+1. C.x[2], C.x[3]: row g+8.
static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma(const int (&lo)[2], const int (&hi)[2], const int2 b) {
    tile<16, 8, int> A;
    A.x[0] = lo[0];
    A.x[1] = lo[1];
    A.x[2] = hi[0];
    A.x[3] = hi[1];
    tile<8, 8, int> B;
    B.x[0] = b.x;
    B.x[1] = b.y;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

static __device__ __forceinline__ tile<16, 8, int> mmq_few_mma_k16(const int (&a)[2], const int b) {
    tile<16, 4, int> A;
    A.x[0] = a[0];
    A.x[1] = a[1];
    tile<8, 4, int> B;
    B.x[0] = b;
    tile<16, 8, int> C;
    mma(C, A, B);
    return C;
}

// sum_d += d * (C * ls) of sub-block s for all column groups, ls are the src0 row scales
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&ls)[2], const mmq_few_y_frag (&yf)[ncg], const int s, float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const tile<16, 8, int> C = mmq_few_mma(lo, hi, mmq_few_get_b(yf[c], s));

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C.x[0]*ls[0]);
        sum_d[c][1] += d.y * float(C.x[1]*ls[0]);
        sum_d[c][2] += d.x * float(C.x[2]*ls[1]);
        sum_d[c][3] += d.y * float(C.x[3]*ls[1]);
    }
}

// Same with one k=16 MMA per half of sub-block s, sc_lo and sc_hi are the scales of the halves (int, or float for NVFP4).
template <ggml_type type, int ncg, typename scale_t>
static __device__ __forceinline__ void mmq_few_mma_k16_add(
        const int (&lo)[2], const int (&hi)[2], const scale_t (&sc_lo)[2], const scale_t (&sc_hi)[2], const mmq_few_y_frag (&yf)[ncg], const int s,
        float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
        const int2 b = mmq_few_get_b(yf[c], s);
        const tile<16, 8, int> C_lo = mmq_few_mma_k16(lo, b.x);
        const tile<16, 8, int> C_hi = mmq_few_mma_k16(hi, b.y);

        const float2 d = mmq_few_get_d<mmq_few_ds_layout(type)>(yf[c], s);
        sum_d[c][0] += d.x * float(C_lo.x[0]*sc_lo[0] + C_hi.x[0]*sc_hi[0]);
        sum_d[c][1] += d.y * float(C_lo.x[1]*sc_lo[0] + C_hi.x[1]*sc_hi[0]);
        sum_d[c][2] += d.x * float(C_lo.x[2]*sc_lo[1] + C_hi.x[2]*sc_hi[1]);
        sum_d[c][3] += d.y * float(C_lo.x[3]*sc_lo[1] + C_hi.x[3]*sc_hi[1]);
    }
}

template <int ncg>
static __device__ __forceinline__ void mmq_few_add_scaled(float (&sum)[ncg][4], const float (&d)[2], const float (&sum_d)[ncg][4]) {
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l];
        }
    }
}

// vec_dot: one unit of 256 values of the 16 rows of a warp, x[0] and x[1] are the rows g and g+8 of lane (g, t).
// The lane decodes the values [4t, 4t + 4) and [16 + 4t, 16 + 4t + 4) of each sub-block, its A fragments.

template <ggml_type type, int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_q45_K(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    using block_t = std::conditional_t<type == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
    const int t = threadIdx.x % 4;

    int   qs[2][4][2];
    [[maybe_unused]] int qh[2][2]; // Q5_K: bit s holds the high bit of sub-block s
    int   sc[2][2];
    int   mn[2][2];
    float d[2];
    float dmin[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const block_t * bx = (const block_t *) x[r];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            qs[r][j][0] = get_int_b4(bx->qs + 32*j,      t);
            qs[r][j][1] = get_int_b4(bx->qs + 32*j + 16, t);
        }
        if constexpr (type == GGML_TYPE_Q5_K) {
            qh[r][0] = get_int_b4(bx->qh,      t);
            qh[r][1] = get_int_b4(bx->qh + 16, t);
        }
        const int4 hdr = *(const int4 *) bx; // dm and the 12 scale bytes
        const int scales[3] = {hdr.y, hdr.z, hdr.w};
        sc[r][0] = unpack_scales_q45_K(scales, 0);
        sc[r][1] = unpack_scales_q45_K(scales, 1);
        mn[r][0] = unpack_scales_q45_K(scales, 2);
        mn[r][1] = unpack_scales_q45_K(scales, 3);
        const float2 dm = __half22float2(bx->dm);
        d[r]    = dm.x;
        dmin[r] = dm.y;
    }

    float sum_d[ncg][4] = {{0.0f}};
    float sum_m[ncg][4] = {{0.0f}};
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const int j     = s/2;
        const int shift = 4*(s % 2);
        int lo[2];
        int hi[2];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            lo[r] = (qs[r][j][0] >> shift) & 0x0F0F0F0F;
            hi[r] = (qs[r][j][1] >> shift) & 0x0F0F0F0F;
            if constexpr (type == GGML_TYPE_Q5_K) {
                lo[r] |= ((qh[r][0] >> s) & 0x01010101) << 4;
                hi[r] |= ((qh[r][1] >> s) & 0x01010101) << 4;
            }
        }
        const int   ls[2] = {(sc[0][s/4] >> (8*(s % 4))) & 0xFF, (sc[1][s/4] >> (8*(s % 4))) & 0xFF};
        const float m0    = (mn[0][s/4] >> (8*(s % 4))) & 0xFF;
        const float m1    = (mn[1][s/4] >> (8*(s % 4))) & 0xFF;
        mmq_few_mma_add<type>(lo, hi, ls, yf, s, sum_d);
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            const float2 sm = mmq_few_get_sum(yf[c], s);
            sum_m[c][0] += m0 * sm.x;
            sum_m[c][1] += m0 * sm.y;
            sum_m[c][2] += m1 * sm.x;
            sum_m[c][3] += m1 * sm.y;
        }
    }
#pragma unroll
    for (int c = 0; c < ncg; ++c) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            sum[c][l] += d[l/2]*sum_d[c][l] - dmin[l/2]*sum_m[c][l];
        }
    }
}

// The doubled E2M1 values of the 4 nibbles in the low 16 bits of q as int8, like get_int_from_table_16.
static __device__ __forceinline__ int mmq_few_e2m1_x4(const int q) {
    const uint32_t * table32 = (const uint32_t *) kvalues_mxfp4;
    const uint32_t low  = __byte_perm(table32[0], table32[1], q);
    const uint32_t high = __byte_perm(table32[2], table32[3], q);
    return __byte_perm(low, high, 0x3210 | ((q & 0x8888) >> 1));
}

// NVFP4 has a UE4M3 scale per 16 values: one k=16 MMA per half of a sub-block, the E2M1 values are converted to int8 with a table.
// Byte i of 16 values holds the values i and i + 8. Lane t takes the bytes 2t and 2t + 1, so src1 has the values 2t, 2t + 8, 2t + 1, 2t + 9 in this order (nvfp4_order in quantize.cu).
template <int ncg>
static __device__ __forceinline__ void mmq_few_vec_dot_nvfp4(const char * const (&x)[2], const mmq_few_y_frag (&yf)[ncg], float (&sum)[ncg][4]) {
    const int t = threadIdx.x % 4;

#pragma unroll
    for (int ib = 0; ib < QK_K/QK_NVFP4; ++ib) {
        int   q[2][4];
        float sc[2][4];
#pragma unroll
        for (int r = 0; r < 2; ++r) {
            const block_nvfp4 * bx = (const block_nvfp4 *) x[r] + ib;
#pragma unroll
            for (int j = 0; j < QK_NVFP4/QK_NVFP4_SUB; ++j) {
                q[r][j]  = mmq_few_e2m1_x4(*(const uint16_t *) (bx->qs + 8*j + 2*t));
            }
            // The 4 UE4M3 scales, not halved like in ggml_cuda_ue4m3_to_fp32 (the write-back halves). As there, the NaN codes 0x7F and 0xFF give 0.
#ifdef FP8_AVAILABLE
            // 2 scales per conversion
            uint32_t d4 = get_int_b4(bx->d, 0);
            const uint32_t nan = ((d4 & 0x7F7F7F7F) + 0x01010101) & 0x80808080; // 0x80 in the bytes 0x7F and 0xFF
            d4 &= ~(nan | (nan - (nan >> 7)));                                  // these bytes to 0
            const float2 s01 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (d4 & 0xFFFF), __NV_E4M3)));
            const float2 s23 = __half22float2(__half2(__nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) (d4 >> 16),    __NV_E4M3)));
            sc[r][0] = s01.x;
            sc[r][1] = s01.y;
            sc[r][2] = s23.x;
            sc[r][3] = s23.y;
#else
#pragma unroll
            for (int j = 0; j < QK_NVFP4/QK_NVFP4_SUB; ++j) {
                sc[r][j] = 2.0f*ggml_cuda_ue4m3_to_fp32(bx->d[j]);
            }
#endif // FP8_AVAILABLE
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int   lo[2]    = {q[0][2*h + 0], q[1][2*h + 0]};
            const int   hi[2]    = {q[0][2*h + 1], q[1][2*h + 1]};
            const float sc_lo[2] = {sc[0][2*h + 0], sc[1][2*h + 0]};
            const float sc_hi[2] = {sc[0][2*h + 1], sc[1][2*h + 1]};
            mmq_few_mma_k16_add<GGML_TYPE_NVFP4>(lo, hi, sc_lo, sc_hi, yf, 2*ib + h, sum);
        }
    }
}

#endif // CP_ASYNC_AVAILABLE

template <ggml_type type, int ncg, int nmt>
__launch_bounds__(MMQ_FEW_NWARPS*WARP_SIZE, 1)
static __global__ void mul_mat_q_few(
        const char * x, const int4 * y, float * dst, const int nunits, const int nrows_x,
        const int ncols, const int64_t stride_row_x, const int stride_col_dst) {
#if defined(CP_ASYNC_AVAILABLE)
    constexpr int nwarps       = MMQ_FEW_NWARPS;
    constexpr int warp_size    = WARP_SIZE;
    constexpr int unit_size    = mmq_few_unit_size(type);
    constexpr int nrows        = nmt*MMQ_FEW_NROWS;
    constexpr int nunits_stage = mmq_few_nunits_stage(ncg, nmt);
    constexpr int nstages      = 2;
    constexpr int sram_stride  = nunits_stage*unit_size;
    constexpr int nchunks      = sram_stride/16;
    constexpr int nbytes_stage = nrows*sram_stride;
    constexpr int ncopies      = nrows*nchunks;
    static_assert(sram_stride % 16 == 0, "expected aligned weight rows");

    extern __shared__ char data_mmq_few[];
    char * ring = data_mmq_few + threadIdx.y*nstages*nbytes_stage;
    const int row0     = blockIdx.x*nrows;
    const int iu_begin = nunits_stage*threadIdx.y;
    const int iu_step  = nunits_stage*nwarps;

    auto load_stage = [&](const int stage, const int iu0) {
        const unsigned int dst_stage = ggml_cuda_cvta_generic_to_shared(ring + stage*nbytes_stage);
#pragma unroll
        for (int c0 = 0; c0 < ncopies; c0 += warp_size) {
            const int c  = c0 + threadIdx.x;
            const int i  = c / nchunks;
            const int ic = c % nchunks;
            if (ncopies % warp_size == 0 || c < ncopies) {
                const int row = min(row0 + i, nrows_x - 1);
                const char * src = x + int64_t(row)*stride_row_x + int64_t(iu0)*unit_size;
                cp_async_cg_16<0>(dst_stage + i*sram_stride + 16*ic, src + 16*ic);
            }
        }
    };

#pragma unroll
    for (int stage = 0; stage < nstages - 1; ++stage) {
        const int iu0 = iu_begin + stage*iu_step;
        if (iu0 < nunits) {
            load_stage(stage, iu0);
        }
        cp_async_commit_group();
    }

    auto load_y = [&](mmq_few_y_frag (&yf)[ncg], const int iu) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
            mmq_few_load_y(yf[c], y + (int64_t(iu)*ncg + c)*MMQ_FEW_Q8_1_INT4);
        }
    };

    // The next src1 fragments are loaded right after the MMAs that use the current ones, an earlier load is slower.
    mmq_few_y_frag yf[nunits_stage][ncg];
    if (iu_begin < nunits) {
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
            load_y(yf[k], iu_begin + k);
        }
    }

    float sum[nmt][ncg][4] = {{{0.0f}}};

    for (int iter = 0, iu0 = iu_begin; iu0 < nunits; ++iter, iu0 += iu_step) {
        const int iu_load = iu0 + (nstages - 1)*iu_step;
        if (iu_load < nunits) {
            load_stage((iter + nstages - 1) % nstages, iu_load);
        }
        cp_async_commit_group();

        const bool has_next = iu0 + iu_step < nunits;

        cp_async_wait_group<nstages - 1>();
        __syncwarp();

        const char * xs = ring + (iter % nstages)*nbytes_stage;
#pragma unroll
        for (int k = 0; k < nunits_stage; ++k) {
#pragma unroll
            for (int m = 0; m < nmt; ++m) {
                const char * const xr[2] = {
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 0)*sram_stride + k*unit_size,
                    xs + (MMQ_FEW_NROWS*m + threadIdx.x/4 + 8)*sram_stride + k*unit_size,
                };
                if constexpr (type == GGML_TYPE_NVFP4) {
                    mmq_few_vec_dot_nvfp4<ncg>(xr, yf[k], sum[m]);
                } else {
                    mmq_few_vec_dot_q45_K<type, ncg>(xr, yf[k], sum[m]);
                }
            }
            if (has_next) {
                load_y(yf[k], iu0 + iu_step + k);
            }
        }
        __syncwarp();
    }
    cp_async_wait_all();

    // reduce the sums over the warps as one flat array
    {
        constexpr int nsum = nmt*ncg*4;
        float * sum_flat = &sum[0][0][0];

        float * buf_sum = (float *) data_mmq_few;
        __syncthreads();
        if (threadIdx.y > 0) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                buf_sum[((threadIdx.y - 1)*nsum + i)*warp_size + threadIdx.x] = sum_flat[i];
            }
        }
        __syncthreads();
        if (threadIdx.y > 0) {
            return;
        }
#pragma unroll
        for (int w = 0; w < nwarps - 1; ++w) {
#pragma unroll
            for (int i = 0; i < nsum; ++i) {
                sum_flat[i] += buf_sum[(w*nsum + i)*warp_size + threadIdx.x];
            }
        }
    }

    // NVFP4 uses doubled E2M1 values in its integer dot products.
    constexpr float scale = type == GGML_TYPE_NVFP4 ? 0.5f : 1.0f;
#pragma unroll
    for (int m = 0; m < nmt; ++m) {
#pragma unroll
        for (int c = 0; c < ncg; ++c) {
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const int i = row0 + MMQ_FEW_NROWS*m + tile<16, 8, int>::get_i(l);
                const int j = c*MMQ_FEW_NCOLS + tile<16, 8, int>::get_j(l);
                if (i < nrows_x && j < ncols) {
                    dst[int64_t(j)*stride_col_dst + i] = scale * sum[m][c][l];
                }
            }
        }
    }
#else
    GGML_UNUSED_VARS(x, y, dst, nunits, nrows_x, ncols, stride_row_x, stride_col_dst);
    NO_DEVICE_CODE;
#endif
}

template <ggml_type type, int ncg, int nmt>
static void launch_mul_mat_q_few(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_TENSOR_BINARY_OP_LOCALS;
    cudaStream_t stream = ctx.stream();
    const int nunits = ne00 / QK_K;
    constexpr int smem = MMQ_FEW_NWARPS*2*nmt*MMQ_FEW_NROWS*mmq_few_nunits_stage(ncg, nmt)*mmq_few_unit_size(type);
    CUDA_SET_SHARED_MEMORY_LIMIT((mul_mat_q_few<type, ncg, nmt>), smem);
    ggml_cuda_pool_alloc<int4> y(ctx.pool(), int64_t(nunits)*ncg*MMQ_FEW_Q8_1_INT4);
    const int threads = CUDA_QUANTIZE_BLOCK_SIZE_MMQ;
    const dim3 grid(ncg*MMQ_FEW_NCOLS, (ne00 + 4*threads - 1)/(4*threads), 1);
    quantize_mmq_few_q8_1<mmq_few_ds_layout(type), type == GGML_TYPE_NVFP4><<<grid, threads, 0, stream>>>(
            (const float *) src1->data, y.get(), ne00, nb11 / sizeof(float), ne11);
    const int rows = nmt*MMQ_FEW_NROWS;
    mul_mat_q_few<type, ncg, nmt><<<(ne01 + rows - 1)/rows, dim3(WARP_SIZE, MMQ_FEW_NWARPS), smem, stream>>>(
            (const char *) src0->data, y.get(), (float *) dst->data, nunits, ne01, ne1, nb01, nb1 / sizeof(float));
}

template <ggml_type type>
static void launch_mmq_few(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * y, ggml_tensor * dst, int ncg, int nmt) {
    switch (ncg) {
        case 1: launch_mul_mat_q_few<type, 1, 1>(ctx, x, y, dst); break;
        case 2:
            if (nmt == 2) {
                launch_mul_mat_q_few<type, 2, 2>(ctx, x, y, dst);
            } else {
                launch_mul_mat_q_few<type, 2, 1>(ctx, x, y, dst);
            }
            break;
        case 3: launch_mul_mat_q_few<type, 3, 1>(ctx, x, y, dst); break;
        default: GGML_ABORT("invalid column group count");
    }
}

bool ggml_cuda_try_mmq_few(ggml_backend_cuda_context & ctx, const ggml_tensor * x, const ggml_tensor * y, ggml_tensor * dst) {
    const auto & dev = ggml_cuda_info().devices[ctx.device];
    const int64_t ncols = y->ne[1];
    if (ncols > MMQ_FEW_MAX_NCG*MMQ_FEW_NCOLS || ncols < 3 || x->ne[0] < 8*QK_K ||
            !blackwell_mma_available(dev.cc) || !ggml_is_matrix(x) || !ggml_is_matrix(y) ||
            x->nb[0] != ggml_type_size(x->type) || y->nb[0] != sizeof(float) ||
            ((uintptr_t) x->data | (uintptr_t) y->data | x->nb[1] | y->nb[1]) % 16 != 0) {
        return false;
    }
    static const bool enabled = !getenv("GGML_CUDA_MMQ_FEW") || atoi(getenv("GGML_CUDA_MMQ_FEW")) != 0;
    if (!enabled) {
        return false;
    }
    const int ncg = (ncols + MMQ_FEW_NCOLS - 1)/MMQ_FEW_NCOLS;
    const int nmt = ncg == 2 && x->ne[1] >= dev.nsm*2*MMQ_FEW_NROWS ? 2 : 1;
    if (x->ne[0] % (mmq_few_nunits_stage(ncg, nmt)*QK_K) != 0) {
        return false;
    }
    switch (x->type) {
        case GGML_TYPE_Q4_K:
            if (ncols < 4) {
                return false;
            }
            launch_mmq_few<GGML_TYPE_Q4_K>(ctx, x, y, dst, ncg, nmt);
            break;
        case GGML_TYPE_Q5_K:
            launch_mmq_few<GGML_TYPE_Q5_K>(ctx, x, y, dst, ncg, nmt);
            break;
        case GGML_TYPE_NVFP4:
            // Like upstream, dense few-row NVFP4 defaults to W4A8 even without a tensor tag.
            if (ncols < 7 || ggml_cuda_mmq_get_prec_src1(x->type,
                    ggml_mul_mat_get_prec_src1(dst) == GGML_PREC_Q4 ? GGML_PREC_Q4 : GGML_PREC_Q8, dev.cc) != GGML_PREC_Q8) {
                return false;
            }
            launch_mmq_few<GGML_TYPE_NVFP4>(ctx, x, y, dst, ncg, nmt);
            break;
        default:
            return false;
    }
    return true;
}

#else
bool ggml_cuda_try_mmq_few(ggml_backend_cuda_context &, const ggml_tensor *, const ggml_tensor *, ggml_tensor *) {
    return false;
}
#endif
