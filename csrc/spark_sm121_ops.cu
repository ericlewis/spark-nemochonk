#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include <math.h>
#include <cstdlib>
#include <cstring>

namespace {

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

// Fast decode 4 FP8 e4m3 bytes packed in uint32_t -> 4 floats via CUDA intrinsic
__device__ __forceinline__ void decode_fp8x4(uint32_t packed, float &f0, float &f1, float &f2, float &f3) {
    __nv_fp8x2_storage_t lo = static_cast<__nv_fp8x2_storage_t>(packed & 0xffffu);
    __nv_fp8x2_storage_t hi = static_cast<__nv_fp8x2_storage_t>(packed >> 16);
    __half2_raw h0 = __nv_cvt_fp8x2_to_halfraw2(lo, __NV_E4M3);
    __half2_raw h1 = __nv_cvt_fp8x2_to_halfraw2(hi, __NV_E4M3);
    __half2 hh0 = *reinterpret_cast<__half2*>(&h0);
    __half2 hh1 = *reinterpret_cast<__half2*>(&h1);
    float2 fl0 = __half22float2(hh0);
    float2 fl1 = __half22float2(hh1);
    f0 = fl0.x; f1 = fl0.y;
    f2 = fl1.x; f3 = fl1.y;
}

// Decode 2 BF16 packed in uint32_t -> float2
__device__ __forceinline__ float2 decode_bf16x2(uint32_t packed) {
    __nv_bfloat162 b2 = *reinterpret_cast<__nv_bfloat162*>(&packed);
    return __bfloat1622float2(b2);
}

// -----------------------------------------------------------------------------
// 1. FP8 W8A16 GEMV: out[m, n] = sum_k x[m, k] * (w_fp8[n, k] * scale[n])
//    K % 16 == 0, N >= 1, M <= 16
//    Each warp processes ROWS_PER_WARP output rows along K in 16-byte uint4 chunks
// -----------------------------------------------------------------------------
template <int M_FIX, int ROWS_PER_WARP, int WARPS_PER_BLOCK>
__global__ void fp8_w8a16_gemv_kernel(
    const uint4* __restrict__ X,
    const uint4* __restrict__ W,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ Y,
    int M, int N, int K_vec) {

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n_base = (blockIdx.x * WARPS_PER_BLOCK + warp_id) * ROWS_PER_WARP;
    if (n_base >= N) return;

    const int m_cnt = (M_FIX > 0) ? M_FIX : M;
    constexpr int MAX_M = (M_FIX > 0) ? M_FIX : 16;

    float acc[MAX_M][ROWS_PER_WARP];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) acc[m][r] = 0.0f;
    }

    // K_vec = K / 16 (since 16 FP8 bytes = 1 uint4, 16 BF16 = 2 uint4)
    const int k_x_vec = K_vec * 2; // 8 bf16 per uint4

    for (int kv = lane; kv < K_vec; kv += 32) {
        // Load 16 FP8 weights for each active row
        uint4 wv[ROWS_PER_WARP];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            int n = n_base + r;
            wv[r] = (n < N) ? __ldcg(&W[(size_t)n * K_vec + kv]) : make_uint4(0, 0, 0, 0);
        }

        // Decode weights in registers
        float wf[ROWS_PER_WARP][16];
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            decode_fp8x4(wv[r].x, wf[r][0],  wf[r][1],  wf[r][2],  wf[r][3]);
            decode_fp8x4(wv[r].y, wf[r][4],  wf[r][5],  wf[r][6],  wf[r][7]);
            decode_fp8x4(wv[r].z, wf[r][8],  wf[r][9],  wf[r][10], wf[r][11]);
            decode_fp8x4(wv[r].w, wf[r][12], wf[r][13], wf[r][14], wf[r][15]);
        }

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIX == 0 && m >= m_cnt) break;
            uint4 x0 = X[(size_t)m * k_x_vec + (kv * 2)];
            uint4 x1 = X[(size_t)m * k_x_vec + (kv * 2 + 1)];
            float2 a0 = decode_bf16x2(x0.x);
            float2 a1 = decode_bf16x2(x0.y);
            float2 a2 = decode_bf16x2(x0.z);
            float2 a3 = decode_bf16x2(x0.w);
            float2 a4 = decode_bf16x2(x1.x);
            float2 a5 = decode_bf16x2(x1.y);
            float2 a6 = decode_bf16x2(x1.z);
            float2 a7 = decode_bf16x2(x1.w);

            #pragma unroll
            for (int r = 0; r < ROWS_PER_WARP; ++r) {
                float s = acc[m][r];
                s = fmaf(a0.x, wf[r][0],  s);
                s = fmaf(a0.y, wf[r][1],  s);
                s = fmaf(a1.x, wf[r][2],  s);
                s = fmaf(a1.y, wf[r][3],  s);
                s = fmaf(a2.x, wf[r][4],  s);
                s = fmaf(a2.y, wf[r][5],  s);
                s = fmaf(a3.x, wf[r][6],  s);
                s = fmaf(a3.y, wf[r][7],  s);
                s = fmaf(a4.x, wf[r][8],  s);
                s = fmaf(a4.y, wf[r][9],  s);
                s = fmaf(a5.x, wf[r][10], s);
                s = fmaf(a5.y, wf[r][11], s);
                s = fmaf(a6.x, wf[r][12], s);
                s = fmaf(a6.y, wf[r][13], s);
                s = fmaf(a7.x, wf[r][14], s);
                s = fmaf(a7.y, wf[r][15], s);
                acc[m][r] = s;
            }
        }
    }

    float sc[ROWS_PER_WARP];
    #pragma unroll
    for (int r = 0; r < ROWS_PER_WARP; ++r) {
        int n = n_base + r;
        sc[r] = (n < N) ? scale[n] : 0.0f;
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIX == 0 && m >= m_cnt) break;
        #pragma unroll
        for (int r = 0; r < ROWS_PER_WARP; ++r) {
            float sum = warp_reduce_sum(acc[m][r]);
            int n = n_base + r;
            if (lane == 0 && n < N) {
                Y[(size_t)m * N + n] = __float2bfloat16(sum * sc[r]);
            }
        }
    }
}

// -----------------------------------------------------------------------------
// 2. BF16 Split-K GEMV: out[m, n] = sum_k x[m, k] * w_bf16[n, k] (FP32 accum)
//    AtomicAdd into zeroed FP32 buffer, optional fast cast to BF16
// -----------------------------------------------------------------------------
template <int M_FIX, int WARPS_PER_BLOCK>
__global__ void bf16_splitk_gemv_kernel(
    const uint4* __restrict__ X,
    const uint4* __restrict__ W,
    float* __restrict__ Y_fp32,
    int M, int N, int K_vec, int split_k) {

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;
    const int n = blockIdx.x * WARPS_PER_BLOCK + warp_id;
    const int sk = blockIdx.y;
    if (n >= N) return;

    const int m_cnt = (M_FIX > 0) ? M_FIX : M;
    constexpr int MAX_M = (M_FIX > 0) ? M_FIX : 16;
    float acc[MAX_M];
    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    const int kv_per_sk = (K_vec + split_k - 1) / split_k;
    const int kv_start = sk * kv_per_sk;
    const int kv_end = min(K_vec, kv_start + kv_per_sk);

    for (int kv = kv_start + lane; kv < kv_end; kv += 32) {
        uint4 wv = __ldcg(&W[(size_t)n * K_vec + kv]);
        float2 w0 = decode_bf16x2(wv.x);
        float2 w1 = decode_bf16x2(wv.y);
        float2 w2 = decode_bf16x2(wv.z);
        float2 w3 = decode_bf16x2(wv.w);

        #pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (M_FIX == 0 && m >= m_cnt) break;
            uint4 xv = X[(size_t)m * K_vec + kv];
            float2 a0 = decode_bf16x2(xv.x);
            float2 a1 = decode_bf16x2(xv.y);
            float2 a2 = decode_bf16x2(xv.z);
            float2 a3 = decode_bf16x2(xv.w);
            float s = acc[m];
            s = fmaf(a0.x, w0.x, s); s = fmaf(a0.y, w0.y, s);
            s = fmaf(a1.x, w1.x, s); s = fmaf(a1.y, w1.y, s);
            s = fmaf(a2.x, w2.x, s); s = fmaf(a2.y, w2.y, s);
            s = fmaf(a3.x, w3.x, s); s = fmaf(a3.y, w3.y, s);
            acc[m] = s;
        }
    }

    #pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (M_FIX == 0 && m >= m_cnt) break;
        float sum = warp_reduce_sum(acc[m]);
        if (lane == 0) {
            if (split_k == 1) {
                Y_fp32[(size_t)m * N + n] = sum;
            } else {
                atomicAdd(&Y_fp32[(size_t)m * N + n], sum);
            }
        }
    }
}

__global__ void fp32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, int total) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total) dst[i] = __float2bfloat16(src[i]);
}

// -----------------------------------------------------------------------------
// 3. Fused WideResidual Read/Write + RMSNorm for M <= 16, QUANTIZE=false
//    256 threads (8 warps) per token row, uint4 (8 elements/thread) coalesced.
// -----------------------------------------------------------------------------
template <int NUM_STREAMS, bool WRITE, bool EXTRA_UPDATE, bool STORE_NORMED, bool READ2, bool STORE_NORMED2>
__global__ void wide_read_rms_norm_kernel(
    const uint4* __restrict__ streams,
    const float* __restrict__ read_logit,
    const uint4* __restrict__ weight1,
    uint4* __restrict__ out1,
    const float* __restrict__ read_logit2,
    const uint4* __restrict__ weight2,
    uint4* __restrict__ out2,
    const uint4* __restrict__ update,
    const uint4* __restrict__ extra_update,
    const float* __restrict__ write_logit,
    const float* __restrict__ retention_logit,
    uint4* __restrict__ new_streams,
    int streams_stride_vec,
    int out1_stride_vec,
    int out2_stride_vec,
    int update_stride_vec,
    int extra_stride_vec,
    int H_vec,
    float eps1,
    float eps2,
    float max_forget) {

    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane = tid & 31;

    __shared__ float smem_f1[NUM_STREAMS], smem_f2[NUM_STREAMS], smem_w[NUM_STREAMS], smem_ret[NUM_STREAMS];
    __shared__ float smem_red[8], smem_red2[8];
    if (tid < NUM_STREAMS) {
        float rl = read_logit[tid];
        smem_f1[tid] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-rl))));
        if constexpr (READ2) {
            float rl2 = read_logit2[tid];
            smem_f2[tid] = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-rl2))));
        }
        if constexpr (WRITE) {
            float wl = write_logit[tid];
            float retl = retention_logit[tid];
            smem_w[tid] = (1.0f / (1.0f + expf(-wl))) * 2.0f;
            smem_ret[tid] = fmaf(1.0f / (1.0f + expf(retl)), -max_forget, 1.0f);
        }
    }
    __syncthreads();

    // Up to ceil(5632 / (256*8)) = 3 chunks per thread.
    // Under PDL (WRITE==true), preload streams & norm weights BEFORE waiting on
    // the producer grid (SparkNet 1-shot AR) which produces `update`.
    uint4 s_buf[3][NUM_STREAMS];
    uint4 w1_buf[3];
    uint4 w2_buf[3];
    if constexpr (WRITE) {
        #pragma unroll
        for (int it = 0; it < 3; ++it) {
            int c = tid + it * 256;
            if (c < H_vec) {
                #pragma unroll
                for (int s = 0; s < NUM_STREAMS; ++s) {
                    s_buf[it][s] = streams[(size_t)row * streams_stride_vec + (size_t)s * H_vec + c];
                }
                if constexpr (STORE_NORMED) {
                    w1_buf[it] = weight1[c];
                }
                if constexpr (READ2 && STORE_NORMED2) {
                    w2_buf[it] = weight2[c];
                }
            }
        }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        cudaGridDependencySynchronize();
#endif
    }

    float m1[3][8];
    float m2[3][8];
    float sq1 = 0.0f, sq2 = 0.0f;

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int c = tid + it * 256;
        if (c < H_vec) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                m1[it][j] = 0.0f;
                if constexpr (READ2) m2[it][j] = 0.0f;
            }
            float upd[8];
            if constexpr (WRITE) {
                uint4 uv = update[(size_t)row * update_stride_vec + c];
                float2 u0 = decode_bf16x2(uv.x); float2 u1 = decode_bf16x2(uv.y);
                float2 u2 = decode_bf16x2(uv.z); float2 u3 = decode_bf16x2(uv.w);
                upd[0]=u0.x; upd[1]=u0.y; upd[2]=u1.x; upd[3]=u1.y;
                upd[4]=u2.x; upd[5]=u2.y; upd[6]=u3.x; upd[7]=u3.y;
                if constexpr (EXTRA_UPDATE) {
                    uint4 ev = extra_update[(size_t)row * extra_stride_vec + c];
                    float2 e0 = decode_bf16x2(ev.x); float2 e1 = decode_bf16x2(ev.y);
                    float2 e2 = decode_bf16x2(ev.z); float2 e3 = decode_bf16x2(ev.w);
                    upd[0]+=e0.x; upd[1]+=e0.y; upd[2]+=e1.x; upd[3]+=e1.y;
                    upd[4]+=e2.x; upd[5]+=e2.y; upd[6]+=e3.x; upd[7]+=e3.y;
                }
            }

            #pragma unroll
            for (int s = 0; s < NUM_STREAMS; ++s) {
                uint4 sv = WRITE ? s_buf[it][s] : streams[(size_t)row * streams_stride_vec + (size_t)s * H_vec + c];
                float2 s0 = decode_bf16x2(sv.x); float2 s1 = decode_bf16x2(sv.y);
                float2 s2 = decode_bf16x2(sv.z); float2 s3 = decode_bf16x2(sv.w);
                float xs[8] = {s0.x, s0.y, s1.x, s1.y, s2.x, s2.y, s3.x, s3.y};
                if constexpr (WRITE) {
                    float w_s = smem_w[s], r_s = smem_ret[s];
                    uint32_t p[4];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        __nv_bfloat16 xb = __float2bfloat16(fmaf(upd[j], w_s, xs[j] * r_s));
                        xs[j] = __bfloat162float(xb);
                    }
                    #pragma unroll
                    for (int g = 0; g < 4; ++g) {
                        __nv_bfloat162 b2 = __floats2bfloat162_rn(xs[2*g], xs[2*g+1]);
                        p[g] = *reinterpret_cast<uint32_t*>(&b2);
                    }
                    new_streams[(size_t)row * (NUM_STREAMS * H_vec) + (size_t)s * H_vec + c] = make_uint4(p[0], p[1], p[2], p[3]);
                }
                float f1 = smem_f1[s];
                #pragma unroll
                for (int j = 0; j < 8; ++j) m1[it][j] = fmaf(f1, xs[j], m1[it][j]);
                if constexpr (READ2) {
                    float f2 = smem_f2[s];
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) m2[it][j] = fmaf(f2, xs[j], m2[it][j]);
                }
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                m1[it][j] = __bfloat162float(__float2bfloat16(m1[it][j]));
                sq1 += m1[it][j] * m1[it][j];
                if constexpr (READ2) {
                    m2[it][j] = __bfloat162float(__float2bfloat16(m2[it][j]));
                    sq2 += m2[it][j] * m2[it][j];
                }
            }
        }
    }

    sq1 = warp_reduce_sum(sq1);
    if constexpr (READ2) sq2 = warp_reduce_sum(sq2);
    if (lane == 0) {
        smem_red[warp_id] = sq1;
        if constexpr (READ2) smem_red2[warp_id] = sq2;
    }
    __syncthreads();
    if (warp_id == 0) {
        float v1 = (lane < 8) ? smem_red[lane] : 0.0f;
        v1 = warp_reduce_sum(v1);
        if (lane == 0) smem_red[0] = rsqrtf(v1 / (float)(H_vec * 8) + eps1);
        if constexpr (READ2) {
            float v2 = (lane < 8) ? smem_red2[lane] : 0.0f;
            v2 = warp_reduce_sum(v2);
            if (lane == 0) smem_red2[0] = rsqrtf(v2 / (float)(H_vec * 8) + eps2);
        }
    }
    __syncthreads();

    float inv1 = smem_red[0];
    float inv2 = READ2 ? smem_red2[0] : 0.0f;

    #pragma unroll
    for (int it = 0; it < 3; ++it) {
        int c = tid + it * 256;
        if (c < H_vec) {
            if constexpr (STORE_NORMED) {
                uint4 wv = WRITE ? w1_buf[it] : weight1[c];
                float2 w0 = decode_bf16x2(wv.x); float2 w1 = decode_bf16x2(wv.y);
                float2 w2 = decode_bf16x2(wv.z); float2 w3 = decode_bf16x2(wv.w);
                float ws[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
                uint32_t p[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(m1[it][2*g] * inv1 * ws[2*g], m1[it][2*g+1] * inv1 * ws[2*g+1]);
                    p[g] = *reinterpret_cast<uint32_t*>(&b2);
                }
                out1[(size_t)row * out1_stride_vec + c] = make_uint4(p[0], p[1], p[2], p[3]);
            }
            if constexpr (READ2 && STORE_NORMED2) {
                uint4 wv = WRITE ? w2_buf[it] : weight2[c];
                float2 w0 = decode_bf16x2(wv.x); float2 w1 = decode_bf16x2(wv.y);
                float2 w2 = decode_bf16x2(wv.z); float2 w3 = decode_bf16x2(wv.w);
                float ws[8] = {w0.x, w0.y, w1.x, w1.y, w2.x, w2.y, w3.x, w3.y};
                uint32_t p[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    __nv_bfloat162 b2 = __floats2bfloat162_rn(m2[it][2*g] * inv2 * ws[2*g], m2[it][2*g+1] * inv2 * ws[2*g+1]);
                    p[g] = *reinterpret_cast<uint32_t*>(&b2);
                }
                out2[(size_t)row * out2_stride_vec + c] = make_uint4(p[0], p[1], p[2], p[3]);
            }
        }
    }
}

} // namespace

template <int RPW>
void launch_fp8_gemv_impl(torch::Tensor x, torch::Tensor w, torch::Tensor scale, torch::Tensor out) {
    int M = (int)x.size(0);
    int K = (int)x.size(1);
    int N = (int)w.size(0);
    int K_vec = K / 16;
    constexpr int WPB = 8;
    int grid_n = (N + (WPB * RPW) - 1) / (WPB * RPW);
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    const uint4* Xp = reinterpret_cast<const uint4*>(x.data_ptr());
    const uint4* Wp = reinterpret_cast<const uint4*>(w.data_ptr());
    const float* Sp = scale.data_ptr<float>();
    __nv_bfloat16* Yp = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());

    if (M <= 4) {
        switch (M) {
            case 1: fp8_w8a16_gemv_kernel<1, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xp, Wp, Sp, Yp, M, N, K_vec); break;
            case 2: fp8_w8a16_gemv_kernel<2, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xp, Wp, Sp, Yp, M, N, K_vec); break;
            case 3: fp8_w8a16_gemv_kernel<3, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xp, Wp, Sp, Yp, M, N, K_vec); break;
            case 4: fp8_w8a16_gemv_kernel<4, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xp, Wp, Sp, Yp, M, N, K_vec); break;
        }
        return;
    }
    int k_x_vec_stride = K_vec * 2;
    for (int m0 = 0; m0 < M; m0 += 4) {
        int rem = M - m0;
        const uint4* Xsub = Xp + (size_t)m0 * k_x_vec_stride;
        __nv_bfloat16* Ysub = Yp + (size_t)m0 * N;
        if (rem >= 4) fp8_w8a16_gemv_kernel<4, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xsub, Wp, Sp, Ysub, 4, N, K_vec);
        else if (rem == 3) fp8_w8a16_gemv_kernel<3, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xsub, Wp, Sp, Ysub, 3, N, K_vec);
        else if (rem == 2) fp8_w8a16_gemv_kernel<2, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xsub, Wp, Sp, Ysub, 2, N, K_vec);
        else fp8_w8a16_gemv_kernel<1, RPW, WPB><<<grid_n, WPB*32, 0, stream>>>(Xsub, Wp, Sp, Ysub, 1, N, K_vec);
    }
}

void fp8_w8a16_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor scale, torch::Tensor out, int64_t rows_per_warp) {
    if (rows_per_warp == 4) launch_fp8_gemv_impl<4>(x, w, scale, out);
    else if (rows_per_warp == 2) launch_fp8_gemv_impl<2>(x, w, scale, out);
    else launch_fp8_gemv_impl<1>(x, w, scale, out);
}

void bf16_gemv(torch::Tensor x, torch::Tensor w, torch::Tensor out_fp32, c10::optional<torch::Tensor> out_bf16) {
    int M = (int)x.size(0);
    int K = (int)x.size(1);
    int N = (int)w.size(0);
    int K_vec = K / 8;
    constexpr int WPB = 8;
    int grid_n = (N + WPB - 1) / WPB;
    // Saturate 48 SMs (~384 warps)
    int split_k = (N >= 1024) ? 1 : max(1, min(16, 384 / max(1, N)));
    auto stream = at::cuda::getCurrentCUDAStream().stream();
    if (split_k > 1) {
        cudaMemsetAsync(out_fp32.data_ptr(), 0, (size_t)M * N * sizeof(float), stream);
    }
    dim3 grid(grid_n, split_k);
    const uint4* Xp = reinterpret_cast<const uint4*>(x.data_ptr());
    const uint4* Wp = reinterpret_cast<const uint4*>(w.data_ptr());
    float* Yp = out_fp32.data_ptr<float>();
    switch (M) {
        case 1: bf16_splitk_gemv_kernel<1, WPB><<<grid, WPB*32, 0, stream>>>(Xp, Wp, Yp, M, N, K_vec, split_k); break;
        case 2: bf16_splitk_gemv_kernel<2, WPB><<<grid, WPB*32, 0, stream>>>(Xp, Wp, Yp, M, N, K_vec, split_k); break;
        case 3: bf16_splitk_gemv_kernel<3, WPB><<<grid, WPB*32, 0, stream>>>(Xp, Wp, Yp, M, N, K_vec, split_k); break;
        case 4: bf16_splitk_gemv_kernel<4, WPB><<<grid, WPB*32, 0, stream>>>(Xp, Wp, Yp, M, N, K_vec, split_k); break;
        default: bf16_splitk_gemv_kernel<0, WPB><<<grid, WPB*32, 0, stream>>>(Xp, Wp, Yp, M, N, K_vec, split_k); break;
    }
    if (out_bf16.has_value()) {
        int tot = M * N;
        int thr = 128;
        fp32_to_bf16_kernel<<<(tot + thr - 1) / thr, thr, 0, stream>>>(
            Yp, reinterpret_cast<__nv_bfloat16*>(out_bf16->data_ptr()), tot);
    }
}

void wide_read_rms_norm(
    torch::Tensor streams,
    c10::optional<torch::Tensor> update,
    c10::optional<torch::Tensor> extra_update,
    c10::optional<torch::Tensor> write_logit,
    c10::optional<torch::Tensor> retention_logit,
    double max_forget,
    torch::Tensor read_logit,
    torch::Tensor weight1,
    torch::Tensor out1,
    double eps1,
    bool store_normed1,
    c10::optional<torch::Tensor> read_logit2,
    c10::optional<torch::Tensor> weight2,
    c10::optional<torch::Tensor> out2,
    double eps2,
    bool store_normed2,
    torch::Tensor new_streams) {

    int M = (int)streams.size(0);
    if (M == 0) return;
    int H = (int)weight1.size(0);
    int H_vec = H / 8;
    int num_streams = (int)streams.size(1) / H;
    TORCH_CHECK(num_streams == 3, "only num_streams=3 specialized");
    TORCH_CHECK(H <= 256 * 8 * 3, "H exceeds 6144");
    bool write = update.has_value();
    bool extra = extra_update.has_value();
    bool read2 = read_logit2.has_value();
    auto stream = at::cuda::getCurrentCUDAStream().stream();

    const uint4* sp = reinterpret_cast<const uint4*>(streams.data_ptr());
    const float* rl1 = read_logit.data_ptr<float>();
    const uint4* w1p = reinterpret_cast<const uint4*>(weight1.data_ptr());
    uint4* o1p = store_normed1 ? reinterpret_cast<uint4*>(out1.data_ptr()) : nullptr;
    const float* rl2 = read2 ? read_logit2->data_ptr<float>() : nullptr;
    const uint4* w2p = read2 ? reinterpret_cast<const uint4*>(weight2->data_ptr()) : nullptr;
    uint4* o2p = (read2 && store_normed2) ? reinterpret_cast<uint4*>(out2->data_ptr()) : nullptr;
    const uint4* up = write ? reinterpret_cast<const uint4*>(update->data_ptr()) : nullptr;
    const uint4* ep = extra ? reinterpret_cast<const uint4*>(extra_update->data_ptr()) : nullptr;
    const float* wlp = write ? write_logit->data_ptr<float>() : nullptr;
    const float* retp = write ? retention_logit->data_ptr<float>() : nullptr;
    uint4* nsp = write ? reinterpret_cast<uint4*>(new_streams.data_ptr()) : nullptr;

    int ss = (int)streams.stride(0) / 8;
    int os1 = store_normed1 ? (int)out1.stride(0) / 8 : 0;
    int os2 = (read2 && store_normed2) ? (int)out2->stride(0) / 8 : 0;
    int us = write ? (int)update->stride(0) / 8 : 0;
    int es = extra ? (int)extra_update->stride(0) / 8 : 0;

    static const bool use_pdl = []() {
        const char* env = std::getenv("VLLM_ML5_SM121_PDL");
        return env == nullptr || std::strcmp(env, "0") != 0;
    }();
    cudaLaunchConfig_t pdl_cfg{};
    cudaLaunchAttribute pdl_attr[1]{};
    pdl_cfg.gridDim = dim3(M, 1, 1);
    pdl_cfg.blockDim = dim3(256, 1, 1);
    pdl_cfg.dynamicSmemBytes = 0;
    pdl_cfg.stream = stream;
    pdl_attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    pdl_attr[0].val.programmaticStreamSerializationAllowed = 1;
    pdl_cfg.attrs = pdl_attr;
    pdl_cfg.numAttrs = 1;

    #define LAUNCH_WR(WR, EX, S1, R2, S2) do { \
        if constexpr (WR) { \
            if (use_pdl) { \
                cudaLaunchKernelEx(&pdl_cfg, wide_read_rms_norm_kernel<3, WR, EX, S1, R2, S2>, \
                    sp, rl1, w1p, o1p, rl2, w2p, o2p, up, ep, wlp, retp, nsp, \
                    ss, os1, os2, us, es, H_vec, (float)eps1, (float)eps2, (float)max_forget); \
            } else { \
                wide_read_rms_norm_kernel<3, WR, EX, S1, R2, S2><<<M, 256, 0, stream>>>( \
                    sp, rl1, w1p, o1p, rl2, w2p, o2p, up, ep, wlp, retp, nsp, \
                    ss, os1, os2, us, es, H_vec, (float)eps1, (float)eps2, (float)max_forget); \
            } \
        } else { \
            wide_read_rms_norm_kernel<3, WR, EX, S1, R2, S2><<<M, 256, 0, stream>>>( \
                sp, rl1, w1p, o1p, rl2, w2p, o2p, up, ep, wlp, retp, nsp, \
                ss, os1, os2, us, es, H_vec, (float)eps1, (float)eps2, (float)max_forget); \
        } \
    } while (0)

    int key = ((int)write << 4) | ((int)extra << 3) | ((int)store_normed1 << 2) | ((int)read2 << 1) | ((int)(read2 && store_normed2));
    switch (key) {
        case 0b00100: LAUNCH_WR(false, false, true,  false, false); break;
        case 0b00111: LAUNCH_WR(false, false, true,  true,  true);  break;
        case 0b10100: LAUNCH_WR(true,  false, true,  false, false); break;
        case 0b10111: LAUNCH_WR(true,  false, true,  true,  true);  break;
        case 0b11100: LAUNCH_WR(true,  true,  true,  false, false); break;
        case 0b11111: LAUNCH_WR(true,  true,  true,  true,  true);  break;
        case 0b10000: LAUNCH_WR(true,  false, false, false, false); break;
        case 0b11000: LAUNCH_WR(true,  true,  false, false, false); break;
        default: TORCH_CHECK(false, "unsupported wide_read_rms_norm flag combo: ", key);
    }
    #undef LAUNCH_WR
}

void bounded_radix_topk(const torch::Tensor& logits, const torch::Tensor& lengths, torch::Tensor& output, int64_t topk, int64_t max_seq_len);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("bounded_radix_topk", &bounded_radix_topk, "SM121 40KiB bounded radix top-k");
    m.def("fp8_w8a16_gemv", &fp8_w8a16_gemv, "SM121 FP8 W8A16 GEMV");
    m.def("bf16_gemv", &bf16_gemv, "SM121 BF16 Split-K GEMV");
    m.def("wide_read_rms_norm", &wide_read_rms_norm, "SM121 WideResidual RMSNorm");
}
