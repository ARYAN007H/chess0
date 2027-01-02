// Bare-Metal Fused CUDA v2 Kernel for Chess0 C0NNUE06 Feature Transformer:
//   - fuse_w1_fp16: zero-modulo single-read w1_fact register broadcast across all king buckets (32x less w1_fact HBM traffic)
//   - Forward: warp-ballot compaction (1 barrier, 0 serial loops) + 128-bit Half8 LDG.128/STG.128 gather + warp-reduced 8-Bucket PSQT
//   - Backward: direct FP16/FP32 grad_ft_out (0 MiB copy), 8-warp parallel ballot compaction, vectorized __half2 saved_acc,
//     merged single-pass d0+d1 scatter, overflow-proof FP32 atomics (GradScaler-safe), and coalesced float4 w1_fact reduction.

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

constexpr int MAX_FEATS = 32;
constexpr int TILE_B = 8;

struct __align__(16) Half8 {
    __half2 h0;
    __half2 h1;
    __half2 h2;
    __half2 h3;
};

__device__ __forceinline__ float clamp_crelu_fp16_safe(float x) {
    if (isnan(x)) return x;
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    return (x < 6.103515625e-5f) ? 6.103515625e-5f : (x > 0.99951171875f ? 0.99951171875f : x);
}

__global__ void fuse_w1_fp16_fact_kernel(
    const float4* __restrict__ w1_main,
    const float4* __restrict__ w1_fact,
    __half2* __restrict__ w1_fp16,
    int fact_f4,
    int king_buckets
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= fact_f4) return;
    const float4 f = w1_fact[idx];
    for (int kb = 0; kb < king_buckets; ++kb) {
        const size_t off = (size_t)kb * (size_t)fact_f4 + (size_t)idx;
        float4 m = w1_main[off];
        m.x += f.x;
        m.y += f.y;
        m.z += f.z;
        m.w += f.w;
        const size_t out_off = off * 2;
        w1_fp16[out_off]     = __float22half2_rn(make_float2(m.x, m.y));
        w1_fp16[out_off + 1] = __float22half2_rn(make_float2(m.z, m.w));
    }
}

__global__ void fuse_w1_fp16_nofact_kernel(
    const float4* __restrict__ w1_main,
    __half2* __restrict__ w1_fp16,
    int total_f4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_f4) return;
    const float4 m = w1_main[idx];
    const size_t out_off = (size_t)idx * 2;
    w1_fp16[out_off]     = __float22half2_rn(make_float2(m.x, m.y));
    w1_fp16[out_off + 1] = __float22half2_rn(make_float2(m.z, m.w));
}

__global__ void reduce_fact_grad_f4_kernel(
    const float4* __restrict__ grad_w1,
    float4* __restrict__ grad_fact,
    int fact_f4,
    int king_buckets
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= fact_f4) return;
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int kb = 0; kb < king_buckets; ++kb) {
        const float4 g = grad_w1[(size_t)kb * (size_t)fact_f4 + (size_t)idx];
        acc.x += g.x;
        acc.y += g.y;
        acc.z += g.z;
        acc.w += g.w;
    }
    grad_fact[idx] = acc;
}

__global__ void ft_pairwise_psqt_fwd_kernel(
    const int16_t* __restrict__ idx_us,
    const int16_t* __restrict__ idx_them,
    const uint8_t* __restrict__ bucket,
    const __half* __restrict__ w1_fp16,
    const __half* __restrict__ b1_fp16,
    const float* __restrict__ psqt_fp32,
    __half* __restrict__ ft_out,
    __half* __restrict__ saved_acc,
    float* __restrict__ psqt_persp,
    int B,
    int inp,
    int h1,
    int buckets
) {
    const int pos = blockIdx.x;
    const int persp = blockIdx.y; // 0 = us, 1 = them
    if (pos >= B) return;

    const int tid = threadIdx.x;
    const int half = h1 >> 1;
    const int half8_cnt = half >> 3;

    __shared__ int s_idx[MAX_FEATS];
    __shared__ int s_n;

    // Warp 0 compacts all 32 feature slots via warp ballot (0 serial loop, 1 barrier total)
    if (tid < MAX_FEATS) {
        const int16_t* row_idx = (persp == 0 ? idx_us : idx_them) + (size_t)pos * MAX_FEATS;
        const int f = (int)row_idx[tid];
        const bool valid = (f >= 0 && f < inp);
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
            const int dst = __popc(mask & ((1u << tid) - 1u));
            s_idx[dst] = f;
        }
        if (tid == 0) {
            s_n = __popc(mask);
        }
        // Warp-parallel PSQT sum in the exact same warp (0 extra barriers!)
        if (psqt_fp32 != nullptr) {
            const int bkt = (int)bucket[pos];
            const bool bkt_ok = (bkt >= 0 && bkt < buckets);
            float pq = (valid && bkt_ok) ? psqt_fp32[(size_t)f * (size_t)buckets + (size_t)bkt] : 0.0f;
            #pragma unroll
            for (int offset = 16; offset > 0; offset >>= 1) {
                pq += __shfl_down_sync(0xFFFFFFFFu, pq, offset);
            }
            if (tid == 0) {
                psqt_persp[(size_t)persp * B + pos] = pq;
            }
        }
    }
    __syncthreads();
    const int n = s_n;

    const Half8* w1_h8 = reinterpret_cast<const Half8*>(w1_fp16);
    const Half8* b1_h8 = reinterpret_cast<const Half8*>(b1_fp16);
    Half8* out_h8 = reinterpret_cast<Half8*>(ft_out + (size_t)pos * h1 + (size_t)persp * half);
    Half8* sav_h8 = reinterpret_cast<Half8*>(saved_acc + ((size_t)persp * B + pos) * h1);
    const size_t row_h8_stride = (size_t)(h1 >> 3);

    for (int j = tid; j < half8_cnt; j += blockDim.x) {
        const Half8 vb0 = b1_h8[j];
        const Half8 vb1 = b1_h8[half8_cnt + j];
        float2 a00 = __half22float2(vb0.h0), a01 = __half22float2(vb0.h1);
        float2 a02 = __half22float2(vb0.h2), a03 = __half22float2(vb0.h3);
        float2 a10 = __half22float2(vb1.h0), a11 = __half22float2(vb1.h1);
        float2 a12 = __half22float2(vb1.h2), a13 = __half22float2(vb1.h3);

        for (int k = 0; k < n; ++k) {
            const size_t base = (size_t)s_idx[k] * row_h8_stride;
            const Half8 vw0 = w1_h8[base + j];
            const Half8 vw1 = w1_h8[base + half8_cnt + j];

            float2 w;
            w = __half22float2(vw0.h0); a00.x += w.x; a00.y += w.y;
            w = __half22float2(vw0.h1); a01.x += w.x; a01.y += w.y;
            w = __half22float2(vw0.h2); a02.x += w.x; a02.y += w.y;
            w = __half22float2(vw0.h3); a03.x += w.x; a03.y += w.y;

            w = __half22float2(vw1.h0); a10.x += w.x; a10.y += w.y;
            w = __half22float2(vw1.h1); a11.x += w.x; a11.y += w.y;
            w = __half22float2(vw1.h2); a12.x += w.x; a12.y += w.y;
            w = __half22float2(vw1.h3); a13.x += w.x; a13.y += w.y;
        }

        Half8 sv0, sv1, ov;
        sv0.h0 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a00.x), clamp_crelu_fp16_safe(a00.y)));
        sv0.h1 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a01.x), clamp_crelu_fp16_safe(a01.y)));
        sv0.h2 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a02.x), clamp_crelu_fp16_safe(a02.y)));
        sv0.h3 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a03.x), clamp_crelu_fp16_safe(a03.y)));

        sv1.h0 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a10.x), clamp_crelu_fp16_safe(a10.y)));
        sv1.h1 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a11.x), clamp_crelu_fp16_safe(a11.y)));
        sv1.h2 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a12.x), clamp_crelu_fp16_safe(a12.y)));
        sv1.h3 = __float22half2_rn(make_float2(clamp_crelu_fp16_safe(a13.x), clamp_crelu_fp16_safe(a13.y)));

        auto c01 = [](float x) -> float {
            if (isnan(x)) return x;
            return x < 0.0f ? 0.0f : (x > 1.0f ? 1.0f : x);
        };
        ov.h0 = __float22half2_rn(make_float2(c01(a00.x) * c01(a10.x), c01(a00.y) * c01(a10.y)));
        ov.h1 = __float22half2_rn(make_float2(c01(a01.x) * c01(a11.x), c01(a01.y) * c01(a11.y)));
        ov.h2 = __float22half2_rn(make_float2(c01(a02.x) * c01(a12.x), c01(a02.y) * c01(a12.y)));
        ov.h3 = __float22half2_rn(make_float2(c01(a03.x) * c01(a13.x), c01(a03.y) * c01(a13.y)));

        sav_h8[j] = sv0;
        sav_h8[half8_cnt + j] = sv1;
        out_h8[j] = ov;
    }
}

template <bool GRAD_FP16>
__global__ void ft_pairwise_psqt_bwd_kernel(
    const void* __restrict__ grad_ft_out_raw,
    const __half* __restrict__ saved_acc,
    const int16_t* __restrict__ idx_us,
    const int16_t* __restrict__ idx_them,
    const uint8_t* __restrict__ bucket,
    const float* __restrict__ grad_psqt_persp,
    float* __restrict__ grad_w1,
    float* __restrict__ grad_b1,
    float* __restrict__ grad_psqt,
    int B,
    int inp,
    int h1,
    int buckets
) {
    // Launched with exactly 256 threads (8 warps = TILE_B warps)
    const int base_pos = blockIdx.x * TILE_B;
    const int persp = blockIdx.y;
    const int tile_cnt = min(TILE_B, B - base_pos);
    if (tile_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int half = h1 >> 1;
    const int half2_cnt = half >> 1;

    __shared__ int s_idx[TILE_B][MAX_FEATS];
    __shared__ int s_n[TILE_B];

    // 8 warps compact all 8 tile positions in parallel via warp ballot (1 barrier total!)
    if (warp_id < tile_cnt) {
        const int16_t* idx_src = (persp == 0) ? idx_us : idx_them;
        const int f = (int)idx_src[(size_t)(base_pos + warp_id) * MAX_FEATS + lane_id];
        const bool valid = (f >= 0 && f < inp);
        const unsigned mask = __ballot_sync(0xFFFFFFFFu, valid);
        if (valid) {
            const int dst = __popc(mask & ((1u << lane_id) - 1u));
            s_idx[warp_id][dst] = f;
        }
        if (lane_id == 0) {
            s_n[warp_id] = __popc(mask);
        }
        // PSQT backward: all 32 lanes of each warp scatter their valid feature in parallel!
        if (grad_psqt != nullptr && grad_psqt_persp != nullptr && valid) {
            const int pos = base_pos + warp_id;
            const float gp = grad_psqt_persp[(size_t)persp * B + pos];
            if (gp != 0.0f) {
                const int bkt = (int)bucket[pos];
                if (bkt >= 0 && bkt < buckets) {
                    atomicAdd(&grad_psqt[(size_t)f * (size_t)buckets + (size_t)bkt], gp);
                }
            }
        }
    }
    __syncthreads();

    const __half2* sav_h2 = reinterpret_cast<const __half2*>(saved_acc);
    const __half2* gft_h2 = GRAD_FP16 ? reinterpret_cast<const __half2*>(grad_ft_out_raw) : nullptr;
    const float2*  gft_f2 = GRAD_FP16 ? nullptr : reinterpret_cast<const float2*>(grad_ft_out_raw);
    const size_t row_h2_stride = (size_t)(h1 >> 1);

    for (int j = tid; j < half2_cnt; j += blockDim.x) {
        float gb_lo_x = 0.0f, gb_lo_y = 0.0f;
        float gb_hi_x = 0.0f, gb_hi_y = 0.0f;
        const int col_lo = j << 1;
        const int col_hi = half + col_lo;

        for (int t = 0; t < tile_cnt; ++t) {
            const int pos = base_pos + t;
            const size_t sav_row = ((size_t)persp * B + pos) * row_h2_stride;
            const float2 c0 = __half22float2(sav_h2[sav_row + j]);
            const float2 c1 = __half22float2(sav_h2[sav_row + half2_cnt + j]);

            const bool a0x = (c0.x > 0.0f && c0.x < 1.0f && c1.x > 0.0f);
            const bool a1x = (c1.x > 0.0f && c1.x < 1.0f && c0.x > 0.0f);
            const bool a0y = (c0.y > 0.0f && c0.y < 1.0f && c1.y > 0.0f);
            const bool a1y = (c1.y > 0.0f && c1.y < 1.0f && c0.y > 0.0f);
            if (!(a0x || a1x || a0y || a1y)) continue;

            const size_t gft_idx = (size_t)pos * row_h2_stride + (size_t)persp * (size_t)half2_cnt + (size_t)j;
            const float2 df = GRAD_FP16 ? __half22float2(gft_h2[gft_idx]) : gft_f2[gft_idx];

            const float d0x = a0x ? (df.x * c1.x) : 0.0f;
            const float d1x = a1x ? (df.x * c0.x) : 0.0f;
            const float d0y = a0y ? (df.y * c1.y) : 0.0f;
            const float d1y = a1y ? (df.y * c0.y) : 0.0f;

            if (d0x == 0.0f && d0y == 0.0f && d1x == 0.0f && d1y == 0.0f) continue;

            gb_lo_x += d0x;
            gb_lo_y += d0y;
            gb_hi_x += d1x;
            gb_hi_y += d1y;

            const int n = s_n[t];
            for (int k = 0; k < n; ++k) {
                const size_t row_off = (size_t)s_idx[t][k] * (size_t)h1;
                if (d0x != 0.0f) atomicAdd(&grad_w1[row_off + col_lo], d0x);
                if (d0y != 0.0f) atomicAdd(&grad_w1[row_off + col_lo + 1], d0y);
                if (d1x != 0.0f) atomicAdd(&grad_w1[row_off + col_hi], d1x);
                if (d1y != 0.0f) atomicAdd(&grad_w1[row_off + col_hi + 1], d1y);
            }
        }
        if (gb_lo_x != 0.0f) atomicAdd(&grad_b1[col_lo], gb_lo_x);
        if (gb_lo_y != 0.0f) atomicAdd(&grad_b1[col_lo + 1], gb_lo_y);
        if (gb_hi_x != 0.0f) atomicAdd(&grad_b1[col_hi], gb_hi_x);
        if (gb_hi_y != 0.0f) atomicAdd(&grad_b1[col_hi + 1], gb_hi_y);
    }
}

torch::Tensor fuse_w1_fp16(torch::Tensor w1_main, torch::Tensor w1_fact) {
    TORCH_CHECK(w1_main.is_cuda() && w1_main.dtype() == torch::kFloat32 && w1_main.is_contiguous());
    c10::cuda::CUDAGuard device_guard(w1_main.device());
    const int inp = (int)w1_main.size(0);
    const int h1 = (int)w1_main.size(1);
    TORCH_CHECK((h1 & 31) == 0, "h1 must be divisible by 32");
    const bool has_fact = w1_fact.defined() && w1_fact.numel() > 0;
    auto out = torch::empty({inp, h1}, torch::TensorOptions().dtype(torch::kFloat16).device(w1_main.device()));
    const int threads = 256;
    if (has_fact) {
        TORCH_CHECK(w1_fact.is_cuda() && w1_fact.dtype() == torch::kFloat32 && w1_fact.is_contiguous());
        TORCH_CHECK(w1_fact.size(0) == 768 && w1_fact.size(1) == h1 && (inp % 768) == 0);
        const int fact_f4 = (768 * h1) >> 2;
        const int king_buckets = inp / 768;
        const int blocks = (fact_f4 + threads - 1) / threads;
        fuse_w1_fp16_fact_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const float4*>(w1_main.data_ptr<float>()),
            reinterpret_cast<const float4*>(w1_fact.data_ptr<float>()),
            reinterpret_cast<__half2*>(out.data_ptr<at::Half>()),
            fact_f4,
            king_buckets
        );
    } else {
        const int total_f4 = (inp * h1) >> 2;
        const int blocks = (total_f4 + threads - 1) / threads;
        fuse_w1_fp16_nofact_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
            reinterpret_cast<const float4*>(w1_main.data_ptr<float>()),
            reinterpret_cast<__half2*>(out.data_ptr<at::Half>()),
            total_f4
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor reduce_fact_grad(torch::Tensor grad_w1) {
    TORCH_CHECK(grad_w1.is_cuda() && grad_w1.dtype() == torch::kFloat32 && grad_w1.is_contiguous());
    c10::cuda::CUDAGuard device_guard(grad_w1.device());
    const int inp = (int)grad_w1.size(0);
    const int h1 = (int)grad_w1.size(1);
    TORCH_CHECK((h1 & 31) == 0 && (inp % 768) == 0, "invalid grad_w1 shape for factorizer reduction");
    const int king_buckets = inp / 768;
    const int fact_f4 = (768 * h1) >> 2;
    auto out = torch::empty({768, h1}, grad_w1.options());
    const int threads = 256;
    const int blocks = (fact_f4 + threads - 1) / threads;
    reduce_fact_grad_f4_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(grad_w1.data_ptr<float>()),
        reinterpret_cast<float4*>(out.data_ptr<float>()),
        fact_f4,
        king_buckets
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

std::vector<torch::Tensor> ft_pairwise_psqt_fwd(
    torch::Tensor idx_us,
    torch::Tensor idx_them,
    torch::Tensor bucket,
    torch::Tensor w1_fp16,
    torch::Tensor b1_fp16,
    torch::Tensor psqt_fp32
) {
    TORCH_CHECK(idx_us.is_cuda() && idx_us.dtype() == torch::kInt16 && idx_us.is_contiguous());
    c10::cuda::CUDAGuard device_guard(idx_us.device());
    TORCH_CHECK(idx_them.is_cuda() && idx_them.dtype() == torch::kInt16 && idx_them.is_contiguous());
    TORCH_CHECK(bucket.is_cuda() && bucket.dtype() == torch::kUInt8 && bucket.is_contiguous());
    TORCH_CHECK(w1_fp16.is_cuda() && w1_fp16.dtype() == torch::kFloat16 && w1_fp16.is_contiguous());
    TORCH_CHECK(b1_fp16.is_cuda() && b1_fp16.dtype() == torch::kFloat16 && b1_fp16.is_contiguous());

    const int B = (int)idx_us.size(0);
    const int inp = (int)w1_fp16.size(0);
    const int h1 = (int)w1_fp16.size(1);
    TORCH_CHECK((h1 & 31) == 0, "h1 must be divisible by 32");

    const bool has_psqt = psqt_fp32.defined() && psqt_fp32.numel() > 0;
    const int buckets = has_psqt ? (int)psqt_fp32.size(1) : 0;
    const float* psqt_ptr = nullptr;
    torch::Tensor psqt_persp;
    float* psqt_out_ptr = nullptr;

    if (has_psqt) {
        TORCH_CHECK(psqt_fp32.is_cuda() && psqt_fp32.dtype() == torch::kFloat32 && psqt_fp32.is_contiguous());
        psqt_ptr = psqt_fp32.data_ptr<float>();
        psqt_persp = torch::empty({2, B}, torch::TensorOptions().dtype(torch::kFloat32).device(idx_us.device()));
        psqt_out_ptr = psqt_persp.data_ptr<float>();
    } else {
        psqt_persp = torch::empty({0}, torch::TensorOptions().dtype(torch::kFloat32).device(idx_us.device()));
    }

    auto ft_out = torch::empty({B, h1}, torch::TensorOptions().dtype(torch::kFloat16).device(idx_us.device()));
    auto saved_acc = torch::empty({2 * B, h1}, torch::TensorOptions().dtype(torch::kFloat16).device(idx_us.device()));

    if (B == 0) {
        return {ft_out, saved_acc, psqt_persp};
    }

    const int half8_cnt = h1 >> 4;
    const int threads = max(32, min(128, ((half8_cnt + 31) / 32) * 32));
    dim3 grid(B, 2);
    dim3 block(threads);

    ft_pairwise_psqt_fwd_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
        idx_us.data_ptr<int16_t>(),
        idx_them.data_ptr<int16_t>(),
        bucket.data_ptr<uint8_t>(),
        reinterpret_cast<const __half*>(w1_fp16.data_ptr<at::Half>()),
        reinterpret_cast<const __half*>(b1_fp16.data_ptr<at::Half>()),
        psqt_ptr,
        reinterpret_cast<__half*>(ft_out.data_ptr<at::Half>()),
        reinterpret_cast<__half*>(saved_acc.data_ptr<at::Half>()),
        psqt_out_ptr,
        B,
        inp,
        h1,
        buckets
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {ft_out, saved_acc, psqt_persp};
}

std::vector<torch::Tensor> ft_pairwise_psqt_bwd(
    torch::Tensor grad_ft_out,
    torch::Tensor saved_acc,
    torch::Tensor idx_us,
    torch::Tensor idx_them,
    torch::Tensor bucket,
    torch::Tensor grad_psqt_persp,
    int inp,
    int h1,
    int buckets
) {
    TORCH_CHECK(grad_ft_out.is_cuda(), "grad_ft_out must be CUDA");
    TORCH_CHECK(saved_acc.is_cuda() && saved_acc.dtype() == torch::kFloat16 && saved_acc.is_contiguous(), "saved_acc must be contiguous CUDA fp16");
    TORCH_CHECK(idx_us.is_cuda() && idx_us.dtype() == torch::kInt16 && idx_us.is_contiguous(), "idx_us must be contiguous CUDA int16");
    TORCH_CHECK(idx_them.is_cuda() && idx_them.dtype() == torch::kInt16 && idx_them.is_contiguous(), "idx_them must be contiguous CUDA int16");
    TORCH_CHECK(bucket.is_cuda() && bucket.dtype() == torch::kUInt8 && bucket.is_contiguous(), "bucket must be contiguous CUDA uint8");
    TORCH_CHECK(inp > 0 && h1 > 0 && (h1 & 31) == 0, "invalid inp/h1");
    c10::cuda::CUDAGuard device_guard(idx_us.device());
    const bool grad_is_fp16 = (grad_ft_out.dtype() == torch::kFloat16);
    torch::Tensor g_ft = grad_is_fp16
        ? grad_ft_out.contiguous()
        : grad_ft_out.contiguous().to(torch::kFloat32);

    const int B = (int)idx_us.size(0);
    auto opts = torch::TensorOptions().dtype(torch::kFloat32).device(idx_us.device());
    auto grad_w1 = torch::zeros({inp, h1}, opts);
    auto grad_b1 = torch::zeros({h1}, opts);

    const bool has_psqt = buckets > 0 && grad_psqt_persp.defined() && grad_psqt_persp.numel() > 0;
    torch::Tensor grad_psqt;
    const float* gp_in = nullptr;
    float* gp_out = nullptr;
    torch::Tensor gp_contig;
    if (has_psqt) {
        gp_contig = grad_psqt_persp.contiguous().to(torch::kFloat32);
        gp_in = gp_contig.data_ptr<float>();
        grad_psqt = torch::zeros({inp, buckets}, opts);
        gp_out = grad_psqt.data_ptr<float>();
    } else {
        grad_psqt = torch::empty({0}, opts);
    }

    if (B == 0) {
        return {grad_w1, grad_b1, grad_psqt};
    }

    dim3 grid((B + TILE_B - 1) / TILE_B, 2);
    dim3 block(TILE_B * MAX_FEATS); // exactly 256 threads = 8 warps

    if (grad_is_fp16) {
        ft_pairwise_psqt_bwd_kernel<true><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            g_ft.data_ptr<at::Half>(),
            reinterpret_cast<const __half*>(saved_acc.data_ptr<at::Half>()),
            idx_us.data_ptr<int16_t>(),
            idx_them.data_ptr<int16_t>(),
            bucket.data_ptr<uint8_t>(),
            gp_in,
            grad_w1.data_ptr<float>(),
            grad_b1.data_ptr<float>(),
            gp_out,
            B,
            inp,
            h1,
            buckets
        );
    } else {
        ft_pairwise_psqt_bwd_kernel<false><<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
            g_ft.data_ptr<float>(),
            reinterpret_cast<const __half*>(saved_acc.data_ptr<at::Half>()),
            idx_us.data_ptr<int16_t>(),
            idx_them.data_ptr<int16_t>(),
            bucket.data_ptr<uint8_t>(),
            gp_in,
            grad_w1.data_ptr<float>(),
            grad_b1.data_ptr<float>(),
            gp_out,
            B,
            inp,
            h1,
            buckets
        );
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_w1, grad_b1, grad_psqt};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fuse_w1_fp16", &fuse_w1_fp16, "C0NNUE06 Fused w1_main + w1_fact -> FP16 (zero-modulo)");
    m.def("reduce_fact_grad", &reduce_fact_grad, "C0NNUE06 Coalesced float4 w1_fact grad reduction");
    m.def("fwd", &ft_pairwise_psqt_fwd, "C0NNUE06 Fused FT + Pairwise CReLU + PSQT Forward (Half8 + ballot)");
    m.def("bwd", &ft_pairwise_psqt_bwd, "C0NNUE06 Fused FT + Pairwise CReLU + PSQT Backward (direct FP16 + ballot)");
}
