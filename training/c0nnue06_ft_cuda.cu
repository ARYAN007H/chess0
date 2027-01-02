// Bare-Metal Fused CUDA Kernel for Chess0 C0NNUE06 Feature Transformer:
//   - Forward: Sparse FP16 w1_eff gather (breaks on padding!) + b1 + clamp(0,1) +
//     Pairwise CReLU (c_lo * c_hi) + 8-Bucket PSQT in ONE register-fused pass
//     (zero acc_both HBM round-trips, zero 64-col expansion, zero % 768!)
//   - Backward: 8-position shared-memory tile, 8x reduced grad_b1 atomics,
//     ~75% zero-gradient atomicAdd skip, overflow-proof FP32 atomics (GradScaler-safe),
//     and exact algebraic chain rule for virtual factorizer (grad_fact = grad_main.sum(bucket)).

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <ATen/cuda/CUDAContext.h>

constexpr int MAX_FEATS = 32;
constexpr int TILE_B = 8;
__device__ __forceinline__ float clamp_crelu_fp16_safe(float x) {
    if (x <= 0.0f) return 0.0f;
    if (x >= 1.0f) return 1.0f;
    // Keep strictly open-interval (0, 1) activations strictly inside (0, 1) after FP16 rounding
    // so backward's (c > 0.0f && c < 1.0f) CReLU derivative mask is 100% exact!
    return fminf(fmaxf(x, 6.103515625e-5f), 0.99951171875f);
}

__global__ void fuse_w1_fp16_kernel(
    const float4* __restrict__ w1_main,
    const float4* __restrict__ w1_fact,
    __half2* __restrict__ w1_fp16,
    int total_f4,
    int fact_f4
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total_f4) return;
    float4 m = w1_main[idx];
    if (w1_fact != nullptr) {
        const float4 f = w1_fact[idx % fact_f4];
        m.x += f.x;
        m.y += f.y;
        m.z += f.z;
        m.w += f.w;
    }
    const size_t out_off = (size_t)idx * 2;
    w1_fp16[out_off]     = __float22half2_rn(make_float2(m.x, m.y));
    w1_fp16[out_off + 1] = __float22half2_rn(make_float2(m.z, m.w));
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
    const int half2_cnt = half >> 1;

    __shared__ int s_idx[MAX_FEATS];
    __shared__ int s_n;

    const int16_t* row_idx = (persp == 0 ? idx_us : idx_them) + (size_t)pos * MAX_FEATS;
    if (tid < MAX_FEATS) {
        int f = (int)row_idx[tid];
        s_idx[tid] = (f >= 0 && f < inp) ? f : -1;
    }
    __syncthreads();
    if (tid == 0) {
        int cnt = 0;
        #pragma unroll
        for (int k = 0; k < MAX_FEATS; ++k) {
            if (s_idx[k] >= 0) {
                s_idx[cnt++] = s_idx[k];
            }
        }
        s_n = cnt;
    }
    __syncthreads();
    const int n = s_n;

    const __half2* w1_h2 = reinterpret_cast<const __half2*>(w1_fp16);
    const __half2* b1_h2 = reinterpret_cast<const __half2*>(b1_fp16);
    __half2* out_h2 = reinterpret_cast<__half2*>(ft_out + (size_t)pos * h1 + (size_t)persp * half);
    __half2* sav_h2 = reinterpret_cast<__half2*>(saved_acc + ((size_t)persp * B + pos) * h1);
    const size_t row_h2_stride = (size_t)(h1 >> 1);

    for (int j = tid; j < half2_cnt; j += blockDim.x) {
        float2 a0 = __half22float2(b1_h2[j]);
        float2 a1 = __half22float2(b1_h2[half2_cnt + j]);
        for (int k = 0; k < n; ++k) {
            const size_t base = (size_t)s_idx[k] * row_h2_stride;
            float2 w0 = __half22float2(w1_h2[base + j]);
            float2 w1 = __half22float2(w1_h2[base + half2_cnt + j]);
            a0.x += w0.x;
            a0.y += w0.y;
            a1.x += w1.x;
            a1.y += w1.y;
        }
        float2 s0 = make_float2(clamp_crelu_fp16_safe(a0.x), clamp_crelu_fp16_safe(a0.y));
        float2 s1 = make_float2(clamp_crelu_fp16_safe(a1.x), clamp_crelu_fp16_safe(a1.y));
        a0.x = fminf(fmaxf(a0.x, 0.0f), 1.0f);
        a0.y = fminf(fmaxf(a0.y, 0.0f), 1.0f);
        a1.x = fminf(fmaxf(a1.x, 0.0f), 1.0f);
        a1.y = fminf(fmaxf(a1.y, 0.0f), 1.0f);

        sav_h2[j] = __float22half2_rn(s0);
        sav_h2[half2_cnt + j] = __float22half2_rn(s1);
        out_h2[j] = __float22half2_rn(make_float2(a0.x * a1.x, a0.y * a1.y));
    }

    if (psqt_fp32 != nullptr && tid == 0) {
        const int bkt = (int)bucket[pos];
        float pq = 0.0f;
        for (int k = 0; k < n; ++k) {
            pq += psqt_fp32[(size_t)s_idx[k] * (size_t)buckets + (size_t)bkt];
        }
        psqt_persp[(size_t)persp * B + pos] = pq;
    }
}

__global__ void ft_pairwise_psqt_bwd_kernel(
    const float* __restrict__ grad_ft_out,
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
    const int base_pos = blockIdx.x * TILE_B;
    const int persp = blockIdx.y;
    const int tile_cnt = min(TILE_B, B - base_pos);
    if (tile_cnt <= 0) return;

    const int tid = threadIdx.x;
    const int half = h1 >> 1;

    __shared__ int s_idx[TILE_B][MAX_FEATS];
    __shared__ int s_n[TILE_B];
    __shared__ int s_bkt[TILE_B];

    const int16_t* idx_src = (persp == 0) ? idx_us : idx_them;
    if (tid < TILE_B * MAX_FEATS) {
        const int t = tid >> 5;
        const int k = tid & 31;
        if (t < tile_cnt) {
            int f = (int)idx_src[(size_t)(base_pos + t) * MAX_FEATS + k];
            s_idx[t][k] = (f >= 0 && f < inp) ? f : -1;
        }
    }
    if (tid < tile_cnt) {
        s_bkt[tid] = (int)bucket[base_pos + tid];
    }
    __syncthreads();

    if (tid < tile_cnt) {
        int cnt = 0;
        #pragma unroll
        for (int k = 0; k < MAX_FEATS; ++k) {
            if (s_idx[tid][k] >= 0) {
                s_idx[tid][cnt++] = s_idx[tid][k];
            }
        }
        s_n[tid] = cnt;
    }
    __syncthreads();

    // PSQT backward: 8 threads in parallel (one per position in tile)
    if (grad_psqt != nullptr && grad_psqt_persp != nullptr && tid < tile_cnt) {
        const int pos = base_pos + tid;
        const float gp = grad_psqt_persp[(size_t)persp * B + pos];
        if (gp != 0.0f) {
            const int bkt = s_bkt[tid];
            const int n = s_n[tid];
            for (int k = 0; k < n; ++k) {
                atomicAdd(&grad_psqt[(size_t)s_idx[tid][k] * (size_t)buckets + (size_t)bkt], gp);
            }
        }
    }

    // Main FT backward: accumulate grad_b1 across TILE_B in registers, skip ~75% zero grads!
    for (int j = tid; j < half; j += blockDim.x) {
        float gb_lo = 0.0f;
        float gb_hi = 0.0f;
        for (int t = 0; t < tile_cnt; ++t) {
            const int pos = base_pos + t;
            const size_t sav_off = ((size_t)persp * B + pos) * h1;
            const float c0 = __half2float(saved_acc[sav_off + j]);
            const float c1 = __half2float(saved_acc[sav_off + half + j]);
            const bool m0 = (c0 > 0.0f && c0 < 1.0f);
            const bool m1 = (c1 > 0.0f && c1 < 1.0f);
            if (!((m0 && c1 > 0.0f) || (m1 && c0 > 0.0f))) continue;

            const float df = grad_ft_out[(size_t)pos * h1 + (size_t)persp * half + j];
            if (df == 0.0f) continue;

            const float d0 = (m0 && c1 > 0.0f) ? (df * c1) : 0.0f;
            const float d1 = (m1 && c0 > 0.0f) ? (df * c0) : 0.0f;

            const int n = s_n[t];
            if (d0 != 0.0f) {
                gb_lo += d0;
                for (int k = 0; k < n; ++k) {
                    atomicAdd(&grad_w1[(size_t)s_idx[t][k] * (size_t)h1 + j], d0);
                }
            }
            if (d1 != 0.0f) {
                gb_hi += d1;
                for (int k = 0; k < n; ++k) {
                    atomicAdd(&grad_w1[(size_t)s_idx[t][k] * (size_t)h1 + half + j], d1);
                }
            }
        }
        if (gb_lo != 0.0f) atomicAdd(&grad_b1[j], gb_lo);
        if (gb_hi != 0.0f) atomicAdd(&grad_b1[half + j], gb_hi);
    }
}

torch::Tensor fuse_w1_fp16(torch::Tensor w1_main, torch::Tensor w1_fact) {
    TORCH_CHECK(w1_main.is_cuda() && w1_main.dtype() == torch::kFloat32 && w1_main.is_contiguous());
    const int inp = (int)w1_main.size(0);
    const int h1 = (int)w1_main.size(1);
    TORCH_CHECK((h1 & 31) == 0, "h1 must be divisible by 32");
    const bool has_fact = w1_fact.defined() && w1_fact.numel() > 0;
    const float4* fact_ptr = nullptr;
    int fact_f4 = 1;
    if (has_fact) {
        TORCH_CHECK(w1_fact.is_cuda() && w1_fact.dtype() == torch::kFloat32 && w1_fact.is_contiguous());
        TORCH_CHECK(w1_fact.size(0) == 768 && w1_fact.size(1) == h1 && (inp % 768) == 0);
        fact_ptr = reinterpret_cast<const float4*>(w1_fact.data_ptr<float>());
        fact_f4 = (768 * h1) >> 2;
    }
    auto out = torch::empty({inp, h1}, torch::TensorOptions().dtype(torch::kFloat16).device(w1_main.device()));
    const int total_f4 = (inp * h1) >> 2;
    const int threads = 256;
    const int blocks = (total_f4 + threads - 1) / threads;
    fuse_w1_fp16_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const float4*>(w1_main.data_ptr<float>()),
        fact_ptr,
        reinterpret_cast<__half2*>(out.data_ptr<at::Half>()),
        total_f4,
        fact_f4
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

    const int half2_cnt = h1 >> 2;
    const int threads = max(32, min(256, half2_cnt));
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
    auto g_ft = grad_ft_out.contiguous().to(torch::kFloat32);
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

    const int half = h1 >> 1;
    const int threads = min(512, max(256, half));
    dim3 grid((B + TILE_B - 1) / TILE_B, 2);
    dim3 block(threads);

    ft_pairwise_psqt_bwd_kernel<<<grid, block, 0, at::cuda::getCurrentCUDAStream()>>>(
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
    C10_CUDA_KERNEL_LAUNCH_CHECK();

    return {grad_w1, grad_b1, grad_psqt};
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fuse_w1_fp16", &fuse_w1_fp16, "C0NNUE06 Fused w1_main + w1_fact -> FP16");
    m.def("fwd", &ft_pairwise_psqt_fwd, "C0NNUE06 Fused FT + Pairwise CReLU + PSQT Forward");
    m.def("bwd", &ft_pairwise_psqt_bwd, "C0NNUE06 Fused FT + Pairwise CReLU + PSQT Backward");
}
