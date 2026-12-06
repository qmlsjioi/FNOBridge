#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdlib>
#include <cstring>
#include <c10/util/complex.h>
#include <cufft.h>

#include <map>
#include <mutex>
#include <string>

namespace {

#define CUDA_CHECK(EXPR) TORCH_CHECK((EXPR) == cudaSuccess, "CUDA error: ", cudaGetErrorString(cudaGetLastError()))
#define CUFFT_CHECK(EXPR) TORCH_CHECK((EXPR) == CUFFT_SUCCESS, "cuFFT error code: ", static_cast<int>(EXPR))

struct PlanEntry {
    cufftHandle handle = 0;
};

std::mutex g_plan_mutex;
std::map<std::string, PlanEntry> g_plan_cache;

enum class BatchedGatherImpl : int {
    Generic = 0,
    Tiled16x16 = 1,
    Tiled32x4 = 2,
};

constexpr int kFusedGatherMulMaxInChannels = 128;

std::string make_plan_key(int device_idx, int batch, int height, int width) {
    return std::to_string(device_idx) + ":" + std::to_string(batch) + ":" + std::to_string(height) + ":" + std::to_string(width);
}

cufftHandle get_or_create_plan(int device_idx, int batch, int height, int width) {
    const std::string key = make_plan_key(device_idx, batch, height, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan;
    CUFFT_CHECK(cufftCreate(&plan));

    int n[2] = {height, width};
    int inembed[2] = {height, width};
    int onembed[2] = {height, width / 2 + 1};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        1,
        height * width,
        onembed,
        1,
        height * (width / 2 + 1),
        CUFFT_R2C,
        batch,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

__global__ void gather_low_modes_kernel(
    const cufftComplex* __restrict__ full,
    c10::complex<float>* __restrict__ packed,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int kh_total = 2 * modes1;
    const int64_t total = static_cast<int64_t>(batch) * channels * kh_total * modes2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int kw = t % modes2;
    t /= modes2;
    const int kh = t % kh_total;
    t /= kh_total;
    const int c = t % channels;
    const int b = t / channels;

    const int src_h = (kh < modes1) ? kh : (height - modes1 + (kh - modes1));
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + src_h) * width_half + kw);
    const cufftComplex val = full[full_offset];
    packed[idx] = c10::complex<float>(val.x, val.y);
}

__global__ void gather_low_modes_batched_kernel(
    const cufftComplex* __restrict__ full,
    c10::complex<float>* __restrict__ packed,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int packed_kh = 2 * modes1;
    const int packed_modes = packed_kh * modes2;
    const int64_t total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int channel = t % channels;
    t /= channels;
    const int b = t % batch;
    const int p = static_cast<int>(t / batch);

    const int kw = p % modes2;
    const int kh = p / modes2;
    const int src_h = (kh < modes1) ? kh : (height - modes1 + (kh - modes1));
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + channel) * height + src_h) * width_half + kw);
    const cufftComplex val = full[full_offset];
    packed[idx] = c10::complex<float>(val.x, val.y);
}

template <int P_TILE, int OC_TILE>
__global__ void gather_low_modes_batched_mul_kernel(
    const cufftComplex* __restrict__ full,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_out,
    int batch,
    int channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int b = blockIdx.z;
    const int p_base = blockIdx.y * P_TILE;
    const int oc_base = blockIdx.x * OC_TILE;
    const int p_local = threadIdx.y;
    const int oc_local = threadIdx.x;
    const int p = p_base + p_local;
    const int oc = oc_base + oc_local;
    const int packed_modes = 2 * modes1 * modes2;

    __shared__ float2 x_sh[P_TILE][kFusedGatherMulMaxInChannels];

    if (p < packed_modes && oc_local == 0) {
        const int kw = p % modes2;
        const int kh = p / modes2;
        const int src_h = (kh < modes1) ? kh : (height - modes1 + (kh - modes1));
        const int64_t full_base =
            ((static_cast<int64_t>(b) * channels) * height + src_h) * width_half + kw;
        const int64_t channel_stride = static_cast<int64_t>(height) * width_half;
        #pragma unroll
        for (int ic = 0; ic < channels; ++ic) {
            const cufftComplex val = full[full_base + static_cast<int64_t>(ic) * channel_stride];
            x_sh[p_local][ic] = make_float2(val.x, val.y);
        }
    }
    __syncthreads();

    if (p >= packed_modes || oc >= out_channels) {
        return;
    }

    float2 acc = make_float2(0.0f, 0.0f);
    const int64_t weight_base = static_cast<int64_t>(p) * channels * out_channels + oc;
    #pragma unroll
    for (int ic = 0; ic < channels; ++ic) {
        const float2 xv = x_sh[p_local][ic];
        const float2 wv = packed_weight[weight_base + static_cast<int64_t>(ic) * out_channels];
        acc.x += xv.x * wv.x - xv.y * wv.y;
        acc.y += xv.x * wv.y + xv.y * wv.x;
    }

    const int64_t out_offset = (static_cast<int64_t>(p) * batch + b) * out_channels + oc;
    y_out[out_offset] = acc;
}

template <int CHANNEL_TILE, int KW_TILE>
__global__ void gather_low_modes_batched_tiled_kernel(
    const cufftComplex* __restrict__ full,
    c10::complex<float>* __restrict__ packed,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int b = blockIdx.x;
    const int kh = blockIdx.y;
    const int channel_base = blockIdx.z * CHANNEL_TILE;
    const int src_h = (kh < modes1) ? kh : (height - modes1 + (kh - modes1));
    const int tid = threadIdx.x;

    __shared__ cufftComplex tile[CHANNEL_TILE][KW_TILE];

    const int load_channel = tid / KW_TILE;
    const int load_kw = tid % KW_TILE;
    if (load_channel < CHANNEL_TILE) {
        const int c = channel_base + load_channel;
        cufftComplex val;
        val.x = 0.0f;
        val.y = 0.0f;
        if (c < channels && load_kw < modes2) {
            const int64_t full_offset =
                (((static_cast<int64_t>(b) * channels + c) * height + src_h) * width_half) + load_kw;
            val = full[full_offset];
        }
        tile[load_channel][load_kw] = val;
    }
    __syncthreads();

    const int store_kw = tid / CHANNEL_TILE;
    const int store_channel = tid % CHANNEL_TILE;
    if (store_kw < modes2) {
        const int c = channel_base + store_channel;
        if (c < channels) {
            const int p = kh * modes2 + store_kw;
            const int64_t out_offset = ((static_cast<int64_t>(p) * batch + b) * channels) + c;
            const cufftComplex val = tile[store_channel][store_kw];
            packed[out_offset] = c10::complex<float>(val.x, val.y);
        }
    }
}

template <int CHANNEL_TILE, int KW_STEP>
__global__ void gather_low_modes_batched_kwstep_kernel(
    const cufftComplex* __restrict__ full,
    c10::complex<float>* __restrict__ packed,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int b = blockIdx.x;
    const int kh = blockIdx.y;
    const int channel_base = blockIdx.z * CHANNEL_TILE;
    const int src_h = (kh < modes1) ? kh : (height - modes1 + (kh - modes1));
    const int tid = threadIdx.x;

    __shared__ cufftComplex tile[CHANNEL_TILE][KW_STEP];

    const int load_channel = tid / KW_STEP;
    const int load_kw_local = tid % KW_STEP;
    const int store_kw_local = tid / CHANNEL_TILE;
    const int store_channel = tid % CHANNEL_TILE;

    for (int kw_base = 0; kw_base < modes2; kw_base += KW_STEP) {
        if (load_channel < CHANNEL_TILE) {
            const int c = channel_base + load_channel;
            const int kw = kw_base + load_kw_local;
            cufftComplex val;
            val.x = 0.0f;
            val.y = 0.0f;
            if (c < channels && kw < modes2) {
                const int64_t full_offset =
                    (((static_cast<int64_t>(b) * channels + c) * height + src_h) * width_half) + kw;
                val = full[full_offset];
            }
            tile[load_channel][load_kw_local] = val;
        }
        __syncthreads();

        if (store_kw_local < KW_STEP) {
            const int c = channel_base + store_channel;
            const int kw = kw_base + store_kw_local;
            if (c < channels && kw < modes2) {
                const int p = kh * modes2 + kw;
                const int64_t out_offset = ((static_cast<int64_t>(p) * batch + b) * channels) + c;
                const cufftComplex val = tile[store_channel][store_kw_local];
                packed[out_offset] = c10::complex<float>(val.x, val.y);
            }
        }
        __syncthreads();
    }
}

inline BatchedGatherImpl get_batched_gather_impl() {
    const char* env = std::getenv("AUTOSPECTRAL_BATCHED_GATHER_IMPL");
    if (env == nullptr || env[0] == '\0') {
        return BatchedGatherImpl::Tiled16x16;
    }
    if (std::strcmp(env, "generic") == 0) {
        return BatchedGatherImpl::Generic;
    }
    if (std::strcmp(env, "tiled16x16") == 0) {
        return BatchedGatherImpl::Tiled16x16;
    }
    if (std::strcmp(env, "tiled32x4") == 0) {
        return BatchedGatherImpl::Tiled32x4;
    }
    return BatchedGatherImpl::Tiled16x16;
}

inline void launch_batched_gather_selected(
    const cufftComplex* full_ptr,
    c10::complex<float>* packed_ptr,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2,
    cudaStream_t stream) {
    constexpr int generic_threads = 256;
    const int64_t total = static_cast<int64_t>(2 * modes1 * modes2) * batch * channels;
    const auto impl = get_batched_gather_impl();

    if (impl == BatchedGatherImpl::Tiled32x4 && channels <= 32 && modes2 <= 16) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 4;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                full_ptr,
                packed_ptr,
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        return;
    }

    if (impl == BatchedGatherImpl::Tiled16x16 && channels <= 32 && modes2 <= 16) {
        constexpr int channel_tile = 16;
        constexpr int kw_tile = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_tiled_kernel<channel_tile, kw_tile>
            <<<grid, channel_tile * kw_tile, 0, stream>>>(
                full_ptr,
                packed_ptr,
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        return;
    }

    const int blocks = static_cast<int>((total + generic_threads - 1) / generic_threads);
    gather_low_modes_batched_kernel<<<blocks, generic_threads, 0, stream>>>(
        full_ptr,
        packed_ptr,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2);
}

}  // namespace

torch::Tensor rfft2_low_mode_gather_cuda(torch::Tensor input, int64_t modes1, int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    const auto batch = static_cast<int>(input.size(0));
    const auto channels = static_cast<int>(input.size(1));
    const auto height = static_cast<int>(input.size(2));
    const auto width = static_cast<int>(input.size(3));
    const auto width_half = width / 2 + 1;

    // Match the current Python benchmark semantics:
    // positive slice uses [0:modes1), negative slice uses [H-modes1:H).
    // For modes1 > H/2 these regions overlap, which is acceptable here because
    // this prototype is for runtime crossover experiments, not a strict unique-mode transform.
    TORCH_CHECK(modes1 > 0 && modes1 <= height, "invalid modes1");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "invalid modes2");

    const c10::cuda::CUDAGuard device_guard(input.device());
    auto full = torch::empty({batch, channels, height, width_half}, input.options().dtype(torch::kComplexFloat));
    auto packed = torch::empty({batch, channels, 2 * modes1, modes2}, input.options().dtype(torch::kComplexFloat));

    const int plan_batch = batch * channels;
    cufftHandle plan = get_or_create_plan(input.get_device(), plan_batch, height, width);
    CUFFT_CHECK(cufftSetStream(plan, at::cuda::getCurrentCUDAStream(input.get_device())));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full.data_ptr<c10::complex<float>>())));

    const int64_t total = static_cast<int64_t>(batch) * channels * (2 * modes1) * modes2;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    gather_low_modes_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream(input.get_device())>>>(
        reinterpret_cast<const cufftComplex*>(full.data_ptr<c10::complex<float>>()),
        packed.data_ptr<c10::complex<float>>(),
        batch,
        channels,
        height,
        width_half,
        static_cast<int>(modes1),
        static_cast<int>(modes2));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gather_low_modes_kernel launch failed");
    return packed;
}

void rfft2_low_mode_gather_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int64_t modes1,
    int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(full_workspace.is_cuda(), "full_workspace must be CUDA");
    TORCH_CHECK(full_workspace.dtype() == torch::kComplexFloat, "full_workspace must be complex64");
    TORCH_CHECK(full_workspace.is_contiguous(), "full_workspace must be contiguous");
    TORCH_CHECK(packed_out.is_cuda(), "packed_out must be CUDA");
    TORCH_CHECK(packed_out.dtype() == torch::kComplexFloat, "packed_out must be complex64");
    TORCH_CHECK(packed_out.is_contiguous(), "packed_out must be contiguous");

    const auto batch = static_cast<int>(input.size(0));
    const auto channels = static_cast<int>(input.size(1));
    const auto height = static_cast<int>(input.size(2));
    const auto width = static_cast<int>(input.size(3));
    const auto width_half = width / 2 + 1;

    TORCH_CHECK(modes1 > 0 && modes1 <= height, "invalid modes1");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "invalid modes2");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch");
    TORCH_CHECK(
        packed_out.sizes() == torch::IntArrayRef({batch, channels, 2 * static_cast<int>(modes1), static_cast<int>(modes2)}),
        "packed_out shape mismatch");

    const c10::cuda::CUDAGuard device_guard(input.device());
    const int plan_batch = batch * channels;
    cufftHandle plan = get_or_create_plan(input.get_device(), plan_batch, height, width);
    CUFFT_CHECK(cufftSetStream(plan, at::cuda::getCurrentCUDAStream(input.get_device())));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    const int64_t total = static_cast<int64_t>(batch) * channels * (2 * modes1) * modes2;
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    gather_low_modes_kernel<<<blocks, threads, 0, at::cuda::getCurrentCUDAStream(input.get_device())>>>(
        reinterpret_cast<const cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        packed_out.data_ptr<c10::complex<float>>(),
        batch,
        channels,
        height,
        width_half,
        static_cast<int>(modes1),
        static_cast<int>(modes2));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gather_low_modes_kernel launch failed");
}

torch::Tensor rfft2_low_mode_gather_batched_cuda(torch::Tensor input, int64_t modes1, int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");

    const auto batch = static_cast<int>(input.size(0));
    const auto channels = static_cast<int>(input.size(1));
    const auto height = static_cast<int>(input.size(2));
    const auto width = static_cast<int>(input.size(3));
    const auto width_half = width / 2 + 1;

    TORCH_CHECK(modes1 > 0 && modes1 <= height, "invalid modes1");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "invalid modes2");

    const c10::cuda::CUDAGuard device_guard(input.device());
    auto full = torch::empty({batch, channels, height, width_half}, input.options().dtype(torch::kComplexFloat));
    auto packed = torch::empty({2 * modes1 * modes2, batch, channels}, input.options().dtype(torch::kComplexFloat));

    const int plan_batch = batch * channels;
    cufftHandle plan = get_or_create_plan(input.get_device(), plan_batch, height, width);
    CUFFT_CHECK(cufftSetStream(plan, at::cuda::getCurrentCUDAStream(input.get_device())));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full.data_ptr<c10::complex<float>>())));

    launch_batched_gather_selected(
        reinterpret_cast<const cufftComplex*>(full.data_ptr<c10::complex<float>>()),
        packed.data_ptr<c10::complex<float>>(),
        batch,
        channels,
        height,
        width_half,
        static_cast<int>(modes1),
        static_cast<int>(modes2),
        at::cuda::getCurrentCUDAStream(input.get_device()));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gather_low_modes_batched_kernel launch failed");
    return packed;
}

void rfft2_low_mode_gather_batched_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int64_t modes1,
    int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(full_workspace.is_cuda(), "full_workspace must be CUDA");
    TORCH_CHECK(full_workspace.dtype() == torch::kComplexFloat, "full_workspace must be complex64");
    TORCH_CHECK(full_workspace.is_contiguous(), "full_workspace must be contiguous");
    TORCH_CHECK(packed_out.is_cuda(), "packed_out must be CUDA");
    TORCH_CHECK(packed_out.dtype() == torch::kComplexFloat, "packed_out must be complex64");
    TORCH_CHECK(packed_out.is_contiguous(), "packed_out must be contiguous");

    const auto batch = static_cast<int>(input.size(0));
    const auto channels = static_cast<int>(input.size(1));
    const auto height = static_cast<int>(input.size(2));
    const auto width = static_cast<int>(input.size(3));
    const auto width_half = width / 2 + 1;
    const auto packed_modes = 2 * static_cast<int>(modes1) * static_cast<int>(modes2);

    TORCH_CHECK(modes1 > 0 && modes1 <= height, "invalid modes1");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "invalid modes2");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch");
    TORCH_CHECK(
        packed_out.sizes() == torch::IntArrayRef({packed_modes, batch, channels}),
        "packed_out shape mismatch");

    const c10::cuda::CUDAGuard device_guard(input.device());
    const int plan_batch = batch * channels;
    cufftHandle plan = get_or_create_plan(input.get_device(), plan_batch, height, width);
    CUFFT_CHECK(cufftSetStream(plan, at::cuda::getCurrentCUDAStream(input.get_device())));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    launch_batched_gather_selected(
        reinterpret_cast<const cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        packed_out.data_ptr<c10::complex<float>>(),
        batch,
        channels,
        height,
        width_half,
        static_cast<int>(modes1),
        static_cast<int>(modes2),
        at::cuda::getCurrentCUDAStream(input.get_device()));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gather_low_modes_batched_kernel launch failed");
}

void rfft2_low_mode_gather_batched_mul_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_out,
    int64_t modes1,
    int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(input.dtype() == torch::kFloat32, "input must be float32");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W]");
    TORCH_CHECK(input.is_contiguous(), "input must be contiguous");
    TORCH_CHECK(full_workspace.is_cuda(), "full_workspace must be CUDA");
    TORCH_CHECK(full_workspace.dtype() == torch::kComplexFloat, "full_workspace must be complex64");
    TORCH_CHECK(full_workspace.is_contiguous(), "full_workspace must be contiguous");
    TORCH_CHECK(packed_weight.is_cuda(), "packed_weight must be CUDA");
    TORCH_CHECK(packed_weight.dtype() == torch::kComplexFloat, "packed_weight must be complex64");
    TORCH_CHECK(packed_weight.is_contiguous(), "packed_weight must be contiguous");
    TORCH_CHECK(y_out.is_cuda(), "y_out must be CUDA");
    TORCH_CHECK(y_out.dtype() == torch::kComplexFloat, "y_out must be complex64");
    TORCH_CHECK(y_out.is_contiguous(), "y_out must be contiguous");

    const auto batch = static_cast<int>(input.size(0));
    const auto channels = static_cast<int>(input.size(1));
    const auto height = static_cast<int>(input.size(2));
    const auto width = static_cast<int>(input.size(3));
    const auto width_half = width / 2 + 1;
    const auto packed_modes = 2 * static_cast<int>(modes1) * static_cast<int>(modes2);
    const auto out_channels = static_cast<int>(packed_weight.size(2));

    TORCH_CHECK(modes1 > 0 && modes1 <= height, "invalid modes1");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "invalid modes2");
    TORCH_CHECK(channels <= kFusedGatherMulMaxInChannels, "channels too large for fused gather+mul kernel");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch");
    TORCH_CHECK(
        packed_weight.sizes() == torch::IntArrayRef({packed_modes, channels, out_channels}),
        "packed_weight shape mismatch");
    TORCH_CHECK(
        y_out.sizes() == torch::IntArrayRef({packed_modes, batch, out_channels}),
        "y_out shape mismatch");

    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const int plan_batch = batch * channels;
    cufftHandle plan = get_or_create_plan(input.get_device(), plan_batch, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    constexpr int p_tile = 8;
    constexpr int oc_tile = 16;
    const dim3 block(oc_tile, p_tile, 1);
    const dim3 grid(
        static_cast<unsigned int>((out_channels + oc_tile - 1) / oc_tile),
        static_cast<unsigned int>((packed_modes + p_tile - 1) / p_tile),
        static_cast<unsigned int>(batch));
    gather_low_modes_batched_mul_kernel<p_tile, oc_tile><<<grid, block, 0, stream>>>(
        reinterpret_cast<const cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_out.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        out_channels,
        height,
        width_half,
        static_cast<int>(modes1),
        static_cast<int>(modes2));
    TORCH_CHECK(cudaGetLastError() == cudaSuccess, "gather_low_modes_batched_mul_kernel launch failed");
}
