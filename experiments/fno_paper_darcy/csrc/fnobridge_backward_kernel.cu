#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/complex.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>

namespace {

#define CUDA_CHECK(EXPR)                                                                                              \
    do {                                                                                                              \
        const cudaError_t error__ = (EXPR);                                                                           \
        TORCH_CHECK(error__ == cudaSuccess, "CUDA error: ", cudaGetErrorString(error__));                            \
    } while (0)

__device__ __forceinline__ float2 load_packed_mode(
    const float2* __restrict__ modes,
    int b,
    int c,
    int h,
    int kw,
    int batch,
    int channels,
    int height,
    int modes1,
    int modes2) {
    int packed_h = -1;
    if (h < modes1) {
        packed_h = h;
    } else if (h >= height - modes1) {
        packed_h = modes1 + h - (height - modes1);
    }
    if (packed_h < 0 || kw >= modes2) {
        return make_float2(0.0f, 0.0f);
    }
    const int p = packed_h * modes2 + kw;
    const int64_t offset = (static_cast<int64_t>(p) * batch + b) * channels + c;
    return modes[offset];
}

__global__ void fused_scatter_project_dx_kernel(
    const float2* __restrict__ modes,
    float2* __restrict__ full,
    int64_t scatter_total,
    int64_t endpoint_total,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2,
    bool has_nyquist) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;

    if (idx < scatter_total) {
        int64_t value = idx;
        const int c = static_cast<int>(value % channels);
        value /= channels;
        const int b = static_cast<int>(value % batch);
        const int p = static_cast<int>(value / batch);
        const int kw = p % modes2;
        const int packed_h = p / modes2;
        const bool endpoint = kw == 0 || (has_nyquist && kw == width_half - 1);
        if (!endpoint) {
            const int h = packed_h < modes1
                ? packed_h
                : height - modes1 + packed_h - modes1;
            const int64_t output_offset =
                ((static_cast<int64_t>(b) * channels + c) * height + h) * width_half + kw;
            full[output_offset] = modes[idx];
        }
    }

    if (idx < endpoint_total) {
        int64_t value = idx;
        const int h = static_cast<int>(value % height);
        value /= height;
        const int c = static_cast<int>(value % channels);
        const int b = static_cast<int>(value / channels);
        const int negative_h = h == 0 ? 0 : height - h;

        const float2 dc_h = load_packed_mode(
            modes, b, c, h, 0, batch, channels, height, modes1, modes2);
        const float2 dc_negative = load_packed_mode(
            modes, b, c, negative_h, 0, batch, channels, height, modes1, modes2);
        const int64_t dc_offset =
            ((static_cast<int64_t>(b) * channels + c) * height + h) * width_half;
        full[dc_offset] = make_float2(
            0.5f * (dc_h.x + dc_negative.x),
            0.5f * (dc_h.y - dc_negative.y));

        if (has_nyquist) {
            const int nyquist = width_half - 1;
            const float2 ny_h = load_packed_mode(
                modes, b, c, h, nyquist, batch, channels, height, modes1, modes2);
            const float2 ny_negative = load_packed_mode(
                modes, b, c, negative_h, nyquist, batch, channels, height, modes1, modes2);
            full[dc_offset + nyquist] = make_float2(
                0.5f * (ny_h.x + ny_negative.x),
                0.5f * (ny_h.y - ny_negative.y));
        }
    }
}

__global__ void project_packed_rfft_endpoints_kernel(
    const float2* __restrict__ modes,
    float2* __restrict__ projected,
    int64_t total,
    int batch,
    int channels,
    int height,
    int width_half,
    int input_modes1,
    int output_modes1,
    int modes2,
    bool has_nyquist) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int64_t value = idx;
    const int c = static_cast<int>(value % channels);
    value /= channels;
    const int b = static_cast<int>(value % batch);
    const int p = static_cast<int>(value / batch);
    const int kw = p % modes2;
    const int packed_h = p / modes2;
    const int h = packed_h < output_modes1
        ? packed_h
        : height - output_modes1 + packed_h - output_modes1;
    const bool endpoint = kw == 0 || (has_nyquist && kw == width_half - 1);
    const float2 q = load_packed_mode(
        modes,
        b,
        c,
        h,
        kw,
        batch,
        channels,
        height,
        input_modes1,
        modes2);
    if (!endpoint) {
        projected[idx] = q;
        return;
    }
    const int negative_h = h == 0 ? 0 : height - h;
    const float2 q_negative = load_packed_mode(
        modes,
        b,
        c,
        negative_h,
        kw,
        batch,
        channels,
        height,
        input_modes1,
        modes2);
    projected[idx] = make_float2(
        0.5f * (q.x + q_negative.x),
        0.5f * (q.y - q_negative.y));
}

}  // namespace

torch::Tensor fused_scatter_project_dx_out_cuda(
    torch::Tensor dx_modes,
    torch::Tensor full_spectrum,
    int64_t modes1_value,
    int64_t modes2_value,
    int64_t width_value) {
    const c10::cuda::CUDAGuard device_guard(dx_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(dx_modes.get_device());
    const int batch = static_cast<int>(dx_modes.size(1));
    const int channels = static_cast<int>(dx_modes.size(2));
    const int height = static_cast<int>(full_spectrum.size(2));
    const int width_half = static_cast<int>(full_spectrum.size(3));
    const int modes1 = static_cast<int>(modes1_value);
    const int modes2 = static_cast<int>(modes2_value);
    const int width = static_cast<int>(width_value);
    const bool has_nyquist = (width % 2 == 0) && modes2 == width_half;

    CUDA_CHECK(cudaMemsetAsync(
        full_spectrum.data_ptr(),
        0,
        static_cast<size_t>(full_spectrum.numel()) * sizeof(float2),
        stream));
    const int64_t scatter_total = dx_modes.numel();
    const int64_t endpoint_total = static_cast<int64_t>(batch) * channels * height;
    const int64_t total = std::max(scatter_total, endpoint_total);
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    fused_scatter_project_dx_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(dx_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(full_spectrum.data_ptr<c10::complex<float>>()),
        scatter_total,
        endpoint_total,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        has_nyquist);
    CUDA_CHECK(cudaGetLastError());
    return full_spectrum;
}

torch::Tensor project_packed_rfft_endpoints_out_cuda(
    torch::Tensor dx_modes,
    torch::Tensor projected_modes,
    int64_t input_modes1_value,
    int64_t output_modes1_value,
    int64_t modes2_value,
    int64_t height_value,
    int64_t width_value) {
    const c10::cuda::CUDAGuard device_guard(dx_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(dx_modes.get_device());
    const int batch = static_cast<int>(dx_modes.size(1));
    const int channels = static_cast<int>(dx_modes.size(2));
    const int input_modes1 = static_cast<int>(input_modes1_value);
    const int output_modes1 = static_cast<int>(output_modes1_value);
    const int modes2 = static_cast<int>(modes2_value);
    const int height = static_cast<int>(height_value);
    const int width = static_cast<int>(width_value);
    const int width_half = width / 2 + 1;
    const bool has_nyquist = (width % 2 == 0) && modes2 == width_half;
    const int64_t total = projected_modes.numel();
    constexpr int threads = 256;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    project_packed_rfft_endpoints_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(dx_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(projected_modes.data_ptr<c10::complex<float>>()),
        total,
        batch,
        channels,
        height,
        width_half,
        input_modes1,
        output_modes1,
        modes2,
        has_nyquist);
    CUDA_CHECK(cudaGetLastError());
    return projected_modes;
}
