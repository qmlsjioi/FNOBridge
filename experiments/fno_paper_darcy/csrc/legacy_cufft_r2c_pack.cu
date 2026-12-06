#include <cuda_runtime.h>
#include <cufft.h>
#include <cufftXt.h>

#include <cstdint>
#include <map>
#include <mutex>
#include <string>

namespace {

struct R2CPackParams {
    cufftComplex* packed;
    std::size_t spectrum_size;
    int batch;
    int channels;
    int height;
    int width_half;
    int modes1;
    int modes2;
};

__device__ void r2c_pack_store_callback(
    void*,
    std::size_t offset,
    cufftComplex element,
    void* caller_info,
    void*) {
    const auto* params = static_cast<const R2CPackParams*>(caller_info);
    const std::size_t transform = offset / params->spectrum_size;
    const std::size_t local = offset - transform * params->spectrum_size;
    const int b = static_cast<int>(transform / params->channels);
    const int c = static_cast<int>(transform - static_cast<std::size_t>(b) * params->channels);
    const int h = static_cast<int>(local / params->width_half);
    const int kw = static_cast<int>(local - static_cast<std::size_t>(h) * params->width_half);
    int packed_h = -1;
    if (h < params->modes1) {
        packed_h = h;
    } else if (h >= params->height - params->modes1) {
        packed_h = params->modes1 + h - (params->height - params->modes1);
    }
    if (packed_h >= 0 && kw < params->modes2) {
        const int p = packed_h * params->modes2 + kw;
        const std::size_t packed_offset =
            (static_cast<std::size_t>(p) * params->batch + b) * params->channels + c;
        params->packed[packed_offset] = element;
    }
}

__device__ cufftCallbackStoreC r2c_pack_store_callback_ptr = r2c_pack_store_callback;

struct PlanEntry {
    cufftHandle plan = 0;
    R2CPackParams* params = nullptr;
};

std::mutex plan_mutex;
std::map<std::string, PlanEntry> plan_cache;

int make_error(cudaError_t error) {
    return error == cudaSuccess ? 0 : -1000 - static_cast<int>(error);
}

std::string make_key(
    int device,
    int batch,
    int channels,
    int height,
    int width,
    int modes1,
    int modes2,
    const void* packed) {
    return std::to_string(device) + ":" + std::to_string(batch) + ":" + std::to_string(channels)
        + ":" + std::to_string(height) + ":" + std::to_string(width)
        + ":" + std::to_string(modes1) + ":" + std::to_string(modes2)
        + ":" + std::to_string(reinterpret_cast<std::uintptr_t>(packed));
}

int get_or_create_plan(
    cufftHandle* out,
    int device,
    int batch,
    int channels,
    int height,
    int width,
    int modes1,
    int modes2,
    cufftComplex* packed) {
    const std::string key = make_key(
        device, batch, channels, height, width, modes1, modes2, packed);
    std::lock_guard<std::mutex> guard(plan_mutex);
    const auto found = plan_cache.find(key);
    if (found != plan_cache.end()) {
        *out = found->second.plan;
        return 0;
    }

    cufftHandle plan = 0;
    cufftResult cufft_error = cufftCreate(&plan);
    if (cufft_error != CUFFT_SUCCESS) {
        return static_cast<int>(cufft_error);
    }
    const int width_half = width / 2 + 1;
    int n[2] = {height, width};
    int inembed[2] = {height, width};
    int onembed[2] = {height, width_half};
    std::size_t work_size = 0;
    cufft_error = cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        1,
        height * width,
        onembed,
        1,
        height * width_half,
        CUFFT_R2C,
        batch * channels,
        &work_size);
    if (cufft_error != CUFFT_SUCCESS) {
        return static_cast<int>(cufft_error);
    }

    R2CPackParams host_params{
        packed,
        static_cast<std::size_t>(height) * width_half,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
    };
    R2CPackParams* device_params = nullptr;
    cudaError_t cuda_error = cudaMalloc(&device_params, sizeof(host_params));
    if (cuda_error != cudaSuccess) {
        return make_error(cuda_error);
    }
    cuda_error = cudaMemcpy(device_params, &host_params, sizeof(host_params), cudaMemcpyHostToDevice);
    if (cuda_error != cudaSuccess) {
        return make_error(cuda_error);
    }
    cufftCallbackStoreC host_callback = nullptr;
    cuda_error = cudaMemcpyFromSymbol(
        &host_callback, r2c_pack_store_callback_ptr, sizeof(host_callback));
    if (cuda_error != cudaSuccess) {
        return make_error(cuda_error);
    }
    void* caller_info[] = {device_params};
    cufft_error = cufftXtSetCallback(
        plan,
        reinterpret_cast<void**>(&host_callback),
        CUFFT_CB_ST_COMPLEX,
        caller_info);
    if (cufft_error != CUFFT_SUCCESS) {
        return static_cast<int>(cufft_error);
    }
    plan_cache.emplace(key, PlanEntry{plan, device_params});
    *out = plan;
    return 0;
}

}  // namespace

extern "C" int fnobridge_legacy_r2c_pack(
    void* input,
    void* full_output,
    void* packed_output,
    int device,
    int batch,
    int channels,
    int height,
    int width,
    int modes1,
    int modes2,
    void* stream_pointer) {
    cudaError_t cuda_error = cudaSetDevice(device);
    if (cuda_error != cudaSuccess) {
        return make_error(cuda_error);
    }
    cufftHandle plan = 0;
    const int plan_error = get_or_create_plan(
        &plan,
        device,
        batch,
        channels,
        height,
        width,
        modes1,
        modes2,
        static_cast<cufftComplex*>(packed_output));
    if (plan_error != 0) {
        return plan_error;
    }
    cufftResult cufft_error = cufftSetStream(plan, static_cast<cudaStream_t>(stream_pointer));
    if (cufft_error != CUFFT_SUCCESS) {
        return static_cast<int>(cufft_error);
    }
    cufft_error = cufftExecR2C(
        plan,
        static_cast<cufftReal*>(input),
        static_cast<cufftComplex*>(full_output));
    return static_cast<int>(cufft_error);
}
