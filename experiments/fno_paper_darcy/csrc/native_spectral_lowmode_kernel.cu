#include <ATen/cuda/CUDAContext.h>
#include <ATen/ops/bmm.h>
#include <c10/cuda/CUDAGuard.h>
#include <c10/util/complex.h>
#include <cuda_runtime.h>
#include <pybind11/pybind11.h>
#include <torch/extension.h>

#include <cufft.h>
#include <cufftXt.h>

#include "cufft_lto_tail_callback_fatbin.h"

#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>

#if defined(CUFFT_VERSION) && CUFFT_VERSION >= 11400
#define FNOBRIDGE_HAS_CUFFT_JIT_CALLBACK 1
#else
#define FNOBRIDGE_HAS_CUFFT_JIT_CALLBACK 0
#endif

namespace {

namespace py = pybind11;

constexpr int kTileH = 32;
constexpr int kTileOC = 8;
constexpr int kMaxInChannels = 256;
constexpr int kMaxModes2 = 64;
constexpr int kHighKIrfftSkipVariantDefault = 0;
constexpr int kHighKIrfftSkipVariantChunkedWvec128 = 1;
constexpr int kHighKIrfftSkipVariantRegBlockOc128 = 2;
constexpr int kHighKIrfftSkipVariantC64Wvec = 3;
constexpr int kHighKIrfftSkipVariantBigCChunked = 4;
constexpr int kHighKIrfftSkipVariantBigCChunked64 = 5;
constexpr int kHighKIrfftSkipVariantBigCChunkedOc8 = 6;
constexpr int kHighKIrfftSkipVariantBigCRegblock = 7;
constexpr int kHighKIrfftSkipVariantBigCChunkedOc8Wpack = 8;
constexpr int kHighkGatherImplAuto = -1;
constexpr int kHighkGatherImplGeneric = 0;
constexpr int kHighkGatherImplTiled32x8 = 1;
constexpr int kHighkGatherImplTiled32x16 = 2;
constexpr int kHighkGatherImplTiled64x8 = 3;
constexpr int kHighkGatherImplTiled32x8Vec2 = 4;
constexpr int kHighkGatherImplTiled16x16 = 5;
constexpr int kHighkGatherImplTiled8x32 = 6;
constexpr int kHighkScatterImplAuto = -1;
constexpr int kHighkScatterImplMemsetScatter = 0;
constexpr int kHighkScatterImplZeroFull = 1;
constexpr int kHighkScatterImplWriteLowOnly = 2;
constexpr int kHighkScatterImplZeroModeSlab = 3;
constexpr int kHighkScatterImplZeroModeSlabCt4 = 4;
constexpr int kHighkScatterImplZeroModeSlabCt16 = 5;
constexpr int kHighkScatterImplZeroModeSlabCt32 = 6;
constexpr int kHighkScatterImplZeroModeSlabSplit = 7;
constexpr int kTailEpilogueImplAuto = -1;
constexpr int kTailEpilogueImplFlat = 0;
constexpr int kTailEpilogueImplRowVec = 1;
constexpr int kTailEpilogueImplChannelVec1 = 2;
constexpr int kTailEpilogueImplChannelVec2 = 3;
constexpr int kTailEpilogueImplChannelVec4 = 4;
constexpr int kPrunedIfftHeightVariantBaseline = 0;
constexpr int kPrunedIfftHeightVariantActiveFrontier = 1;
constexpr int kPrunedIfftHeightVariantSplitFrontierHighK = 2;
constexpr int kPrunedIfftWidthVariantBaseline = 0;
constexpr int kPrunedIfftWidthVariantActiveFrontier = 1;
constexpr int kPrunedIfftHeightProfileSlots = 4;
constexpr int kPrunedIfftWidthProfileSlots = 4;
#define CUDA_CHECK(EXPR)                                                                                              \
    do {                                                                                                              \
        cudaError_t err__ = (EXPR);                                                                                   \
        TORCH_CHECK(err__ == cudaSuccess, "CUDA error: ", cudaGetErrorString(err__));                                \
    } while (0)

#define CUFFT_CHECK(EXPR) TORCH_CHECK((EXPR) == CUFFT_SUCCESS, "cuFFT error code: ", static_cast<int>(EXPR))

__device__ __forceinline__ int reverse_bits_pow2(int index, int log_width) {
    return static_cast<int>(__brev(static_cast<unsigned int>(index)) >> (32 - log_width));
}

struct PlanEntry {
    cufftHandle handle = 0;
    void* callback_params = nullptr;
};

struct FNOBridgeCufftTailParamsHost {
    const float* skip;
    const float* bias;
    unsigned long long spatial_size;
    int channels;
    float norm;
    int apply_gelu;
    int has_bias;
};

struct FNOBridgeCufftLoadMaskParamsHost {
    int height;
    int width_half;
    int modes1;
    int modes2;
    unsigned long long spectrum_size;
};

struct FNOBridgeR2CPackParamsHost {
    cufftComplex* packed;
    unsigned long long spectrum_size;
    int batch;
    int channels;
    int height;
    int width_half;
    int modes1;
    int modes2;
};

static_assert(sizeof(FNOBridgeCufftTailParamsHost) == 40, "Unexpected callback parameter layout.");
static_assert(sizeof(FNOBridgeCufftLoadMaskParamsHost) == 24, "Unexpected load-mask parameter layout.");
static_assert(sizeof(FNOBridgeR2CPackParamsHost) == 40, "Unexpected R2C-pack parameter layout.");

std::mutex g_plan_mutex;
std::map<std::string, PlanEntry> g_plan_cache;

std::string make_plan_key(const char* kind, int device_idx, int batch, int height, int width) {
    return std::string(kind) + ":" + std::to_string(device_idx) + ":" + std::to_string(batch) + ":"
        + std::to_string(height) + ":" + std::to_string(width);
}

cufftHandle get_or_create_r2c_plan(int device_idx, int batch, int height, int width) {
    const std::string key = make_plan_key("r2c", device_idx, batch, height, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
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

cufftHandle get_or_create_c2r_plan(int device_idx, int batch, int height, int width) {
    const std::string key = make_plan_key("c2r", device_idx, batch, height, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));

    int n[2] = {height, width};
    int inembed[2] = {height, width / 2 + 1};
    int onembed[2] = {height, width};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        1,
        height * (width / 2 + 1),
        onembed,
        1,
        height * width,
        CUFFT_C2R,
        batch,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_c2r_inplace_plan(int device_idx, int batch, int height, int width) {
    const std::string key = make_plan_key("c2r_inplace", device_idx, batch, height, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    const int width_half = width / 2 + 1;
    int n[2] = {height, width};
    int inembed[2] = {height, width_half};
    // In-place C2R uses the standard W+2 real-valued row pitch, which is
    // byte-identical to width_half complex values.
    int onembed[2] = {height, width + 2};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        1,
        height * width_half,
        onembed,
        1,
        height * (width + 2),
        CUFFT_C2R,
        batch,
        &work_size));
    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_c2r_tail_callback_plan(
    int device_idx,
    int batch,
    int height,
    int width,
    const float* skip,
    const float* bias,
    int channels,
    bool has_bias,
    bool apply_gelu) {
#if !FNOBRIDGE_HAS_CUFFT_JIT_CALLBACK
    TORCH_CHECK(
        false,
        "cuFFT JIT callbacks require cuFFT >= 11.4; this toolkit provides cuFFT ",
        CUFFT_VERSION);
    return 0;
#else
    const std::string key =
        make_plan_key("c2r_tail_callback", device_idx, batch, height, width)
        + ":skip=" + std::to_string(reinterpret_cast<std::uintptr_t>(skip))
        + ":bias=" + std::to_string(reinterpret_cast<std::uintptr_t>(bias))
        + ":channels=" + std::to_string(channels)
        + ":has_bias=" + std::to_string(static_cast<int>(has_bias))
        + ":gelu=" + std::to_string(static_cast<int>(apply_gelu));
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));

    const FNOBridgeCufftTailParamsHost host_params{
        skip,
        bias,
        static_cast<unsigned long long>(height) * static_cast<unsigned long long>(width),
        channels,
        1.0f / static_cast<float>(height * width),
        static_cast<int>(apply_gelu),
        static_cast<int>(has_bias),
    };
    FNOBridgeCufftTailParamsHost* device_params = nullptr;
    CUDA_CHECK(cudaMalloc(&device_params, sizeof(host_params)));
    CUDA_CHECK(cudaMemcpy(device_params, &host_params, sizeof(host_params), cudaMemcpyHostToDevice));
    void* caller_info[] = {device_params};
    CUFFT_CHECK(cufftXtSetJITCallback(
        plan,
        "fnobridge_cufft_tail_store_callback",
        fnobridge_cufft_tail_callback_fatbin,
        sizeof(fnobridge_cufft_tail_callback_fatbin),
        CUFFT_CB_ST_REAL,
        caller_info));

    int n[2] = {height, width};
    int inembed[2] = {height, width / 2 + 1};
    int onembed[2] = {height, width};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        1,
        height * (width / 2 + 1),
        onembed,
        1,
        height * width,
        CUFFT_C2R,
        batch,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan, device_params});
    return plan;
#endif
}

cufftHandle get_or_create_c2r_load_mask_plan(
    int device_idx,
    int batch,
    int height,
    int width,
    int modes1,
    int modes2) {
#if !FNOBRIDGE_HAS_CUFFT_JIT_CALLBACK
    TORCH_CHECK(
        false,
        "cuFFT JIT callbacks require cuFFT >= 11.4; this toolkit provides cuFFT ",
        CUFFT_VERSION);
    return 0;
#else
    const std::string key =
        make_plan_key("c2r_load_mask", device_idx, batch, height, width)
        + ":m1=" + std::to_string(modes1)
        + ":m2=" + std::to_string(modes2);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    const int width_half = width / 2 + 1;
    const FNOBridgeCufftLoadMaskParamsHost host_params{
        height,
        width_half,
        modes1,
        modes2,
        static_cast<unsigned long long>(height) * static_cast<unsigned long long>(width_half),
    };
    FNOBridgeCufftLoadMaskParamsHost* device_params = nullptr;
    CUDA_CHECK(cudaMalloc(&device_params, sizeof(host_params)));
    CUDA_CHECK(cudaMemcpy(device_params, &host_params, sizeof(host_params), cudaMemcpyHostToDevice));
    void* caller_info[] = {device_params};
    const cufftResult load_callback_result = cufftXtSetJITCallback(
        plan,
        "fnobridge_cufft_low_mode_load_callback",
        fnobridge_cufft_tail_callback_fatbin,
        sizeof(fnobridge_cufft_tail_callback_fatbin),
        CUFFT_CB_LD_COMPLEX,
        caller_info);
    TORCH_CHECK(
        load_callback_result == CUFFT_SUCCESS,
        "cuFFT load-mask JIT callback registration error code: ",
        static_cast<int>(load_callback_result));

    int n[2] = {height, width};
    int inembed[2] = {height, width_half};
    int onembed[2] = {height, width};
    size_t work_size = 0;
    const cufftResult load_mask_plan_result = cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        1,
        height * width_half,
        onembed,
        1,
        height * width,
        CUFFT_C2R,
        batch,
        &work_size);
    TORCH_CHECK(
        load_mask_plan_result == CUFFT_SUCCESS,
        "cuFFT load-mask MakePlanMany error code: ",
        static_cast<int>(load_mask_plan_result));
    g_plan_cache.emplace(key, PlanEntry{plan, device_params});
    return plan;
#endif
}

cufftHandle get_or_create_r2c_pack_callback_plan(
    int device_idx,
    int batch,
    int channels,
    int height,
    int width,
    int modes1,
    int modes2,
    cufftComplex* packed) {
#if !FNOBRIDGE_HAS_CUFFT_JIT_CALLBACK
    TORCH_CHECK(
        false,
        "cuFFT JIT callbacks require cuFFT >= 11.4; this toolkit provides cuFFT ",
        CUFFT_VERSION);
    return 0;
#else
    const std::string key =
        make_plan_key("r2c_pack_callback", device_idx, batch * channels, height, width)
        + ":m1=" + std::to_string(modes1)
        + ":m2=" + std::to_string(modes2)
        + ":packed=" + std::to_string(reinterpret_cast<std::uintptr_t>(packed));
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    const int width_half = width / 2 + 1;
    const FNOBridgeR2CPackParamsHost host_params{
        packed,
        static_cast<unsigned long long>(height) * static_cast<unsigned long long>(width_half),
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
    };
    FNOBridgeR2CPackParamsHost* device_params = nullptr;
    CUDA_CHECK(cudaMalloc(&device_params, sizeof(host_params)));
    CUDA_CHECK(cudaMemcpy(device_params, &host_params, sizeof(host_params), cudaMemcpyHostToDevice));
    void* caller_info[] = {device_params};
    CUFFT_CHECK(cufftXtSetJITCallback(
        plan,
        "fnobridge_cufft_r2c_pack_store_callback",
        fnobridge_cufft_tail_callback_fatbin,
        sizeof(fnobridge_cufft_tail_callback_fatbin),
        CUFFT_CB_ST_COMPLEX,
        caller_info));

    int n[2] = {height, width};
    int inembed[2] = {height, width};
    int onembed[2] = {height, width_half};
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
        height * width_half,
        CUFFT_R2C,
        batch * channels,
        &work_size));
    g_plan_cache.emplace(key, PlanEntry{plan, device_params});
    return plan;
#endif
}

cufftHandle get_or_create_r2c_mode_major_bs1_plan(int device_idx, int channels, int height, int width) {
    const std::string key = make_plan_key("r2c_mode_major_bs1", device_idx, channels, height, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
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
        channels,
        1,
        CUFFT_R2C,
        channels,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_c2r_mode_major_bs1_plan(int device_idx, int channels, int height, int width) {
    const std::string key = make_plan_key("c2r_mode_major_bs1", device_idx, channels, height, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));

    int n[2] = {height, width};
    int inembed[2] = {height, width / 2 + 1};
    int onembed[2] = {height, width};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        2,
        n,
        inembed,
        channels,
        1,
        onembed,
        1,
        height * width,
        CUFFT_C2R,
        channels,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_r2c_width_plan(int device_idx, int batch, int width) {
    const std::string key = make_plan_key("r2c_width", device_idx, batch, 1, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));

    int n[1] = {width};
    int inembed[1] = {width};
    int onembed[1] = {width / 2 + 1};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        1,
        n,
        inembed,
        1,
        width,
        onembed,
        1,
        width / 2 + 1,
        CUFFT_R2C,
        batch,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_c2r_width_plan(int device_idx, int batch, int width) {
    const std::string key = make_plan_key("c2r_width", device_idx, batch, 1, width);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));

    int n[1] = {width};
    int inembed[1] = {width / 2 + 1};
    int onembed[1] = {width};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        1,
        n,
        inembed,
        1,
        width / 2 + 1,
        onembed,
        1,
        width,
        CUFFT_C2R,
        batch,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_c2c_1d_plan(int device_idx, int batch, int length) {
    const std::string key = make_plan_key("c2c_1d", device_idx, batch, length, 1);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));

    int n[1] = {length};
    int embed[1] = {length};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        1,
        n,
        embed,
        1,
        length,
        embed,
        1,
        length,
        CUFFT_C2C,
        batch,
        &work_size));

    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

cufftHandle get_or_create_c2c_1d_mode_major_output_plan(
    int device_idx,
    int batch_transforms,
    int length) {
    const std::string key = make_plan_key(
        "c2c_1d_mode_major_output", device_idx, batch_transforms, length, 1);
    std::lock_guard<std::mutex> guard(g_plan_mutex);
    auto it = g_plan_cache.find(key);
    if (it != g_plan_cache.end()) {
        return it->second.handle;
    }

    cufftHandle plan = 0;
    CUFFT_CHECK(cufftCreate(&plan));
    int n[1] = {length};
    int embed[1] = {length};
    size_t work_size = 0;
    CUFFT_CHECK(cufftMakePlanMany(
        plan,
        1,
        n,
        embed,
        1,
        length,
        embed,
        batch_transforms,
        1,
        CUFFT_C2C,
        batch_transforms,
        &work_size));
    g_plan_cache.emplace(key, PlanEntry{plan});
    return plan;
}

__global__ void gather_low_modes_batched_kernel(
    const float2* __restrict__ full,
    float2* __restrict__ packed,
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
    const int kh_packed = p / modes2;
    const int src_h = (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + channel) * height + src_h) * width_half) + kw;
    packed[idx] = full[full_offset];
}

__global__ void gather_low_modes_cb_kernel(
    const float2* __restrict__ full,
    float2* __restrict__ packed_cb,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int packed_kh = 2 * modes1;
    const int packed_modes = packed_kh * modes2;
    const int64_t total = static_cast<int64_t>(packed_modes) * channels * batch;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int b = t % batch;
    t /= batch;
    const int channel = t % channels;
    const int p = static_cast<int>(t / channels);

    const int kw = p % modes2;
    const int kh_packed = p / modes2;
    const int src_h = (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + channel) * height + src_h) * width_half) + kw;
    packed_cb[idx] = full[full_offset];
}

__global__ void gather_width_columns_to_height_contig_kernel(
    const float2* __restrict__ row_ft,
    float2* __restrict__ col_workspace,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes2) {
    const int64_t total = static_cast<int64_t>(batch) * channels * modes2 * height;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int h = static_cast<int>(t % height);
    t /= height;
    const int kw = static_cast<int>(t % modes2);
    t /= modes2;
    const int c = static_cast<int>(t % channels);
    const int b = static_cast<int>(t / channels);

    const int64_t src_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + h) * width_half) + kw;
    col_workspace[idx] = row_ft[src_offset];
}

template <int TileDim, int BlockRows>
__global__ void gather_width_columns_to_height_contig_tiled_kernel(
    const float2* __restrict__ row_ft,
    float2* __restrict__ col_workspace,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes2) {
    __shared__ float2 tile[TileDim][TileDim + 1];
    const int bc = static_cast<int>(blockIdx.z);
    if (bc >= batch * channels) {
        return;
    }
    const int kw_load = static_cast<int>(blockIdx.x) * TileDim + threadIdx.x;
    const int h_load_base = static_cast<int>(blockIdx.y) * TileDim + threadIdx.y;
    const int64_t src_base = static_cast<int64_t>(bc) * height * width_half;
    #pragma unroll
    for (int row = 0; row < TileDim; row += BlockRows) {
        const int h_load = h_load_base + row;
        if (kw_load < modes2 && h_load < height) {
            tile[threadIdx.y + row][threadIdx.x] =
                row_ft[src_base + static_cast<int64_t>(h_load) * width_half + kw_load];
        }
    }
    __syncthreads();

    const int h_store = static_cast<int>(blockIdx.y) * TileDim + threadIdx.x;
    const int kw_store_base = static_cast<int>(blockIdx.x) * TileDim + threadIdx.y;
    const int64_t dst_base = static_cast<int64_t>(bc) * modes2 * height;
    #pragma unroll
    for (int row = 0; row < TileDim; row += BlockRows) {
        const int kw_store = kw_store_base + row;
        if (kw_store < modes2 && h_store < height) {
            col_workspace[dst_base + static_cast<int64_t>(kw_store) * height + h_store] =
                tile[threadIdx.x][threadIdx.y + row];
        }
    }
}

__global__ void gather_width_columns_to_kwbc_height_contig_kernel(
    const float2* __restrict__ row_ft,
    float2* __restrict__ height_input,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes2) {
    const int64_t total = static_cast<int64_t>(modes2) * batch * channels * height;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    int64_t t = idx;
    const int h = static_cast<int>(t % height);
    t /= height;
    const int c = static_cast<int>(t % channels);
    t /= channels;
    const int b = static_cast<int>(t % batch);
    const int kw = static_cast<int>(t / batch);
    const int64_t src_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + h) * width_half) + kw;
    height_input[idx] = row_ft[src_offset];
}

__global__ void pack_height_contig_low_modes_kernel(
    const float2* __restrict__ col_workspace,
    float2* __restrict__ packed,
    int batch,
    int channels,
    int height,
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
    const int c = static_cast<int>(t % channels);
    t /= channels;
    const int b = static_cast<int>(t % batch);
    const int p = static_cast<int>(t / batch);

    const int kw = p % modes2;
    const int kh_packed = p / modes2;
    const int src_h = (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
    const int64_t src_offset =
        (((static_cast<int64_t>(b) * channels + c) * modes2 + kw) * height) + src_h;
    packed[idx] = col_workspace[src_offset];
}

__global__ void scatter_modes_to_height_contig_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ col_workspace,
    int batch,
    int channels,
    int height,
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
    const int c = static_cast<int>(t % channels);
    t /= channels;
    const int b = static_cast<int>(t % batch);
    const int p = static_cast<int>(t / batch);

    const int kw = p % modes2;
    const int kh_packed = p / modes2;
    const int dst_h = (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
    const int64_t dst_offset =
        (((static_cast<int64_t>(b) * channels + c) * modes2 + kw) * height) + dst_h;
    col_workspace[dst_offset] = y_modes[idx];
}

__global__ void scatter_height_contig_to_width_workspace_kernel(
    const float2* __restrict__ col_workspace,
    float2* __restrict__ full_workspace,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes2) {
    const int64_t total = static_cast<int64_t>(batch) * channels * height * modes2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int kw = static_cast<int>(t % modes2);
    t /= modes2;
    const int h = static_cast<int>(t % height);
    t /= height;
    const int c = static_cast<int>(t % channels);
    const int b = static_cast<int>(t / channels);

    const int64_t src_offset =
        (((static_cast<int64_t>(b) * channels + c) * modes2 + kw) * height) + h;
    const int64_t dst_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + h) * width_half) + kw;
    full_workspace[dst_offset] = col_workspace[src_offset];
}

__global__ void scatter_low_modes_batched_to_full_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ full,
    int batch,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int packed_kh = 2 * modes1;
    const int packed_modes = packed_kh * modes2;
    const int64_t total = static_cast<int64_t>(packed_modes) * batch * out_channels;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int out_c = t % out_channels;
    t /= out_channels;
    const int b = t % batch;
    const int p = static_cast<int>(t / batch);

    const int kw = p % modes2;
    const int kh_packed = p / modes2;
    const int dst_h = (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * out_channels + out_c) * height + dst_h) * width_half) + kw;
    full[full_offset] = y_modes[idx];
}

__global__ void scatter_low_modes_cb_to_full_kernel(
    const float2* __restrict__ y_modes_cb,
    float2* __restrict__ full,
    int batch,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int packed_kh = 2 * modes1;
    const int packed_modes = packed_kh * modes2;
    const int64_t total = static_cast<int64_t>(packed_modes) * out_channels * batch;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int b = t % batch;
    t /= batch;
    const int out_c = t % out_channels;
    const int p = static_cast<int>(t / out_channels);

    const int kw = p % modes2;
    const int kh_packed = p / modes2;
    const int dst_h = (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * out_channels + out_c) * height + dst_h) * width_half) + kw;
    full[full_offset] = y_modes_cb[idx];
}

__global__ void zero_non_low_modes_kernel(
    float2* __restrict__ full,
    int64_t total,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int64_t spectrum_size = static_cast<int64_t>(height) * width_half;
    const int64_t local = idx % spectrum_size;
    const int h = static_cast<int>(local / width_half);
    const int kw = static_cast<int>(local - static_cast<int64_t>(h) * width_half);
    const bool retained_h = h < modes1 || h >= height - modes1;
    if (!(retained_h && kw < modes2)) {
        full[idx] = make_float2(0.0f, 0.0f);
    }
}

__global__ void scale_real_output_kernel(
    float* __restrict__ out,
    int64_t total,
    float norm) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    out[idx] *= norm;
}

__global__ void scale_real_output_vec4_kernel(
    float4* __restrict__ out,
    int64_t total_vec4,
    float norm) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) {
        return;
    }
    float4 value = out[idx];
    value.x *= norm;
    value.y *= norm;
    value.z *= norm;
    value.w *= norm;
    out[idx] = value;
}

__global__ void scale_add_skip_gelu_real_output_kernel(
    float* __restrict__ out,
    const float* __restrict__ skip_out,
    int64_t total,
    float norm,
    bool apply_gelu) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    float value = out[idx] * norm + skip_out[idx];
    if (apply_gelu) {
        value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
    }
    out[idx] = value;
}

__global__ void scale_add_skip_gelu_real_output_vec4_kernel(
    float4* __restrict__ out,
    const float4* __restrict__ skip_out,
    int64_t total_vec4,
    float norm,
    bool apply_gelu) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) {
        return;
    }

    float4 out_v = out[idx];
    const float4 skip_v = skip_out[idx];

    float values[4] = {
        out_v.x * norm + skip_v.x,
        out_v.y * norm + skip_v.y,
        out_v.z * norm + skip_v.z,
        out_v.w * norm + skip_v.w,
    };
    if (apply_gelu) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = 0.5f * values[i] * (1.0f + erff(values[i] * 0.7071067811865476f));
        }
    }

    out_v.x = values[0];
    out_v.y = values[1];
    out_v.z = values[2];
    out_v.w = values[3];
    out[idx] = out_v;
}

__global__ void scale_add_skip_bias_gelu_real_output_kernel(
    float* __restrict__ out,
    const float* __restrict__ skip_out,
    const float* __restrict__ skip_bias,
    int64_t total,
    int64_t spatial_size,
    int channels,
    float norm,
    bool apply_gelu) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    const int channel = static_cast<int>((idx / spatial_size) % channels);
    float value = out[idx] * norm + skip_out[idx] + skip_bias[channel];
    if (apply_gelu) {
        value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
    }
    out[idx] = value;
}

__global__ void scale_add_skip_bias_gelu_real_output_vec4_kernel(
    float4* __restrict__ out,
    const float4* __restrict__ skip_out,
    const float* __restrict__ skip_bias,
    int64_t total_vec4,
    int64_t spatial_size,
    int channels,
    float norm,
    bool apply_gelu) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total_vec4) {
        return;
    }

    const int64_t scalar_idx = idx * 4;
    const int channel = static_cast<int>((scalar_idx / spatial_size) % channels);
    const float bias = skip_bias[channel];
    float4 out_v = out[idx];
    const float4 skip_v = skip_out[idx];

    float values[4] = {
        out_v.x * norm + skip_v.x + bias,
        out_v.y * norm + skip_v.y + bias,
        out_v.z * norm + skip_v.z + bias,
        out_v.w * norm + skip_v.w + bias,
    };
    if (apply_gelu) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = 0.5f * values[i] * (1.0f + erff(values[i] * 0.7071067811865476f));
        }
    }

    out_v.x = values[0];
    out_v.y = values[1];
    out_v.z = values[2];
    out_v.w = values[3];
    out[idx] = out_v;
}

template <int VECS_PER_THREAD>
__global__ void scale_add_skip_bias_gelu_channel_vec4_kernel(
    float4* __restrict__ out,
    const float4* __restrict__ skip_out,
    const float* __restrict__ skip_bias,
    int batch_channels,
    int channels,
    int spatial_vec4,
    float norm,
    bool apply_gelu) {
    static_assert(
        VECS_PER_THREAD == 1 || VECS_PER_THREAD == 2 || VECS_PER_THREAD == 4,
        "Unsupported channel-tail vector count.");
    const int bc = blockIdx.y;
    if (bc >= batch_channels) {
        return;
    }
    const int local_base =
        blockIdx.x * blockDim.x * VECS_PER_THREAD + threadIdx.x;
    const int64_t channel_base = static_cast<int64_t>(bc) * spatial_vec4;
    const float bias = skip_bias[bc % channels];
#pragma unroll
    for (int item = 0; item < VECS_PER_THREAD; ++item) {
        const int local_index = local_base + item * blockDim.x;
        if (local_index >= spatial_vec4) {
            continue;
        }
        const int64_t index = channel_base + local_index;
        float4 out_v = out[index];
        const float4 skip_v = skip_out[index];
        float values[4] = {
            out_v.x * norm + skip_v.x + bias,
            out_v.y * norm + skip_v.y + bias,
            out_v.z * norm + skip_v.z + bias,
            out_v.w * norm + skip_v.w + bias,
        };
        if (apply_gelu) {
#pragma unroll
            for (int value_index = 0; value_index < 4; ++value_index) {
                values[value_index] = 0.5f * values[value_index]
                    * (1.0f + erff(values[value_index] * 0.7071067811865476f));
            }
        }
        out_v.x = values[0];
        out_v.y = values[1];
        out_v.z = values[2];
        out_v.w = values[3];
        out[index] = out_v;
    }
}

__global__ void scale_add_skip_bias_gelu_inplace_pitched_vec2_kernel(
    const float2* __restrict__ inplace_pitched,
    const float2* __restrict__ skip_out,
    const float* __restrict__ skip_bias,
    float2* __restrict__ output,
    int batch_channels,
    int channels,
    int height,
    int width,
    float norm,
    bool apply_gelu) {
    const int width_vec2 = width / 2;
    const int64_t total_vec2 =
        static_cast<int64_t>(batch_channels) * height * width_vec2;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total_vec2) {
        return;
    }
    int64_t value = index;
    const int w_vec2 = static_cast<int>(value % width_vec2);
    value /= width_vec2;
    const int h = static_cast<int>(value % height);
    const int bc = static_cast<int>(value / height);
    const int channel = bc % channels;
    const int real_pitch = width + 2;
    const int64_t pitched_scalar_offset =
        (static_cast<int64_t>(bc) * height + h) * real_pitch + 2 * w_vec2;
    const float2 spectral_v = *reinterpret_cast<const float2*>(
        reinterpret_cast<const float*>(inplace_pitched) + pitched_scalar_offset);
    const float2 skip_v = skip_out[index];
    const float bias = skip_bias[channel];
    float value0 = spectral_v.x * norm + skip_v.x + bias;
    float value1 = spectral_v.y * norm + skip_v.y + bias;
    if (apply_gelu) {
        value0 = 0.5f * value0 * (1.0f + erff(value0 * 0.7071067811865476f));
        value1 = 0.5f * value1 * (1.0f + erff(value1 * 0.7071067811865476f));
    }
    output[index] = make_float2(value0, value1);
}

template <int TILE_THREADS>
__global__ void scale_add_skip_gelu_nchw_rowvec_vec4_kernel(
    float4* __restrict__ out,
    const float4* __restrict__ skip_out,
    int batch_channels,
    int height,
    int width_vec4,
    float norm,
    bool apply_gelu) {
    const int vec_idx = blockIdx.x * TILE_THREADS + threadIdx.x;
    const int h = blockIdx.y;
    const int bc = blockIdx.z;
    if (vec_idx >= width_vec4 || h >= height || bc >= batch_channels) {
        return;
    }

    const int64_t row_offset = (static_cast<int64_t>(bc) * height + h) * width_vec4 + vec_idx;
    float4 out_v = out[row_offset];
    const float4 skip_v = skip_out[row_offset];

    float values[4] = {
        out_v.x * norm + skip_v.x,
        out_v.y * norm + skip_v.y,
        out_v.z * norm + skip_v.z,
        out_v.w * norm + skip_v.w,
    };
    if (apply_gelu) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = 0.5f * values[i] * (1.0f + erff(values[i] * 0.7071067811865476f));
        }
    }

    out_v.x = values[0];
    out_v.y = values[1];
    out_v.z = values[2];
    out_v.w = values[3];
    out[row_offset] = out_v;
}

template <int TILE_THREADS>
__global__ void scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel(
    float4* __restrict__ out,
    const float4* __restrict__ skip_out,
    const float* __restrict__ skip_bias,
    int batch_channels,
    int height,
    int width_vec4,
    int channels,
    float norm,
    bool apply_gelu) {
    const int vec_idx = blockIdx.x * TILE_THREADS + threadIdx.x;
    const int h = blockIdx.y;
    const int bc = blockIdx.z;
    if (vec_idx >= width_vec4 || h >= height || bc >= batch_channels) {
        return;
    }

    const int64_t row_offset = (static_cast<int64_t>(bc) * height + h) * width_vec4 + vec_idx;
    const float bias = skip_bias[bc % channels];
    float4 out_v = out[row_offset];
    const float4 skip_v = skip_out[row_offset];

    float values[4] = {
        out_v.x * norm + skip_v.x + bias,
        out_v.y * norm + skip_v.y + bias,
        out_v.z * norm + skip_v.z + bias,
        out_v.w * norm + skip_v.w + bias,
    };
    if (apply_gelu) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = 0.5f * values[i] * (1.0f + erff(values[i] * 0.7071067811865476f));
        }
    }

    out_v.x = values[0];
    out_v.y = values[1];
    out_v.z = values[2];
    out_v.w = values[3];
    out[row_offset] = out_v;
}

inline bool is_aligned_16(const void* ptr) {
    return (reinterpret_cast<std::uintptr_t>(ptr) & 0xF) == 0;
}

template <typename KernelT>
py::dict build_kernel_resource_dict(
    const char* kernel_name,
    KernelT kernel,
    int block_threads,
    size_t dynamic_smem_bytes) {
    int device_idx = 0;
    CUDA_CHECK(cudaGetDevice(&device_idx));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device_idx));

    cudaFuncAttributes attr{};
    CUDA_CHECK(cudaFuncGetAttributes(&attr, kernel));

    int active_blocks_per_sm = 0;
    CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &active_blocks_per_sm,
        kernel,
        block_threads,
        dynamic_smem_bytes));

    const double occupancy_pct =
        100.0 * static_cast<double>(active_blocks_per_sm * block_threads)
        / static_cast<double>(prop.maxThreadsPerMultiProcessor);

    py::dict out;
    out["kernel_name"] = kernel_name;
    out["device_name"] = std::string(prop.name);
    out["block_threads"] = block_threads;
    out["dynamic_smem_bytes"] = static_cast<int64_t>(dynamic_smem_bytes);
    out["num_regs"] = attr.numRegs;
    out["static_smem_bytes"] = static_cast<int64_t>(attr.sharedSizeBytes);
    out["local_mem_bytes"] = static_cast<int64_t>(attr.localSizeBytes);
    out["max_dynamic_smem_bytes"] = static_cast<int64_t>(attr.maxDynamicSharedSizeBytes);
    out["max_threads_per_block"] = attr.maxThreadsPerBlock;
    out["active_blocks_per_sm"] = active_blocks_per_sm;
    out["max_threads_per_sm"] = prop.maxThreadsPerMultiProcessor;
    out["occupancy_pct"] = occupancy_pct;
    out["warp_size"] = prop.warpSize;
    return out;
}

void launch_scale_real_output(
    torch::Tensor output,
    float norm,
    cudaStream_t stream) {
    constexpr int threads = 256;
    const int64_t total = output.numel();
    auto* out_ptr = output.data_ptr<float>();
    if ((total % 4) == 0 && is_aligned_16(out_ptr)) {
        const int64_t total_vec4 = total / 4;
        const int blocks = static_cast<int>((total_vec4 + threads - 1) / threads);
        scale_real_output_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float4*>(out_ptr),
            total_vec4,
            norm);
    } else {
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        scale_real_output_kernel<<<blocks, threads, 0, stream>>>(
            out_ptr,
            total,
            norm);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_scale_add_skip_gelu_real_output(
    torch::Tensor output,
    torch::Tensor skip_out,
    float norm,
    bool apply_gelu,
    cudaStream_t stream,
    int tail_epilogue_impl = kTailEpilogueImplFlat) {
    constexpr int threads = 256;
    const int64_t total = output.numel();
    auto* out_ptr = output.data_ptr<float>();
    auto* skip_ptr = skip_out.data_ptr<float>();
    const bool rowvec_eligible =
        output.dim() == 4
        && output.is_contiguous()
        && skip_out.dim() == 4
        && skip_out.is_contiguous()
        && output.size(0) == skip_out.size(0)
        && output.size(1) == skip_out.size(1)
        && output.size(2) == skip_out.size(2)
        && output.size(3) == skip_out.size(3)
        && (output.size(3) % 4) == 0
        && is_aligned_16(out_ptr)
        && is_aligned_16(skip_ptr);
    const int resolved_impl =
        (tail_epilogue_impl == kTailEpilogueImplAuto)
            ? (rowvec_eligible ? kTailEpilogueImplRowVec : kTailEpilogueImplFlat)
            : tail_epilogue_impl;
    if (resolved_impl == kTailEpilogueImplRowVec && rowvec_eligible) {
        const int batch_channels = static_cast<int>(output.size(0) * output.size(1));
        const int height = static_cast<int>(output.size(2));
        const int width_vec4 = static_cast<int>(output.size(3) / 4);
        if (width_vec4 >= 64) {
            constexpr int row_threads = 256;
            const dim3 block(row_threads, 1, 1);
            const dim3 grid(
                static_cast<unsigned int>((width_vec4 + row_threads - 1) / row_threads),
                static_cast<unsigned int>(height),
                static_cast<unsigned int>(batch_channels));
            scale_add_skip_gelu_nchw_rowvec_vec4_kernel<row_threads><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                batch_channels,
                height,
                width_vec4,
                norm,
                apply_gelu);
        } else {
            constexpr int row_threads = 128;
            const dim3 block(row_threads, 1, 1);
            const dim3 grid(
                static_cast<unsigned int>((width_vec4 + row_threads - 1) / row_threads),
                static_cast<unsigned int>(height),
                static_cast<unsigned int>(batch_channels));
            scale_add_skip_gelu_nchw_rowvec_vec4_kernel<row_threads><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                batch_channels,
                height,
                width_vec4,
                norm,
                apply_gelu);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if ((total % 4) == 0 && is_aligned_16(out_ptr) && is_aligned_16(skip_ptr)) {
        const int64_t total_vec4 = total / 4;
        const int blocks = static_cast<int>((total_vec4 + threads - 1) / threads);
        scale_add_skip_gelu_real_output_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float4*>(out_ptr),
            reinterpret_cast<const float4*>(skip_ptr),
            total_vec4,
            norm,
            apply_gelu);
    } else {
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        scale_add_skip_gelu_real_output_kernel<<<blocks, threads, 0, stream>>>(
            out_ptr,
            skip_ptr,
            total,
            norm,
            apply_gelu);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_scale_add_skip_bias_gelu_real_output(
    torch::Tensor output,
    torch::Tensor skip_out,
    torch::Tensor skip_bias,
    float norm,
    bool apply_gelu,
    cudaStream_t stream,
    int tail_epilogue_impl = kTailEpilogueImplFlat) {
    constexpr int threads = 256;
    const int64_t total = output.numel();
    const int64_t spatial_size = static_cast<int64_t>(output.size(2)) * output.size(3);
    const int channels = static_cast<int>(output.size(1));
    auto* out_ptr = output.data_ptr<float>();
    auto* skip_ptr = skip_out.data_ptr<float>();
    auto* bias_ptr = skip_bias.data_ptr<float>();
    const bool rowvec_eligible =
        output.dim() == 4
        && output.is_contiguous()
        && skip_out.dim() == 4
        && skip_out.is_contiguous()
        && output.size(0) == skip_out.size(0)
        && output.size(1) == skip_out.size(1)
        && output.size(2) == skip_out.size(2)
        && output.size(3) == skip_out.size(3)
        && (output.size(3) % 4) == 0
        && is_aligned_16(out_ptr)
        && is_aligned_16(skip_ptr);
    const int resolved_impl =
        (tail_epilogue_impl == kTailEpilogueImplAuto)
            ? (rowvec_eligible ? kTailEpilogueImplRowVec : kTailEpilogueImplFlat)
            : tail_epilogue_impl;
    if (
        resolved_impl >= kTailEpilogueImplChannelVec1
        && resolved_impl <= kTailEpilogueImplChannelVec4
        && rowvec_eligible) {
        const int batch_channels = static_cast<int>(output.size(0) * output.size(1));
        const int spatial_vec4 = static_cast<int>(spatial_size / 4);
        const int vecs_per_thread =
            (resolved_impl == kTailEpilogueImplChannelVec1)
                ? 1
                : ((resolved_impl == kTailEpilogueImplChannelVec2) ? 2 : 4);
        const dim3 block(threads, 1, 1);
        const dim3 grid(
            static_cast<unsigned int>(
                (spatial_vec4 + threads * vecs_per_thread - 1)
                / (threads * vecs_per_thread)),
            static_cast<unsigned int>(batch_channels),
            1);
        if (vecs_per_thread == 1) {
            scale_add_skip_bias_gelu_channel_vec4_kernel<1><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                bias_ptr,
                batch_channels,
                channels,
                spatial_vec4,
                norm,
                apply_gelu);
        } else if (vecs_per_thread == 2) {
            scale_add_skip_bias_gelu_channel_vec4_kernel<2><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                bias_ptr,
                batch_channels,
                channels,
                spatial_vec4,
                norm,
                apply_gelu);
        } else {
            scale_add_skip_bias_gelu_channel_vec4_kernel<4><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                bias_ptr,
                batch_channels,
                channels,
                spatial_vec4,
                norm,
                apply_gelu);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (resolved_impl == kTailEpilogueImplRowVec && rowvec_eligible) {
        const int batch_channels = static_cast<int>(output.size(0) * output.size(1));
        const int height = static_cast<int>(output.size(2));
        const int width_vec4 = static_cast<int>(output.size(3) / 4);
        if (width_vec4 >= 64) {
            constexpr int row_threads = 256;
            const dim3 block(row_threads, 1, 1);
            const dim3 grid(
                static_cast<unsigned int>((width_vec4 + row_threads - 1) / row_threads),
                static_cast<unsigned int>(height),
                static_cast<unsigned int>(batch_channels));
            scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel<row_threads><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                bias_ptr,
                batch_channels,
                height,
                width_vec4,
                channels,
                norm,
                apply_gelu);
        } else {
            constexpr int row_threads = 128;
            const dim3 block(row_threads, 1, 1);
            const dim3 grid(
                static_cast<unsigned int>((width_vec4 + row_threads - 1) / row_threads),
                static_cast<unsigned int>(height),
                static_cast<unsigned int>(batch_channels));
            scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel<row_threads><<<grid, block, 0, stream>>>(
                reinterpret_cast<float4*>(out_ptr),
                reinterpret_cast<const float4*>(skip_ptr),
                bias_ptr,
                batch_channels,
                height,
                width_vec4,
                channels,
                norm,
                apply_gelu);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if ((total % 4) == 0 && (spatial_size % 4) == 0 && is_aligned_16(out_ptr) && is_aligned_16(skip_ptr)) {
        const int64_t total_vec4 = total / 4;
        const int blocks = static_cast<int>((total_vec4 + threads - 1) / threads);
        scale_add_skip_bias_gelu_real_output_vec4_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<float4*>(out_ptr),
            reinterpret_cast<const float4*>(skip_ptr),
            bias_ptr,
            total_vec4,
            spatial_size,
            channels,
            norm,
            apply_gelu);
    } else {
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        scale_add_skip_bias_gelu_real_output_kernel<<<blocks, threads, 0, stream>>>(
            out_ptr,
            skip_ptr,
            bias_ptr,
            total,
            spatial_size,
            channels,
            norm,
            apply_gelu);
    }
    CUDA_CHECK(cudaGetLastError());
}

py::dict query_highk_tail_kernel_resources_cuda_impl(
    bool has_bias,
    int width,
    int tail_epilogue_impl,
    bool rowvec_eligible,
    bool vec4_eligible) {
    TORCH_CHECK(width > 0, "width must be positive.");
    const int width_vec4 = width / 4;
    const int resolved_impl =
        (tail_epilogue_impl == kTailEpilogueImplAuto)
            ? (rowvec_eligible ? kTailEpilogueImplRowVec : kTailEpilogueImplFlat)
            : tail_epilogue_impl;
    if (resolved_impl == kTailEpilogueImplRowVec && rowvec_eligible) {
        if (width_vec4 >= 64) {
            if (has_bias) {
                py::dict out = build_kernel_resource_dict(
                    "scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel<256>",
                    scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel<256>,
                    256,
                    0);
                out["resolved_impl"] = "rowvec256";
                return out;
            }
            py::dict out = build_kernel_resource_dict(
                "scale_add_skip_gelu_nchw_rowvec_vec4_kernel<256>",
                scale_add_skip_gelu_nchw_rowvec_vec4_kernel<256>,
                256,
                0);
            out["resolved_impl"] = "rowvec256";
            return out;
        }
        if (has_bias) {
            py::dict out = build_kernel_resource_dict(
                "scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel<128>",
                scale_add_skip_bias_gelu_nchw_rowvec_vec4_kernel<128>,
                128,
                0);
            out["resolved_impl"] = "rowvec128";
            return out;
        }
        py::dict out = build_kernel_resource_dict(
            "scale_add_skip_gelu_nchw_rowvec_vec4_kernel<128>",
            scale_add_skip_gelu_nchw_rowvec_vec4_kernel<128>,
            128,
            0);
        out["resolved_impl"] = "rowvec128";
        return out;
    }
    if (vec4_eligible) {
        if (has_bias) {
            py::dict out = build_kernel_resource_dict(
                "scale_add_skip_bias_gelu_real_output_vec4_kernel",
                scale_add_skip_bias_gelu_real_output_vec4_kernel,
                256,
                0);
            out["resolved_impl"] = "flat_vec4";
            return out;
        }
        py::dict out = build_kernel_resource_dict(
            "scale_add_skip_gelu_real_output_vec4_kernel",
            scale_add_skip_gelu_real_output_vec4_kernel,
            256,
            0);
        out["resolved_impl"] = "flat_vec4";
        return out;
    }
    if (has_bias) {
        py::dict out = build_kernel_resource_dict(
            "scale_add_skip_bias_gelu_real_output_kernel",
            scale_add_skip_bias_gelu_real_output_kernel,
            256,
            0);
        out["resolved_impl"] = "flat_scalar";
        return out;
    }
    py::dict out = build_kernel_resource_dict(
        "scale_add_skip_gelu_real_output_kernel",
        scale_add_skip_gelu_real_output_kernel,
        256,
        0);
    out["resolved_impl"] = "flat_scalar";
    return out;
}

template <int CHANNEL_TILE, int KW_STEP>
__global__ void gather_low_modes_batched_channel_kwstep_kernel(
    const float2* __restrict__ full,
    float2* __restrict__ packed,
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

    __shared__ float2 tile[CHANNEL_TILE][KW_STEP];

    const int load_channel = tid / KW_STEP;
    const int load_kw_local = tid % KW_STEP;
    const int store_kw_local = tid / CHANNEL_TILE;
    const int store_channel = tid % CHANNEL_TILE;

    for (int kw_base = 0; kw_base < modes2; kw_base += KW_STEP) {
        if (load_channel < CHANNEL_TILE) {
            const int c = channel_base + load_channel;
            const int kw = kw_base + load_kw_local;
            float2 val = make_float2(0.0f, 0.0f);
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
                packed[out_offset] = tile[store_channel][store_kw_local];
            }
        }
        __syncthreads();
    }
}

template <int CHANNEL_TILE, int KW_STEP>
__global__ void gather_low_modes_batched_channel_kwstep_vec2_kernel(
    const float2* __restrict__ full,
    float2* __restrict__ packed,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    static_assert((KW_STEP % 2) == 0, "KW_STEP must be even for vec2 gather.");
    constexpr int kKwVec = 2;
    constexpr int kPairs = KW_STEP / kKwVec;

    const int b = blockIdx.x;
    const int kh = blockIdx.y;
    const int channel_base = blockIdx.z * CHANNEL_TILE;
    const int src_h = (kh < modes1) ? kh : (height - modes1 + (kh - modes1));
    const int tid = threadIdx.x;

    __shared__ float2 tile[CHANNEL_TILE][KW_STEP];

    const int load_channel = tid / kPairs;
    const int load_pair = tid % kPairs;
    const int store_pair = tid / CHANNEL_TILE;
    const int store_channel = tid % CHANNEL_TILE;

    for (int kw_base = 0; kw_base < modes2; kw_base += KW_STEP) {
        if (load_channel < CHANNEL_TILE) {
            const int c = channel_base + load_channel;
            const int kw0 = kw_base + load_pair * kKwVec;
            float2 val0 = make_float2(0.0f, 0.0f);
            float2 val1 = make_float2(0.0f, 0.0f);
            if (c < channels) {
                if (kw0 < modes2) {
                    const int64_t full_offset0 =
                        (((static_cast<int64_t>(b) * channels + c) * height + src_h) * width_half) + kw0;
                    val0 = full[full_offset0];
                }
                if ((kw0 + 1) < modes2) {
                    const int64_t full_offset1 =
                        (((static_cast<int64_t>(b) * channels + c) * height + src_h) * width_half) + (kw0 + 1);
                    val1 = full[full_offset1];
                }
            }
            tile[load_channel][load_pair * kKwVec + 0] = val0;
            tile[load_channel][load_pair * kKwVec + 1] = val1;
        }
        __syncthreads();

        if (store_pair < kPairs) {
            const int c = channel_base + store_channel;
            if (c < channels) {
                const int kw0 = kw_base + store_pair * kKwVec;
                if (kw0 < modes2) {
                    const int p0 = kh * modes2 + kw0;
                    const int64_t out_offset0 = ((static_cast<int64_t>(p0) * batch + b) * channels) + c;
                    packed[out_offset0] = tile[store_channel][store_pair * kKwVec + 0];
                }
                if ((kw0 + 1) < modes2) {
                    const int p1 = kh * modes2 + (kw0 + 1);
                    const int64_t out_offset1 = ((static_cast<int64_t>(p1) * batch + b) * channels) + c;
                    packed[out_offset1] = tile[store_channel][store_pair * kKwVec + 1];
                }
            }
        }
        __syncthreads();
    }
}

template <int WIDTH_TILE>
__global__ void scatter_low_modes_batched_zero_full_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ full,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int w = blockIdx.x * WIDTH_TILE + threadIdx.x;
    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int c = blockIdx.z;
    if (w >= width_half) {
        return;
    }

    float2 out = make_float2(0.0f, 0.0f);
    const bool low_h = (h < modes1) || (h >= (height - modes1));
    if (low_h && w < modes2) {
        const int kh_packed = (h < modes1) ? h : (modes1 + (h - (height - modes1)));
        const int p = kh_packed * modes2 + w;
        const int64_t y_offset = ((static_cast<int64_t>(p) * batch + b) * channels) + c;
        out = y_modes[y_offset];
    }

    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + h) * width_half) + w;
    full[full_offset] = out;
}

template <int CHANNEL_TILE, int WIDTH_TILE>
__global__ void scatter_low_modes_batched_zero_mode_slab_tiled_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ full,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    __shared__ float2 tile[CHANNEL_TILE][WIDTH_TILE + 1];
    const int load_c_local = threadIdx.x % CHANNEL_TILE;
    const int load_w = threadIdx.x / CHANNEL_TILE;
    const int load_c = blockIdx.x * CHANNEL_TILE + load_c_local;
    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const bool low_h = (h < modes1) || (h >= (height - modes1));
    float2 value = make_float2(0.0f, 0.0f);
    if (low_h && load_w < modes2 && load_c < channels) {
        const int kh_packed = (h < modes1) ? h : (modes1 + (h - (height - modes1)));
        const int p = kh_packed * modes2 + load_w;
        const int64_t y_offset = ((static_cast<int64_t>(p) * batch + b) * channels) + load_c;
        value = y_modes[y_offset];
    }
    tile[load_c_local][load_w] = value;
    __syncthreads();

    const int store_c_local = threadIdx.x / WIDTH_TILE;
    const int store_w = threadIdx.x % WIDTH_TILE;
    const int store_c = blockIdx.x * CHANNEL_TILE + store_c_local;
    if (store_c < channels && store_w < modes2) {
        const int64_t full_offset =
            (((static_cast<int64_t>(b) * channels + store_c) * height + h) * width_half) + store_w;
        full[full_offset] = tile[store_c_local][store_w];
    }
}

__global__ void zero_middle_mode_slab_kernel(
    float2* __restrict__ full,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int middle_height = height - 2 * modes1;
    const int64_t total =
        static_cast<int64_t>(batch) * channels * middle_height * modes2;
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= total) {
        return;
    }
    int64_t value = index;
    const int w = static_cast<int>(value % modes2);
    value /= modes2;
    const int middle_h = static_cast<int>(value % middle_height);
    value /= middle_height;
    const int c = static_cast<int>(value % channels);
    const int b = static_cast<int>(value / channels);
    const int h = modes1 + middle_h;
    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + h) * width_half) + w;
    full[full_offset] = make_float2(0.0f, 0.0f);
}

template <int CHANNEL_TILE, int WIDTH_TILE>
__global__ void scatter_low_rows_batched_tiled_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ full,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    __shared__ float2 tile[CHANNEL_TILE][WIDTH_TILE + 1];
    const int load_c_local = threadIdx.x % CHANNEL_TILE;
    const int load_w = threadIdx.x / CHANNEL_TILE;
    const int load_c = blockIdx.x * CHANNEL_TILE + load_c_local;
    const int packed_row = blockIdx.y;
    const int b = packed_row / (2 * modes1);
    const int kh_packed = packed_row % (2 * modes1);

    float2 value = make_float2(0.0f, 0.0f);
    if (load_w < modes2 && load_c < channels) {
        const int p = kh_packed * modes2 + load_w;
        const int64_t y_offset = ((static_cast<int64_t>(p) * batch + b) * channels) + load_c;
        value = y_modes[y_offset];
    }
    tile[load_c_local][load_w] = value;
    __syncthreads();

    const int store_c_local = threadIdx.x / WIDTH_TILE;
    const int store_w = threadIdx.x % WIDTH_TILE;
    const int store_c = blockIdx.x * CHANNEL_TILE + store_c_local;
    if (store_c < channels && store_w < modes2) {
        const int h =
            (kh_packed < modes1)
                ? kh_packed
                : (height - modes1 + (kh_packed - modes1));
        const int64_t full_offset =
            (((static_cast<int64_t>(b) * channels + store_c) * height + h) * width_half) + store_w;
        full[full_offset] = tile[store_c_local][store_w];
    }
}

template <int WIDTH_TILE>
__global__ void scatter_low_modes_cb_zero_full_kernel(
    const float2* __restrict__ y_modes_cb,
    float2* __restrict__ full,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int w = blockIdx.x * WIDTH_TILE + threadIdx.x;
    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int c = blockIdx.z;
    if (w >= width_half) {
        return;
    }

    float2 out = make_float2(0.0f, 0.0f);
    const bool low_h = (h < modes1) || (h >= (height - modes1));
    if (low_h && w < modes2) {
        const int kh_packed = (h < modes1) ? h : (modes1 + (h - (height - modes1)));
        const int p = kh_packed * modes2 + w;
        const int64_t y_offset = (static_cast<int64_t>(p) * channels + c) * batch + b;
        out = y_modes_cb[y_offset];
    }

    const int64_t full_offset =
        (((static_cast<int64_t>(b) * channels + c) * height + h) * width_half) + w;
    full[full_offset] = out;
}

__global__ void idft_height_kernel(
    const float2* __restrict__ y_modes,
    const float2* __restrict__ inv_h,
    float2* __restrict__ z,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2) {
    const int packed_kh = 2 * modes1;
    const int64_t total = static_cast<int64_t>(batch) * out_channels * height * modes2;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int kw = t % modes2;
    t /= modes2;
    const int h = t % height;
    t /= height;
    const int out_c = t % out_channels;
    const int b = static_cast<int>(t / out_channels);

    float2 acc = make_float2(0.0f, 0.0f);
    for (int kh = 0; kh < packed_kh; ++kh) {
        const int p = kh * modes2 + kw;
        const float2 y = y_modes[(static_cast<int64_t>(p) * batch + b) * out_channels + out_c];
        const float2 basis = inv_h[static_cast<int64_t>(kh) * height + h];
        acc.x += y.x * basis.x - y.y * basis.y;
        acc.y += y.x * basis.y + y.y * basis.x;
    }

    z[idx] = acc;
}

__global__ void idft_width_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    int modes2,
    float norm) {
    const int64_t total = static_cast<int64_t>(batch) * out_channels * height * width;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }

    int64_t t = idx;
    const int w = t % width;
    t /= width;
    const int h = t % height;
    t /= height;
    const int out_c = t % out_channels;
    const int b = static_cast<int>(t / out_channels);

    float acc = 0.0f;
    const int64_t z_base = ((static_cast<int64_t>(b) * out_channels + out_c) * height + h) * modes2;
    for (int kw = 0; kw < modes2; ++kw) {
        const float2 val = z[z_base + kw];
        const int64_t basis_offset = static_cast<int64_t>(kw) * width + w;
        acc += val.x * inv_w_real[basis_offset] + val.y * inv_w_imag[basis_offset];
    }

    out[idx] = acc * norm;
}

template <int TILE_H, int TILE_OC>
__global__ void idft_height_tiled_kernel(
    const float2* __restrict__ y_modes,
    const float2* __restrict__ inv_h,
    float2* __restrict__ z,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2) {
    const int h = blockIdx.x * TILE_H + threadIdx.x;
    const int oc = blockIdx.y * TILE_OC + threadIdx.y;
    const int bkw = blockIdx.z;
    const int b = bkw / modes2;
    const int kw = bkw % modes2;
    const int packed_kh = 2 * modes1;

    __shared__ float2 basis_sh[TILE_H];
    __shared__ float2 y_sh[TILE_OC];

    float2 acc = make_float2(0.0f, 0.0f);
    for (int kh = 0; kh < packed_kh; ++kh) {
        const int p = kh * modes2 + kw;
        if (threadIdx.y == 0 && h < height) {
            basis_sh[threadIdx.x] = inv_h[static_cast<int64_t>(kh) * height + h];
        }
        if (threadIdx.x == 0 && oc < out_channels) {
            y_sh[threadIdx.y] = y_modes[(static_cast<int64_t>(p) * batch + b) * out_channels + oc];
        }
        __syncthreads();

        if (h < height && oc < out_channels) {
            const float2 basis = basis_sh[threadIdx.x];
            const float2 yv = y_sh[threadIdx.y];
            acc.x += yv.x * basis.x - yv.y * basis.y;
            acc.y += yv.x * basis.y + yv.y * basis.x;
        }
        __syncthreads();
    }

    if (h < height && oc < out_channels) {
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + kw;
        z[out_offset] = acc;
    }
}

__global__ void pruned_ifft_height_shared_dif_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ z,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2,
    int log_height) {
    extern __shared__ float2 spec[];

    const int row = blockIdx.x;
    const int total_rows = batch * out_channels * modes2;
    if (row >= total_rows) {
        return;
    }

    const int kw = row % modes2;
    const int tmp = row / modes2;
    const int oc = tmp % out_channels;
    const int b = tmp / out_channels;
    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < height; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    for (int kh = threadIdx.x; kh < modes1; kh += threads) {
        const int p_lo = kh * modes2 + kw;
        spec[kh] = y_modes[(static_cast<int64_t>(p_lo) * batch + b) * out_channels + oc];

        const int p_hi = (modes1 + kh) * modes2 + kw;
        const int hi_idx = height - modes1 + kh;
        spec[hi_idx] = y_modes[(static_cast<int64_t>(p_hi) * batch + b) * out_channels + oc];
    }
    __syncthreads();

    for (int m = height; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int butterflies = height >> 1;
        for (int idx = threadIdx.x; idx < butterflies; idx += threads) {
            const int group = idx / half;
            const int j = idx - group * half;
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            if ((u.x == 0.0f && u.y == 0.0f) && (v.x == 0.0f && v.y == 0.0f)) {
                continue;
            }

            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    for (int h = threadIdx.x; h < height; h += threads) {
        const int br = reverse_bits_pow2(h, log_height);
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + kw;
        z[out_offset] = spec[br];
    }
}

__global__ void pruned_ifft_height_shared_dif_profiled_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ z,
    unsigned long long* __restrict__ profile_cycles,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2,
    int log_height) {
    extern __shared__ float2 spec[];

    const int row = blockIdx.x;
    const int total_rows = batch * out_channels * modes2;
    if (row >= total_rows) {
        return;
    }

    const int kw = row % modes2;
    const int tmp = row / modes2;
    const int oc = tmp % out_channels;
    const int b = tmp / out_channels;
    const int threads = blockDim.x;
    const int stage_count = log_height;

    unsigned long long t0 = 0;
    unsigned long long t1 = 0;
    unsigned long long t2 = 0;
    unsigned long long t3 = 0;
    unsigned long long t4 = 0;

    if (threadIdx.x == 0) {
        t0 = clock64();
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < height; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        t1 = clock64();
    }
    __syncthreads();

    for (int kh = threadIdx.x; kh < modes1; kh += threads) {
        const int p_lo = kh * modes2 + kw;
        spec[kh] = y_modes[(static_cast<int64_t>(p_lo) * batch + b) * out_channels + oc];

        const int p_hi = (modes1 + kh) * modes2 + kw;
        const int hi_idx = height - modes1 + kh;
        spec[hi_idx] = y_modes[(static_cast<int64_t>(p_hi) * batch + b) * out_channels + oc];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        t2 = clock64();
    }
    __syncthreads();

    unsigned long long stage_cycles = 0;
    for (int m = height; m >= 2; m >>= 1) {
        unsigned long long stage_start = 0;
        if (threadIdx.x == 0) {
            stage_start = clock64();
        }
        __syncthreads();

        const int half = m >> 1;
        const int butterflies = height >> 1;
        for (int idx = threadIdx.x; idx < butterflies; idx += threads) {
            const int group = idx / half;
            const int j = idx - group * half;
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            if ((u.x == 0.0f && u.y == 0.0f) && (v.x == 0.0f && v.y == 0.0f)) {
                continue;
            }

            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            stage_cycles += clock64() - stage_start;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        t3 = clock64();
    }
    __syncthreads();

    for (int h = threadIdx.x; h < height; h += threads) {
        const int br = reverse_bits_pow2(h, log_height);
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + kw;
        z[out_offset] = spec[br];
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        t4 = clock64();
        const int64_t base = static_cast<int64_t>(row) * kPrunedIfftHeightProfileSlots;
        profile_cycles[base + 0] = t1 - t0;
        profile_cycles[base + 1] = t2 - t1;
        profile_cycles[base + 2] = stage_cycles;
        profile_cycles[base + 3] = t4 - t3;
    }
}

__global__ void pruned_ifft_height_active_frontier_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ z,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2,
    int log_height) {
    extern __shared__ float2 spec[];

    const int row = blockIdx.x;
    const int total_rows = batch * out_channels * modes2;
    if (row >= total_rows) {
        return;
    }

    const int kw = row % modes2;
    const int tmp = row / modes2;
    const int oc = tmp % out_channels;
    const int b = tmp / out_channels;
    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < height; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    for (int kh = threadIdx.x; kh < modes1; kh += threads) {
        const int p_lo = kh * modes2 + kw;
        spec[kh] = y_modes[(static_cast<int64_t>(p_lo) * batch + b) * out_channels + oc];

        const int p_hi = (modes1 + kh) * modes2 + kw;
        const int hi_idx = height - modes1 + kh;
        spec[hi_idx] = y_modes[(static_cast<int64_t>(p_hi) * batch + b) * out_channels + oc];
    }
    __syncthreads();

    for (int m = height; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int groups = height / m;
        const int frontier = (modes1 < half) ? modes1 : half;
        const bool full_half = (frontier == half) || (2 * frontier >= half);
        const int active_per_group = full_half ? half : (2 * frontier);
        const int total_active = groups * active_per_group;

        for (int active_idx = threadIdx.x; active_idx < total_active; active_idx += threads) {
            int group = 0;
            int j = 0;
            if (full_half) {
                group = active_idx / half;
                j = active_idx - group * half;
            } else {
                group = active_idx / active_per_group;
                const int local = active_idx - group * active_per_group;
                j = (local < frontier) ? local : (half - frontier + (local - frontier));
            }
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    for (int h = threadIdx.x; h < height; h += threads) {
        const int br = reverse_bits_pow2(h, log_height);
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + kw;
        z[out_offset] = spec[br];
    }
}

__global__ void pruned_ifft_height_split_frontier_highk_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ z,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2,
    int log_height) {
    extern __shared__ float2 spec[];

    const int row = blockIdx.x;
    const int total_rows = batch * out_channels * modes2;
    if (row >= total_rows) {
        return;
    }

    const int kw = row % modes2;
    const int tmp = row / modes2;
    const int oc = tmp % out_channels;
    const int b = tmp / out_channels;
    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < height; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    for (int kh = threadIdx.x; kh < modes1; kh += threads) {
        const int p_lo = kh * modes2 + kw;
        spec[kh] = y_modes[(static_cast<int64_t>(p_lo) * batch + b) * out_channels + oc];

        const int p_hi = (modes1 + kh) * modes2 + kw;
        const int hi_idx = height - modes1 + kh;
        spec[hi_idx] = y_modes[(static_cast<int64_t>(p_hi) * batch + b) * out_channels + oc];
    }
    __syncthreads();

    for (int m = height; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int groups = height / m;
        const int frontier = (modes1 < half) ? modes1 : half;
        const bool full_half = (frontier == half) || (2 * frontier >= half);
        const int active_per_group = full_half ? half : (2 * frontier);
        const int total_active = groups * active_per_group;
        for (int active_idx = threadIdx.x; active_idx < total_active; active_idx += threads) {
            int group = 0;
            int j = 0;
            if (full_half) {
                group = active_idx / half;
                j = active_idx - group * half;
            } else {
                group = active_idx / active_per_group;
                const int local = active_idx - group * active_per_group;
                j = (local < frontier) ? local : (half - frontier + (local - frontier));
            }
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            if ((u.x == 0.0f && u.y == 0.0f) && (v.x == 0.0f && v.y == 0.0f)) {
                continue;
            }

            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    for (int h = threadIdx.x; h < height; h += threads) {
        const int br = reverse_bits_pow2(h, log_height);
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + kw;
        z[out_offset] = spec[br];
    }
}

__global__ void fused_pruned_ifft2_skip_kernel(
    const float2* __restrict__ y_modes,
    const float* __restrict__ skip_out,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    int modes1,
    int modes2,
    int log_height,
    int log_width,
    float norm,
    bool apply_gelu) {
    extern __shared__ float2 shmem[];
    float2* zbuf = shmem;
    float2* spec = zbuf + static_cast<int64_t>(modes2) * height;

    const int row = blockIdx.x;
    const int total_rows = batch * out_channels;
    if (row >= total_rows) {
        return;
    }

    const int oc = row % out_channels;
    const int b = row / out_channels;
    const int threads = blockDim.x;
    const int max_len = (height > width) ? height : width;

    for (int kw = 0; kw < modes2; ++kw) {
        for (int idx = threadIdx.x; idx < height; idx += threads) {
            spec[idx] = make_float2(0.0f, 0.0f);
        }
        __syncthreads();

        for (int kh = threadIdx.x; kh < modes1; kh += threads) {
            const int p_lo = kh * modes2 + kw;
            spec[kh] = y_modes[(static_cast<int64_t>(p_lo) * batch + b) * out_channels + oc];

            const int p_hi = (modes1 + kh) * modes2 + kw;
            const int hi_idx = height - modes1 + kh;
            spec[hi_idx] = y_modes[(static_cast<int64_t>(p_hi) * batch + b) * out_channels + oc];
        }
        __syncthreads();

        for (int m = height; m >= 2; m >>= 1) {
            const int half = m >> 1;
            const int groups = height / m;
            const int frontier = (modes1 < half) ? modes1 : half;
            const int active_per_group = (frontier == half) ? half : (2 * frontier);
            const int total_active = groups * active_per_group;

            for (int active_idx = threadIdx.x; active_idx < total_active; active_idx += threads) {
                int group = 0;
                int j = 0;
                if (frontier == half) {
                    group = active_idx / half;
                    j = active_idx - group * half;
                } else {
                    group = active_idx / active_per_group;
                    const int local = active_idx - group * active_per_group;
                    j = (local < frontier) ? local : (half - frontier + (local - frontier));
                }
                const int base = group * m;
                const int i0 = base + j;
                const int i1 = i0 + half;

                const float2 u = spec[i0];
                const float2 v = spec[i1];
                const float2 sum = make_float2(u.x + v.x, u.y + v.y);
                const float2 diff = make_float2(u.x - v.x, u.y - v.y);

                float sin_theta = 0.0f;
                float cos_theta = 1.0f;
                sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
                const float2 twiddled = make_float2(
                    diff.x * cos_theta - diff.y * sin_theta,
                    diff.x * sin_theta + diff.y * cos_theta);

                spec[i0] = sum;
                spec[i1] = twiddled;
            }
            __syncthreads();
        }

        for (int h = threadIdx.x; h < height; h += threads) {
            zbuf[kw * height + h] = spec[reverse_bits_pow2(h, log_height)];
        }
        __syncthreads();
    }

    for (int h = 0; h < height; ++h) {
        for (int idx = threadIdx.x; idx < max_len; idx += threads) {
            if (idx < width) {
                spec[idx] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();

        for (int kw = threadIdx.x; kw < modes2; kw += threads) {
            const float2 value = zbuf[kw * height + h];
            if (kw == 0) {
                spec[0] = value;
            } else if ((kw << 1) == width) {
                spec[kw] = make_float2(value.x, 0.0f);
            } else {
                spec[kw] = value;
                spec[width - kw] = make_float2(value.x, -value.y);
            }
        }
        __syncthreads();

        for (int m = width; m >= 2; m >>= 1) {
            const int half = m >> 1;
            const int butterflies = width >> 1;
            for (int idx = threadIdx.x; idx < butterflies; idx += threads) {
                const int group = idx / half;
                const int j = idx - group * half;
                const int base = group * m;
                const int i0 = base + j;
                const int i1 = i0 + half;

                const float2 u = spec[i0];
                const float2 v = spec[i1];
                if ((u.x == 0.0f && u.y == 0.0f) && (v.x == 0.0f && v.y == 0.0f)) {
                    continue;
                }
                const float2 sum = make_float2(u.x + v.x, u.y + v.y);
                const float2 diff = make_float2(u.x - v.x, u.y - v.y);

                float sin_theta = 0.0f;
                float cos_theta = 1.0f;
                sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
                const float2 twiddled = make_float2(
                    diff.x * cos_theta - diff.y * sin_theta,
                    diff.x * sin_theta + diff.y * cos_theta);

                spec[i0] = sum;
                spec[i1] = twiddled;
            }
            __syncthreads();
        }

        const int64_t out_base = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width;
        for (int w = threadIdx.x; w < width; w += threads) {
            float value = spec[reverse_bits_pow2(w, log_width)].x * norm + skip_out[out_base + w];
            if (apply_gelu) {
                value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
            }
            out[out_base + w] = value;
        }
        __syncthreads();
    }
}

__global__ void split_quad_pruned_ifft_height_kernel(
    const float2* __restrict__ y_modes,
    float2* __restrict__ z_out,
    int batch,
    int channels,
    int height,
    int modes1,
    int modes2,
    int log_half_height) {
    extern __shared__ float2 spec[];

    const int half_height = height >> 1;
    const int row = blockIdx.x;
    const int total_rows = batch * channels * modes2 * 4;
    if (row >= total_rows) {
        return;
    }

    const int parity = row % 4;
    const int tmp0 = row / 4;
    const int kw = tmp0 % modes2;
    const int tmp1 = tmp0 / modes2;
    const int oc = tmp1 % channels;
    const int b = tmp1 / channels;
    const int ph = parity >> 1;
    const int pw = parity & 1;
    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < half_height; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const float angle_w = 6.28318530717958647692f * static_cast<float>(pw * kw) / static_cast<float>(height);
    float sin_w = 0.0f;
    float cos_w = 1.0f;
    sincosf(angle_w, &sin_w, &cos_w);

    for (int kh = threadIdx.x; kh < modes1; kh += threads) {
        const int p_lo = kh * modes2 + kw;
        const float2 lo = y_modes[(static_cast<int64_t>(p_lo) * batch + b) * channels + oc];
        const float angle_h_lo = 6.28318530717958647692f * static_cast<float>(ph * kh) / static_cast<float>(height);
        float sin_h_lo = 0.0f;
        float cos_h_lo = 1.0f;
        sincosf(angle_h_lo, &sin_h_lo, &cos_h_lo);
        const float2 phase_lo = make_float2(
            cos_h_lo * cos_w - sin_h_lo * sin_w,
            sin_h_lo * cos_w + cos_h_lo * sin_w);
        spec[kh] = make_float2(
            lo.x * phase_lo.x - lo.y * phase_lo.y,
            lo.x * phase_lo.y + lo.y * phase_lo.x);

        const int p_hi = (modes1 + kh) * modes2 + kw;
        const float2 hi = y_modes[(static_cast<int64_t>(p_hi) * batch + b) * channels + oc];
        const int hi_freq = height - modes1 + kh;
        const int hi_idx = half_height - modes1 + kh;
        const float angle_h_hi = 6.28318530717958647692f * static_cast<float>(ph * hi_freq) / static_cast<float>(height);
        float sin_h_hi = 0.0f;
        float cos_h_hi = 1.0f;
        sincosf(angle_h_hi, &sin_h_hi, &cos_h_hi);
        const float2 phase_hi = make_float2(
            cos_h_hi * cos_w - sin_h_hi * sin_w,
            sin_h_hi * cos_w + cos_h_hi * sin_w);
        spec[hi_idx] = make_float2(
            hi.x * phase_hi.x - hi.y * phase_hi.y,
            hi.x * phase_hi.y + hi.y * phase_hi.x);
    }
    __syncthreads();

    for (int m = half_height; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int groups = half_height / m;
        const int frontier = (modes1 < half) ? modes1 : half;
        const bool full_half = (frontier == half) || (2 * frontier >= half);
        const int active_per_group = full_half ? half : (2 * frontier);
        const int total_active = groups * active_per_group;

        for (int active_idx = threadIdx.x; active_idx < total_active; active_idx += threads) {
            int group = 0;
            int j = 0;
            if (full_half) {
                group = active_idx / half;
                j = active_idx - group * half;
            } else {
                group = active_idx / active_per_group;
                const int local = active_idx - group * active_per_group;
                j = (local < frontier) ? local : (half - frontier + (local - frontier));
            }
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    for (int h = threadIdx.x; h < half_height; h += threads) {
        const int br = reverse_bits_pow2(h, log_half_height);
        const int64_t out_offset =
            ((((static_cast<int64_t>(b) * channels + oc) * 4 + parity) * half_height + h) * modes2) + kw;
        z_out[out_offset] = spec[br];
    }
}

__global__ void split_quad_pruned_irfft_width_skip_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ skip_out,
    float* __restrict__ out,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    int log_half_width,
    float norm,
    bool apply_gelu) {
    extern __shared__ float2 spec[];
    const int half_height = height >> 1;
    const int half_width = width >> 1;
    const int row = blockIdx.x;
    const int total_rows = batch * channels * half_height * 4;
    if (row >= total_rows) {
        return;
    }

    const int parity = row % 4;
    const int tmp0 = row / 4;
    const int h = tmp0 % half_height;
    const int tmp1 = tmp0 / half_height;
    const int oc = tmp1 % channels;
    const int b = tmp1 / channels;
    const int ph = parity >> 1;
    const int pw = parity & 1;
    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < half_width; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int64_t z_base =
        ((((static_cast<int64_t>(b) * channels + oc) * 4 + parity) * half_height + h) * modes2);
    for (int kw = threadIdx.x; kw < modes2; kw += threads) {
        const float2 value = z[z_base + kw];
        if (kw == 0) {
            spec[0] = value;
        } else if ((kw << 1) == half_width) {
            spec[kw] = make_float2(value.x, 0.0f);
        } else {
            spec[kw] = value;
            spec[half_width - kw] = make_float2(value.x, -value.y);
        }
    }
    __syncthreads();

    for (int m = half_width; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int groups = half_width / m;
        const int frontier = (modes2 < half) ? modes2 : half;
        const bool full_half = (frontier == half) || (2 * frontier >= half);
        const int active_per_group = full_half ? half : (2 * frontier);
        const int total_active = groups * active_per_group;

        for (int active_idx = threadIdx.x; active_idx < total_active; active_idx += threads) {
            int group = 0;
            int j = 0;
            if (full_half) {
                group = active_idx / half;
                j = active_idx - group * half;
            } else {
                group = active_idx / active_per_group;
                const int local = active_idx - group * active_per_group;
                j = (local < frontier) ? local : (half - frontier + (local - frontier));
            }
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    const int out_h = (h << 1) + ph;
    const int64_t out_base = ((static_cast<int64_t>(b) * channels + oc) * height + out_h) * width;
    for (int w = threadIdx.x; w < half_width; w += threads) {
        const int br = reverse_bits_pow2(w, log_half_width);
        float value = spec[br].x * norm + skip_out[out_base + ((w << 1) + pw)];
        if (apply_gelu) {
            value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
        }
        out[out_base + ((w << 1) + pw)] = value;
    }
}

void launch_split_quad_pruned_ifft_height(
    torch::Tensor y_modes,
    torch::Tensor z_out,
    int batch,
    int channels,
    int height,
    int modes1,
    int modes2,
    cudaStream_t stream) {
    TORCH_CHECK(height >= 64 && (height & (height - 1)) == 0, "split-quad pruned inverse requires power-of-two height >= 64.");
    const int half_height = height >> 1;
    const int rows = batch * channels * modes2 * 4;
    const dim3 grid(rows);
    int threads = 256;
    if (half_height <= 64) {
        threads = 64;
    } else if (half_height <= 128) {
        threads = 128;
    }
    const size_t shared_bytes = static_cast<size_t>(half_height) * sizeof(float2);
    const int log_half_height = __builtin_ctz(half_height);
    split_quad_pruned_ifft_height_kernel<<<grid, threads, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_out.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2,
        log_half_height);
    CUDA_CHECK(cudaGetLastError());
}

void launch_split_quad_pruned_irfft_width_skip_epilogue(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    cudaStream_t stream) {
    TORCH_CHECK(width >= 64 && (width & (width - 1)) == 0, "split-quad pruned inverse requires power-of-two width >= 64.");
    const int half_width = width >> 1;
    const int half_height = height >> 1;
    const int rows = batch * channels * half_height * 4;
    const dim3 grid(rows);
    int threads = 256;
    if (half_width <= 64) {
        threads = 32;
    } else if (half_width <= 128) {
        threads = 64;
    } else if (half_width <= 256) {
        threads = 128;
    }
    const size_t shared_bytes = static_cast<size_t>(half_width) * sizeof(float2);
    const int log_half_width = __builtin_ctz(half_width);
    split_quad_pruned_irfft_width_skip_kernel<<<grid, threads, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        skip_out.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        channels,
        height,
        width,
        modes2,
        log_half_width,
        1.0f / static_cast<float>(height * width),
        apply_gelu);
    CUDA_CHECK(cudaGetLastError());
}

int get_max_optin_shared_memory_bytes(int device_idx) {
    int bytes = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, device_idx));
    return bytes;
}

bool experimental_pruned_z_fusion_enabled() {
    const char* value = std::getenv("FNO_ENABLE_EXPERIMENTAL_PRUNED_Z_FUSION");
    return value != nullptr && value[0] == '1';
}

template <int TILE_W>
__global__ void idft_width_tiled_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    int modes2,
    float norm) {
    const int row = static_cast<int>(blockIdx.y + static_cast<unsigned int>(blockIdx.z) * gridDim.y);
    const int w = blockIdx.x * TILE_W + threadIdx.x;
    const int total_rows = batch * out_channels * height;
    if (row >= total_rows) {
        return;
    }
    const int b = row / (out_channels * height);
    const int rem = row % (out_channels * height);
    const int oc = rem / height;
    const int h = rem % height;

    __shared__ float2 z_sh[64];
    if (threadIdx.x < modes2) {
        const int64_t z_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + threadIdx.x;
        z_sh[threadIdx.x] = z[z_offset];
    }
    __syncthreads();

    if (w < width) {
        float acc = 0.0f;
        for (int kw = 0; kw < modes2; ++kw) {
            const float2 zv = z_sh[kw];
            const int64_t basis_offset = static_cast<int64_t>(kw) * width + w;
            acc += zv.x * inv_w_real[basis_offset] + zv.y * inv_w_imag[basis_offset];
        }
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        out[out_offset] = acc * norm;
    }
}

__global__ void pruned_irfft_width_shared_dif_skip_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ skip_out,
    float* __restrict__ out,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    int log_width,
    float norm,
    bool apply_gelu) {
    extern __shared__ float2 spec[];
    const int row = blockIdx.x;
    const int total_rows = batch * channels * height;
    if (row >= total_rows) {
        return;
    }

    const int b = row / (channels * height);
    const int rem = row % (channels * height);
    const int oc = rem / height;
    const int h = rem % height;

    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < width; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int64_t z_base = ((static_cast<int64_t>(b) * channels + oc) * height + h) * modes2;
    for (int kw = threadIdx.x; kw < modes2; kw += threads) {
        const float2 value = z[z_base + kw];
        if (kw == 0) {
            spec[0] = value;
            continue;
        }
        if ((kw << 1) == width) {
            spec[kw] = make_float2(value.x, 0.0f);
            continue;
        }
        spec[kw] = value;
        spec[width - kw] = make_float2(value.x, -value.y);
    }
    __syncthreads();

    for (int m = width; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int butterflies = width >> 1;
        for (int idx = threadIdx.x; idx < butterflies; idx += threads) {
            const int group = idx / half;
            const int j = idx - group * half;
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            if ((u.x == 0.0f && u.y == 0.0f) && (v.x == 0.0f && v.y == 0.0f)) {
                continue;
            }

            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    const int64_t out_base = ((static_cast<int64_t>(b) * channels + oc) * height + h) * width;
    for (int w = threadIdx.x; w < width; w += threads) {
        const int br = reverse_bits_pow2(w, log_width);
        float value = spec[br].x * norm + skip_out[out_base + w];
        if (apply_gelu) {
            value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
        }
        out[out_base + w] = value;
    }
}

__global__ void pruned_irfft_width_active_frontier_skip_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ skip_out,
    float* __restrict__ out,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    int log_width,
    float norm,
    bool apply_gelu) {
    extern __shared__ float2 spec[];
    const int row = blockIdx.x;
    const int total_rows = batch * channels * height;
    if (row >= total_rows) {
        return;
    }

    const int b = row / (channels * height);
    const int rem = row % (channels * height);
    const int oc = rem / height;
    const int h = rem % height;
    const int threads = blockDim.x;

    for (int idx = threadIdx.x; idx < width; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    const int64_t z_base = ((static_cast<int64_t>(b) * channels + oc) * height + h) * modes2;
    for (int kw = threadIdx.x; kw < modes2; kw += threads) {
        const float2 value = z[z_base + kw];
        if (kw == 0) {
            spec[0] = value;
        } else if ((kw << 1) == width) {
            spec[kw] = make_float2(value.x, 0.0f);
        } else {
            spec[kw] = value;
            spec[width - kw] = make_float2(value.x, -value.y);
        }
    }
    __syncthreads();

    for (int m = width; m >= 2; m >>= 1) {
        const int half = m >> 1;
        const int groups = width / m;
        const int frontier = (modes2 < half) ? modes2 : half;
        const bool full_half = (frontier == half) || (2 * frontier >= half);
        const int active_per_group = full_half ? half : (2 * frontier);
        const int total_active = groups * active_per_group;

        for (int active_idx = threadIdx.x; active_idx < total_active; active_idx += threads) {
            int group = 0;
            int j = 0;
            if (full_half) {
                group = active_idx / half;
                j = active_idx - group * half;
            } else {
                group = active_idx / active_per_group;
                const int local = active_idx - group * active_per_group;
                j = (local < frontier) ? local : (half - frontier + (local - frontier));
            }
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
    }

    const int64_t out_base = ((static_cast<int64_t>(b) * channels + oc) * height + h) * width;
    for (int w = threadIdx.x; w < width; w += threads) {
        const int br = reverse_bits_pow2(w, log_width);
        float value = spec[br].x * norm + skip_out[out_base + w];
        if (apply_gelu) {
            value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
        }
        out[out_base + w] = value;
    }
}

__global__ void pruned_irfft_width_shared_dif_skip_profiled_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ skip_out,
    float* __restrict__ out,
    unsigned long long* __restrict__ profile_cycles,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    int log_width,
    float norm,
    bool apply_gelu) {
    extern __shared__ float2 spec[];
    const int row = blockIdx.x;
    const int total_rows = batch * channels * height;
    if (row >= total_rows) {
        return;
    }

    const int b = row / (channels * height);
    const int rem = row % (channels * height);
    const int oc = rem / height;
    const int h = rem % height;
    const int threads = blockDim.x;

    unsigned long long t0 = 0;
    unsigned long long t1 = 0;
    unsigned long long t2 = 0;
    unsigned long long t3 = 0;
    unsigned long long t4 = 0;

    if (threadIdx.x == 0) {
        t0 = clock64();
    }
    __syncthreads();

    for (int idx = threadIdx.x; idx < width; idx += threads) {
        spec[idx] = make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        t1 = clock64();
    }
    __syncthreads();

    const int64_t z_base = ((static_cast<int64_t>(b) * channels + oc) * height + h) * modes2;
    for (int kw = threadIdx.x; kw < modes2; kw += threads) {
        const float2 value = z[z_base + kw];
        if (kw == 0) {
            spec[0] = value;
            continue;
        }
        if ((kw << 1) == width) {
            spec[kw] = make_float2(value.x, 0.0f);
            continue;
        }
        spec[kw] = value;
        spec[width - kw] = make_float2(value.x, -value.y);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        t2 = clock64();
    }
    __syncthreads();

    unsigned long long stage_cycles = 0;
    for (int m = width; m >= 2; m >>= 1) {
        unsigned long long stage_start = 0;
        if (threadIdx.x == 0) {
            stage_start = clock64();
        }
        __syncthreads();

        const int half = m >> 1;
        const int butterflies = width >> 1;
        for (int idx = threadIdx.x; idx < butterflies; idx += threads) {
            const int group = idx / half;
            const int j = idx - group * half;
            const int base = group * m;
            const int i0 = base + j;
            const int i1 = i0 + half;

            const float2 u = spec[i0];
            const float2 v = spec[i1];
            if ((u.x == 0.0f && u.y == 0.0f) && (v.x == 0.0f && v.y == 0.0f)) {
                continue;
            }

            const float2 sum = make_float2(u.x + v.x, u.y + v.y);
            const float2 diff = make_float2(u.x - v.x, u.y - v.y);

            float sin_theta = 0.0f;
            float cos_theta = 1.0f;
            sincosf(6.28318530717958647692f * static_cast<float>(j) / static_cast<float>(m), &sin_theta, &cos_theta);
            const float2 twiddled = make_float2(
                diff.x * cos_theta - diff.y * sin_theta,
                diff.x * sin_theta + diff.y * cos_theta);

            spec[i0] = sum;
            spec[i1] = twiddled;
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            stage_cycles += clock64() - stage_start;
        }
        __syncthreads();
    }

    if (threadIdx.x == 0) {
        t3 = clock64();
    }
    __syncthreads();

    const int64_t out_base = ((static_cast<int64_t>(b) * channels + oc) * height + h) * width;
    for (int w = threadIdx.x; w < width; w += threads) {
        const int br = reverse_bits_pow2(w, log_width);
        float value = spec[br].x * norm + skip_out[out_base + w];
        if (apply_gelu) {
            value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
        }
        out[out_base + w] = value;
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        t4 = clock64();
        const int64_t base = static_cast<int64_t>(row) * kPrunedIfftWidthProfileSlots;
        profile_cycles[base + 0] = t1 - t0;
        profile_cycles[base + 1] = t2 - t1;
        profile_cycles[base + 2] = stage_cycles;
        profile_cycles[base + 3] = t4 - t3;
    }
}

template <int TILE_W>
__global__ void idft_width_skip_conv_gelu_tiled_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int row = blockIdx.y;
    const int w = blockIdx.x * TILE_W + threadIdx.x;
    const int b = row / (out_channels * height);
    const int rem = row % (out_channels * height);
    const int oc = rem / height;
    const int h = rem % height;

    __shared__ float2 z_sh[64];
    __shared__ float skip_w_sh[kMaxInChannels];

    if (threadIdx.x < modes2) {
        const int64_t z_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + threadIdx.x;
        z_sh[threadIdx.x] = z[z_offset];
    }
    if (threadIdx.x < in_channels) {
        skip_w_sh[threadIdx.x] = skip_weight[static_cast<int64_t>(oc) * in_channels + threadIdx.x];
    }
    __syncthreads();

    if (w < width) {
        float acc = 0.0f;
        for (int kw = 0; kw < modes2; ++kw) {
            const float2 zv = z_sh[kw];
            const int64_t basis_offset = static_cast<int64_t>(kw) * width + w;
            acc += zv.x * inv_w_real[basis_offset] + zv.y * inv_w_imag[basis_offset];
        }
        acc *= norm;
        if (has_bias) {
            acc += skip_bias[oc];
        }
        for (int ic = 0; ic < in_channels; ++ic) {
            const int64_t x_offset = ((static_cast<int64_t>(b) * in_channels + ic) * height + h) * width + w;
            acc += x[x_offset] * skip_w_sh[ic];
        }
        if (apply_gelu) {
            acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
        }
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        out[out_offset] = acc;
    }
}

template <int TILE_W, int IC, int KW>
__global__ void idft_width_skip_conv_gelu_fixed_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int row = blockIdx.y;
    const int w = blockIdx.x * TILE_W + threadIdx.x;
    const int b = row / (out_channels * height);
    const int rem = row % (out_channels * height);
    const int oc = rem / height;
    const int h = rem % height;

    __shared__ float2 z_sh[KW];
    __shared__ float skip_w_sh[IC];

    if (threadIdx.x < KW) {
        const int64_t z_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * KW + threadIdx.x;
        z_sh[threadIdx.x] = z[z_offset];
    }
    if (threadIdx.x < IC) {
        skip_w_sh[threadIdx.x] = skip_weight[static_cast<int64_t>(oc) * IC + threadIdx.x];
    }
    __syncthreads();

    if (w < width) {
        float acc = 0.0f;
        #pragma unroll
        for (int kw = 0; kw < KW; ++kw) {
            const float2 zv = z_sh[kw];
            const int64_t basis_offset = static_cast<int64_t>(kw) * width + w;
            acc += zv.x * inv_w_real[basis_offset] + zv.y * inv_w_imag[basis_offset];
        }
        acc *= norm;
        if (has_bias) {
            acc += skip_bias[oc];
        }

        const int64_t x_row_base =
            static_cast<int64_t>(b) * IC * height * width + static_cast<int64_t>(h) * width + w;
        const int64_t x_plane_stride = static_cast<int64_t>(height) * width;
        #pragma unroll
        for (int ic = 0; ic < IC; ++ic) {
            acc += x[x_row_base + static_cast<int64_t>(ic) * x_plane_stride] * skip_w_sh[ic];
        }
        if (apply_gelu) {
            acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
        }
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        out[out_offset] = acc;
    }
}

template <int TILE_THREADS, int VEC, int IC, int KW>
__global__ void idft_width_skip_conv_gelu_wvec_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int row = blockIdx.y;
    const int tx = threadIdx.x;
    const int w_base = blockIdx.x * (TILE_THREADS * VEC) + tx * VEC;
    const int b = row / (out_channels * height);
    const int rem = row % (out_channels * height);
    const int oc = rem / height;
    const int h = rem % height;

    __shared__ float2 z_sh[KW];
    __shared__ float skip_w_sh[IC];

    if (tx < KW) {
        const int64_t z_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * KW + tx;
        z_sh[tx] = z[z_offset];
    }
    if (tx < IC) {
        skip_w_sh[tx] = skip_weight[static_cast<int64_t>(oc) * IC + tx];
    }
    __syncthreads();

    float acc[VEC] = {0.0f};
    bool valid[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid[v] = (w_base + v) < width;
    }

    #pragma unroll
    for (int kw = 0; kw < KW; ++kw) {
        const float2 zv = z_sh[kw];
        const int64_t basis_offset = static_cast<int64_t>(kw) * width + w_base;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            if (valid[v]) {
                acc[v] += zv.x * inv_w_real[basis_offset + v] + zv.y * inv_w_imag[basis_offset + v];
            }
        }
    }

    if (has_bias) {
        const float bias = skip_bias[oc];
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            acc[v] = acc[v] * norm + bias;
        }
    } else {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            acc[v] *= norm;
        }
    }

    #pragma unroll
    for (int ic = 0; ic < IC; ++ic) {
        const float wv = skip_w_sh[ic];
        const int64_t x_offset = ((static_cast<int64_t>(b) * IC + ic) * height + h) * width + w_base;
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            if (valid[v]) {
                acc[v] += x[x_offset + v] * wv;
            }
        }
    }

    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        if (!valid[v]) {
            continue;
        }
        float out_val = acc[v];
        if (apply_gelu) {
            out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
        }
        const int64_t out_offset =
            ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
        out[out_offset] = out_val;
    }
}

template <int TILE_THREADS, int VEC, int IC, int KW>
__global__ void idft_width_skip_conv_gelu_wvec_oc_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int row = blockIdx.y;
    const int tx = threadIdx.x;
    const int oc = blockIdx.z;
    const int w_base = blockIdx.x * (TILE_THREADS * VEC) + tx * VEC;
    const int b = row / height;
    const int h = row % height;

    if (oc >= out_channels || b >= batch) {
        return;
    }

    __shared__ float2 z_sh[KW];
    __shared__ float skip_w_sh[IC];

    for (int kw = tx; kw < KW; kw += TILE_THREADS) {
        const int64_t z_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * KW + kw;
        z_sh[kw] = z[z_offset];
    }
    for (int ic = tx; ic < IC; ic += TILE_THREADS) {
        skip_w_sh[ic] = skip_weight[static_cast<int64_t>(oc) * IC + ic];
    }
    __syncthreads();

    float acc[VEC] = {0.0f};
    bool valid[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid[v] = (w_base + v) < width;
    }
    const bool full_vec = (w_base + VEC) <= width;

    #pragma unroll
    for (int kw = 0; kw < KW; ++kw) {
        const float2 zv = z_sh[kw];
        const int64_t basis_offset = static_cast<int64_t>(kw) * width + w_base;
        if (full_vec) {
            const float4 br = *reinterpret_cast<const float4*>(inv_w_real + basis_offset);
            const float4 bi = *reinterpret_cast<const float4*>(inv_w_imag + basis_offset);
            acc[0] += zv.x * br.x + zv.y * bi.x;
            acc[1] += zv.x * br.y + zv.y * bi.y;
            acc[2] += zv.x * br.z + zv.y * bi.z;
            acc[3] += zv.x * br.w + zv.y * bi.w;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (valid[v]) {
                    acc[v] += zv.x * inv_w_real[basis_offset + v] + zv.y * inv_w_imag[basis_offset + v];
                }
            }
        }
    }

    if (has_bias) {
        const float bias = skip_bias[oc];
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            acc[v] = acc[v] * norm + bias;
        }
    } else {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            acc[v] *= norm;
        }
    }

    #pragma unroll
    for (int ic = 0; ic < IC; ++ic) {
        const float wv = skip_w_sh[ic];
        const int64_t x_offset = ((static_cast<int64_t>(b) * IC + ic) * height + h) * width + w_base;
        if (full_vec) {
            const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
            acc[0] += xv.x * wv;
            acc[1] += xv.y * wv;
            acc[2] += xv.z * wv;
            acc[3] += xv.w * wv;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (valid[v]) {
                    acc[v] += x[x_offset + v] * wv;
                }
            }
        }
    }

    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        if (!valid[v]) {
            continue;
        }
        float out_val = acc[v];
        if (apply_gelu) {
            out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
        }
        const int64_t out_offset =
            ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
        out[out_offset] = out_val;
    }
}

template <int TILE_W, int TILE_OC>
__global__ void idft_width_skip_conv_gelu_oc_tiled_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int threads_per_block = TILE_W * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w = blockIdx.x * TILE_W + tx;

    __shared__ float2 z_sh[TILE_OC][kMaxModes2];
    __shared__ float skip_w_sh[TILE_OC][kMaxInChannels];
    __shared__ float x_sh[kMaxInChannels][TILE_W];

    for (int load_idx = tid; load_idx < TILE_OC * modes2; load_idx += threads_per_block) {
        const int oc_local = load_idx / modes2;
        const int kw = load_idx % modes2;
        if (oc_base + oc_local < out_channels) {
            const int64_t z_offset =
                ((static_cast<int64_t>(b) * out_channels + (oc_base + oc_local)) * height + h) * modes2 + kw;
            z_sh[oc_local][kw] = z[z_offset];
        }
    }

    for (int load_idx = tid; load_idx < TILE_OC * in_channels; load_idx += threads_per_block) {
        const int oc_local = load_idx / in_channels;
        const int ic = load_idx % in_channels;
        if (oc_base + oc_local < out_channels) {
            skip_w_sh[oc_local][ic] = skip_weight[static_cast<int64_t>(oc_base + oc_local) * in_channels + ic];
        }
    }

    for (int load_idx = tid; load_idx < in_channels * TILE_W; load_idx += threads_per_block) {
        const int ic = load_idx / TILE_W;
        const int wx = load_idx % TILE_W;
        const int global_w = blockIdx.x * TILE_W + wx;
        if (global_w < width) {
            const int64_t x_offset = ((static_cast<int64_t>(b) * in_channels + ic) * height + h) * width + global_w;
            x_sh[ic][wx] = x[x_offset];
        } else {
            x_sh[ic][wx] = 0.0f;
        }
    }
    __syncthreads();

    if (oc < out_channels && w < width) {
        float acc = 0.0f;
        for (int kw = 0; kw < modes2; ++kw) {
            const float2 zv = z_sh[ty][kw];
            const int64_t basis_offset = static_cast<int64_t>(kw) * width + w;
            acc += zv.x * inv_w_real[basis_offset] + zv.y * inv_w_imag[basis_offset];
        }
        acc *= norm;
        if (has_bias) {
            acc += skip_bias[oc];
        }
        #pragma unroll 8
        for (int ic = 0; ic < in_channels; ++ic) {
            acc += x_sh[ic][tx] * skip_w_sh[ty][ic];
        }
        if (apply_gelu) {
            acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
        }
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        out[out_offset] = acc;
    }
}

template <int TILE_THREADS, int VEC, int TILE_OC, int IC_CHUNK>
__global__ void idft_width_skip_conv_gelu_bigc_chunked_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_THREADS + tx;
    const int threads_per_block = TILE_THREADS * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float2 z_sh[TILE_OC][kMaxModes2];
    __shared__ float basis_r_sh[kMaxModes2][TILE_W];
    __shared__ float basis_i_sh[kMaxModes2][TILE_W];
    __shared__ float skip_w_sh[TILE_OC][IC_CHUNK];
    __shared__ float x_sh[IC_CHUNK][TILE_W];

    for (int load_idx = tid; load_idx < TILE_OC * modes2; load_idx += threads_per_block) {
        const int oc_local = load_idx / modes2;
        const int kw = load_idx % modes2;
        if (oc_base + oc_local < out_channels) {
            const int64_t z_offset =
                ((static_cast<int64_t>(b) * out_channels + (oc_base + oc_local)) * height + h) * modes2 + kw;
            z_sh[oc_local][kw] = z[z_offset];
        }
    }

    for (int load_idx = tid; load_idx < modes2 * TILE_W; load_idx += threads_per_block) {
        const int kw = load_idx / TILE_W;
        const int wx = load_idx % TILE_W;
        const int global_w = blockIdx.x * TILE_W + wx;
        if (global_w < width) {
            const int64_t basis_offset = static_cast<int64_t>(kw) * width + global_w;
            basis_r_sh[kw][wx] = inv_w_real[basis_offset];
            basis_i_sh[kw][wx] = inv_w_imag[basis_offset];
        } else {
            basis_r_sh[kw][wx] = 0.0f;
            basis_i_sh[kw][wx] = 0.0f;
        }
    }
    __syncthreads();

    float acc[VEC];
    bool valid[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid[v] = (w_base + v) < width;
        acc[v] = 0.0f;
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int kw = 0; kw < kMaxModes2; ++kw) {
            if (kw >= modes2) {
                break;
            }
            const float2 zv = z_sh[ty][kw];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (valid[v]) {
                    const int wx = tx * VEC + v;
                    acc[v] += zv.x * basis_r_sh[kw][wx] + zv.y * basis_i_sh[kw][wx];
                }
            }
        }
        if (has_bias) {
            const float bias = skip_bias[oc];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] = acc[v] * norm + bias;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] *= norm;
            }
        }
    }

    for (int ic_base = 0; ic_base < in_channels; ic_base += IC_CHUNK) {
        const int chunk = ((ic_base + IC_CHUNK) <= in_channels) ? IC_CHUNK : (in_channels - ic_base);

        for (int load_idx = tid; load_idx < TILE_OC * chunk; load_idx += threads_per_block) {
            const int oc_local = load_idx / chunk;
            const int ic_local = load_idx % chunk;
            if (oc_base + oc_local < out_channels) {
                skip_w_sh[oc_local][ic_local] =
                    skip_weight[static_cast<int64_t>(oc_base + oc_local) * in_channels + (ic_base + ic_local)];
            }
        }

        for (int load_idx = tid; load_idx < chunk * TILE_THREADS; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_THREADS;
            const int wx_vec = load_idx % TILE_THREADS;
            const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
            const int64_t x_offset =
                ((static_cast<int64_t>(b) * in_channels + (ic_base + ic_local)) * height + h) * width + global_w;
            if (global_w + VEC <= width) {
                const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                x_sh[ic_local][wx_vec * VEC + 0] = xv.x;
                x_sh[ic_local][wx_vec * VEC + 1] = xv.y;
                x_sh[ic_local][wx_vec * VEC + 2] = xv.z;
                x_sh[ic_local][wx_vec * VEC + 3] = xv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = global_w + v;
                    x_sh[ic_local][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (oc < out_channels && w_base < width) {
            for (int ic_local = 0; ic_local < chunk; ++ic_local) {
                const float wv = skip_w_sh[ty][ic_local];
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    if (valid[v]) {
                        acc[v] += x_sh[ic_local][tx * VEC + v] * wv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            if (!valid[v]) {
                continue;
            }
            float out_val = acc[v];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_THREADS, int VEC, int TILE_OC, int IC_CHUNK>
__global__ void idft_width_skip_conv_gelu_bigc_chunked_wpack_kernel(
    const float2* __restrict__ z,
    const float* __restrict__ inv_w_real,
    const float* __restrict__ inv_w_imag,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight_t,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    constexpr int TILE_OC_VEC = TILE_OC / 4;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_THREADS + tx;
    const int threads_per_block = TILE_THREADS * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float2 z_sh[TILE_OC][kMaxModes2];
    __shared__ float basis_r_sh[kMaxModes2][TILE_W];
    __shared__ float basis_i_sh[kMaxModes2][TILE_W];
    __shared__ float skip_w_sh[TILE_OC][IC_CHUNK];
    __shared__ float x_sh[IC_CHUNK][TILE_W];

    for (int load_idx = tid; load_idx < TILE_OC * modes2; load_idx += threads_per_block) {
        const int oc_local = load_idx / modes2;
        const int kw = load_idx % modes2;
        if (oc_base + oc_local < out_channels) {
            const int64_t z_offset =
                ((static_cast<int64_t>(b) * out_channels + (oc_base + oc_local)) * height + h) * modes2 + kw;
            z_sh[oc_local][kw] = z[z_offset];
        }
    }

    for (int load_idx = tid; load_idx < modes2 * TILE_W; load_idx += threads_per_block) {
        const int kw = load_idx / TILE_W;
        const int wx = load_idx % TILE_W;
        const int global_w = blockIdx.x * TILE_W + wx;
        if (global_w < width) {
            const int64_t basis_offset = static_cast<int64_t>(kw) * width + global_w;
            basis_r_sh[kw][wx] = inv_w_real[basis_offset];
            basis_i_sh[kw][wx] = inv_w_imag[basis_offset];
        } else {
            basis_r_sh[kw][wx] = 0.0f;
            basis_i_sh[kw][wx] = 0.0f;
        }
    }
    __syncthreads();

    float acc[VEC];
    bool valid[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid[v] = (w_base + v) < width;
        acc[v] = 0.0f;
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int kw = 0; kw < kMaxModes2; ++kw) {
            if (kw >= modes2) {
                break;
            }
            const float2 zv = z_sh[ty][kw];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (valid[v]) {
                    const int wx = tx * VEC + v;
                    acc[v] += zv.x * basis_r_sh[kw][wx] + zv.y * basis_i_sh[kw][wx];
                }
            }
        }
        if (has_bias) {
            const float bias = skip_bias[oc];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] = acc[v] * norm + bias;
            }
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] *= norm;
            }
        }
    }

    for (int ic_base = 0; ic_base < in_channels; ic_base += IC_CHUNK) {
        const int chunk = ((ic_base + IC_CHUNK) <= in_channels) ? IC_CHUNK : (in_channels - ic_base);

        for (int load_idx = tid; load_idx < chunk * TILE_OC_VEC; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_OC_VEC;
            const int oc_vec = load_idx % TILE_OC_VEC;
            const int oc_local = oc_vec * 4;
            const int global_oc = oc_base + oc_local;
            const int global_ic = ic_base + ic_local;
            const int64_t w_offset = static_cast<int64_t>(global_ic) * out_channels + global_oc;
            if (global_oc + 4 <= out_channels) {
                const float4 wv = *reinterpret_cast<const float4*>(skip_weight_t + w_offset);
                skip_w_sh[oc_local + 0][ic_local] = wv.x;
                skip_w_sh[oc_local + 1][ic_local] = wv.y;
                skip_w_sh[oc_local + 2][ic_local] = wv.z;
                skip_w_sh[oc_local + 3][ic_local] = wv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int oc_inner = oc_local + v;
                    skip_w_sh[oc_inner][ic_local] =
                        (global_oc + v < out_channels) ? skip_weight_t[w_offset + v] : 0.0f;
                }
            }
        }

        for (int load_idx = tid; load_idx < chunk * TILE_THREADS; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_THREADS;
            const int wx_vec = load_idx % TILE_THREADS;
            const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
            const int64_t x_offset =
                ((static_cast<int64_t>(b) * in_channels + (ic_base + ic_local)) * height + h) * width + global_w;
            if (global_w + VEC <= width) {
                const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                x_sh[ic_local][wx_vec * VEC + 0] = xv.x;
                x_sh[ic_local][wx_vec * VEC + 1] = xv.y;
                x_sh[ic_local][wx_vec * VEC + 2] = xv.z;
                x_sh[ic_local][wx_vec * VEC + 3] = xv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = global_w + v;
                    x_sh[ic_local][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (oc < out_channels && w_base < width) {
            for (int ic_local = 0; ic_local < chunk; ++ic_local) {
                const float wv = skip_w_sh[ty][ic_local];
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    if (valid[v]) {
                        acc[v] += x_sh[ic_local][tx * VEC + v] * wv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            if (!valid[v]) {
                continue;
            }
            float out_val = acc[v];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_W, int TILE_OC>
__global__ void irfft_skip_conv_gelu_oc_tiled_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int threads_per_block = TILE_W * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w = blockIdx.x * TILE_W + tx;

    __shared__ float skip_w_sh[TILE_OC][kMaxInChannels];
    __shared__ float x_sh[kMaxInChannels][TILE_W];

    for (int load_idx = tid; load_idx < TILE_OC * in_channels; load_idx += threads_per_block) {
        const int oc_local = load_idx / in_channels;
        const int ic = load_idx % in_channels;
        if (oc_base + oc_local < out_channels) {
            skip_w_sh[oc_local][ic] = skip_weight[static_cast<int64_t>(oc_base + oc_local) * in_channels + ic];
        }
    }

    for (int load_idx = tid; load_idx < in_channels * TILE_W; load_idx += threads_per_block) {
        const int ic = load_idx / TILE_W;
        const int wx = load_idx % TILE_W;
        const int global_w = blockIdx.x * TILE_W + wx;
        if (global_w < width) {
            const int64_t x_offset = ((static_cast<int64_t>(b) * in_channels + ic) * height + h) * width + global_w;
            x_sh[ic][wx] = x[x_offset];
        } else {
            x_sh[ic][wx] = 0.0f;
        }
    }
    __syncthreads();

    if (oc < out_channels && w < width) {
        const int64_t spectral_offset =
            ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        float acc = spectral_raw[spectral_offset] * norm;
        if (has_bias) {
            acc += skip_bias[oc];
        }
        #pragma unroll 8
        for (int ic = 0; ic < in_channels; ++ic) {
            acc += x_sh[ic][tx] * skip_w_sh[ty][ic];
        }
        if (apply_gelu) {
            acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
        }
        out[spectral_offset] = acc;
    }
}

template <int TILE_W, int TILE_OC, int IC>
__global__ void irfft_skip_conv_gelu_oc_tiled_fixed_ic_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int threads_per_block = TILE_W * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w = blockIdx.x * TILE_W + tx;

    __shared__ float skip_w_sh[TILE_OC][IC];
    __shared__ float x_sh[IC][TILE_W];

    for (int load_idx = tid; load_idx < TILE_OC * IC; load_idx += threads_per_block) {
        const int oc_local = load_idx / IC;
        const int ic = load_idx % IC;
        if (oc_base + oc_local < out_channels) {
            skip_w_sh[oc_local][ic] = skip_weight[static_cast<int64_t>(oc_base + oc_local) * IC + ic];
        }
    }

    for (int load_idx = tid; load_idx < IC * TILE_W; load_idx += threads_per_block) {
        const int ic = load_idx / TILE_W;
        const int wx = load_idx % TILE_W;
        const int global_w = blockIdx.x * TILE_W + wx;
        if (global_w < width) {
            const int64_t x_offset = ((static_cast<int64_t>(b) * IC + ic) * height + h) * width + global_w;
            x_sh[ic][wx] = x[x_offset];
        } else {
            x_sh[ic][wx] = 0.0f;
        }
    }
    __syncthreads();

    if (oc < out_channels && w < width) {
        const int64_t spectral_offset =
            ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        float acc = spectral_raw[spectral_offset] * norm;
        if (has_bias) {
            acc += skip_bias[oc];
        }
        #pragma unroll
        for (int ic = 0; ic < IC; ++ic) {
            acc += x_sh[ic][tx] * skip_w_sh[ty][ic];
        }
        if (apply_gelu) {
            acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
        }
        out[spectral_offset] = acc;
    }
}

template <int TILE_THREADS, int VEC, int TILE_OC, int IC>
__global__ void irfft_skip_conv_gelu_oc_tiled_wvec_fixed_ic_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_THREADS + tx;
    const int threads_per_block = TILE_THREADS * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float skip_w_sh[TILE_OC][IC];
    __shared__ float x_sh[IC][TILE_W];

    for (int load_idx = tid; load_idx < TILE_OC * IC; load_idx += threads_per_block) {
        const int oc_local = load_idx / IC;
        const int ic = load_idx % IC;
        if (oc_base + oc_local < out_channels) {
            skip_w_sh[oc_local][ic] = skip_weight[static_cast<int64_t>(oc_base + oc_local) * IC + ic];
        }
    }

    for (int load_idx = tid; load_idx < IC * TILE_THREADS; load_idx += threads_per_block) {
        const int ic = load_idx / TILE_THREADS;
        const int wx_vec = load_idx % TILE_THREADS;
        const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
        const int64_t x_offset = ((static_cast<int64_t>(b) * IC + ic) * height + h) * width + global_w;
        if (global_w + VEC <= width) {
            const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
            x_sh[ic][wx_vec * VEC + 0] = xv.x;
            x_sh[ic][wx_vec * VEC + 1] = xv.y;
            x_sh[ic][wx_vec * VEC + 2] = xv.z;
            x_sh[ic][wx_vec * VEC + 3] = xv.w;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const int w = global_w + v;
                x_sh[ic][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
            }
        }
    }
    __syncthreads();

    if (oc < out_channels && w_base < width) {
        float acc[VEC];
        if (w_base + VEC <= width) {
            const int64_t spectral_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w_base;
            const float4 sv = *reinterpret_cast<const float4*>(spectral_raw + spectral_offset);
            acc[0] = sv.x * norm;
            acc[1] = sv.y * norm;
            acc[2] = sv.z * norm;
            acc[3] = sv.w * norm;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const int w = w_base + v;
                if (w < width) {
                    const int64_t spectral_offset =
                        ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
                    acc[v] = spectral_raw[spectral_offset] * norm;
                } else {
                    acc[v] = 0.0f;
                }
            }
        }

        if (has_bias) {
            const float bias = skip_bias[oc];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] += bias;
            }
        }

        #pragma unroll
        for (int ic = 0; ic < IC; ++ic) {
            const float wv = skip_w_sh[ty][ic];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const int w = w_base + v;
                if (w < width) {
                    acc[v] += x_sh[ic][tx * VEC + v] * wv;
                }
            }
        }

        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            const int w = w_base + v;
            if (w >= width) {
                continue;
            }
            float out_val = acc[v];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_W, int TILE_OC, int IC, int IC_CHUNK>
__global__ void irfft_skip_conv_gelu_oc_tiled_chunked_ic_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_W + tx;
    const int threads_per_block = TILE_W * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w = blockIdx.x * TILE_W + tx;

    __shared__ float skip_w_sh[TILE_OC][IC_CHUNK];
    __shared__ float x_sh[IC_CHUNK][TILE_W];

    float acc = 0.0f;
    if (oc < out_channels && w < width) {
        const int64_t spectral_offset =
            ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        acc = spectral_raw[spectral_offset] * norm;
        if (has_bias) {
            acc += skip_bias[oc];
        }
    }

    #pragma unroll
    for (int ic_base = 0; ic_base < IC; ic_base += IC_CHUNK) {
        for (int load_idx = tid; load_idx < TILE_OC * IC_CHUNK; load_idx += threads_per_block) {
            const int oc_local = load_idx / IC_CHUNK;
            const int ic_local = load_idx % IC_CHUNK;
            if (oc_base + oc_local < out_channels) {
                skip_w_sh[oc_local][ic_local] =
                    skip_weight[static_cast<int64_t>(oc_base + oc_local) * IC + (ic_base + ic_local)];
            }
        }

        if constexpr (TILE_W % 4 == 0) {
            constexpr int TILE_W_VEC = TILE_W / 4;
            for (int load_idx = tid; load_idx < IC_CHUNK * TILE_W_VEC; load_idx += threads_per_block) {
                const int ic_local = load_idx / TILE_W_VEC;
                const int wx_vec = load_idx % TILE_W_VEC;
                const int global_w = blockIdx.x * TILE_W + wx_vec * 4;
                const int64_t x_offset =
                    ((static_cast<int64_t>(b) * IC + (ic_base + ic_local)) * height + h) * width + global_w;
                if (global_w + 4 <= width) {
                    const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                    x_sh[ic_local][wx_vec * 4 + 0] = xv.x;
                    x_sh[ic_local][wx_vec * 4 + 1] = xv.y;
                    x_sh[ic_local][wx_vec * 4 + 2] = xv.z;
                    x_sh[ic_local][wx_vec * 4 + 3] = xv.w;
                } else {
                    #pragma unroll
                    for (int v = 0; v < 4; ++v) {
                        const int w = global_w + v;
                        x_sh[ic_local][wx_vec * 4 + v] = (w < width) ? x[x_offset + v] : 0.0f;
                    }
                }
            }
        } else {
            for (int load_idx = tid; load_idx < IC_CHUNK * TILE_W; load_idx += threads_per_block) {
                const int ic_local = load_idx / TILE_W;
                const int wx = load_idx % TILE_W;
                const int global_w = blockIdx.x * TILE_W + wx;
                if (global_w < width) {
                    const int64_t x_offset =
                        ((static_cast<int64_t>(b) * IC + (ic_base + ic_local)) * height + h) * width + global_w;
                    x_sh[ic_local][wx] = x[x_offset];
                } else {
                    x_sh[ic_local][wx] = 0.0f;
                }
            }
        }
        __syncthreads();

        if (oc < out_channels && w < width) {
            #pragma unroll
            for (int ic_local = 0; ic_local < IC_CHUNK; ++ic_local) {
                acc += x_sh[ic_local][tx] * skip_w_sh[ty][ic_local];
            }
        }
        __syncthreads();
    }

    if (oc < out_channels && w < width) {
        if (apply_gelu) {
            acc = 0.5f * acc * (1.0f + erff(acc * 0.7071067811865476f));
        }
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
        out[out_offset] = acc;
    }
}

template <int TILE_THREADS, int VEC, int TILE_OC, int IC_CHUNK>
__global__ void irfft_skip_conv_gelu_oc_tiled_chunked_runtime_ic_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_THREADS + tx;
    const int threads_per_block = TILE_THREADS * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float skip_w_sh[TILE_OC][IC_CHUNK];
    __shared__ float x_sh[IC_CHUNK][TILE_W];

    float acc[VEC];
    bool valid[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid[v] = (w_base + v) < width;
        acc[v] = 0.0f;
    }

    if (oc < out_channels && w_base < width) {
        if (w_base + VEC <= width) {
            const int64_t spectral_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w_base;
            const float4 sv = *reinterpret_cast<const float4*>(spectral_raw + spectral_offset);
            acc[0] = sv.x * norm;
            acc[1] = sv.y * norm;
            acc[2] = sv.z * norm;
            acc[3] = sv.w * norm;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (valid[v]) {
                    const int64_t spectral_offset =
                        ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
                    acc[v] = spectral_raw[spectral_offset] * norm;
                }
            }
        }
        if (has_bias) {
            const float bias = skip_bias[oc];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] += bias;
            }
        }
    }

    for (int ic_base = 0; ic_base < in_channels; ic_base += IC_CHUNK) {
        const int chunk = ((ic_base + IC_CHUNK) <= in_channels) ? IC_CHUNK : (in_channels - ic_base);

        for (int load_idx = tid; load_idx < TILE_OC * chunk; load_idx += threads_per_block) {
            const int oc_local = load_idx / chunk;
            const int ic_local = load_idx % chunk;
            if (oc_base + oc_local < out_channels) {
                skip_w_sh[oc_local][ic_local] =
                    skip_weight[static_cast<int64_t>(oc_base + oc_local) * in_channels + (ic_base + ic_local)];
            }
        }

        for (int load_idx = tid; load_idx < chunk * TILE_THREADS; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_THREADS;
            const int wx_vec = load_idx % TILE_THREADS;
            const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
            const int64_t x_offset =
                ((static_cast<int64_t>(b) * in_channels + (ic_base + ic_local)) * height + h) * width + global_w;
            if (global_w + VEC <= width) {
                const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                x_sh[ic_local][wx_vec * VEC + 0] = xv.x;
                x_sh[ic_local][wx_vec * VEC + 1] = xv.y;
                x_sh[ic_local][wx_vec * VEC + 2] = xv.z;
                x_sh[ic_local][wx_vec * VEC + 3] = xv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = global_w + v;
                    x_sh[ic_local][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (oc < out_channels && w_base < width) {
            for (int ic_local = 0; ic_local < chunk; ++ic_local) {
                const float wv = skip_w_sh[ty][ic_local];
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    if (valid[v]) {
                        acc[v] += x_sh[ic_local][tx * VEC + v] * wv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            if (!valid[v]) {
                continue;
            }
            float out_val = acc[v];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_THREADS, int VEC, int TILE_OC, int IC_CHUNK>
__global__ void irfft_skip_conv_gelu_oc_tiled_chunked_runtime_ic_wpack_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight_t,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    constexpr int TILE_OC_VEC = TILE_OC / 4;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_THREADS + tx;
    const int threads_per_block = TILE_THREADS * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float skip_w_sh[TILE_OC][IC_CHUNK];
    __shared__ float x_sh[IC_CHUNK][TILE_W];

    float acc[VEC];
    bool valid[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid[v] = (w_base + v) < width;
        acc[v] = 0.0f;
    }

    if (oc < out_channels && w_base < width) {
        if (w_base + VEC <= width) {
            const int64_t spectral_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w_base;
            const float4 sv = *reinterpret_cast<const float4*>(spectral_raw + spectral_offset);
            acc[0] = sv.x * norm;
            acc[1] = sv.y * norm;
            acc[2] = sv.z * norm;
            acc[3] = sv.w * norm;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (valid[v]) {
                    const int64_t spectral_offset =
                        ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
                    acc[v] = spectral_raw[spectral_offset] * norm;
                }
            }
        }
        if (has_bias) {
            const float bias = skip_bias[oc];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] += bias;
            }
        }
    }

    for (int ic_base = 0; ic_base < in_channels; ic_base += IC_CHUNK) {
        const int chunk = ((ic_base + IC_CHUNK) <= in_channels) ? IC_CHUNK : (in_channels - ic_base);

        for (int load_idx = tid; load_idx < chunk * TILE_OC_VEC; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_OC_VEC;
            const int oc_vec = load_idx % TILE_OC_VEC;
            const int oc_local = oc_vec * 4;
            const int global_oc = oc_base + oc_local;
            const int global_ic = ic_base + ic_local;
            const int64_t w_offset = static_cast<int64_t>(global_ic) * out_channels + global_oc;
            if (global_oc + 4 <= out_channels) {
                const float4 wv = *reinterpret_cast<const float4*>(skip_weight_t + w_offset);
                skip_w_sh[oc_local + 0][ic_local] = wv.x;
                skip_w_sh[oc_local + 1][ic_local] = wv.y;
                skip_w_sh[oc_local + 2][ic_local] = wv.z;
                skip_w_sh[oc_local + 3][ic_local] = wv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int oc_inner = oc_local + v;
                    skip_w_sh[oc_inner][ic_local] =
                        (global_oc + v < out_channels) ? skip_weight_t[w_offset + v] : 0.0f;
                }
            }
        }

        for (int load_idx = tid; load_idx < chunk * TILE_THREADS; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_THREADS;
            const int wx_vec = load_idx % TILE_THREADS;
            const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
            const int64_t x_offset =
                ((static_cast<int64_t>(b) * in_channels + (ic_base + ic_local)) * height + h) * width + global_w;
            if (global_w + VEC <= width) {
                const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                x_sh[ic_local][wx_vec * VEC + 0] = xv.x;
                x_sh[ic_local][wx_vec * VEC + 1] = xv.y;
                x_sh[ic_local][wx_vec * VEC + 2] = xv.z;
                x_sh[ic_local][wx_vec * VEC + 3] = xv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = global_w + v;
                    x_sh[ic_local][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (oc < out_channels && w_base < width) {
            for (int ic_local = 0; ic_local < chunk; ++ic_local) {
                const float wv = skip_w_sh[ty][ic_local];
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    if (valid[v]) {
                        acc[v] += x_sh[ic_local][tx * VEC + v] * wv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            if (!valid[v]) {
                continue;
            }
            float out_val = acc[v];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_THREADS, int VEC, int OC_TILE, int IC_CHUNK>
__global__ void irfft_skip_conv_gelu_regblock_oc_runtime_ic_wvec_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    const int tx = threadIdx.x;
    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * OC_TILE;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float x_sh[IC_CHUNK][TILE_W];
    __shared__ float skip_w_sh[OC_TILE][IC_CHUNK];

    float acc[OC_TILE][VEC];
    bool valid_oc[OC_TILE];
    bool valid_w[VEC];

    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        valid_w[v] = (w_base + v) < width;
    }

    #pragma unroll
    for (int j = 0; j < OC_TILE; ++j) {
        const int oc = oc_base + j;
        valid_oc[j] = (oc < out_channels && w_base < width);
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            acc[j][v] = 0.0f;
            if (valid_oc[j] && valid_w[v]) {
                const int64_t spectral_offset =
                    ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
                acc[j][v] = spectral_raw[spectral_offset] * norm;
                if (has_bias) {
                    acc[j][v] += skip_bias[oc];
                }
            }
        }
    }

    for (int ic_base = 0; ic_base < in_channels; ic_base += IC_CHUNK) {
        const int chunk = ((ic_base + IC_CHUNK) <= in_channels) ? IC_CHUNK : (in_channels - ic_base);

        for (int load_idx = tx; load_idx < chunk * TILE_THREADS; load_idx += TILE_THREADS) {
            const int ic_local = load_idx / TILE_THREADS;
            const int wx_vec = load_idx % TILE_THREADS;
            const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
            const int64_t x_offset =
                ((static_cast<int64_t>(b) * in_channels + (ic_base + ic_local)) * height + h) * width + global_w;
            if (global_w + VEC <= width) {
                const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                x_sh[ic_local][wx_vec * VEC + 0] = xv.x;
                x_sh[ic_local][wx_vec * VEC + 1] = xv.y;
                x_sh[ic_local][wx_vec * VEC + 2] = xv.z;
                x_sh[ic_local][wx_vec * VEC + 3] = xv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = global_w + v;
                    x_sh[ic_local][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
                }
            }
        }

        for (int load_idx = tx; load_idx < OC_TILE * chunk; load_idx += TILE_THREADS) {
            const int oc_local = load_idx / chunk;
            const int ic_local = load_idx % chunk;
            if (oc_base + oc_local < out_channels) {
                skip_w_sh[oc_local][ic_local] =
                    skip_weight[static_cast<int64_t>(oc_base + oc_local) * in_channels + (ic_base + ic_local)];
            }
        }
        __syncthreads();

        if (w_base < width) {
            for (int ic_local = 0; ic_local < chunk; ++ic_local) {
                const float* xv = &x_sh[ic_local][tx * VEC];
                #pragma unroll
                for (int j = 0; j < OC_TILE; ++j) {
                    if (!valid_oc[j]) {
                        continue;
                    }
                    const float wv = skip_w_sh[j][ic_local];
                    #pragma unroll
                    for (int v = 0; v < VEC; ++v) {
                        if (valid_w[v]) {
                            acc[j][v] += xv[v] * wv;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (w_base < width) {
        #pragma unroll
        for (int j = 0; j < OC_TILE; ++j) {
            if (!valid_oc[j]) {
                continue;
            }
            const int oc = oc_base + j;
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                if (!valid_w[v]) {
                    continue;
                }
                float out_val = acc[j][v];
                if (apply_gelu) {
                    out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
                }
                const int64_t out_offset =
                    ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + (w_base + v);
                out[out_offset] = out_val;
            }
        }
    }
}

template <int TILE_THREADS, int VEC, int TILE_OC, int IC, int IC_CHUNK>
__global__ void irfft_skip_conv_gelu_oc_tiled_chunked_wvec_ic_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    constexpr int TILE_W = TILE_THREADS * VEC;
    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * TILE_THREADS + tx;
    const int threads_per_block = TILE_THREADS * TILE_OC;

    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * TILE_OC;
    const int oc = oc_base + ty;
    const int w_base = blockIdx.x * TILE_W + tx * VEC;

    __shared__ float skip_w_sh[TILE_OC][IC_CHUNK];
    __shared__ float x_sh[IC_CHUNK][TILE_W];

    float acc[VEC];
    #pragma unroll
    for (int v = 0; v < VEC; ++v) {
        acc[v] = 0.0f;
    }

    if (oc < out_channels && w_base < width) {
        if (w_base + VEC <= width) {
            const int64_t spectral_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w_base;
            const float4 sv = *reinterpret_cast<const float4*>(spectral_raw + spectral_offset);
            acc[0] = sv.x * norm;
            acc[1] = sv.y * norm;
            acc[2] = sv.z * norm;
            acc[3] = sv.w * norm;
        } else {
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                const int w = w_base + v;
                if (w < width) {
                    const int64_t spectral_offset =
                        ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
                    acc[v] = spectral_raw[spectral_offset] * norm;
                }
            }
        }
        if (has_bias) {
            const float bias = skip_bias[oc];
            #pragma unroll
            for (int v = 0; v < VEC; ++v) {
                acc[v] += bias;
            }
        }
    }

    #pragma unroll
    for (int ic_base = 0; ic_base < IC; ic_base += IC_CHUNK) {
        for (int load_idx = tid; load_idx < TILE_OC * IC_CHUNK; load_idx += threads_per_block) {
            const int oc_local = load_idx / IC_CHUNK;
            const int ic_local = load_idx % IC_CHUNK;
            if (oc_base + oc_local < out_channels) {
                skip_w_sh[oc_local][ic_local] =
                    skip_weight[static_cast<int64_t>(oc_base + oc_local) * IC + (ic_base + ic_local)];
            }
        }

        for (int load_idx = tid; load_idx < IC_CHUNK * TILE_THREADS; load_idx += threads_per_block) {
            const int ic_local = load_idx / TILE_THREADS;
            const int wx_vec = load_idx % TILE_THREADS;
            const int global_w = blockIdx.x * TILE_W + wx_vec * VEC;
            const int64_t x_offset =
                ((static_cast<int64_t>(b) * IC + (ic_base + ic_local)) * height + h) * width + global_w;
            if (global_w + VEC <= width) {
                const float4 xv = *reinterpret_cast<const float4*>(x + x_offset);
                x_sh[ic_local][wx_vec * VEC + 0] = xv.x;
                x_sh[ic_local][wx_vec * VEC + 1] = xv.y;
                x_sh[ic_local][wx_vec * VEC + 2] = xv.z;
                x_sh[ic_local][wx_vec * VEC + 3] = xv.w;
            } else {
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = global_w + v;
                    x_sh[ic_local][wx_vec * VEC + v] = (w < width) ? x[x_offset + v] : 0.0f;
                }
            }
        }
        __syncthreads();

        if (oc < out_channels && w_base < width) {
            #pragma unroll
            for (int ic_local = 0; ic_local < IC_CHUNK; ++ic_local) {
                const float wv = skip_w_sh[ty][ic_local];
                #pragma unroll
                for (int v = 0; v < VEC; ++v) {
                    const int w = w_base + v;
                    if (w < width) {
                        acc[v] += x_sh[ic_local][tx * VEC + v] * wv;
                    }
                }
            }
        }
        __syncthreads();
    }

    if (oc < out_channels && w_base < width) {
        #pragma unroll
        for (int v = 0; v < VEC; ++v) {
            const int w = w_base + v;
            if (w >= width) {
                continue;
            }
            float out_val = acc[v];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_W, int OC_TILE, int IC, int IC_CHUNK>
__global__ void irfft_skip_conv_gelu_regblock_oc_chunked_ic_kernel(
    const float* __restrict__ spectral_raw,
    const float* __restrict__ x,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ out,
    int batch,
    int out_channels,
    int height,
    int width,
    float norm,
    bool apply_gelu,
    bool has_bias) {
    const int tx = threadIdx.x;
    const int row = blockIdx.y;
    const int b = row / height;
    const int h = row % height;
    const int oc_base = blockIdx.z * OC_TILE;
    const int w = blockIdx.x * TILE_W + tx;

    __shared__ float x_sh[IC_CHUNK][TILE_W];
    __shared__ float skip_w_sh[OC_TILE][IC_CHUNK];

    float acc[OC_TILE];
    bool valid_oc[OC_TILE];
    #pragma unroll
    for (int j = 0; j < OC_TILE; ++j) {
        const int oc = oc_base + j;
        valid_oc[j] = (oc < out_channels && w < width);
        acc[j] = 0.0f;
        if (valid_oc[j]) {
            const int64_t spectral_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
            acc[j] = spectral_raw[spectral_offset] * norm;
            if (has_bias) {
                acc[j] += skip_bias[oc];
            }
        }
    }

    #pragma unroll
    for (int ic_base = 0; ic_base < IC; ic_base += IC_CHUNK) {
        for (int load_idx = tx; load_idx < IC_CHUNK * TILE_W; load_idx += TILE_W) {
            const int ic_local = load_idx / TILE_W;
            const int wx = load_idx % TILE_W;
            const int global_w = blockIdx.x * TILE_W + wx;
            if (global_w < width) {
                const int64_t x_offset =
                    ((static_cast<int64_t>(b) * IC + (ic_base + ic_local)) * height + h) * width + global_w;
                x_sh[ic_local][wx] = x[x_offset];
            } else {
                x_sh[ic_local][wx] = 0.0f;
            }
        }
        for (int load_idx = tx; load_idx < OC_TILE * IC_CHUNK; load_idx += TILE_W) {
            const int oc_local = load_idx / IC_CHUNK;
            const int ic_local = load_idx % IC_CHUNK;
            if (oc_base + oc_local < out_channels) {
                skip_w_sh[oc_local][ic_local] =
                    skip_weight[static_cast<int64_t>(oc_base + oc_local) * IC + (ic_base + ic_local)];
            }
        }
        __syncthreads();

        if (w < width) {
            #pragma unroll
            for (int ic_local = 0; ic_local < IC_CHUNK; ++ic_local) {
                const float xv = x_sh[ic_local][tx];
                #pragma unroll
                for (int j = 0; j < OC_TILE; ++j) {
                    if (valid_oc[j]) {
                        acc[j] += xv * skip_w_sh[j][ic_local];
                    }
                }
            }
        }
        __syncthreads();
    }

    if (w < width) {
        #pragma unroll
        for (int j = 0; j < OC_TILE; ++j) {
            if (!valid_oc[j]) {
                continue;
            }
            float out_val = acc[j];
            if (apply_gelu) {
                out_val = 0.5f * out_val * (1.0f + erff(out_val * 0.7071067811865476f));
            }
            const int oc = oc_base + j;
            const int64_t out_offset =
                ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * width + w;
            out[out_offset] = out_val;
        }
    }
}

template <int TILE_H, int TILE_OC>
__global__ void fused_cgemm_idft_height_tiled_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    const float2* __restrict__ inv_h,
    float2* __restrict__ z,
    int batch,
    int in_channels,
    int out_channels,
    int height,
    int modes1,
    int modes2) {
    const int h = blockIdx.x * TILE_H + threadIdx.x;
    const int oc = blockIdx.y * TILE_OC + threadIdx.y;
    const int bkw = blockIdx.z;
    const int b = bkw / modes2;
    const int kw = bkw % modes2;
    const int packed_kh = 2 * modes1;

    __shared__ float2 x_sh[kMaxInChannels];
    __shared__ float2 y_sh[TILE_OC];
    __shared__ float2 basis_sh[TILE_H];

    float2 acc = make_float2(0.0f, 0.0f);
    for (int kh = 0; kh < packed_kh; ++kh) {
        const int p = kh * modes2 + kw;
        if (threadIdx.y == 0 && threadIdx.x < in_channels) {
            x_sh[threadIdx.x] = x_modes[(static_cast<int64_t>(p) * batch + b) * in_channels + threadIdx.x];
        }
        if (threadIdx.y == 0 && h < height) {
            basis_sh[threadIdx.x] = inv_h[static_cast<int64_t>(kh) * height + h];
        }
        __syncthreads();

        if (threadIdx.x == 0 && oc < out_channels) {
            float2 yv = make_float2(0.0f, 0.0f);
            const int64_t weight_base = static_cast<int64_t>(p) * in_channels * out_channels + oc;
            for (int ic = 0; ic < in_channels; ++ic) {
                const float2 xv = x_sh[ic];
                const float2 wv = packed_weight[weight_base + static_cast<int64_t>(ic) * out_channels];
                yv.x += xv.x * wv.x - xv.y * wv.y;
                yv.y += xv.x * wv.y + xv.y * wv.x;
            }
            y_sh[threadIdx.y] = yv;
        }
        __syncthreads();

        if (h < height && oc < out_channels) {
            const float2 basis = basis_sh[threadIdx.x];
            const float2 yv = y_sh[threadIdx.y];
            acc.x += yv.x * basis.x - yv.y * basis.y;
            acc.y += yv.x * basis.y + yv.y * basis.x;
        }
        __syncthreads();
    }

    if (h < height && oc < out_channels) {
        const int64_t out_offset = ((static_cast<int64_t>(b) * out_channels + oc) * height + h) * modes2 + kw;
        z[out_offset] = acc;
    }
}

void launch_common_rfft_gather(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    int batch,
    int in_channels,
    int height,
    int width,
    int modes1,
    int modes2,
    int requested_impl,
    cudaStream_t stream) {
    const int width_half = width / 2 + 1;
    cufftHandle plan = get_or_create_r2c_plan(input.get_device(), batch * in_channels, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    const int resolved_impl =
        (requested_impl == kHighkGatherImplAuto)
            ? ((in_channels >= 64 && modes2 <= 64) ? kHighkGatherImplTiled32x8 : kHighkGatherImplGeneric)
            : requested_impl;

    if (resolved_impl == kHighkGatherImplTiled32x16) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((in_channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
                batch,
                in_channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled64x8) {
        constexpr int channel_tile = 64;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((in_channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
                batch,
                in_channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled32x8) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((in_channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
                batch,
                in_channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled32x8Vec2) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((in_channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_vec2_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * (kw_step / 2), 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
                batch,
                in_channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled16x16) {
        constexpr int channel_tile = 16;
        constexpr int kw_step = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((in_channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
                batch,
                in_channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled8x32) {
        constexpr int channel_tile = 8;
        constexpr int kw_step = 32;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((in_channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
                batch,
                in_channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const int packed_modes = 2 * modes1 * modes2;
    constexpr int threads = 256;
    const int64_t gather_total = static_cast<int64_t>(packed_modes) * batch * in_channels;
    const int gather_blocks = static_cast<int>((gather_total + threads - 1) / threads);
    gather_low_modes_batched_kernel<<<gather_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
}

void launch_highk_gather_from_full_only(
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2,
    int requested_impl,
    cudaStream_t stream) {
    const int resolved_impl =
        (requested_impl == kHighkGatherImplAuto)
            ? ((channels >= 64 && modes2 <= 64) ? kHighkGatherImplTiled32x8 : kHighkGatherImplGeneric)
            : requested_impl;

    if (resolved_impl == kHighkGatherImplTiled32x16) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled64x8) {
        constexpr int channel_tile = 64;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled32x8) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled32x8Vec2) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_vec2_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * (kw_step / 2), 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled16x16) {
        constexpr int channel_tile = 16;
        constexpr int kw_step = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkGatherImplTiled8x32) {
        constexpr int channel_tile = 8;
        constexpr int kw_step = 32;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t gather_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int gather_blocks = static_cast<int>((gather_total + threads - 1) / threads);
    gather_low_modes_batched_kernel<<<gather_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
}

template <int CHANNEL_TILE>
void launch_zero_mode_slab_tiled(
    torch::Tensor y_modes_workspace,
    torch::Tensor inverse_workspace,
    int batch,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2,
    cudaStream_t stream) {
    constexpr int width_tile = 32;
    const dim3 grid(
        static_cast<unsigned int>((out_channels + CHANNEL_TILE - 1) / CHANNEL_TILE),
        static_cast<unsigned int>(batch * height),
        1);
    scatter_low_modes_batched_zero_mode_slab_tiled_kernel<CHANNEL_TILE, width_tile>
        <<<grid, CHANNEL_TILE * width_tile, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(inverse_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
}

void launch_zero_mode_slab_split(
    torch::Tensor y_modes_workspace,
    torch::Tensor inverse_workspace,
    int batch,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2,
    cudaStream_t stream) {
    constexpr int threads = 256;
    const int middle_height = height - 2 * modes1;
    if (middle_height > 0) {
        const int64_t zero_total =
            static_cast<int64_t>(batch) * out_channels * middle_height * modes2;
        const int zero_blocks = static_cast<int>((zero_total + threads - 1) / threads);
        zero_middle_mode_slab_kernel<<<zero_blocks, threads, 0, stream>>>(
            reinterpret_cast<float2*>(inverse_workspace.data_ptr<c10::complex<float>>()),
            batch,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
        CUDA_CHECK(cudaGetLastError());
    }

    constexpr int channel_tile = 8;
    constexpr int width_tile = 32;
    const dim3 scatter_grid(
        static_cast<unsigned int>((out_channels + channel_tile - 1) / channel_tile),
        static_cast<unsigned int>(batch * 2 * modes1),
        1);
    scatter_low_rows_batched_tiled_kernel<channel_tile, width_tile>
        <<<scatter_grid, channel_tile * width_tile, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(inverse_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
}

void launch_highk_scatter_to_full(
    torch::Tensor y_modes_workspace,
    torch::Tensor inverse_workspace,
    int batch,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2,
    int requested_impl,
    cudaStream_t stream) {
    const int resolved_impl =
        (requested_impl == kHighkScatterImplAuto)
            ? kHighkScatterImplMemsetScatter
            : requested_impl;

    if (resolved_impl == kHighkScatterImplZeroFull) {
        constexpr int width_tile = 128;
        const dim3 grid(
            static_cast<unsigned int>((width_half + width_tile - 1) / width_tile),
            static_cast<unsigned int>(batch * height),
            static_cast<unsigned int>(out_channels));
        scatter_low_modes_batched_zero_full_kernel<width_tile><<<grid, width_tile, 0, stream>>>(
            reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(inverse_workspace.data_ptr<c10::complex<float>>()),
            batch,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    if (resolved_impl == kHighkScatterImplZeroModeSlabSplit) {
        launch_zero_mode_slab_split(
            y_modes_workspace,
            inverse_workspace,
            batch,
            out_channels,
            height,
            width_half,
            modes1,
            modes2,
            stream);
        return;
    }

    if (
        resolved_impl == kHighkScatterImplZeroModeSlab ||
        resolved_impl == kHighkScatterImplZeroModeSlabCt4 ||
        resolved_impl == kHighkScatterImplZeroModeSlabCt16 ||
        resolved_impl == kHighkScatterImplZeroModeSlabCt32) {
        // For the out-of-place C2R plan used here, zero-padded columns to the
        // right of modes2 remain zero across execution.  Restore only the
        // active low-frequency slab that cuFFT uses as scratch, while writing
        // retained modes into that slab in the same pass.
        if (resolved_impl == kHighkScatterImplZeroModeSlabCt4) {
            launch_zero_mode_slab_tiled<4>(
                y_modes_workspace, inverse_workspace, batch, out_channels, height, width_half, modes1, modes2, stream);
        } else if (resolved_impl == kHighkScatterImplZeroModeSlabCt16) {
            launch_zero_mode_slab_tiled<16>(
                y_modes_workspace, inverse_workspace, batch, out_channels, height, width_half, modes1, modes2, stream);
        } else if (resolved_impl == kHighkScatterImplZeroModeSlabCt32) {
            launch_zero_mode_slab_tiled<32>(
                y_modes_workspace, inverse_workspace, batch, out_channels, height, width_half, modes1, modes2, stream);
        } else {
            launch_zero_mode_slab_tiled<8>(
                y_modes_workspace, inverse_workspace, batch, out_channels, height, width_half, modes1, modes2, stream);
        }
        return;
    }

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t scatter_total = static_cast<int64_t>(packed_modes) * batch * out_channels;
    const int scatter_blocks = static_cast<int>((scatter_total + threads - 1) / threads);
    if (resolved_impl == kHighkScatterImplWriteLowOnly) {
        scatter_low_modes_batched_to_full_kernel<<<scatter_blocks, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(inverse_workspace.data_ptr<c10::complex<float>>()),
            batch,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    CUDA_CHECK(cudaMemsetAsync(
        inverse_workspace.data_ptr<c10::complex<float>>(),
        0,
        inverse_workspace.numel() * sizeof(c10::complex<float>),
        stream));
    scatter_low_modes_batched_to_full_kernel<<<scatter_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(inverse_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
}

py::dict query_highk_gather_kernel_resources_cuda_impl(
    int gather_impl,
    int channels,
    int modes2) {
    const int resolved_impl =
        (gather_impl == kHighkGatherImplAuto)
            ? ((channels >= 64 && modes2 <= 64) ? kHighkGatherImplTiled32x8 : kHighkGatherImplGeneric)
            : gather_impl;
    switch (resolved_impl) {
        case kHighkGatherImplTiled32x16: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_channel_kwstep_kernel<32,16>",
                gather_low_modes_batched_channel_kwstep_kernel<32, 16>,
                32 * 16,
                0);
            out["resolved_impl"] = "tiled32x16";
            return out;
        }
        case kHighkGatherImplTiled64x8: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_channel_kwstep_kernel<64,8>",
                gather_low_modes_batched_channel_kwstep_kernel<64, 8>,
                64 * 8,
                0);
            out["resolved_impl"] = "tiled64x8";
            return out;
        }
        case kHighkGatherImplTiled32x8: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_channel_kwstep_kernel<32,8>",
                gather_low_modes_batched_channel_kwstep_kernel<32, 8>,
                32 * 8,
                0);
            out["resolved_impl"] = "tiled32x8";
            return out;
        }
        case kHighkGatherImplTiled32x8Vec2: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_channel_kwstep_vec2_kernel<32,8>",
                gather_low_modes_batched_channel_kwstep_vec2_kernel<32, 8>,
                32 * (8 / 2),
                0);
            out["resolved_impl"] = "tiled32x8_vec2";
            return out;
        }
        case kHighkGatherImplTiled16x16: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_channel_kwstep_kernel<16,16>",
                gather_low_modes_batched_channel_kwstep_kernel<16, 16>,
                16 * 16,
                0);
            out["resolved_impl"] = "tiled16x16";
            return out;
        }
        case kHighkGatherImplTiled8x32: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_channel_kwstep_kernel<8,32>",
                gather_low_modes_batched_channel_kwstep_kernel<8, 32>,
                8 * 32,
                0);
            out["resolved_impl"] = "tiled8x32";
            return out;
        }
        default: {
            py::dict out = build_kernel_resource_dict(
                "gather_low_modes_batched_kernel",
                gather_low_modes_batched_kernel,
                256,
                0);
            out["resolved_impl"] = "generic";
            return out;
        }
    }
}

py::dict query_highk_scatter_kernel_resources_cuda_impl(
    int scatter_impl,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int resolved_impl =
        (scatter_impl == kHighkScatterImplAuto)
            ? kHighkScatterImplMemsetScatter
            : scatter_impl;
    if (resolved_impl == kHighkScatterImplZeroFull) {
        constexpr int width_tile = 128;
        py::dict out = build_kernel_resource_dict(
            "scatter_low_modes_batched_zero_full_kernel<128>",
            scatter_low_modes_batched_zero_full_kernel<width_tile>,
            width_tile,
            0);
        out["resolved_impl"] = "zero_full";
        out["includes_memset"] = false;
        return out;
    }
    if (
        resolved_impl == kHighkScatterImplZeroModeSlab ||
        resolved_impl == kHighkScatterImplZeroModeSlabCt4 ||
        resolved_impl == kHighkScatterImplZeroModeSlabCt16 ||
        resolved_impl == kHighkScatterImplZeroModeSlabCt32) {
        constexpr int width_tile = 32;
        py::dict out;
        if (resolved_impl == kHighkScatterImplZeroModeSlabCt4) {
            constexpr int channel_tile = 4;
            out = build_kernel_resource_dict(
                "scatter_low_modes_batched_zero_mode_slab_tiled_kernel<4,32>",
                scatter_low_modes_batched_zero_mode_slab_tiled_kernel<channel_tile, width_tile>,
                channel_tile * width_tile,
                0);
            out["resolved_impl"] = "zero_mode_slab_ct4";
        } else if (resolved_impl == kHighkScatterImplZeroModeSlabCt16) {
            constexpr int channel_tile = 16;
            out = build_kernel_resource_dict(
                "scatter_low_modes_batched_zero_mode_slab_tiled_kernel<16,32>",
                scatter_low_modes_batched_zero_mode_slab_tiled_kernel<channel_tile, width_tile>,
                channel_tile * width_tile,
                0);
            out["resolved_impl"] = "zero_mode_slab_ct16";
        } else if (resolved_impl == kHighkScatterImplZeroModeSlabCt32) {
            constexpr int channel_tile = 32;
            out = build_kernel_resource_dict(
                "scatter_low_modes_batched_zero_mode_slab_tiled_kernel<32,32>",
                scatter_low_modes_batched_zero_mode_slab_tiled_kernel<channel_tile, width_tile>,
                channel_tile * width_tile,
                0);
            out["resolved_impl"] = "zero_mode_slab_ct32";
        } else {
            constexpr int channel_tile = 8;
            out = build_kernel_resource_dict(
                "scatter_low_modes_batched_zero_mode_slab_tiled_kernel<8,32>",
                scatter_low_modes_batched_zero_mode_slab_tiled_kernel<channel_tile, width_tile>,
                channel_tile * width_tile,
                0);
            out["resolved_impl"] = "zero_mode_slab";
        }
        out["includes_memset"] = false;
        return out;
    }
    py::dict out = build_kernel_resource_dict(
        "scatter_low_modes_batched_to_full_kernel",
        scatter_low_modes_batched_to_full_kernel,
        256,
        0);
    out["resolved_impl"] =
        (resolved_impl == kHighkScatterImplWriteLowOnly) ? "write_low_only" : "memset_scatter";
    out["includes_memset"] = (resolved_impl != kHighkScatterImplWriteLowOnly);
    out["batch"] = batch;
    out["channels"] = channels;
    out["height"] = height;
    out["width_half"] = width_half;
    out["modes1"] = modes1;
    out["modes2"] = modes2;
    return out;
}

void launch_tiled_width(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor output,
    int batch,
    int out_channels,
    int height,
    int width,
    int modes2,
    cudaStream_t stream) {
    constexpr int tile_w = 128;
    const int rows = batch * out_channels * height;
    const int rows_y = std::min(rows, 65535);
    const int rows_z = (rows + rows_y - 1) / rows_y;
    const dim3 grid((width + tile_w - 1) / tile_w, rows_y, rows_z);
    idft_width_tiled_kernel<tile_w><<<grid, tile_w, 0, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        inv_w_real.data_ptr<float>(),
        inv_w_imag.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        out_channels,
        height,
        width,
        modes2,
        1.0f / static_cast<float>(height * width));
    CUDA_CHECK(cudaGetLastError());
}

void launch_pruned_ifft_height_to_z(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2,
    cudaStream_t stream) {
    TORCH_CHECK(height > 0 && (height & (height - 1)) == 0, "pruned height fft requires power-of-two height.");
    TORCH_CHECK(height <= 1024, "pruned height fft currently supports height <= 1024.");
    const int rows = batch * out_channels * modes2;
    const dim3 grid(rows);
    const int log_height = __builtin_ctz(height);
    int threads = 256;
    if (height <= 64) {
        threads = 32;
    } else if (height <= 128) {
        threads = 64;
    } else if (height <= 256) {
        threads = 128;
    }
    const size_t shared_bytes = static_cast<size_t>(height) * sizeof(float2);
    pruned_ifft_height_shared_dif_kernel<<<grid, threads, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2,
        log_height);
    CUDA_CHECK(cudaGetLastError());
}

void launch_pruned_ifft_height_to_z_variant(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    int batch,
    int out_channels,
    int height,
    int modes1,
    int modes2,
    int variant,
    torch::Tensor profile_cycles,
    cudaStream_t stream) {
    TORCH_CHECK(height > 0 && (height & (height - 1)) == 0, "pruned height fft requires power-of-two height.");
    TORCH_CHECK(height <= 1024, "pruned height fft currently supports height <= 1024.");
    const int rows = batch * out_channels * modes2;
    const dim3 grid(rows);
    const int log_height = __builtin_ctz(height);
    int threads = 256;
    if (height <= 64) {
        threads = 32;
    } else if (height <= 128) {
        threads = 64;
    } else if (height <= 256) {
        threads = 128;
    } else if (variant == kPrunedIfftHeightVariantSplitFrontierHighK && modes1 >= 32) {
        threads = 128;
    }
    const size_t shared_bytes = static_cast<size_t>(height) * sizeof(float2);
    const bool do_profile = profile_cycles.defined() && profile_cycles.numel() > 0;
    TORCH_CHECK(
        !do_profile || profile_cycles.numel() == static_cast<int64_t>(rows) * kPrunedIfftHeightProfileSlots,
        "profile_cycles must have shape [rows, ", kPrunedIfftHeightProfileSlots, "].");
    if (do_profile) {
        TORCH_CHECK(profile_cycles.dtype() == torch::kInt64, "profile_cycles must be int64.");
        TORCH_CHECK(profile_cycles.is_cuda(), "profile_cycles must be CUDA tensor.");
        pruned_ifft_height_shared_dif_profiled_kernel<<<grid, threads, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<unsigned long long*>(profile_cycles.data_ptr<int64_t>()),
            batch,
            out_channels,
            height,
            modes1,
            modes2,
            log_height);
    } else if (variant == kPrunedIfftHeightVariantActiveFrontier) {
        pruned_ifft_height_active_frontier_kernel<<<grid, threads, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            batch,
            out_channels,
            height,
            modes1,
            modes2,
            log_height);
    } else if (variant == kPrunedIfftHeightVariantSplitFrontierHighK) {
        pruned_ifft_height_split_frontier_highk_kernel<<<grid, threads, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            batch,
            out_channels,
            height,
            modes1,
            modes2,
            log_height);
    } else {
        pruned_ifft_height_shared_dif_kernel<<<grid, threads, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            batch,
            out_channels,
            height,
            modes1,
            modes2,
            log_height);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool try_launch_fused_pruned_ifft2_skip(
    torch::Tensor y_modes,
    torch::Tensor skip_out,
    torch::Tensor output,
    int batch,
    int channels,
    int height,
    int width,
    int modes1,
    int modes2,
    bool apply_gelu,
    cudaStream_t stream) {
    if (!experimental_pruned_z_fusion_enabled()) {
        return false;
    }

    if (modes2 < 32) {
        return false;
    }

    const int max_len = (height > width) ? height : width;
    const size_t zbuf_elems = static_cast<size_t>(height) * static_cast<size_t>(modes2);
    const size_t total_elems = zbuf_elems + static_cast<size_t>(max_len);
    const size_t shared_bytes = total_elems * sizeof(float2);
    const int device_idx = y_modes.get_device();
    const int max_shared_bytes = get_max_optin_shared_memory_bytes(device_idx);
    if (shared_bytes > static_cast<size_t>(max_shared_bytes)) {
        return false;
    }

    int threads = 256;
    if (max_len <= 64) {
        threads = 64;
    } else if (max_len <= 128) {
        threads = 128;
    }

    const int rows = batch * channels;
    const dim3 grid(rows);
    const int log_height = __builtin_ctz(height);
    const int log_width = __builtin_ctz(width);

    CUDA_CHECK(cudaFuncSetAttribute(
        fused_pruned_ifft2_skip_kernel,
        cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(shared_bytes)));
    fused_pruned_ifft2_skip_kernel<<<grid, threads, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        skip_out.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        channels,
        height,
        width,
        modes1,
        modes2,
        log_height,
        log_width,
        1.0f / static_cast<float>(height * width),
        apply_gelu);
    CUDA_CHECK(cudaGetLastError());
    return true;
}

void launch_pruned_irfft_width_skip_epilogue_variant(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    int variant,
    bool apply_gelu,
    cudaStream_t stream) {
    TORCH_CHECK(width > 0 && (width & (width - 1)) == 0, "pruned inverse fft template requires power-of-two width.");
    TORCH_CHECK(width >= 32 && width <= 1024, "pruned inverse fft template supports width in [32, 1024].");
    TORCH_CHECK(modes2 <= (width / 2 + 1), "modes2 must be <= width/2+1.");
    const int rows = batch * channels * height;
    const dim3 grid(rows);
    const float norm = 1.0f / static_cast<float>(height * width);
    const int log_width = __builtin_ctz(width);
    int threads = 256;
    if (width <= 64) {
        threads = 32;
    } else if (width <= 128) {
        threads = 64;
    } else if (width <= 256) {
        threads = 128;
    }
    const size_t shared_bytes = static_cast<size_t>(width) * sizeof(float2);
    if (variant == kPrunedIfftWidthVariantActiveFrontier) {
        pruned_irfft_width_active_frontier_skip_kernel<<<grid, threads, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            skip_out.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            channels,
            height,
            width,
            modes2,
            log_width,
            norm,
            apply_gelu);
    } else {
        pruned_irfft_width_shared_dif_skip_kernel<<<grid, threads, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            skip_out.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            channels,
            height,
            width,
            modes2,
            log_width,
            norm,
            apply_gelu);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_pruned_irfft_width_skip_epilogue(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    cudaStream_t stream) {
    launch_pruned_irfft_width_skip_epilogue_variant(
        z_workspace,
        skip_out,
        output,
        batch,
        channels,
        height,
        width,
        modes2,
        kPrunedIfftWidthVariantBaseline,
        apply_gelu,
        stream);
}

void launch_pruned_irfft_width_skip_epilogue_profiled_variant(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor profile_cycles,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    int variant,
    bool apply_gelu,
    cudaStream_t stream) {
    TORCH_CHECK(width > 0 && (width & (width - 1)) == 0, "pruned inverse fft template requires power-of-two width.");
    TORCH_CHECK(width >= 32 && width <= 1024, "pruned inverse fft template supports width in [32, 1024].");
    TORCH_CHECK(modes2 <= (width / 2 + 1), "modes2 must be <= width/2+1.");
    const int rows = batch * channels * height;
    TORCH_CHECK(
        profile_cycles.numel() == static_cast<int64_t>(rows) * kPrunedIfftWidthProfileSlots,
        "profile_cycles must have shape [rows, ", kPrunedIfftWidthProfileSlots, "].");
    const dim3 grid(rows);
    const float norm = 1.0f / static_cast<float>(height * width);
    const int log_width = __builtin_ctz(width);
    int threads = 256;
    if (width <= 64) {
        threads = 32;
    } else if (width <= 128) {
        threads = 64;
    } else if (width <= 256) {
        threads = 128;
    }
    const size_t shared_bytes = static_cast<size_t>(width) * sizeof(float2);
    TORCH_CHECK(
        variant == kPrunedIfftWidthVariantBaseline,
        "profiled pruned irfft width currently supports baseline variant only.");
    pruned_irfft_width_shared_dif_skip_profiled_kernel<<<grid, threads, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        skip_out.data_ptr<float>(),
        output.data_ptr<float>(),
        reinterpret_cast<unsigned long long*>(profile_cycles.data_ptr<int64_t>()),
        batch,
        channels,
        height,
        width,
        modes2,
        log_width,
        norm,
        apply_gelu);
    CUDA_CHECK(cudaGetLastError());
}

void launch_pruned_irfft_width_skip_epilogue_profiled(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor profile_cycles,
    int batch,
    int channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    cudaStream_t stream) {
    launch_pruned_irfft_width_skip_epilogue_profiled_variant(
        z_workspace,
        skip_out,
        output,
        profile_cycles,
        batch,
        channels,
        height,
        width,
        modes2,
        kPrunedIfftWidthVariantBaseline,
        apply_gelu,
        stream);
}

void launch_tiled_width_skip_epilogue(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    bool has_bias,
    cudaStream_t stream) {
    constexpr int tile_w = 128;
    const int rows = batch * out_channels * height;
    const dim3 grid((width + tile_w - 1) / tile_w, rows, 1);
    if (in_channels == 32 && modes2 == 12) {
        idft_width_skip_conv_gelu_fixed_kernel<tile_w, 32, 12><<<grid, tile_w, 0, stream>>>(
            reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            inv_w_real.data_ptr<float>(),
            inv_w_imag.data_ptr<float>(),
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            skip_bias.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            out_channels,
            height,
            width,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            has_bias);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    idft_width_skip_conv_gelu_tiled_kernel<tile_w><<<grid, tile_w, 0, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        inv_w_real.data_ptr<float>(),
        inv_w_imag.data_ptr<float>(),
        input.data_ptr<float>(),
        skip_weight.data_ptr<float>(),
        skip_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        has_bias);
    CUDA_CHECK(cudaGetLastError());
}

void launch_tiled_width_skip_epilogue_wvec(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    bool has_bias,
    cudaStream_t stream) {
    TORCH_CHECK(in_channels == 32, "wvec skip epilogue requires in_channels == 32");
    TORCH_CHECK(modes2 == 12, "wvec skip epilogue requires modes2 == 12");
    constexpr int tile_threads = 32;
    constexpr int vec = 4;
    const int rows = batch * out_channels * height;
    const dim3 grid((width + tile_threads * vec - 1) / (tile_threads * vec), rows, 1);
    idft_width_skip_conv_gelu_wvec_kernel<tile_threads, vec, 32, 12><<<grid, tile_threads, 0, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        inv_w_real.data_ptr<float>(),
        inv_w_imag.data_ptr<float>(),
        input.data_ptr<float>(),
        skip_weight.data_ptr<float>(),
        skip_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        out_channels,
        height,
        width,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        has_bias);
    CUDA_CHECK(cudaGetLastError());
}

void launch_tiled_width_skip_epilogue_fixed32x12(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    bool has_bias,
    cudaStream_t stream) {
    TORCH_CHECK(in_channels == 32, "fixed32x12 skip epilogue requires in_channels == 32");
    TORCH_CHECK(modes2 == 12, "fixed32x12 skip epilogue requires modes2 == 12");
    constexpr int tile_w = 128;
    const int rows = batch * out_channels * height;
    const dim3 grid((width + tile_w - 1) / tile_w, rows, 1);
    idft_width_skip_conv_gelu_fixed_kernel<tile_w, 32, 12><<<grid, tile_w, 0, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        inv_w_real.data_ptr<float>(),
        inv_w_imag.data_ptr<float>(),
        input.data_ptr<float>(),
        skip_weight.data_ptr<float>(),
        skip_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        out_channels,
        height,
        width,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        has_bias);
    CUDA_CHECK(cudaGetLastError());
}

void launch_tiled_width_skip_epilogue_oc_tiled(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    bool has_bias,
    cudaStream_t stream) {
    TORCH_CHECK(in_channels <= kMaxInChannels, "oc-tiled skip epilogue requires in_channels <= ", kMaxInChannels);
    TORCH_CHECK(modes2 <= kMaxModes2, "oc-tiled skip epilogue requires modes2 <= ", kMaxModes2);
    const float norm = 1.0f / static_cast<float>(height * width);
    if (in_channels > 128 && modes2 <= 32 && (width % 4 == 0)) {
        constexpr int tile_threads = 8;
        constexpr int vec = 4;
        constexpr int tile_oc = 8;
        constexpr int ic_chunk = 64;
        const dim3 block(tile_threads, tile_oc, 1);
        const dim3 grid(
            (width + tile_threads * vec - 1) / (tile_threads * vec),
            batch * height,
            (out_channels + tile_oc - 1) / tile_oc);
        idft_width_skip_conv_gelu_bigc_chunked_kernel<tile_threads, vec, tile_oc, ic_chunk><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            inv_w_real.data_ptr<float>(),
            inv_w_imag.data_ptr<float>(),
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            skip_bias.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            out_channels,
            in_channels,
            height,
            width,
            modes2,
            norm,
            apply_gelu,
            has_bias);
    } else {
        constexpr int tile_w = 32;
        constexpr int tile_oc = 8;
        const dim3 block(tile_w, tile_oc, 1);
        const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
        idft_width_skip_conv_gelu_oc_tiled_kernel<tile_w, tile_oc><<<grid, block, 0, stream>>>(
            reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
            inv_w_real.data_ptr<float>(),
            inv_w_imag.data_ptr<float>(),
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            skip_bias.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            out_channels,
            in_channels,
            height,
            width,
            modes2,
            norm,
            apply_gelu,
            has_bias);
    }
    CUDA_CHECK(cudaGetLastError());
}

void launch_tiled_width_skip_epilogue_oc_tiled_wpack(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor input,
    torch::Tensor skip_weight_t,
    torch::Tensor skip_bias,
    torch::Tensor output,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    int modes2,
    bool apply_gelu,
    bool has_bias,
    cudaStream_t stream) {
    TORCH_CHECK(in_channels <= kMaxInChannels, "oc-tiled wpack skip epilogue requires in_channels <= ", kMaxInChannels);
    TORCH_CHECK(modes2 <= kMaxModes2, "oc-tiled wpack skip epilogue requires modes2 <= ", kMaxModes2);
    TORCH_CHECK(skip_weight_t.size(0) == in_channels, "oc-tiled wpack skip epilogue expects skip_weight_t shape [Cin, Cout].");
    TORCH_CHECK(skip_weight_t.size(1) == out_channels, "oc-tiled wpack skip epilogue expects skip_weight_t shape [Cin, Cout].");
    constexpr int tile_threads = 8;
    constexpr int vec = 4;
    constexpr int tile_oc = 8;
    constexpr int ic_chunk = 64;
    const dim3 block(tile_threads, tile_oc, 1);
    const dim3 grid(
        (width + tile_threads * vec - 1) / (tile_threads * vec),
        batch * height,
        (out_channels + tile_oc - 1) / tile_oc);
    idft_width_skip_conv_gelu_bigc_chunked_wpack_kernel<tile_threads, vec, tile_oc, ic_chunk><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        inv_w_real.data_ptr<float>(),
        inv_w_imag.data_ptr<float>(),
        input.data_ptr<float>(),
        skip_weight_t.data_ptr<float>(),
        skip_bias.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        has_bias);
    CUDA_CHECK(cudaGetLastError());
}

void launch_irfft_skip_epilogue_oc_tiled(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    int batch,
    int out_channels,
    int in_channels,
    int height,
    int width,
    bool apply_gelu,
    bool has_bias,
    int variant,
    cudaStream_t stream) {
    if (in_channels == 64) {
        TORCH_CHECK(
            variant == kHighKIrfftSkipVariantDefault || variant == kHighKIrfftSkipVariantC64Wvec,
            "unsupported high-k irfft variant for C=64");
        constexpr int tile_threads = 32;
        constexpr int vec = 4;
        constexpr int tile_oc = 8;
        constexpr int tile_w = tile_threads * vec;
        const dim3 block(tile_threads, tile_oc, 1);
        const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
        irfft_skip_conv_gelu_oc_tiled_wvec_fixed_ic_kernel<tile_threads, vec, tile_oc, 64><<<grid, block, 0, stream>>>(
            spectral_raw.data_ptr<float>(),
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            skip_bias.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            out_channels,
            height,
            width,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            has_bias);
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    if (in_channels == 128) {
        if (variant == kHighKIrfftSkipVariantChunkedWvec128) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            constexpr int tile_oc = 4;
            constexpr int tile_w = tile_threads * vec;
            const dim3 block(tile_threads, tile_oc, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
            irfft_skip_conv_gelu_oc_tiled_chunked_wvec_ic_kernel<tile_threads, vec, tile_oc, 128, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        if (variant == kHighKIrfftSkipVariantRegBlockOc128) {
            constexpr int tile_w = 64;
            constexpr int oc_tile = 4;
            const dim3 block(tile_w, 1, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + oc_tile - 1) / oc_tile);
            irfft_skip_conv_gelu_regblock_oc_chunked_ic_kernel<tile_w, oc_tile, 128, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
        {
            constexpr int tile_oc = 8;
            constexpr int tile_w = 32;
            const dim3 block(tile_w, tile_oc, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
            irfft_skip_conv_gelu_oc_tiled_chunked_ic_kernel<tile_w, tile_oc, 128, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
            CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (in_channels > kMaxInChannels) {
        TORCH_CHECK(
            variant == kHighKIrfftSkipVariantDefault
                || variant == kHighKIrfftSkipVariantBigCChunked
                || variant == kHighKIrfftSkipVariantBigCChunked64
                || variant == kHighKIrfftSkipVariantBigCChunkedOc8
                || variant == kHighKIrfftSkipVariantBigCRegblock
                || variant == kHighKIrfftSkipVariantBigCChunkedOc8Wpack,
            "unsupported high-k irfft variant for in_channels > ", kMaxInChannels);
        if (variant == kHighKIrfftSkipVariantBigCChunked64) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            constexpr int tile_oc = 4;
            constexpr int tile_w = tile_threads * vec;
            const dim3 block(tile_threads, tile_oc, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
            irfft_skip_conv_gelu_oc_tiled_chunked_runtime_ic_kernel<tile_threads, vec, tile_oc, 64><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                in_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
        } else if (variant == kHighKIrfftSkipVariantBigCChunkedOc8Wpack) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            constexpr int tile_oc = 8;
            constexpr int tile_w = tile_threads * vec;
            const dim3 block(tile_threads, tile_oc, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
            irfft_skip_conv_gelu_oc_tiled_chunked_runtime_ic_wpack_kernel<tile_threads, vec, tile_oc, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                in_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
        } else if (variant == kHighKIrfftSkipVariantBigCRegblock) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            constexpr int oc_tile = 4;
            constexpr int tile_w = tile_threads * vec;
            const dim3 block(tile_threads, 1, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + oc_tile - 1) / oc_tile);
            irfft_skip_conv_gelu_regblock_oc_runtime_ic_wvec_kernel<tile_threads, vec, oc_tile, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                in_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
        } else if (variant == kHighKIrfftSkipVariantBigCChunkedOc8) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            constexpr int tile_oc = 8;
            constexpr int tile_w = tile_threads * vec;
            const dim3 block(tile_threads, tile_oc, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
            irfft_skip_conv_gelu_oc_tiled_chunked_runtime_ic_kernel<tile_threads, vec, tile_oc, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                in_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
        } else {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            constexpr int tile_oc = 4;
            constexpr int tile_w = tile_threads * vec;
            const dim3 block(tile_threads, tile_oc, 1);
            const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
            irfft_skip_conv_gelu_oc_tiled_chunked_runtime_ic_kernel<tile_threads, vec, tile_oc, 32><<<grid, block, 0, stream>>>(
                spectral_raw.data_ptr<float>(),
                input.data_ptr<float>(),
                skip_weight.data_ptr<float>(),
                skip_bias.data_ptr<float>(),
                output.data_ptr<float>(),
                batch,
                out_channels,
                in_channels,
                height,
                width,
                1.0f / static_cast<float>(height * width),
                apply_gelu,
                has_bias);
        }
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    {
        constexpr int tile_w = 32;
        constexpr int tile_oc = 8;
        const dim3 block(tile_w, tile_oc, 1);
        const dim3 grid((width + tile_w - 1) / tile_w, batch * height, (out_channels + tile_oc - 1) / tile_oc);
        irfft_skip_conv_gelu_oc_tiled_kernel<tile_w, tile_oc><<<grid, block, 0, stream>>>(
            spectral_raw.data_ptr<float>(),
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            skip_bias.data_ptr<float>(),
            output.data_ptr<float>(),
            batch,
            out_channels,
            in_channels,
            height,
            width,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            has_bias);
        CUDA_CHECK(cudaGetLastError());
    }
}

}  // namespace

torch::Tensor spectral_conv2d_rfft_bmm_idft_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor output) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int packed_modes = packed_kh * modes2;
    const int out_channels = static_cast<int>(packed_weight.size(2));

    cufftHandle plan = get_or_create_r2c_plan(input.get_device(), batch * in_channels, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    constexpr int threads = 256;
    const int64_t gather_total = static_cast<int64_t>(packed_modes) * batch * in_channels;
    const int gather_blocks = static_cast<int>((gather_total + threads - 1) / threads);
    gather_low_modes_batched_kernel<<<gather_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const int64_t height_total = static_cast<int64_t>(batch) * out_channels * height * modes2;
    const int height_blocks = static_cast<int>((height_total + threads - 1) / threads);
    idft_height_kernel<<<height_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    const int64_t width_total = static_cast<int64_t>(batch) * out_channels * height * width;
    const int width_blocks = static_cast<int>((width_total + threads - 1) / threads);
    idft_width_kernel<<<width_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        inv_w_real.data_ptr<float>(),
        inv_w_imag.data_ptr<float>(),
        output.data_ptr<float>(),
        batch,
        out_channels,
        height,
        width,
        modes2,
        1.0f / static_cast<float>(height * width));
    CUDA_CHECK(cudaGetLastError());

    return output;
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor output) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width(z_workspace, inv_w_real, inv_w_imag, output, batch, out_channels, height, width, modes2, stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_cgemm_idft_height_fused_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor output) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    TORCH_CHECK(in_channels <= kMaxInChannels, "fused_cgemm_idft_height currently supports in_channels <= ", kMaxInChannels);

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    fused_cgemm_idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width(z_workspace, inv_w_real, inv_w_imag, output, batch, out_channels, height, width, modes2, stream);
    return output;
}

torch::Tensor direct_rfft_gather_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    int modes1,
    int modes2,
    int gather_impl) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        static_cast<int>(input.size(0)),
        static_cast<int>(input.size(1)),
        static_cast<int>(input.size(2)),
        static_cast<int>(input.size(3)),
        modes1,
        modes2,
        gather_impl,
        stream);
    return x_modes_workspace;
}

torch::Tensor direct_rfft_gather_cb_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_cb_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;

    cufftHandle plan = get_or_create_r2c_plan(input.get_device(), batch * in_channels, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t total = static_cast<int64_t>(packed_modes) * in_channels * batch;
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    gather_low_modes_cb_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(x_modes_cb_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return x_modes_cb_workspace;
}

torch::Tensor direct_batched_complex_gemm_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);
    return y_modes_workspace;
}

__global__ void direct_batched_complex_gemm_bsmall_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int batch,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_tile = blockIdx.x;
    const int p = blockIdx.y;
    const int lane = threadIdx.x;
    const int oc = oc_tile * 32 + lane;
    if (p >= packed_modes) {
        return;
    }

    const int x_count = batch * in_channels;
    const float2* x_ptr = x_modes + static_cast<long long>(p) * batch * in_channels;
    for (int idx = lane; idx < x_count; idx += 32) {
        x_shared[idx] = x_ptr[idx];
    }
    __syncwarp();

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;

    if (oc < out_channels) {
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
#pragma unroll 4
        for (int ic = 0; ic < in_channels; ++ic) {
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            const float2 x0 = x_shared[ic];
            acc0_r += x0.x * w.x - x0.y * w.y;
            acc0_i += x0.x * w.y + x0.y * w.x;
            if (batch > 1) {
                const float2 x1 = x_shared[in_channels + ic];
                acc1_r += x1.x * w.x - x1.y * w.y;
                acc1_i += x1.x * w.y + x1.y * w.x;
            }
            if (batch > 2) {
                const float2 x2 = x_shared[2 * in_channels + ic];
                acc2_r += x2.x * w.x - x2.y * w.y;
                acc2_i += x2.x * w.y + x2.y * w.x;
            }
            if (batch > 3) {
                const float2 x3 = x_shared[3 * in_channels + ic];
                acc3_r += x3.x * w.x - x3.y * w.y;
                acc3_i += x3.x * w.y + x3.y * w.x;
            }
        }

        float2* y_ptr = y_modes + static_cast<long long>(p) * batch * out_channels + oc;
        y_ptr[0] = make_float2(acc0_r, acc0_i);
        if (batch > 1) {
            y_ptr[out_channels] = make_float2(acc1_r, acc1_i);
        }
        if (batch > 2) {
            y_ptr[2 * out_channels] = make_float2(acc2_r, acc2_i);
        }
        if (batch > 3) {
            y_ptr[3 * out_channels] = make_float2(acc3_r, acc3_i);
        }
    }
}

torch::Tensor direct_batched_complex_gemm_bsmall_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch >= 1 && batch <= 4, "direct_batched_complex_gemm_bsmall_out_cuda requires 1 <= batch <= 4.");

    const dim3 block(32, 1, 1);
    const dim3 grid((out_channels + 31) / 32, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(batch) * static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemm_bsmall_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        batch,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

__global__ void lowrank_spectral_core_c64_r16_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ factors_a,
    const float2* __restrict__ factors_b,
    float2* __restrict__ y_modes,
    int packed_modes,
    int batch,
    int rank) {
    extern __shared__ float shared[];
    float* tmp_r = shared;
    float* tmp_i = shared + batch * rank;
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    if (p >= packed_modes) {
        return;
    }

    const int tmp_count = batch * rank;
    for (int idx = tid; idx < tmp_count; idx += blockDim.x) {
        tmp_r[idx] = 0.0f;
        tmp_i[idx] = 0.0f;
    }
    __syncthreads();

    constexpr int kChannels = 64;
    constexpr int kOutChannels = 64;
    const long long x_base = static_cast<long long>(p) * batch * kChannels;
    const long long a_base = static_cast<long long>(p) * kChannels * rank;
    const int first_total = batch * rank * kChannels;
    for (int idx = tid; idx < first_total; idx += blockDim.x) {
        const int c = idx % kChannels;
        const int r = (idx / kChannels) % rank;
        const int b = idx / (kChannels * rank);
        const float2 x = x_modes[x_base + static_cast<long long>(b) * kChannels + c];
        const float2 a = factors_a[a_base + static_cast<long long>(c) * rank + r];
        const float rr = x.x * a.x - x.y * a.y;
        const float ii = x.x * a.y + x.y * a.x;
        const int tmp_idx = b * rank + r;
        atomicAdd(tmp_r + tmp_idx, rr);
        atomicAdd(tmp_i + tmp_idx, ii);
    }
    __syncthreads();

    const long long b_base = static_cast<long long>(p) * rank * kOutChannels;
    const long long y_base = static_cast<long long>(p) * batch * kOutChannels;
    const int out_total = batch * kOutChannels;
    for (int idx = tid; idx < out_total; idx += blockDim.x) {
        const int o = idx % kOutChannels;
        const int b = idx / kOutChannels;
        float acc_r = 0.0f;
        float acc_i = 0.0f;
        for (int r = 0; r < rank; ++r) {
            const float xr = tmp_r[b * rank + r];
            const float xi = tmp_i[b * rank + r];
            const float2 bf = factors_b[b_base + static_cast<long long>(r) * kOutChannels + o];
            acc_r += xr * bf.x - xi * bf.y;
            acc_i += xr * bf.y + xi * bf.x;
        }
        y_modes[y_base + static_cast<long long>(b) * kOutChannels + o] = make_float2(acc_r, acc_i);
    }
}

torch::Tensor lowrank_spectral_core_c64_r16_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor factors_a,
    torch::Tensor factors_b,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int rank = static_cast<int>(factors_a.size(2));
    const int out_channels = static_cast<int>(factors_b.size(2));
    TORCH_CHECK(in_channels == 64, "lowrank_spectral_core_c64_r16_out_cuda requires Cin == 64.");
    TORCH_CHECK(out_channels == 64, "lowrank_spectral_core_c64_r16_out_cuda requires Cout == 64.");
    TORCH_CHECK(rank >= 1 && rank <= 16, "lowrank_spectral_core_c64_r16_out_cuda requires 1 <= rank <= 16.");
    TORCH_CHECK(factors_a.size(0) == packed_modes && factors_a.size(1) == 64, "factors_a shape mismatch.");
    TORCH_CHECK(factors_b.size(0) == packed_modes && factors_b.size(1) == rank, "factors_b shape mismatch.");
    TORCH_CHECK(y_modes_workspace.size(0) == packed_modes && y_modes_workspace.size(1) == batch && y_modes_workspace.size(2) == 64, "y_modes_workspace shape mismatch.");

    constexpr int threads = 256;
    const size_t shared_bytes = static_cast<size_t>(2) * static_cast<size_t>(batch) * static_cast<size_t>(rank) * sizeof(float);
    lowrank_spectral_core_c64_r16_kernel<<<packed_modes, threads, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(factors_a.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(factors_b.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        batch,
        rank);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

template <int OutputsPerLane>
__global__ void direct_batched_complex_gemm_bsmall_octile_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int batch,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_group = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_group * OutputsPerLane;
    const int p = blockIdx.y;
    const int lane = threadIdx.x;
    if (p >= packed_modes) {
        return;
    }

    const int x_count = batch * in_channels;
    const float2* x_ptr = x_modes + static_cast<long long>(p) * batch * in_channels;
    for (int idx = lane; idx < x_count; idx += 32) {
        x_shared[idx] = x_ptr[idx];
    }
    __syncwarp();

    float acc_r[4][OutputsPerLane];
    float acc_i[4][OutputsPerLane];
#pragma unroll
    for (int b = 0; b < 4; ++b) {
#pragma unroll
        for (int o = 0; o < OutputsPerLane; ++o) {
            acc_r[b][o] = 0.0f;
            acc_i[b][o] = 0.0f;
        }
    }

    if (oc_base < out_channels) {
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc_base;
#pragma unroll 4
        for (int ic = 0; ic < in_channels; ++ic) {
            float2 w[OutputsPerLane];
            const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels;
#pragma unroll
            for (int o = 0; o < OutputsPerLane; ++o) {
                if ((oc_base + o) < out_channels) {
                    w[o] = w_ic[o];
                } else {
                    w[o] = make_float2(0.0f, 0.0f);
                }
            }
            if constexpr (OutputsPerLane == 2) {
                if ((oc_base + 1) < out_channels) {
                    const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
                    w[0] = make_float2(w01.x, w01.y);
                    w[1] = make_float2(w01.z, w01.w);
                }
            }
            if constexpr (OutputsPerLane == 4) {
                if ((oc_base + 3) < out_channels) {
                    const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
                    const float4 w23 = *(reinterpret_cast<const float4*>(w_ic) + 1);
                    w[0] = make_float2(w01.x, w01.y);
                    w[1] = make_float2(w01.z, w01.w);
                    w[2] = make_float2(w23.x, w23.y);
                    w[3] = make_float2(w23.z, w23.w);
                }
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                if (b < batch) {
                    const float2 x = x_shared[b * in_channels + ic];
#pragma unroll
                    for (int o = 0; o < OutputsPerLane; ++o) {
                        acc_r[b][o] += x.x * w[o].x - x.y * w[o].y;
                        acc_i[b][o] += x.x * w[o].y + x.y * w[o].x;
                    }
                }
            }
        }

#pragma unroll
        for (int b = 0; b < 4; ++b) {
            if (b < batch) {
                float2* y_ptr = y_modes + static_cast<long long>(p) * batch * out_channels + b * out_channels + oc_base;
#pragma unroll
                for (int o = 0; o < OutputsPerLane; ++o) {
                    if ((oc_base + o) < out_channels) {
                        y_ptr[o] = make_float2(acc_r[b][o], acc_i[b][o]);
                    }
                }
            }
        }
    }
}

torch::Tensor direct_batched_complex_gemm_bsmall_oc4_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch >= 1 && batch <= 4, "direct_batched_complex_gemm_bsmall_oc4_out_cuda requires 1 <= batch <= 4.");

    const dim3 block(32, 1, 1);
    const size_t shared_bytes = static_cast<size_t>(batch) * static_cast<size_t>(in_channels) * sizeof(float2);
    if (out_channels >= 128 && batch <= 2) {
        constexpr int kOutputsPerLane = 4;
        const dim3 grid((out_channels + 32 * kOutputsPerLane - 1) / (32 * kOutputsPerLane), packed_modes, 1);
        direct_batched_complex_gemm_bsmall_octile_kernel<kOutputsPerLane><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            batch,
            in_channels,
            out_channels);
    } else if (out_channels >= 64) {
        constexpr int kOutputsPerLane = 2;
        const dim3 grid((out_channels + 32 * kOutputsPerLane - 1) / (32 * kOutputsPerLane), packed_modes, 1);
        direct_batched_complex_gemm_bsmall_octile_kernel<kOutputsPerLane><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            batch,
            in_channels,
            out_channels);
    } else {
        direct_batched_complex_gemm_bsmall_out_cuda(
            x_modes_workspace,
            packed_weight,
            y_modes_workspace);
        return y_modes_workspace;
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

__global__ void direct_batched_complex_gemm_bsmall_cb_kernel(
    const float2* __restrict__ x_modes_cb,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes_cb,
    int packed_modes,
    int batch,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    const int lane = threadIdx.x;
    if (p >= packed_modes) {
        return;
    }

    const int x_count = in_channels * batch;
    const float2* x_ptr = x_modes_cb + static_cast<long long>(p) * in_channels * batch;
    for (int idx = lane; idx < x_count; idx += 32) {
        x_shared[idx] = x_ptr[idx];
    }
    __syncwarp();

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;

    if (oc < out_channels) {
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
#pragma unroll 4
        for (int ic = 0; ic < in_channels; ++ic) {
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            const int x_base = ic * batch;
            const float2 x0 = x_shared[x_base];
            acc0_r += x0.x * w.x - x0.y * w.y;
            acc0_i += x0.x * w.y + x0.y * w.x;
            if (batch > 1) {
                const float2 x1 = x_shared[x_base + 1];
                acc1_r += x1.x * w.x - x1.y * w.y;
                acc1_i += x1.x * w.y + x1.y * w.x;
            }
            if (batch > 2) {
                const float2 x2 = x_shared[x_base + 2];
                acc2_r += x2.x * w.x - x2.y * w.y;
                acc2_i += x2.x * w.y + x2.y * w.x;
            }
            if (batch > 3) {
                const float2 x3 = x_shared[x_base + 3];
                acc3_r += x3.x * w.x - x3.y * w.y;
                acc3_i += x3.x * w.y + x3.y * w.x;
            }
        }

        float2* y_ptr = y_modes_cb + (static_cast<long long>(p) * out_channels + oc) * batch;
        y_ptr[0] = make_float2(acc0_r, acc0_i);
        if (batch > 1) {
            y_ptr[1] = make_float2(acc1_r, acc1_i);
        }
        if (batch > 2) {
            y_ptr[2] = make_float2(acc2_r, acc2_i);
        }
        if (batch > 3) {
            y_ptr[3] = make_float2(acc3_r, acc3_i);
        }
    }
}

torch::Tensor direct_batched_complex_gemm_bsmall_cb_out_cuda(
    torch::Tensor x_modes_cb_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_cb_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_cb_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_cb_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_cb_workspace.size(0));
    const int in_channels = static_cast<int>(x_modes_cb_workspace.size(1));
    const int batch = static_cast<int>(x_modes_cb_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch >= 1 && batch <= 4, "direct_batched_complex_gemm_bsmall_cb_out_cuda requires 1 <= batch <= 4.");

    const dim3 block(32, 1, 1);
    const dim3 grid((out_channels + 31) / 32, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * static_cast<size_t>(batch) * sizeof(float2);
    direct_batched_complex_gemm_bsmall_cb_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_cb_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_cb_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        batch,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_cb_workspace;
}

__global__ void direct_batched_complex_gemm_bsmall_warpgroup_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int batch,
    int in_channels,
    int out_channels,
    int modes_per_block) {
    extern __shared__ float2 x_shared_base[];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (warp >= modes_per_block) {
        return;
    }
    const int oc = blockIdx.x * 32 + lane;
    const int p = blockIdx.y * modes_per_block + warp;
    if (p >= packed_modes) {
        return;
    }

    const int x_count = batch * in_channels;
    float2* x_shared = x_shared_base + static_cast<int64_t>(warp) * x_count;
    const float2* x_ptr = x_modes + static_cast<long long>(p) * batch * in_channels;
    for (int idx = lane; idx < x_count; idx += 32) {
        x_shared[idx] = x_ptr[idx];
    }
    __syncwarp();

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;

    if (oc < out_channels) {
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
#pragma unroll 4
        for (int ic = 0; ic < in_channels; ++ic) {
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            const float2 x0 = x_shared[ic];
            acc0_r += x0.x * w.x - x0.y * w.y;
            acc0_i += x0.x * w.y + x0.y * w.x;
            if (batch > 1) {
                const float2 x1 = x_shared[in_channels + ic];
                acc1_r += x1.x * w.x - x1.y * w.y;
                acc1_i += x1.x * w.y + x1.y * w.x;
            }
            if (batch > 2) {
                const float2 x2 = x_shared[2 * in_channels + ic];
                acc2_r += x2.x * w.x - x2.y * w.y;
                acc2_i += x2.x * w.y + x2.y * w.x;
            }
            if (batch > 3) {
                const float2 x3 = x_shared[3 * in_channels + ic];
                acc3_r += x3.x * w.x - x3.y * w.y;
                acc3_i += x3.x * w.y + x3.y * w.x;
            }
        }

        float2* y_ptr = y_modes + static_cast<long long>(p) * batch * out_channels + oc;
        y_ptr[0] = make_float2(acc0_r, acc0_i);
        if (batch > 1) {
            y_ptr[out_channels] = make_float2(acc1_r, acc1_i);
        }
        if (batch > 2) {
            y_ptr[2 * out_channels] = make_float2(acc2_r, acc2_i);
        }
        if (batch > 3) {
            y_ptr[3 * out_channels] = make_float2(acc3_r, acc3_i);
        }
    }
}

torch::Tensor direct_batched_complex_gemm_bsmall_warpgroup_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch >= 1 && batch <= 4, "direct_batched_complex_gemm_bsmall_warpgroup_out_cuda requires 1 <= batch <= 4.");
    TORCH_CHECK(modes_per_block == 2 || modes_per_block == 4, "modes_per_block must be 2 or 4.");

    const dim3 block(32 * modes_per_block, 1, 1);
    const dim3 grid((out_channels + 31) / 32, (packed_modes + modes_per_block - 1) / modes_per_block, 1);
    const size_t shared_bytes =
        static_cast<size_t>(modes_per_block) * static_cast<size_t>(batch) * static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemm_bsmall_warpgroup_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        batch,
        in_channels,
        out_channels,
        modes_per_block);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

__global__ void fused_skip_conv_add_bias_gelu_nchw_kernel(
    const float* __restrict__ input,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ output,
    int batch,
    int in_channels,
    int out_channels,
    int height,
    int width,
    bool has_skip_bias,
    bool apply_gelu) {
    const int64_t hw = static_cast<int64_t>(height) * width;
    const int64_t nhw = static_cast<int64_t>(batch) * hw;
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int oc = blockIdx.y;
    if (linear >= nhw || oc >= out_channels) {
        return;
    }
    const int b = static_cast<int>(linear / hw);
    const int64_t spatial = linear - static_cast<int64_t>(b) * hw;

    float acc = 0.0f;
    const float* x_ptr = input + (static_cast<int64_t>(b) * in_channels * hw) + spatial;
    const float* w_ptr = skip_weight + static_cast<int64_t>(oc) * in_channels;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        acc += __ldg(x_ptr + static_cast<int64_t>(ic) * hw) * __ldg(w_ptr + ic);
    }
    if (has_skip_bias) {
        acc += __ldg(skip_bias + oc);
    }

    const int64_t out_offset = (static_cast<int64_t>(b) * out_channels + oc) * hw + spatial;
    float value = output[out_offset] + acc;
    if (apply_gelu) {
        value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
    }
    output[out_offset] = value;
}

__global__ void fused_skip_conv_add_bias_gelu_nchw_oc4_kernel(
    const float* __restrict__ input,
    const float* __restrict__ skip_weight,
    const float* __restrict__ skip_bias,
    float* __restrict__ output,
    int batch,
    int in_channels,
    int out_channels,
    int height,
    int width,
    bool has_skip_bias,
    bool apply_gelu) {
    const int64_t hw = static_cast<int64_t>(height) * width;
    const int64_t nhw = static_cast<int64_t>(batch) * hw;
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int oc_base = blockIdx.y * 4;
    if (linear >= nhw || oc_base >= out_channels) {
        return;
    }
    const int b = static_cast<int>(linear / hw);
    const int64_t spatial = linear - static_cast<int64_t>(b) * hw;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;
    const float* x_ptr = input + (static_cast<int64_t>(b) * in_channels * hw) + spatial;
    const float* w0_ptr = skip_weight + static_cast<int64_t>(oc_base) * in_channels;
    const float* w1_ptr = w0_ptr + in_channels;
    const float* w2_ptr = w1_ptr + in_channels;
    const float* w3_ptr = w2_ptr + in_channels;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float x_value = __ldg(x_ptr + static_cast<int64_t>(ic) * hw);
        acc0 += x_value * __ldg(w0_ptr + ic);
        acc1 += x_value * __ldg(w1_ptr + ic);
        acc2 += x_value * __ldg(w2_ptr + ic);
        acc3 += x_value * __ldg(w3_ptr + ic);
    }
    if (has_skip_bias) {
        acc0 += __ldg(skip_bias + oc_base);
        acc1 += __ldg(skip_bias + oc_base + 1);
        acc2 += __ldg(skip_bias + oc_base + 2);
        acc3 += __ldg(skip_bias + oc_base + 3);
    }

    float values[4];
    values[0] = output[(static_cast<int64_t>(b) * out_channels + oc_base) * hw + spatial] + acc0;
    values[1] = output[(static_cast<int64_t>(b) * out_channels + oc_base + 1) * hw + spatial] + acc1;
    values[2] = output[(static_cast<int64_t>(b) * out_channels + oc_base + 2) * hw + spatial] + acc2;
    values[3] = output[(static_cast<int64_t>(b) * out_channels + oc_base + 3) * hw + spatial] + acc3;
    if (apply_gelu) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            values[i] = 0.5f * values[i] * (1.0f + erff(values[i] * 0.7071067811865476f));
        }
    }
    output[(static_cast<int64_t>(b) * out_channels + oc_base) * hw + spatial] = values[0];
    output[(static_cast<int64_t>(b) * out_channels + oc_base + 1) * hw + spatial] = values[1];
    output[(static_cast<int64_t>(b) * out_channels + oc_base + 2) * hw + spatial] = values[2];
    output[(static_cast<int64_t>(b) * out_channels + oc_base + 3) * hw + spatial] = values[3];
}

torch::Tensor fused_skip_conv_add_bias_gelu_nchw_out_cuda(
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool has_skip_bias,
    bool apply_gelu) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(skip_weight.size(0));
    const int64_t nhw = static_cast<int64_t>(batch) * height * width;
    const int threads = 256;
    const dim3 block(threads, 1, 1);
    if ((out_channels % 4) == 0) {
        const dim3 grid((nhw + threads - 1) / threads, out_channels / 4, 1);
        fused_skip_conv_add_bias_gelu_nchw_oc4_kernel<<<grid, block, 0, stream>>>(
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            has_skip_bias ? skip_bias.data_ptr<float>() : nullptr,
            output.data_ptr<float>(),
            batch,
            in_channels,
            out_channels,
            height,
            width,
            has_skip_bias,
            apply_gelu);
    } else {
        const dim3 grid((nhw + threads - 1) / threads, out_channels, 1);
        fused_skip_conv_add_bias_gelu_nchw_kernel<<<grid, block, 0, stream>>>(
            input.data_ptr<float>(),
            skip_weight.data_ptr<float>(),
            has_skip_bias ? skip_bias.data_ptr<float>() : nullptr,
            output.data_ptr<float>(),
            batch,
            in_channels,
            out_channels,
            height,
            width,
            has_skip_bias,
            apply_gelu);
    }
    CUDA_CHECK(cudaGetLastError());
    return output;
}

__device__ __forceinline__ int packed_mode_to_dst_h(int p, int height, int modes1, int modes2) {
    const int kh_packed = p / modes2;
    return (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
}

__global__ void direct_batched_complex_gemv_bs1_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= packed_modes || oc >= out_channels) {
        if (p >= packed_modes) {
            return;
        }
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float2* w_ptr = packed_weight + (static_cast<long long>(p) * in_channels * out_channels) + oc;

    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc >= out_channels) {
        return;
    }

    float acc_r = 0.0f;
    float acc_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
        acc_r += x.x * w.x - x.y * w.y;
        acc_i += x.x * w.y + x.y * w.x;
    }
    y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(acc_r, acc_i);
}

__global__ void direct_batched_complex_gemv_bs1_oc1_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc >= out_channels) {
        return;
    }

    const float2* w_ptr =
        packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
    float acc_r = 0.0f;
    float acc_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
        acc_r += x.x * w.x - x.y * w.y;
        acc_i += x.x * w.y + x.y * w.x;
    }
    y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(acc_r, acc_i);
}

__global__ void direct_batched_complex_gemv_bs1_scatter_full_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc >= out_channels) {
        return;
    }

    const float2* w_ptr = packed_weight + (static_cast<long long>(p) * in_channels * out_channels) + oc;
    float acc_r = 0.0f;
    float acc_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
        acc_r += x.x * w.x - x.y * w.y;
        acc_i += x.x * w.y + x.y * w.x;
    }

    const int kw = p % modes2;
    const int dst_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    const int64_t full_offset =
        ((static_cast<int64_t>(oc) * height + dst_h) * width_half) + kw;
    full[full_offset] = make_float2(acc_r, acc_i);
}

__global__ void direct_batched_complex_gemv_bs1_oc2_scatter_full_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float2* w_ptr = packed_weight + (static_cast<long long>(p) * in_channels * out_channels);
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    const bool has_oc1 = (oc_base + 1) < out_channels;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels + oc_base;
        float2 w0;
        float2 w1;
        if (has_oc1) {
            const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
            w0 = make_float2(w01.x, w01.y);
            w1 = make_float2(w01.z, w01.w);
        } else {
            w0 = w_ic[0];
            w1 = make_float2(0.0f, 0.0f);
        }
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        if (has_oc1) {
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    const int kw = p % modes2;
    const int dst_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    full[((static_cast<int64_t>(oc_base) * height + dst_h) * width_half) + kw] =
        make_float2(acc0_r, acc0_i);
    if (has_oc1) {
        full[((static_cast<int64_t>(oc_base + 1) * height + dst_h) * width_half) + kw] =
            make_float2(acc1_r, acc1_i);
    }
}

// Exact B=1 direct-output variant for the low-K inverse lifecycle.  Unlike
// direct_batched_complex_gemv_bs1_scatter_full_kernel, this kernel does not
// clear the full [C,H,W/2+1] workspace.  The out-of-place C2R plan leaves the
// columns to the right of the active low-mode slab unchanged, so every call
// only needs to (1) overwrite the retained top/bottom modes and (2) reset the
// middle rows in [0,modes2).  Mapping the middle-slab reset onto the same mode
// CTAs removes the packed y_modes write/read and the following scatter launch.
__global__ void direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + static_cast<long long>(p) * in_channels * out_channels) + oc_pair;
    const int out_channel_pairs = out_channels / 2;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = __ldcg(
            w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
    }

    const int kw = p % modes2;
    const int dst_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    full[((static_cast<int64_t>(oc_base) * height + dst_h) * width_half) + kw] =
        make_float2(acc0_r, acc0_i);
    full[((static_cast<int64_t>(oc_base + 1) * height + dst_h) * width_half) + kw] =
        make_float2(acc1_r, acc1_i);

    const int middle_mode_count = (height - 2 * modes1) * modes2;
    for (int middle_index = p; middle_index < middle_mode_count;
         middle_index += packed_modes) {
        const int middle_h = modes1 + middle_index / modes2;
        const int middle_w = middle_index % modes2;
        full[((static_cast<int64_t>(oc_base) * height + middle_h) * width_half) + middle_w] =
            make_float2(0.0f, 0.0f);
        full[((static_cast<int64_t>(oc_base + 1) * height + middle_h) * width_half) + middle_w] =
            make_float2(0.0f, 0.0f);
    }
}

template <int CHANNEL_TILE>
__global__ void gather_full_low_modes_mode_lane_bs1_kernel(
    const float2* __restrict__ full,
    float2* __restrict__ mode_lane,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const int kw = blockIdx.z * 32 + threadIdx.x;
    const int c = blockIdx.x * CHANNEL_TILE + threadIdx.y;
    const int kh_packed = blockIdx.y;
    if (kw >= modes2 || c >= channels || kh_packed >= 2 * modes1) {
        return;
    }
    const int src_h =
        (kh_packed < modes1) ? kh_packed : (height - modes1 + kh_packed - modes1);
    const int64_t src_offset =
        (static_cast<int64_t>(c) * height + src_h) * width_half + kw;
    const int64_t dst_offset =
        (static_cast<int64_t>(kh_packed) * channels + c) * modes2 + kw;
    mode_lane[dst_offset] = full[src_offset];
}

// Prepacked layout:
//   x_mode_lane      [2*K_h, Cin, K_w]
//   weight_mode_lane [2*K_h, Cout, Cin, K_w]
// A warp follows K_w, so both weight reads and writes into the inverse
// workspace are contiguous.  Each thread computes two adjacent output
// channels, while all output-channel pairs in a CTA share the gathered X row.
template <int OUT_CHANNEL_TILE>
__global__ void direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_kernel(
    const float2* __restrict__ x_mode_lane,
    const float2* __restrict__ weight_mode_lane,
    float2* __restrict__ full,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int lane_width = min(modes2, 32);
    const int kw = blockIdx.z * lane_width + threadIdx.x;
    const int oc_pair_local = threadIdx.y;
    const int oc_base = blockIdx.x * OUT_CHANNEL_TILE + 2 * oc_pair_local;
    const int kh_packed = blockIdx.y;
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int threads_per_block = blockDim.x * blockDim.y;
    const int x_row_elements = in_channels * modes2;

    const float2* x_row =
        x_mode_lane + static_cast<int64_t>(kh_packed) * x_row_elements;
    for (int index = tid; index < in_channels * lane_width; index += threads_per_block) {
        const int src_kw = blockIdx.z * lane_width + index % lane_width;
        x_shared[index] = src_kw < modes2
            ? x_row[(index / lane_width) * modes2 + src_kw]
            : make_float2(0.0f, 0.0f);
    }
    __syncthreads();

    if (kw >= modes2 || oc_base >= out_channels) {
        return;
    }
    const bool has_oc1 = (oc_base + 1) < out_channels;
    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;

    const int64_t weight_kh_stride =
        static_cast<int64_t>(out_channels) * in_channels * modes2;
    const int64_t weight_oc_stride = static_cast<int64_t>(in_channels) * modes2;
    const float2* weight0 =
        weight_mode_lane + static_cast<int64_t>(kh_packed) * weight_kh_stride
        + static_cast<int64_t>(oc_base) * weight_oc_stride + kw;
    const float2* weight1 = weight0 + weight_oc_stride;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic * lane_width + threadIdx.x];
        const float2 w0 = __ldcg(weight0 + static_cast<int64_t>(ic) * modes2);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        if (has_oc1) {
            const float2 w1 = __ldcg(weight1 + static_cast<int64_t>(ic) * modes2);
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    const int dst_h = (kh_packed < modes1)
        ? kh_packed
        : (height - modes1 + kh_packed - modes1);
    full[(static_cast<int64_t>(oc_base) * height + dst_h) * width_half + kw] =
        make_float2(acc0_r, acc0_i);
    if (has_oc1) {
        full[(static_cast<int64_t>(oc_base + 1) * height + dst_h) * width_half + kw] =
            make_float2(acc1_r, acc1_i);
    }

    const int middle_height = height - 2 * modes1;
    for (int middle_row = kh_packed; middle_row < middle_height;
         middle_row += 2 * modes1) {
        const int dst_middle_h = modes1 + middle_row;
        full[(static_cast<int64_t>(oc_base) * height + dst_middle_h) * width_half + kw] =
            make_float2(0.0f, 0.0f);
        if (has_oc1) {
            full[(static_cast<int64_t>(oc_base + 1) * height + dst_middle_h) * width_half + kw] =
                make_float2(0.0f, 0.0f);
        }
    }
}

__global__ void direct_batched_complex_gemv_bs1_oc4_scatter_full_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc_quad = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_quad * 4;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + (static_cast<long long>(p) * in_channels * out_channels)) + (oc_quad * 2);
    const int out_channel_pairs = out_channels / 2;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs];
        const float4 w23 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs + 1];
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        const float2 w2 = make_float2(w23.x, w23.y);
        const float2 w3 = make_float2(w23.z, w23.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
        acc2_r += x.x * w2.x - x.y * w2.y;
        acc2_i += x.x * w2.y + x.y * w2.x;
        acc3_r += x.x * w3.x - x.y * w3.y;
        acc3_i += x.x * w3.y + x.y * w3.x;
    }

    const int kw = p % modes2;
    const int dst_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    full[((static_cast<int64_t>(oc_base) * height + dst_h) * width_half) + kw] =
        make_float2(acc0_r, acc0_i);
    full[((static_cast<int64_t>(oc_base + 1) * height + dst_h) * width_half) + kw] =
        make_float2(acc1_r, acc1_i);
    full[((static_cast<int64_t>(oc_base + 2) * height + dst_h) * width_half) + kw] =
        make_float2(acc2_r, acc2_i);
    full[((static_cast<int64_t>(oc_base + 3) * height + dst_h) * width_half) + kw] =
        make_float2(acc3_r, acc3_i);
}

__global__ void direct_batched_complex_gemv_bs1_oc2_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float2* w_ptr = packed_weight + (static_cast<long long>(p) * in_channels * out_channels);

    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    const bool has_oc1 = (oc_base + 1) < out_channels;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels + oc_base;
        float2 w0;
        float2 w1;
        if (has_oc1) {
            const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
            w0 = make_float2(w01.x, w01.y);
            w1 = make_float2(w01.z, w01.w);
        } else {
            w0 = w_ic[0];
            w1 = make_float2(0.0f, 0.0f);
        }
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        if (has_oc1) {
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    if (has_oc1) {
        y_ptr[1] = make_float2(acc1_r, acc1_i);
    }
}

__global__ void direct_batched_complex_gemv_bs1_oc2_exact_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + (static_cast<long long>(p) * in_channels * out_channels)) + oc_pair;
    const int out_channel_pairs = out_channels / 2;

    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs];
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
}

template <int CACHE_POLICY>
__device__ __forceinline__ float4 load_weight_float4(const float4* ptr) {
    if constexpr (CACHE_POLICY == 0 || CACHE_POLICY == 2) {
        return __ldcg(ptr);
    } else {
        return __ldcs(ptr);
    }
}

template <int CACHE_POLICY, int UNROLL_FACTOR = 4>
__global__ void direct_batched_complex_gemv_bs1_oc2_cache_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + (static_cast<long long>(p) * in_channels * out_channels)) + oc_pair;
    const int out_channel_pairs = out_channels / 2;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;

    if constexpr (UNROLL_FACTOR == 32) {
        // Experimental ILP4: four independent FP32 accumulation chains.
        // This changes reduction order, not precision or dense-weight semantics.
        float r0[4] = {}, i0[4] = {}, r1[4] = {}, i1[4] = {};
        for (int base = 0; base < in_channels; base += 4) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int ic = base + j;
                if (ic < in_channels) {
                    const float2 x = x_shared[ic];
                    const float4 w = load_weight_float4<CACHE_POLICY>(
                        w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
                    r0[j] += x.x * w.x - x.y * w.y;
                    i0[j] += x.x * w.y + x.y * w.x;
                    r1[j] += x.x * w.z - x.y * w.w;
                    i1[j] += x.x * w.w + x.y * w.z;
                }
            }
        }
        acc0_r = (r0[0] + r0[1]) + (r0[2] + r0[3]);
        acc0_i = (i0[0] + i0[1]) + (i0[2] + i0[3]);
        acc1_r = (r1[0] + r1[1]) + (r1[2] + r1[3]);
        acc1_i = (i1[0] + i1[1]) + (i1[2] + i1[3]);
    } else if constexpr (CACHE_POLICY >= 2) {
        float4 prefetched = load_weight_float4<CACHE_POLICY>(w4_ptr);
#pragma unroll UNROLL_FACTOR
        for (int ic = 0; ic < in_channels; ++ic) {
            const float4 w01 = prefetched;
            if (ic + 1 < in_channels) {
                prefetched = load_weight_float4<CACHE_POLICY>(
                    w4_ptr + static_cast<long long>(ic + 1) * out_channel_pairs);
            }
            const float2 x = x_shared[ic];
            const float2 w0 = make_float2(w01.x, w01.y);
            const float2 w1 = make_float2(w01.z, w01.w);
            acc0_r += x.x * w0.x - x.y * w0.y;
            acc0_i += x.x * w0.y + x.y * w0.x;
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    } else {
#pragma unroll UNROLL_FACTOR
        for (int ic = 0; ic < in_channels; ++ic) {
            const float2 x = x_shared[ic];
            const float4 w01 = load_weight_float4<CACHE_POLICY>(
                w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
            const float2 w0 = make_float2(w01.x, w01.y);
            const float2 w1 = make_float2(w01.z, w01.w);
            acc0_r += x.x * w0.x - x.y * w0.y;
            acc0_i += x.x * w0.y + x.y * w0.x;
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
}

template <int MODE_GROUP>
__global__ void direct_batched_complex_gemv_bs1_oc2_cg_mode_group_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ mode_group_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    static_assert(
        MODE_GROUP == 2 || MODE_GROUP == 4 || MODE_GROUP == 8 || MODE_GROUP == 16,
        "Unsupported mode group.");
    extern __shared__ float2 x_shared[];
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();
    if (oc_base >= out_channels) {
        return;
    }

    // Static preparation changes [P,Cin,Cout] into
    // [P/MODE_GROUP,Cin,MODE_GROUP,Cout].  Consecutively scheduled mode CTAs
    // therefore read adjacent Cout-wide rows for each input channel while
    // retaining the current one-mode-per-CTA X reuse and output mapping.
    const int mode_group_index = p / MODE_GROUP;
    const int mode_lane = p % MODE_GROUP;
    const int out_channel_pairs = out_channels / 2;
    const int grouped_ic_stride_pairs = MODE_GROUP * out_channel_pairs;
    const int64_t group_base_complex =
        static_cast<int64_t>(mode_group_index) * in_channels * MODE_GROUP * out_channels;
    const int64_t lane_base_complex =
        group_base_complex + static_cast<int64_t>(mode_lane) * out_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        mode_group_weight + lane_base_complex) + oc_pair;

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = __ldcg(
            w4_ptr + static_cast<long long>(ic) * grouped_ic_stride_pairs);
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
}

__global__ void direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int mode_stride) {
    extern __shared__ float2 x_shared[];
    const int raw_p = blockIdx.y;
    // The wrapper requires a power-of-two P and an odd stride, so this maps
    // every logical mode exactly once while changing only CTA issue order.
    const int p = (raw_p * mode_stride) & (packed_modes - 1);
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + static_cast<long long>(p) * in_channels * out_channels) + oc_pair;
    const int out_channel_pairs = out_channels / 2;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();
    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
#pragma unroll 8
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = __ldcg(
            w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
    }
    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
}

// Keep the matrix body [Cin,Cout] unchanged, but allow a small gap between
// consecutive mode matrices.  For C=128 the natural 128-KiB power-of-two
// mode stride can align simultaneously resident CTAs to the same L2/HBM
// partition pattern.  Padding only the static prepared weight organization
// breaks that stride without changing arithmetic or bytes actually loaded.
__global__ void direct_batched_complex_gemv_bs1_oc2_cg_padded_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ padded_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int weight_stride_complex) {
    extern __shared__ float2 x_shared[];
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        padded_weight + static_cast<long long>(p) * weight_stride_complex) + oc_pair;
    const int out_channel_pairs = out_channels / 2;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }
    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = __ldcg(
            w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
}

__global__ void direct_batched_complex_gemv_bs1_oc2_cg_persistent_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int worker_blocks) {
    extern __shared__ float2 x_shared[];
    const int oc_pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int worker = blockIdx.y;
    const int out_channel_pairs = out_channels / 2;

    for (int p = worker; p < packed_modes; p += worker_blocks) {
        const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
        for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
            x_shared[ic] = x_ptr[ic];
        }
        __syncthreads();

        if (oc_base < out_channels) {
            const float4* w4_ptr = reinterpret_cast<const float4*>(
                packed_weight + static_cast<long long>(p) * in_channels * out_channels) + oc_pair;
            float acc0_r = 0.0f;
            float acc0_i = 0.0f;
            float acc1_r = 0.0f;
            float acc1_i = 0.0f;
#pragma unroll 4
            for (int ic = 0; ic < in_channels; ++ic) {
                const float2 x = x_shared[ic];
                const float4 w01 = __ldcg(
                    w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
                const float2 w0 = make_float2(w01.x, w01.y);
                const float2 w1 = make_float2(w01.z, w01.w);
                acc0_r += x.x * w0.x - x.y * w0.y;
                acc0_i += x.x * w0.y + x.y * w0.x;
                acc1_r += x.x * w1.x - x.y * w1.y;
                acc1_i += x.x * w1.y + x.y * w1.x;
            }
            float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
            y_ptr[0] = make_float2(acc0_r, acc0_i);
            y_ptr[1] = make_float2(acc1_r, acc1_i);
        }
        __syncthreads();
    }
}

template <int MODES_PER_BLOCK>
__global__ void direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    constexpr int kThreadsPerMode = 64;
    constexpr int kOutputChannelsPerBlock = 2 * kThreadsPerMode;
    extern __shared__ float2 grouped_shared_storage[];
    float2* x_shared = grouped_shared_storage;
    float2* y_shared = x_shared + MODES_PER_BLOCK * in_channels;

    const int mode_local = threadIdx.y;
    const int p = blockIdx.y * MODES_PER_BLOCK + mode_local;
    const int oc_pair = blockIdx.x * kThreadsPerMode + threadIdx.x;
    const int oc_base = oc_pair * 2;
    const int local_oc_base = threadIdx.x * 2;
    const int out_channel_pairs = out_channels / 2;

    if (p < packed_modes) {
        const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
        for (int ic = threadIdx.x; ic < in_channels; ic += kThreadsPerMode) {
            x_shared[mode_local * in_channels + ic] = x_ptr[ic];
        }
    }
    __syncthreads();

    if (p < packed_modes && oc_base < out_channels) {
        const float4* w4_ptr = reinterpret_cast<const float4*>(
            packed_weight + static_cast<long long>(p) * in_channels * out_channels) + oc_pair;
        float acc0_r = 0.0f;
        float acc0_i = 0.0f;
        float acc1_r = 0.0f;
        float acc1_i = 0.0f;
#pragma unroll 4
        for (int ic = 0; ic < in_channels; ++ic) {
            const float2 x = x_shared[mode_local * in_channels + ic];
            const float4 w01 = __ldcg(
                w4_ptr + static_cast<long long>(ic) * out_channel_pairs);
            const float2 w0 = make_float2(w01.x, w01.y);
            const float2 w1 = make_float2(w01.z, w01.w);
            acc0_r += x.x * w0.x - x.y * w0.y;
            acc0_i += x.x * w0.y + x.y * w0.x;
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
        y_shared[local_oc_base * MODES_PER_BLOCK + mode_local] =
            make_float2(acc0_r, acc0_i);
        if (oc_base + 1 < out_channels) {
            y_shared[(local_oc_base + 1) * MODES_PER_BLOCK + mode_local] =
                make_float2(acc1_r, acc1_i);
        }
    }
    __syncthreads();

    const int tid = mode_local * kThreadsPerMode + threadIdx.x;
    const int threads_per_block = kThreadsPerMode * MODES_PER_BLOCK;
    const int tile_elements = kOutputChannelsPerBlock * MODES_PER_BLOCK;
    for (int index = tid; index < tile_elements; index += threads_per_block) {
        const int local_oc = index / MODES_PER_BLOCK;
        const int store_mode_local = index % MODES_PER_BLOCK;
        const int store_p = blockIdx.y * MODES_PER_BLOCK + store_mode_local;
        const int store_oc = blockIdx.x * kOutputChannelsPerBlock + local_oc;
        if (store_p >= packed_modes || store_oc >= out_channels) {
            continue;
        }
        const int kw = store_p % modes2;
        const int dst_h = packed_mode_to_dst_h(store_p, height, modes1, modes2);
        full[(static_cast<int64_t>(store_oc) * height + dst_h) * width_half + kw] =
            y_shared[local_oc * MODES_PER_BLOCK + store_mode_local];

        const int middle_mode_count = (height - 2 * modes1) * modes2;
        for (int middle_index = store_p; middle_index < middle_mode_count;
             middle_index += packed_modes) {
            const int middle_h = modes1 + middle_index / modes2;
            const int middle_w = middle_index % modes2;
            full[(static_cast<int64_t>(store_oc) * height + middle_h) * width_half + middle_w] =
                make_float2(0.0f, 0.0f);
        }
    }
}

__global__ void direct_batched_complex_gemv_bs1_oc4_exact_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_quad = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_quad * 4;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + (static_cast<long long>(p) * in_channels * out_channels)) + (oc_quad * 2);
    const int out_channel_pairs = out_channels / 2;

    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4 w01 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs];
        const float4 w23 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs + 1];
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        const float2 w2 = make_float2(w23.x, w23.y);
        const float2 w3 = make_float2(w23.z, w23.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
        acc2_r += x.x * w2.x - x.y * w2.y;
        acc2_i += x.x * w2.y + x.y * w2.x;
        acc3_r += x.x * w3.x - x.y * w3.y;
        acc3_i += x.x * w3.y + x.y * w3.x;
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
    y_ptr[2] = make_float2(acc2_r, acc2_i);
    y_ptr[3] = make_float2(acc3_r, acc3_i);
}

template <int CACHE_POLICY>
__global__ void direct_batched_complex_gemv_bs1_oc4_cache_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc_quad = blockIdx.x * blockDim.x + threadIdx.x;
    const int oc_base = oc_quad * 4;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }
    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + static_cast<long long>(p) * in_channels * out_channels) + (oc_quad * 2);
    const int out_channel_pairs = out_channels / 2;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();
    if (oc_base >= out_channels) {
        return;
    }

    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float4* w_ic = w4_ptr + static_cast<long long>(ic) * out_channel_pairs;
        const float4 w01 = load_weight_float4<CACHE_POLICY>(w_ic);
        const float4 w23 = load_weight_float4<CACHE_POLICY>(w_ic + 1);
        const float2 w0 = make_float2(w01.x, w01.y);
        const float2 w1 = make_float2(w01.z, w01.w);
        const float2 w2 = make_float2(w23.x, w23.y);
        const float2 w3 = make_float2(w23.z, w23.w);
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        acc1_r += x.x * w1.x - x.y * w1.y;
        acc1_i += x.x * w1.y + x.y * w1.x;
        acc2_r += x.x * w2.x - x.y * w2.y;
        acc2_i += x.x * w2.y + x.y * w2.x;
        acc3_r += x.x * w3.x - x.y * w3.y;
        acc3_i += x.x * w3.y + x.y * w3.x;
    }
    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
    y_ptr[2] = make_float2(acc2_r, acc2_i);
    y_ptr[3] = make_float2(acc3_r, acc3_i);
}

template <int ModesPerBlock>
__global__ void direct_batched_complex_gemv_bs1_oc4_modewarp_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    static_assert(ModesPerBlock == 2 || ModesPerBlock == 4, "Unsupported mode-warp count.");
    extern __shared__ float2 x_shared[];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int p = blockIdx.y * ModesPerBlock + warp;
    const int oc_base = (blockIdx.x * 32 + lane) * 4;
    if (warp >= ModesPerBlock || p >= packed_modes) {
        return;
    }

    float2* x_warp_shared = x_shared + static_cast<long long>(warp) * in_channels;
    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    for (int ic = lane; ic < in_channels; ic += 32) {
        x_warp_shared[ic] = x_ptr[ic];
    }
    __syncwarp();
    if (oc_base >= out_channels) {
        return;
    }

    const int out_channel_pairs = out_channels / 2;
    const int oc_pair = oc_base / 2;
    const float4* w4_ptr = reinterpret_cast<const float4*>(
        packed_weight + static_cast<long long>(p) * in_channels * out_channels) + oc_pair;
    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    float acc2_r = 0.0f;
    float acc2_i = 0.0f;
    float acc3_r = 0.0f;
    float acc3_i = 0.0f;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_warp_shared[ic];
        const float4 w01 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs];
        const float4 w23 = w4_ptr[static_cast<long long>(ic) * out_channel_pairs + 1];
        acc0_r += x.x * w01.x - x.y * w01.y;
        acc0_i += x.x * w01.y + x.y * w01.x;
        acc1_r += x.x * w01.z - x.y * w01.w;
        acc1_i += x.x * w01.w + x.y * w01.z;
        acc2_r += x.x * w23.x - x.y * w23.y;
        acc2_i += x.x * w23.y + x.y * w23.x;
        acc3_r += x.x * w23.z - x.y * w23.w;
        acc3_i += x.x * w23.w + x.y * w23.z;
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    y_ptr[1] = make_float2(acc1_r, acc1_i);
    y_ptr[2] = make_float2(acc2_r, acc2_i);
    y_ptr[3] = make_float2(acc3_r, acc3_i);
}

__global__ void direct_batched_complex_gemv_bs1_warpk_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    constexpr int kWarpsPerBlock = 4;
    constexpr int kOcPerWarp = 8;
    constexpr unsigned kFullMask = 0xffffffffu;

    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const int tid = threadIdx.x;
    for (int ic = tid; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_modes[static_cast<long long>(p) * in_channels + ic];
    }
    __syncthreads();

    const int warp_id = tid >> 5;
    if (warp_id >= kWarpsPerBlock) {
        return;
    }
    const int lane = tid & 31;
    const int oc_lane = lane & (kOcPerWarp - 1);
    const int k_lane = lane >> 3;
    const int oc = blockIdx.x * (kWarpsPerBlock * kOcPerWarp) + warp_id * kOcPerWarp + oc_lane;

    float acc_r = 0.0f;
    float acc_i = 0.0f;
    if (oc < out_channels) {
        const float2* w_ptr =
            packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
#pragma unroll 4
        for (int ic = k_lane; ic < in_channels; ic += 4) {
            const float2 x = x_shared[ic];
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            acc_r += x.x * w.x - x.y * w.y;
            acc_i += x.x * w.y + x.y * w.x;
        }
    }

    acc_r += __shfl_down_sync(kFullMask, acc_r, 16);
    acc_i += __shfl_down_sync(kFullMask, acc_i, 16);
    acc_r += __shfl_down_sync(kFullMask, acc_r, 8);
    acc_i += __shfl_down_sync(kFullMask, acc_i, 8);

    if (k_lane == 0 && oc < out_channels) {
        y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(acc_r, acc_i);
    }
}

template <int OutputsPerLane>
__global__ void direct_batched_complex_gemv_bs1_persistent_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int worker_blocks) {
    extern __shared__ float2 x_shared[];
    const int lane = threadIdx.x;
    const int worker = blockIdx.y;
    const int output_tile = OutputsPerLane * 32;
    const int oc_base = blockIdx.x * output_tile + lane * OutputsPerLane;

    for (int p = worker; p < packed_modes; p += worker_blocks) {
        const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
        for (int ic = lane; ic < in_channels; ic += 32) {
            x_shared[ic] = x_ptr[ic];
        }
        __syncwarp();

        float acc0_r = 0.0f;
        float acc0_i = 0.0f;
        float acc1_r = 0.0f;
        float acc1_i = 0.0f;
        float acc2_r = 0.0f;
        float acc2_i = 0.0f;
        float acc3_r = 0.0f;
        float acc3_i = 0.0f;

        if (oc_base < out_channels) {
            const float2* w_ptr =
                packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc_base;
#pragma unroll 4
            for (int ic = 0; ic < in_channels; ++ic) {
                const float2 x = x_shared[ic];
                const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels;

                float2 w0 = w_ic[0];
                float2 w1 = make_float2(0.0f, 0.0f);
                float2 w2 = make_float2(0.0f, 0.0f);
                float2 w3 = make_float2(0.0f, 0.0f);
                if constexpr (OutputsPerLane == 2) {
                    if ((oc_base + 1) < out_channels) {
                        const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
                        w0 = make_float2(w01.x, w01.y);
                        w1 = make_float2(w01.z, w01.w);
                    }
                } else if constexpr (OutputsPerLane == 4) {
                    if ((oc_base + 3) < out_channels) {
                        const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
                        const float4 w23 = *(reinterpret_cast<const float4*>(w_ic) + 1);
                        w0 = make_float2(w01.x, w01.y);
                        w1 = make_float2(w01.z, w01.w);
                        w2 = make_float2(w23.x, w23.y);
                        w3 = make_float2(w23.z, w23.w);
                    } else {
                        if ((oc_base + 1) < out_channels) {
                            w1 = w_ic[1];
                        }
                        if ((oc_base + 2) < out_channels) {
                            w2 = w_ic[2];
                        }
                    }
                }

                acc0_r += x.x * w0.x - x.y * w0.y;
                acc0_i += x.x * w0.y + x.y * w0.x;
                if constexpr (OutputsPerLane >= 2) {
                    if ((oc_base + 1) < out_channels) {
                        acc1_r += x.x * w1.x - x.y * w1.y;
                        acc1_i += x.x * w1.y + x.y * w1.x;
                    }
                }
                if constexpr (OutputsPerLane == 4) {
                    if ((oc_base + 2) < out_channels) {
                        acc2_r += x.x * w2.x - x.y * w2.y;
                        acc2_i += x.x * w2.y + x.y * w2.x;
                    }
                    if ((oc_base + 3) < out_channels) {
                        acc3_r += x.x * w3.x - x.y * w3.y;
                        acc3_i += x.x * w3.y + x.y * w3.x;
                    }
                }
            }

            float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
            y_ptr[0] = make_float2(acc0_r, acc0_i);
            if constexpr (OutputsPerLane >= 2) {
                if ((oc_base + 1) < out_channels) {
                    y_ptr[1] = make_float2(acc1_r, acc1_i);
                }
            }
            if constexpr (OutputsPerLane == 4) {
                if ((oc_base + 2) < out_channels) {
                    y_ptr[2] = make_float2(acc2_r, acc2_i);
                }
                if ((oc_base + 3) < out_channels) {
                    y_ptr[3] = make_float2(acc3_r, acc3_i);
                }
            }
        }
        __syncwarp();
    }
}

__global__ void direct_batched_complex_gemv_bs1_splitk32_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float partial[];
    float* partial_r = partial;
    float* partial_i = partial + 4 * 32;
    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int oc = blockIdx.x * 32 + lane;
    const int p = blockIdx.y;
    if (p >= packed_modes || split >= 4) {
        return;
    }

    float acc_r = 0.0f;
    float acc_i = 0.0f;
    if (oc < out_channels) {
        const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
        for (int ic = split; ic < in_channels; ic += 4) {
            const float2 x = x_ptr[ic];
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            acc_r += x.x * w.x - x.y * w.y;
            acc_i += x.x * w.y + x.y * w.x;
        }
    }
    const int partial_idx = split * 32 + lane;
    partial_r[partial_idx] = acc_r;
    partial_i[partial_idx] = acc_i;
    __syncthreads();

    if (split == 0 && oc < out_channels) {
        float sum_r = 0.0f;
        float sum_i = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = s * 32 + lane;
            sum_r += partial_r[idx];
            sum_i += partial_i[idx];
        }
        y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(sum_r, sum_i);
    }
}

__global__ void direct_batched_complex_gemv_bs1_splitk8_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    constexpr int kSplits = 8;
    constexpr int kTileOC = 32;
    extern __shared__ float partial[];
    float* partial_r = partial;
    float* partial_i = partial + kSplits * kTileOC;
    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int oc = blockIdx.x * kTileOC + lane;
    const int p = blockIdx.y;
    if (p >= packed_modes || split >= kSplits) {
        return;
    }

    float acc_r = 0.0f;
    float acc_i = 0.0f;
    if (oc < out_channels) {
        const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
        for (int ic = split; ic < in_channels; ic += kSplits) {
            const float2 x = x_ptr[ic];
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            acc_r += x.x * w.x - x.y * w.y;
            acc_i += x.x * w.y + x.y * w.x;
        }
    }
    const int partial_idx = split * kTileOC + lane;
    partial_r[partial_idx] = acc_r;
    partial_i[partial_idx] = acc_i;
    __syncthreads();

    if (split == 0 && oc < out_channels) {
        float sum_r = 0.0f;
        float sum_i = 0.0f;
#pragma unroll
        for (int s = 0; s < kSplits; ++s) {
            const int idx = s * kTileOC + lane;
            sum_r += partial_r[idx];
            sum_i += partial_i[idx];
        }
        y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(sum_r, sum_i);
    }
}

__global__ void direct_batched_complex_gemv_bs1_splitk32_scatter_full_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float partial[];
    float* partial_r = partial;
    float* partial_i = partial + 4 * 32;
    const int lane = threadIdx.x & 31;
    const int split = threadIdx.x >> 5;
    const int oc = blockIdx.x * 32 + lane;
    const int p = blockIdx.y;
    if (p >= packed_modes || split >= 4) {
        return;
    }

    float acc_r = 0.0f;
    float acc_i = 0.0f;
    if (oc < out_channels) {
        const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
        const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
        for (int ic = split; ic < in_channels; ic += 4) {
            const float2 x = x_ptr[ic];
            const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
            acc_r += x.x * w.x - x.y * w.y;
            acc_i += x.x * w.y + x.y * w.x;
        }
    }
    const int partial_idx = split * 32 + lane;
    partial_r[partial_idx] = acc_r;
    partial_i[partial_idx] = acc_i;
    __syncthreads();

    if (split == 0 && oc < out_channels) {
        float sum_r = 0.0f;
        float sum_i = 0.0f;
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int idx = s * 32 + lane;
            sum_r += partial_r[idx];
            sum_i += partial_i[idx];
        }
        const int kw = p % modes2;
        const int dst_h = packed_mode_to_dst_h(p, height, modes1, modes2);
        full[((static_cast<int64_t>(oc) * height + dst_h) * width_half) + kw] = make_float2(sum_r, sum_i);
    }
}

torch::Tensor direct_batched_complex_gemv_bs1_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_out_cuda requires batch size == 1.");

    const bool use_oc4_exact_kernel = (out_channels >= 128) && ((out_channels % 4) == 0) && ((in_channels % 4) == 0);
    const bool use_oc2_exact_kernel = (out_channels >= 128) && ((out_channels % 2) == 0);
    const bool use_oc2_kernel = (!use_oc4_exact_kernel) && (!use_oc2_exact_kernel) && (out_channels >= 64);
    const int threads = (out_channels <= 64) ? 32 : ((out_channels <= 128) ? 64 : 128);
    const dim3 block(threads, 1, 1);
    const int outputs_per_block =
        use_oc4_exact_kernel ? (threads * 4) : ((use_oc2_exact_kernel || use_oc2_kernel) ? (threads * 2) : threads);
    const dim3 grid((out_channels + outputs_per_block - 1) / outputs_per_block, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if (use_oc4_exact_kernel) {
        direct_batched_complex_gemv_bs1_oc4_exact_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    } else if (use_oc2_exact_kernel) {
        direct_batched_complex_gemv_bs1_oc2_exact_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    } else if (use_oc2_kernel) {
        direct_batched_complex_gemv_bs1_oc2_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    } else {
        direct_batched_complex_gemv_bs1_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    }
      CUDA_CHECK(cudaGetLastError());
      return y_modes_workspace;
  }

torch::Tensor direct_batched_complex_gemv_bs1_oc1_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_oc1_out_cuda requires batch size == 1.");

    const int threads = (out_channels <= 32) ? 32 : ((out_channels <= 64) ? 64 : 128);
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + threads - 1) / threads, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc1_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_oc2_out_cuda requires batch size == 1.");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const int outputs_per_block = threads * 2;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + outputs_per_block - 1) / outputs_per_block, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if ((out_channels % 2) == 0) {
        direct_batched_complex_gemv_bs1_oc2_exact_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    } else {
        direct_batched_complex_gemv_bs1_oc2_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cache_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int cache_policy) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "oc2 cache-policy GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "oc2 cache-policy GEMV requires even Cout.");
    TORCH_CHECK(cache_policy >= 0 && cache_policy <= 3, "cache_policy must be in [0, 3].");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if (cache_policy == 0) {
        direct_batched_complex_gemv_bs1_oc2_cache_kernel<0><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    } else if (cache_policy == 1) {
        direct_batched_complex_gemv_bs1_oc2_cache_kernel<1><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    } else if (cache_policy == 2) {
        direct_batched_complex_gemv_bs1_oc2_cache_kernel<2><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    } else {
        direct_batched_complex_gemv_bs1_oc2_cache_kernel<3><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_unroll_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int unroll_factor) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "OC2-CG unroll GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "OC2-CG unroll GEMV requires even Cout.");

    const int threads = unroll_factor == 64 ? 128 :
        (unroll_factor == 128 ? 32 : ((out_channels <= 64) ? 32 : 64));
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
#define LAUNCH_UNROLL(FACTOR) \
    direct_batched_complex_gemv_bs1_oc2_cache_kernel<0, FACTOR><<< \
        grid, block, shared_bytes, stream>>>( \
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()), \
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()), \
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()), \
        packed_modes, in_channels, out_channels)
    if (unroll_factor == 1) {
        LAUNCH_UNROLL(1);
    } else if (unroll_factor == 2) {
        LAUNCH_UNROLL(2);
    } else if (unroll_factor == 4) {
        LAUNCH_UNROLL(4);
    } else if (unroll_factor == 8) {
        LAUNCH_UNROLL(8);
    } else if (unroll_factor == 16) {
        LAUNCH_UNROLL(16);
    } else if (unroll_factor == 32) {
        LAUNCH_UNROLL(32);
    } else if (unroll_factor == 64 || unroll_factor == 128) {
        LAUNCH_UNROLL(8);
    } else {
        TORCH_CHECK(false, "unroll_factor must be one of 1, 2, 4, 8, or 16.");
    }
#undef LAUNCH_UNROLL
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int unroll_factor,
    int64_t window_bytes,
    double hit_ratio) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "OC2-CG L2 GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "OC2-CG L2 GEMV requires even Cout.");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    const auto* x_ptr = reinterpret_cast<const float2*>(
        x_modes_workspace.data_ptr<c10::complex<float>>());
    const auto* weight_ptr = reinterpret_cast<const float2*>(
        packed_weight.data_ptr<c10::complex<float>>());
    auto* output_ptr = reinterpret_cast<float2*>(
        y_modes_workspace.data_ptr<c10::complex<float>>());

    cudaLaunchAttribute attribute{};
    attribute.id = cudaLaunchAttributeAccessPolicyWindow;
    attribute.val.accessPolicyWindow.base_ptr = const_cast<float2*>(weight_ptr);
    attribute.val.accessPolicyWindow.num_bytes = static_cast<size_t>(window_bytes);
    attribute.val.accessPolicyWindow.hitRatio = static_cast<float>(hit_ratio);
    attribute.val.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attribute.val.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;

    cudaLaunchConfig_t config{};
    config.gridDim = grid;
    config.blockDim = block;
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = 1;

#define LAUNCH_UNROLL_L2(FACTOR) \
    CUDA_CHECK(cudaLaunchKernelEx( \
        &config, \
        direct_batched_complex_gemv_bs1_oc2_cache_kernel<0, FACTOR>, \
        x_ptr, \
        weight_ptr, \
        output_ptr, \
        packed_modes, \
        in_channels, \
        out_channels))
    if (unroll_factor == 1) {
        LAUNCH_UNROLL_L2(1);
    } else if (unroll_factor == 2) {
        LAUNCH_UNROLL_L2(2);
    } else if (unroll_factor == 4) {
        LAUNCH_UNROLL_L2(4);
    } else if (unroll_factor == 8) {
        LAUNCH_UNROLL_L2(8);
    } else if (unroll_factor == 16) {
        LAUNCH_UNROLL_L2(16);
    } else {
        TORCH_CHECK(false, "unroll_factor must be one of 1, 2, 4, 8, or 16.");
    }
#undef LAUNCH_UNROLL_L2
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int mode_stride) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "OC2-CG mode-swizzle GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "OC2-CG mode-swizzle GEMV requires even Cout.");
    TORCH_CHECK(
        packed_modes > 0 && (packed_modes & (packed_modes - 1)) == 0,
        "OC2-CG mode-swizzle GEMV requires a power-of-two packed mode count.");
    TORCH_CHECK(mode_stride > 0 && (mode_stride & 1) == 1, "mode_stride must be positive and odd.");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_kernel<<<
        grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels,
        mode_stride);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor mode_group_weight,
    torch::Tensor y_modes_workspace,
    int mode_group) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(y_modes_workspace.size(2));
    TORCH_CHECK(batch == 1, "mode-group OC2-CG GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "mode-group OC2-CG GEMV requires even Cout.");
    TORCH_CHECK((packed_modes % mode_group) == 0, "packed mode count must divide mode group.");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
#define LAUNCH_MODE_GROUP(GROUP) \
    direct_batched_complex_gemv_bs1_oc2_cg_mode_group_kernel<GROUP><<< \
        grid, block, shared_bytes, stream>>>( \
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()), \
        reinterpret_cast<const float2*>(mode_group_weight.data_ptr<c10::complex<float>>()), \
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()), \
        packed_modes, in_channels, out_channels)
    if (mode_group == 2) {
        LAUNCH_MODE_GROUP(2);
    } else if (mode_group == 4) {
        LAUNCH_MODE_GROUP(4);
    } else if (mode_group == 8) {
        LAUNCH_MODE_GROUP(8);
    } else if (mode_group == 16) {
        LAUNCH_MODE_GROUP(16);
    } else {
        TORCH_CHECK(false, "mode_group must be one of 2, 4, 8, or 16.");
    }
#undef LAUNCH_MODE_GROUP
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_padded_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor padded_weight,
    torch::Tensor y_modes_workspace,
    int out_channels) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int weight_stride_complex = static_cast<int>(padded_weight.size(1));
    TORCH_CHECK(batch == 1, "padded OC2-CG GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "padded OC2-CG GEMV requires even Cout.");
    TORCH_CHECK(
        weight_stride_complex >= in_channels * out_channels,
        "padded weight stride is smaller than the matrix body.");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc2_cg_padded_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(padded_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels,
        weight_stride_complex);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_persistent_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int blocks_per_sm) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "persistent OC2-CG GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "persistent OC2-CG GEMV requires even Cout.");
    TORCH_CHECK(blocks_per_sm > 0, "blocks_per_sm must be positive.");

    const cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    const int worker_blocks = std::max(
        1,
        std::min(packed_modes, prop->multiProcessorCount * blocks_per_sm));
    constexpr int threads = 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), worker_blocks, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc2_cg_persistent_kernel<<<
        grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels,
        worker_blocks);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int modes_per_block) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    TORCH_CHECK(batch == 1, "grouped direct OC2-CG GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "grouped direct OC2-CG GEMV requires even Cout.");
    TORCH_CHECK(
        modes_per_block == 2 || modes_per_block == 4 || modes_per_block == 8,
        "modes_per_block must be 2, 4, or 8.");

    constexpr int threads_per_mode = 64;
    const dim3 block(threads_per_mode, modes_per_block, 1);
    const dim3 grid(
        (out_channels + 2 * threads_per_mode - 1) / (2 * threads_per_mode),
        (packed_modes + modes_per_block - 1) / modes_per_block,
        1);
    const size_t shared_bytes = static_cast<size_t>(modes_per_block)
        * static_cast<size_t>(in_channels + 2 * threads_per_mode) * sizeof(float2);
#define LAUNCH_GROUP_DIRECT(MODES) \
    direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_kernel<MODES><<< \
        grid, block, shared_bytes, stream>>>( \
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()), \
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()), \
        reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()), \
        packed_modes, in_channels, out_channels, height, width_half, modes1, modes2)
    if (modes_per_block == 2) {
        LAUNCH_GROUP_DIRECT(2);
    } else if (modes_per_block == 4) {
        LAUNCH_GROUP_DIRECT(4);
    } else {
        LAUNCH_GROUP_DIRECT(8);
    }
#undef LAUNCH_GROUP_DIRECT
    CUDA_CHECK(cudaGetLastError());
    return full_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc4_t32_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int cache_policy) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "oc4-t32 GEMV requires batch size == 1.");
    TORCH_CHECK(out_channels >= 128 && (out_channels % 4) == 0, "oc4-t32 GEMV requires Cout>=128 divisible by 4.");
    TORCH_CHECK(cache_policy >= -1 && cache_policy <= 1, "oc4-t32 cache_policy must be -1, 0, or 1.");

    constexpr int threads = 32;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 4 * threads - 1) / (4 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if (cache_policy < 0) {
        direct_batched_complex_gemv_bs1_oc4_exact_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    } else if (cache_policy == 0) {
        direct_batched_complex_gemv_bs1_oc4_cache_kernel<0><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    } else {
        direct_batched_complex_gemv_bs1_oc4_cache_kernel<1><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes, in_channels, out_channels);
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_t32_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "oc2-t32 GEMV requires batch size == 1.");
    TORCH_CHECK((out_channels % 2) == 0, "oc2-t32 GEMV requires even Cout.");

    constexpr int threads = 32;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc2_exact_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc4_modewarp_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "oc4 mode-warp GEMV requires batch size == 1.");
    TORCH_CHECK(out_channels >= 128 && (out_channels % 128) == 0, "oc4 mode-warp GEMV requires Cout divisible by 128.");
    TORCH_CHECK(modes_per_block == 2 || modes_per_block == 4, "modes_per_block must be 2 or 4.");

    const dim3 block(modes_per_block * 32, 1, 1);
    const dim3 grid(out_channels / 128, (packed_modes + modes_per_block - 1) / modes_per_block, 1);
    const size_t shared_bytes =
        static_cast<size_t>(modes_per_block) * static_cast<size_t>(in_channels) * sizeof(float2);
    if (modes_per_block == 2) {
        direct_batched_complex_gemv_bs1_oc4_modewarp_kernel<2><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    } else {
        direct_batched_complex_gemv_bs1_oc4_modewarp_kernel<4><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels);
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_warpk_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_warpk_out_cuda requires batch size == 1.");

    constexpr int kThreads = 128;
    constexpr int kOutputsPerBlock = 32;
    const dim3 block(kThreads, 1, 1);
    const dim3 grid((out_channels + kOutputsPerBlock - 1) / kOutputsPerBlock, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_warpk_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

__global__ void direct_batched_complex_gemv_bs1_oc2_warpgroup_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int modes_per_block) {
    extern __shared__ float2 x_shared_base[];
    const int local_thread = threadIdx.x;
    const int mode_lane = local_thread & 63;
    const int mode_group = local_thread >> 6;
    if (mode_group >= modes_per_block) {
        return;
    }

    const int p = blockIdx.y * modes_per_block + mode_group;
    if (p >= packed_modes) {
        return;
    }

    float2* x_shared = x_shared_base + static_cast<int64_t>(mode_group) * in_channels;
    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    for (int ic = mode_lane; ic < in_channels; ic += 64) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    const int oc_base = blockIdx.x * 128 + mode_lane * 2;
    if (oc_base >= out_channels) {
        return;
    }

    const bool has_oc1 = (oc_base + 1) < out_channels;
    const float2* w_ptr =
        packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc_base;
    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels;
        float2 w0;
        float2 w1;
        if (has_oc1) {
            const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
            w0 = make_float2(w01.x, w01.y);
            w1 = make_float2(w01.z, w01.w);
        } else {
            w0 = w_ic[0];
            w1 = make_float2(0.0f, 0.0f);
        }
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        if (has_oc1) {
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    if (has_oc1) {
        y_ptr[1] = make_float2(acc1_r, acc1_i);
    }
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_warpgroup_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_oc2_warpgroup_out_cuda requires batch size == 1.");
    TORCH_CHECK(
        modes_per_block == 2 || modes_per_block == 4,
        "direct_batched_complex_gemv_bs1_oc2_warpgroup_out_cuda requires modes_per_block 2 or 4.");

    if (out_channels < 128) {
        return direct_batched_complex_gemv_bs1_oc2_out_cuda(
            x_modes_workspace,
            packed_weight,
            y_modes_workspace);
    }

    const dim3 block(64 * modes_per_block, 1, 1);
    const dim3 grid((out_channels + 127) / 128, (packed_modes + modes_per_block - 1) / modes_per_block, 1);
    const size_t shared_bytes =
        static_cast<size_t>(modes_per_block) * static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc2_warpgroup_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels,
        modes_per_block);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_persistent_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int blocks_per_sm) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_persistent_out_cuda requires batch size == 1.");
    TORCH_CHECK(blocks_per_sm > 0, "blocks_per_sm must be positive.");

    const cudaDeviceProp* prop = at::cuda::getCurrentDeviceProperties();
    const int outputs_per_lane = (out_channels <= 32) ? 1 : ((out_channels <= 64) ? 2 : 4);
    const int output_tile = outputs_per_lane * 32;
    const int output_tiles = (out_channels + output_tile - 1) / output_tile;
    const int worker_blocks = std::max(1, std::min(packed_modes, prop->multiProcessorCount * blocks_per_sm));
    const dim3 block(32, 1, 1);
    const dim3 grid(output_tiles, worker_blocks, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if (outputs_per_lane == 1) {
        direct_batched_complex_gemv_bs1_persistent_kernel<1><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            worker_blocks);
    } else if (outputs_per_lane == 2) {
        direct_batched_complex_gemv_bs1_persistent_kernel<2><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            worker_blocks);
    } else {
        direct_batched_complex_gemv_bs1_persistent_kernel<4><<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            worker_blocks);
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_splitk32_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_splitk32_out_cuda requires batch size == 1.");

    const dim3 block(4 * 32, 1, 1);
    const dim3 grid((out_channels + 31) / 32, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(4 * 32 * 2) * sizeof(float);
    direct_batched_complex_gemv_bs1_splitk32_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_splitk8_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_splitk8_out_cuda requires batch size == 1.");

    const dim3 block(8 * 32, 1, 1);
    const dim3 grid((out_channels + 31) / 32, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(8 * 32 * 2) * sizeof(float);
    direct_batched_complex_gemv_bs1_splitk8_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_splitk32_scatter_full_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_splitk32_scatter_full_out_cuda requires batch size == 1.");

    CUDA_CHECK(cudaMemsetAsync(
        full_workspace.data_ptr<c10::complex<float>>(),
        0,
        full_workspace.numel() * sizeof(c10::complex<float>),
        stream));

    const dim3 block(4 * 32, 1, 1);
    const dim3 grid((out_channels + 31) / 32, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(4 * 32 * 2) * sizeof(float);
    direct_batched_complex_gemv_bs1_splitk32_scatter_full_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return full_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_scatter_full_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_scatter_full_out_cuda requires batch size == 1.");

    CUDA_CHECK(cudaMemsetAsync(
        full_workspace.data_ptr<c10::complex<float>>(),
        0,
        full_workspace.numel() * sizeof(c10::complex<float>),
        stream));

    const bool use_oc4_kernel = (out_channels >= 128) && ((out_channels % 4) == 0) && ((in_channels % 4) == 0);
    const bool use_oc2_kernel = (!use_oc4_kernel) && (out_channels >= 64);
    const int threads = (out_channels <= 64) ? 32 : ((out_channels <= 128) ? 64 : 128);
    const int outputs_per_block = use_oc4_kernel ? (threads * 4) : (use_oc2_kernel ? (threads * 2) : threads);
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + outputs_per_block - 1) / outputs_per_block, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);

    if (use_oc4_kernel) {
        direct_batched_complex_gemv_bs1_oc4_scatter_full_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    } else if (use_oc2_kernel) {
        direct_batched_complex_gemv_bs1_oc2_scatter_full_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    } else {
        direct_batched_complex_gemv_bs1_scatter_full_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    }
    CUDA_CHECK(cudaGetLastError());
    return full_workspace;
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    TORCH_CHECK(
        batch == 1,
        "direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda requires batch size == 1.");
    TORCH_CHECK(
        (out_channels % 2) == 0,
        "direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda requires even Cout.");

    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + 2 * threads - 1) / (2 * threads), packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_kernel<<<
        grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return full_workspace;
}

torch::Tensor gather_full_low_modes_mode_lane_bs1_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor mode_lane_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());
    const int channels = static_cast<int>(full_workspace.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    constexpr int channel_tile = 8;
    const dim3 block(32, channel_tile, 1);
    const dim3 grid((channels + channel_tile - 1) / channel_tile, 2 * modes1, (modes2 + 31) / 32);
    gather_full_low_modes_mode_lane_bs1_kernel<channel_tile><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(mode_lane_workspace.data_ptr<c10::complex<float>>()),
        channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return mode_lane_workspace;
}

torch::Tensor direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda(
    torch::Tensor x_mode_lane,
    torch::Tensor weight_mode_lane,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int out_channel_tile) {
    const c10::cuda::CUDAGuard device_guard(x_mode_lane.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_mode_lane.get_device());
    const int in_channels = static_cast<int>(x_mode_lane.size(1));
    const int out_channels = static_cast<int>(weight_mode_lane.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    TORCH_CHECK(
        out_channel_tile == 8 || out_channel_tile == 16 ||
        out_channel_tile == 32 || out_channel_tile == 64,
        "mode-lane out_channel_tile must be 8, 16, 32, or 64.");
    const int output_channel_pairs = out_channel_tile / 2;
    const dim3 block(32, output_channel_pairs, 1);
    const dim3 grid(
        (out_channels + out_channel_tile - 1) / out_channel_tile,
        2 * modes1,
        (modes2 + 31) / 32);
    const size_t shared_bytes =
        static_cast<size_t>(in_channels) * std::min(modes2, 32) * sizeof(float2);
    const auto x_ptr = reinterpret_cast<const float2*>(x_mode_lane.data_ptr<c10::complex<float>>());
    const auto weight_ptr = reinterpret_cast<const float2*>(weight_mode_lane.data_ptr<c10::complex<float>>());
    auto* full_ptr = reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>());
#define LAUNCH_MODE_LANE_DIRECT(OC_TILE) \
    CUDA_CHECK(cudaFuncSetAttribute( \
        direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_kernel<OC_TILE>, \
        cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shared_bytes))); \
    direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_kernel<OC_TILE><<< \
        grid, block, shared_bytes, stream>>>( \
        x_ptr, weight_ptr, full_ptr, in_channels, out_channels, height, width_half, modes1, modes2)
    if (out_channel_tile == 8) {
        LAUNCH_MODE_LANE_DIRECT(8);
    } else if (out_channel_tile == 16) {
        LAUNCH_MODE_LANE_DIRECT(16);
    } else if (out_channel_tile == 32) {
        LAUNCH_MODE_LANE_DIRECT(32);
    } else {
        LAUNCH_MODE_LANE_DIRECT(64);
    }
#undef LAUNCH_MODE_LANE_DIRECT
    CUDA_CHECK(cudaGetLastError());
    return full_workspace;
}

__global__ void direct_full_gather_complex_gemv_bs1_kernel(
    const float2* __restrict__ full,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const int kw = p % modes2;
    const int src_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        const int64_t full_offset = (static_cast<int64_t>(ic) * height + src_h) * width_half + kw;
        x_shared[ic] = full[full_offset];
    }
    __syncthreads();

    if (oc >= out_channels) {
        return;
    }

    const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
    float acc_r = 0.0f;
    float acc_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
        acc_r += x.x * w.x - x.y * w.y;
        acc_i += x.x * w.y + x.y * w.x;
    }
    y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(acc_r, acc_i);
}

__global__ void direct_full_gather_complex_gemv_bs1_oc2_kernel(
    const float2* __restrict__ full,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const int kw = p % modes2;
    const int src_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        const int64_t full_offset = (static_cast<int64_t>(ic) * height + src_h) * width_half + kw;
        x_shared[ic] = full[full_offset];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels;
    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    const bool has_oc1 = (oc_base + 1) < out_channels;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels + oc_base;
        float2 w0;
        float2 w1;
        if (has_oc1) {
            const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
            w0 = make_float2(w01.x, w01.y);
            w1 = make_float2(w01.z, w01.w);
        } else {
            w0 = w_ic[0];
            w1 = make_float2(0.0f, 0.0f);
        }
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        if (has_oc1) {
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    float2* y_ptr = y_modes + static_cast<long long>(p) * out_channels + oc_base;
    y_ptr[0] = make_float2(acc0_r, acc0_i);
    if (has_oc1) {
        y_ptr[1] = make_float2(acc1_r, acc1_i);
    }
}

torch::Tensor direct_full_gather_complex_gemv_bs1_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());

    const int batch = static_cast<int>(full_workspace.size(0));
    const int in_channels = static_cast<int>(full_workspace.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int packed_modes = static_cast<int>(y_modes_workspace.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    TORCH_CHECK(batch == 1, "direct_full_gather_complex_gemv_bs1_out_cuda requires batch size == 1.");

    const bool use_oc2 = out_channels >= 64;
    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const int outputs_per_block = use_oc2 ? (threads * 2) : threads;
    const dim3 grid((out_channels + outputs_per_block - 1) / outputs_per_block, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if (use_oc2) {
        direct_full_gather_complex_gemv_bs1_oc2_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    } else {
        direct_full_gather_complex_gemv_bs1_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    }
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

__global__ void zero_rfft_nyquist_column_bs1_kernel(
    float2* __restrict__ full,
    int channels,
    int height,
    int width_half) {
    const int64_t total = static_cast<int64_t>(channels) * height;
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) {
        return;
    }
    const int h = static_cast<int>(idx % height);
    const int c = static_cast<int>(idx / height);
    full[(static_cast<int64_t>(c) * height + h) * width_half + (width_half - 1)] = make_float2(0.0f, 0.0f);
}

__global__ void direct_full_gather_complex_gemv_bs1_scatter_full_kernel(
    const float2* __restrict__ full_in,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full_out,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const int kw = p % modes2;
    const int src_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        const int64_t full_offset = (static_cast<int64_t>(ic) * height + src_h) * width_half + kw;
        x_shared[ic] = full_in[full_offset];
    }
    __syncthreads();

    if (oc >= out_channels) {
        return;
    }

    const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels + oc;
    float acc_r = 0.0f;
    float acc_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2 w = w_ptr[static_cast<long long>(ic) * out_channels];
        acc_r += x.x * w.x - x.y * w.y;
        acc_i += x.x * w.y + x.y * w.x;
    }

    const int64_t out_offset = (static_cast<int64_t>(oc) * height + src_h) * width_half + kw;
    full_out[out_offset] = make_float2(acc_r, acc_i);
}

__global__ void direct_full_gather_complex_gemv_bs1_oc2_scatter_full_kernel(
    const float2* __restrict__ full_in,
    const float2* __restrict__ packed_weight,
    float2* __restrict__ full_out,
    int packed_modes,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    extern __shared__ float2 x_shared[];
    const int oc_base = (blockIdx.x * blockDim.x + threadIdx.x) * 2;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const int kw = p % modes2;
    const int src_h = packed_mode_to_dst_h(p, height, modes1, modes2);
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        const int64_t full_offset = (static_cast<int64_t>(ic) * height + src_h) * width_half + kw;
        x_shared[ic] = full_in[full_offset];
    }
    __syncthreads();

    if (oc_base >= out_channels) {
        return;
    }

    const float2* w_ptr = packed_weight + static_cast<long long>(p) * in_channels * out_channels;
    float acc0_r = 0.0f;
    float acc0_i = 0.0f;
    float acc1_r = 0.0f;
    float acc1_i = 0.0f;
    const bool has_oc1 = (oc_base + 1) < out_channels;

#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2* w_ic = w_ptr + static_cast<long long>(ic) * out_channels + oc_base;
        float2 w0;
        float2 w1;
        if (has_oc1) {
            const float4 w01 = *reinterpret_cast<const float4*>(w_ic);
            w0 = make_float2(w01.x, w01.y);
            w1 = make_float2(w01.z, w01.w);
        } else {
            w0 = w_ic[0];
            w1 = make_float2(0.0f, 0.0f);
        }
        acc0_r += x.x * w0.x - x.y * w0.y;
        acc0_i += x.x * w0.y + x.y * w0.x;
        if (has_oc1) {
            acc1_r += x.x * w1.x - x.y * w1.y;
            acc1_i += x.x * w1.y + x.y * w1.x;
        }
    }

    const int64_t out_offset0 = (static_cast<int64_t>(oc_base) * height + src_h) * width_half + kw;
    full_out[out_offset0] = make_float2(acc0_r, acc0_i);
    if (has_oc1) {
        const int64_t out_offset1 = (static_cast<int64_t>(oc_base + 1) * height + src_h) * width_half + kw;
        full_out[out_offset1] = make_float2(acc1_r, acc1_i);
    }
}

torch::Tensor direct_full_gather_complex_gemv_bs1_scatter_full_out_cuda(
    torch::Tensor full_in_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_out_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(full_in_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_in_workspace.get_device());

    const int batch = static_cast<int>(full_in_workspace.size(0));
    const int in_channels = static_cast<int>(full_in_workspace.size(1));
    const int height = static_cast<int>(full_in_workspace.size(2));
    const int width_half = static_cast<int>(full_in_workspace.size(3));
    const int out_channels = static_cast<int>(full_out_workspace.size(1));
    const int packed_modes = 2 * modes1 * modes2;
    TORCH_CHECK(batch == 1, "direct_full_gather_complex_gemv_bs1_scatter_full_out_cuda requires batch size == 1.");

    constexpr int threads_zero = 256;
    if ((2 * modes1 == height) && (modes2 + 1 == width_half)) {
        const int64_t zero_total = static_cast<int64_t>(out_channels) * height;
        const int zero_blocks = static_cast<int>((zero_total + threads_zero - 1) / threads_zero);
        zero_rfft_nyquist_column_bs1_kernel<<<zero_blocks, threads_zero, 0, stream>>>(
            reinterpret_cast<float2*>(full_out_workspace.data_ptr<c10::complex<float>>()),
            out_channels,
            height,
            width_half);
    } else {
        CUDA_CHECK(cudaMemsetAsync(
            full_out_workspace.data_ptr<c10::complex<float>>(),
            0,
            full_out_workspace.numel() * sizeof(c10::complex<float>),
            stream));
    }

    const bool use_oc2 = out_channels >= 64;
    const int threads = (out_channels <= 64) ? 32 : 64;
    const dim3 block(threads, 1, 1);
    const int outputs_per_block = use_oc2 ? (threads * 2) : threads;
    const dim3 grid((out_channels + outputs_per_block - 1) / outputs_per_block, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    if (use_oc2) {
        direct_full_gather_complex_gemv_bs1_oc2_scatter_full_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(full_in_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_out_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    } else {
        direct_full_gather_complex_gemv_bs1_scatter_full_kernel<<<grid, block, shared_bytes, stream>>>(
            reinterpret_cast<const float2*>(full_in_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_out_workspace.data_ptr<c10::complex<float>>()),
            packed_modes,
            in_channels,
            out_channels,
            height,
            width_half,
            modes1,
            modes2);
    }
    CUDA_CHECK(cudaGetLastError());
    return full_out_workspace;
}

__global__ void direct_batched_complex_gemv_bs1_transposed_kernel(
    const float2* __restrict__ x_modes,
    const float2* __restrict__ packed_weight_transposed,
    float2* __restrict__ y_modes,
    int packed_modes,
    int in_channels,
    int out_channels) {
    extern __shared__ float2 x_shared[];
    const int oc = blockIdx.x * blockDim.x + threadIdx.x;
    const int p = blockIdx.y;
    if (p >= packed_modes) {
        return;
    }

    const float2* x_ptr = x_modes + static_cast<long long>(p) * in_channels;
    for (int ic = threadIdx.x; ic < in_channels; ic += blockDim.x) {
        x_shared[ic] = x_ptr[ic];
    }
    __syncthreads();

    if (oc >= out_channels) {
        return;
    }

    const float2* w_ptr =
        packed_weight_transposed + (static_cast<long long>(p) * out_channels + oc) * in_channels;
    float acc_r = 0.0f;
    float acc_i = 0.0f;
#pragma unroll 4
    for (int ic = 0; ic < in_channels; ++ic) {
        const float2 x = x_shared[ic];
        const float2 w = w_ptr[ic];
        acc_r += x.x * w.x - x.y * w.y;
        acc_i += x.x * w.y + x.y * w.x;
    }
    y_modes[static_cast<long long>(p) * out_channels + oc] = make_float2(acc_r, acc_i);
}

torch::Tensor direct_batched_complex_gemv_bs1_transposed_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight_transposed,
    torch::Tensor y_modes_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight_transposed.size(1));
    TORCH_CHECK(batch == 1, "direct_batched_complex_gemv_bs1_transposed_out_cuda requires batch size == 1.");

    const int threads = (out_channels <= 64) ? 64 : 128;
    const dim3 block(threads, 1, 1);
    const dim3 grid((out_channels + threads - 1) / threads, packed_modes, 1);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);
    direct_batched_complex_gemv_bs1_transposed_kernel<<<grid, block, shared_bytes, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight_transposed.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        packed_modes,
        in_channels,
        out_channels);
    CUDA_CHECK(cudaGetLastError());
    return y_modes_workspace;
}

py::dict query_direct_batched_complex_gemv_bs1_kernel_resources_cuda_impl(
    int in_channels,
    int out_channels) {
    TORCH_CHECK(in_channels > 0, "in_channels must be positive.");
    TORCH_CHECK(out_channels > 0, "out_channels must be positive.");

    const bool use_oc4_exact_kernel = (out_channels >= 128) && ((out_channels % 4) == 0) && ((in_channels % 4) == 0);
    const bool use_oc2_exact_kernel = (out_channels >= 128) && ((out_channels % 2) == 0);
    const bool use_oc2_kernel = (!use_oc4_exact_kernel) && (!use_oc2_exact_kernel) && (out_channels >= 64);
    const int threads = (out_channels <= 64) ? 32 : ((out_channels <= 128) ? 64 : 128);
    const size_t shared_bytes = static_cast<size_t>(in_channels) * sizeof(float2);

    if (use_oc4_exact_kernel) {
        py::dict out = build_kernel_resource_dict(
            "direct_batched_complex_gemv_bs1_oc4_exact_kernel",
            direct_batched_complex_gemv_bs1_oc4_exact_kernel,
            threads,
            shared_bytes);
        out["kernel_variant"] = "oc4_exact";
        return out;
    }
    if (use_oc2_exact_kernel) {
        py::dict out = build_kernel_resource_dict(
            "direct_batched_complex_gemv_bs1_oc2_exact_kernel",
            direct_batched_complex_gemv_bs1_oc2_exact_kernel,
            threads,
            shared_bytes);
        out["kernel_variant"] = "oc2_exact";
        return out;
    }
    if (use_oc2_kernel) {
        py::dict out = build_kernel_resource_dict(
            "direct_batched_complex_gemv_bs1_oc2_kernel",
            direct_batched_complex_gemv_bs1_oc2_kernel,
            threads,
            shared_bytes);
        out["kernel_variant"] = "oc2";
        return out;
    }
    py::dict out = build_kernel_resource_dict(
        "direct_batched_complex_gemv_bs1_kernel",
        direct_batched_complex_gemv_bs1_kernel,
        threads,
        shared_bytes);
    out["kernel_variant"] = "scalar_oc";
    return out;
}

torch::Tensor direct_idft_height_out_cuda(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace) {
    const c10::cuda::CUDAGuard device_guard(y_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes_workspace.get_device());

    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int batch = static_cast<int>(y_modes_workspace.size(1));
    const int out_channels = static_cast<int>(y_modes_workspace.size(2));
    const int height = static_cast<int>(inv_h.size(1));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(y_modes_workspace.size(0) / packed_kh);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return z_workspace;
}

torch::Tensor pruned_ifft_height_out_cuda(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    int variant,
    torch::Tensor profile_cycles) {
    const c10::cuda::CUDAGuard device_guard(y_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes_workspace.get_device());

    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int batch = static_cast<int>(y_modes_workspace.size(1));
    const int out_channels = static_cast<int>(y_modes_workspace.size(2));
    const int height = static_cast<int>(inv_h.size(1));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(y_modes_workspace.size(0) / packed_kh);

    launch_pruned_ifft_height_to_z_variant(
        y_modes_workspace,
        z_workspace,
        batch,
        out_channels,
        height,
        modes1,
        modes2,
        variant,
        profile_cycles,
        stream);
    return z_workspace;
}

torch::Tensor direct_fused_cgemm_idft_height_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor z_workspace) {
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));
    const int height = static_cast<int>(inv_h.size(1));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(x_modes_workspace.size(0) / packed_kh);

    TORCH_CHECK(in_channels <= kMaxInChannels, "fused_cgemm_idft_height currently supports in_channels <= ", kMaxInChannels);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    fused_cgemm_idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return z_workspace;
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue_oc_tiled(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    TORCH_CHECK(in_channels <= kMaxInChannels, "fused_cgemm_idft_height currently supports in_channels <= ", kMaxInChannels);

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    fused_cgemm_idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue_oc_tiled(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_wpack_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight_t,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue_oc_tiled_wpack(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight_t,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_wpack_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight_t,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    TORCH_CHECK(in_channels <= kMaxInChannels, "fused_cgemm_idft_height currently supports in_channels <= ", kMaxInChannels);

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    fused_cgemm_idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        in_channels,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue_oc_tiled_wpack(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight_t,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_wvec_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue_wvec(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_fixed32x12_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor z_workspace,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        kHighkGatherImplAuto,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (out_channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        out_channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width_skip_epilogue_fixed32x12(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor spectral_conv2d_rfft_bmm_scatter_irfft_skip_epilogue_out_cuda(
    torch::Tensor input,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    torch::Tensor y_modes_workspace,
    torch::Tensor inverse_workspace,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias,
    int variant,
    int gather_impl,
    int scatter_impl) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    launch_common_rfft_gather(
        input,
        full_workspace,
        x_modes_workspace,
        batch,
        in_channels,
        height,
        width,
        modes1,
        modes2,
        gather_impl,
        stream);

    at::bmm_out(y_modes_workspace, x_modes_workspace, packed_weight);

    launch_highk_scatter_to_full(
        y_modes_workspace,
        inverse_workspace,
        batch,
        out_channels,
        height,
        width_half,
        modes1,
        modes2,
        scatter_impl,
        stream);

    cufftHandle inv_plan = get_or_create_c2r_plan(input.get_device(), batch * out_channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(inverse_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_irfft_skip_epilogue_oc_tiled(
        output,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        apply_gelu,
        has_bias,
        variant,
        stream);
    return output;
}

torch::Tensor highk_rfft2_low_mode_gather_batched_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2,
    int gather_impl) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;

    cufftHandle plan = get_or_create_r2c_plan(input.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));

    const int resolved_impl =
        (gather_impl == kHighkGatherImplAuto)
            ? ((channels >= 64 && modes2 <= 64) ? kHighkGatherImplTiled32x8 : kHighkGatherImplGeneric)
            : gather_impl;
    if (resolved_impl == kHighkGatherImplTiled32x16) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return packed_out;
    }

    if (resolved_impl == kHighkGatherImplTiled64x8) {
        constexpr int channel_tile = 64;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return packed_out;
    }

    if (resolved_impl == kHighkGatherImplTiled32x8) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return packed_out;
    }

    if (resolved_impl == kHighkGatherImplTiled32x8Vec2) {
        constexpr int channel_tile = 32;
        constexpr int kw_step = 8;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_vec2_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * (kw_step / 2), 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return packed_out;
    }

    if (resolved_impl == kHighkGatherImplTiled16x16) {
        constexpr int channel_tile = 16;
        constexpr int kw_step = 16;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return packed_out;
    }

    if (resolved_impl == kHighkGatherImplTiled8x32) {
        constexpr int channel_tile = 8;
        constexpr int kw_step = 32;
        const dim3 grid(
            static_cast<unsigned int>(batch),
            static_cast<unsigned int>(2 * modes1),
            static_cast<unsigned int>((channels + channel_tile - 1) / channel_tile));
        gather_low_modes_batched_channel_kwstep_kernel<channel_tile, kw_step>
            <<<grid, channel_tile * kw_step, 0, stream>>>(
                reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
                reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
                batch,
                channels,
                height,
                width_half,
                modes1,
                modes2);
        CUDA_CHECK(cudaGetLastError());
        return packed_out;
    }

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t gather_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int gather_blocks = static_cast<int>((gather_total + threads - 1) / threads);
    gather_low_modes_batched_kernel<<<gather_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return packed_out;
}

torch::Tensor highk_rfft2_full_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));

    cufftHandle plan = get_or_create_r2c_plan(input.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));
    return full_workspace;
}

torch::Tensor highk_rfft2_low_mode_store_callback_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    cufftHandle plan = get_or_create_r2c_pack_callback_plan(
        input.get_device(),
        batch,
        channels,
        height,
        width,
        modes1,
        modes2,
        reinterpret_cast<cufftComplex*>(packed_out.data_ptr<c10::complex<float>>()));
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>())));
    return packed_out;
}

torch::Tensor rfft2_mode_major_bs1_out_cuda(
    torch::Tensor input,
    torch::Tensor mode_major_workspace) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    TORCH_CHECK(batch == 1, "rfft2_mode_major_bs1_out_cuda requires batch size == 1.");

    cufftHandle plan = get_or_create_r2c_mode_major_bs1_plan(input.get_device(), channels, height, width);
    CUFFT_CHECK(cufftSetStream(plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(mode_major_workspace.data_ptr<c10::complex<float>>())));
    return mode_major_workspace;
}

torch::Tensor gather_mode_major_low_modes_bs1_out_cuda(
    torch::Tensor mode_major_workspace,
    torch::Tensor packed_out,
    int height,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(mode_major_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(mode_major_workspace.get_device());

    const int channels = static_cast<int>(mode_major_workspace.size(2));
    const int full_modes = static_cast<int>(mode_major_workspace.size(0));
    const int width_half = full_modes / height;
    const size_t element_bytes = sizeof(c10::complex<float>);
    const size_t copy_width = static_cast<size_t>(modes2) * channels * element_bytes;
    const size_t full_pitch = static_cast<size_t>(width_half) * channels * element_bytes;
    const size_t packed_pitch = copy_width;

    const auto* full_ptr = mode_major_workspace.data_ptr<c10::complex<float>>();
    auto* packed_ptr = packed_out.data_ptr<c10::complex<float>>();
    CUDA_CHECK(cudaMemcpy2DAsync(
        packed_ptr,
        packed_pitch,
        full_ptr,
        full_pitch,
        copy_width,
        modes1,
        cudaMemcpyDeviceToDevice,
        stream));
    CUDA_CHECK(cudaMemcpy2DAsync(
        packed_ptr + static_cast<int64_t>(modes1) * modes2 * channels,
        packed_pitch,
        full_ptr + static_cast<int64_t>(height - modes1) * width_half * channels,
        full_pitch,
        copy_width,
        modes1,
        cudaMemcpyDeviceToDevice,
        stream));
    return packed_out;
}

torch::Tensor highk_separable_rfft2_low_mode_gather_batched_out_cuda(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;

    cufftHandle width_plan = get_or_create_r2c_width_plan(input.get_device(), batch * channels * height, width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        width_plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(row_workspace.data_ptr<c10::complex<float>>())));

    constexpr int threads = 256;
    const int64_t column_total = static_cast<int64_t>(batch) * channels * modes2 * height;
    const int column_blocks = static_cast<int>((column_total + threads - 1) / threads);
    gather_width_columns_to_height_contig_kernel<<<column_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(row_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle height_plan = get_or_create_c2c_1d_plan(input.get_device(), batch * channels * modes2, height);
    CUFFT_CHECK(cufftSetStream(height_plan, stream));
    CUFFT_CHECK(cufftExecC2C(
        height_plan,
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        CUFFT_FORWARD));

    const int packed_modes = 2 * modes1 * modes2;
    const int64_t pack_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int pack_blocks = static_cast<int>((pack_total + threads - 1) / threads);
    pack_height_contig_low_modes_kernel<<<pack_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return packed_out;
}

torch::Tensor highk_separable_rfft2_low_mode_gather_batched_tiled_out_cuda(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;

    cufftHandle width_plan = get_or_create_r2c_width_plan(
        input.get_device(), batch * channels * height, width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        width_plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(row_workspace.data_ptr<c10::complex<float>>())));

    constexpr int tile_dim = 32;
    constexpr int block_rows = 8;
    const dim3 block(tile_dim, block_rows, 1);
    const dim3 grid(
        static_cast<unsigned int>((modes2 + tile_dim - 1) / tile_dim),
        static_cast<unsigned int>((height + tile_dim - 1) / tile_dim),
        static_cast<unsigned int>(batch * channels));
    gather_width_columns_to_height_contig_tiled_kernel<tile_dim, block_rows>
        <<<grid, block, 0, stream>>>(
            reinterpret_cast<const float2*>(row_workspace.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(height_workspace.data_ptr<c10::complex<float>>()),
            batch,
            channels,
            height,
            width_half,
            modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle height_plan = get_or_create_c2c_1d_plan(
        input.get_device(), batch * channels * modes2, height);
    CUFFT_CHECK(cufftSetStream(height_plan, stream));
    CUFFT_CHECK(cufftExecC2C(
        height_plan,
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        CUFFT_FORWARD));

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t pack_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int pack_blocks = static_cast<int>((pack_total + threads - 1) / threads);
    pack_height_contig_low_modes_kernel<<<pack_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(packed_out.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return packed_out;
}

torch::Tensor highk_separable_rfft2_low_mode_mode_major_out_cuda(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());
    const int batch = static_cast<int>(input.size(0));
    const int channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int width_half = width / 2 + 1;

    cufftHandle width_plan = get_or_create_r2c_width_plan(
        input.get_device(), batch * channels * height, width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecR2C(
        width_plan,
        reinterpret_cast<cufftReal*>(input.data_ptr<float>()),
        reinterpret_cast<cufftComplex*>(row_workspace.data_ptr<c10::complex<float>>())));

    constexpr int threads = 256;
    const int transforms = modes2 * batch * channels;
    const int64_t gather_total = static_cast<int64_t>(transforms) * height;
    const int gather_blocks = static_cast<int>((gather_total + threads - 1) / threads);
    gather_width_columns_to_kwbc_height_contig_kernel<<<gather_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(row_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle height_plan = get_or_create_c2c_1d_mode_major_output_plan(
        input.get_device(), transforms, height);
    CUFFT_CHECK(cufftSetStream(height_plan, stream));
    CUFFT_CHECK(cufftExecC2C(
        height_plan,
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftComplex*>(row_workspace.data_ptr<c10::complex<float>>()),
        CUFFT_FORWARD));

    const int64_t slab_elements = static_cast<int64_t>(modes1) * transforms;
    const size_t slab_bytes = static_cast<size_t>(slab_elements) * sizeof(c10::complex<float>);
    auto* packed_ptr = packed_out.data_ptr<c10::complex<float>>();
    const auto* mode_major_ptr = row_workspace.data_ptr<c10::complex<float>>();
    CUDA_CHECK(cudaMemcpyAsync(
        packed_ptr,
        mode_major_ptr,
        slab_bytes,
        cudaMemcpyDeviceToDevice,
        stream));
    CUDA_CHECK(cudaMemcpyAsync(
        packed_ptr + slab_elements,
        mode_major_ptr + static_cast<int64_t>(height - modes1) * transforms,
        slab_bytes,
        cudaMemcpyDeviceToDevice,
        stream));
    return packed_out;
}

torch::Tensor highk_gather_from_full_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2,
    int gather_impl) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());

    const int batch = static_cast<int>(full_workspace.size(0));
    const int channels = static_cast<int>(full_workspace.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));

    launch_highk_gather_from_full_only(
        full_workspace,
        packed_out,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        gather_impl,
        stream);
    return packed_out;
}

torch::Tensor highk_scatter_low_modes_batched_to_full_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int scatter_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));

    launch_highk_scatter_to_full(
        y_modes,
        full_workspace,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        scatter_impl,
        stream);
    return full_workspace;
}

torch::Tensor highk_scatter_irfft2_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2,
    int scatter_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int width = static_cast<int>(output.size(3));

    launch_highk_scatter_to_full(
        y_modes,
        full_workspace,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        scatter_impl,
        stream);

    cufftHandle inv_plan = get_or_create_c2r_plan(y_modes.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_real_output(
        output,
        1.0f / static_cast<float>(height * width),
        stream);
    return output;
}

torch::Tensor zero_non_low_modes_out_cuda(
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    constexpr int threads = 256;
    const int64_t total = full_workspace.numel();
    const int blocks = static_cast<int>((total + threads - 1) / threads);
    zero_non_low_modes_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        total,
        height,
        width_half,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());
    return full_workspace;
}

torch::Tensor highk_scatter_irfft2_cb_out_cuda(
    torch::Tensor y_modes_cb,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(y_modes_cb.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes_cb.get_device());

    const int packed_modes = static_cast<int>(y_modes_cb.size(0));
    const int channels = static_cast<int>(y_modes_cb.size(1));
    const int batch = static_cast<int>(y_modes_cb.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int width = static_cast<int>(output.size(3));

    constexpr int threads = 256;
    if (batch == 4 && channels >= 64 && modes2 >= 64) {
        constexpr int width_tile = 128;
        const dim3 grid(
            static_cast<unsigned int>((width_half + width_tile - 1) / width_tile),
            static_cast<unsigned int>(batch * height),
            static_cast<unsigned int>(channels));
        scatter_low_modes_cb_zero_full_kernel<width_tile><<<grid, width_tile, 0, stream>>>(
            reinterpret_cast<const float2*>(y_modes_cb.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            batch,
            channels,
            height,
            width_half,
            modes1,
            modes2);
        CUDA_CHECK(cudaGetLastError());
    } else {
        CUDA_CHECK(cudaMemsetAsync(
            full_workspace.data_ptr<c10::complex<float>>(),
            0,
            full_workspace.numel() * sizeof(c10::complex<float>),
            stream));
        const int64_t total = static_cast<int64_t>(packed_modes) * channels * batch;
        const int blocks = static_cast<int>((total + threads - 1) / threads);
        scatter_low_modes_cb_to_full_kernel<<<blocks, threads, 0, stream>>>(
            reinterpret_cast<const float2*>(y_modes_cb.data_ptr<c10::complex<float>>()),
            reinterpret_cast<float2*>(full_workspace.data_ptr<c10::complex<float>>()),
            batch,
            channels,
            height,
            width_half,
            modes1,
            modes2);
        CUDA_CHECK(cudaGetLastError());
    }

    cufftHandle inv_plan = get_or_create_c2r_plan(y_modes_cb.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_real_output(
        output,
        1.0f / static_cast<float>(height * width),
        stream);
    return output;
}

torch::Tensor highk_irfft2_from_full_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor output) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());

    const int batch = static_cast<int>(full_workspace.size(0));
    const int channels = static_cast<int>(full_workspace.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width = static_cast<int>(output.size(3));

    cufftHandle inv_plan = get_or_create_c2r_plan(full_workspace.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_real_output(
        output,
        1.0f / static_cast<float>(height * width),
        stream);
    return output;
}

torch::Tensor irfft2_mode_major_bs1_out_cuda(
    torch::Tensor mode_major_workspace,
    torch::Tensor output) {
    const c10::cuda::CUDAGuard device_guard(mode_major_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(mode_major_workspace.get_device());

    const int batch = static_cast<int>(output.size(0));
    const int channels = static_cast<int>(output.size(1));
    const int height = static_cast<int>(output.size(2));
    const int width = static_cast<int>(output.size(3));
    TORCH_CHECK(batch == 1, "irfft2_mode_major_bs1_out_cuda requires batch size == 1.");

    cufftHandle inv_plan = get_or_create_c2r_mode_major_bs1_plan(
        mode_major_workspace.get_device(),
        channels,
        height,
        width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(mode_major_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_real_output(
        output,
        1.0f / static_cast<float>(height * width),
        stream);
    return output;
}

torch::Tensor scatter_mode_major_low_modes_bs1_out_cuda(
    torch::Tensor packed_modes,
    torch::Tensor mode_major_workspace,
    int height,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(packed_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(packed_modes.get_device());

    const int channels = static_cast<int>(packed_modes.size(2));
    const int full_modes = static_cast<int>(mode_major_workspace.size(0));
    const int width_half = full_modes / height;
    const size_t element_bytes = sizeof(c10::complex<float>);
    const size_t copy_width = static_cast<size_t>(modes2) * channels * element_bytes;
    const size_t full_pitch = static_cast<size_t>(width_half) * channels * element_bytes;
    const size_t packed_pitch = copy_width;

    CUDA_CHECK(cudaMemsetAsync(
        mode_major_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(mode_major_workspace.numel()) * element_bytes,
        stream));
    const auto* packed_ptr = packed_modes.data_ptr<c10::complex<float>>();
    auto* full_ptr = mode_major_workspace.data_ptr<c10::complex<float>>();
    CUDA_CHECK(cudaMemcpy2DAsync(
        full_ptr,
        full_pitch,
        packed_ptr,
        packed_pitch,
        copy_width,
        modes1,
        cudaMemcpyDeviceToDevice,
        stream));
    CUDA_CHECK(cudaMemcpy2DAsync(
        full_ptr + static_cast<int64_t>(height - modes1) * width_half * channels,
        full_pitch,
        packed_ptr + static_cast<int64_t>(modes1) * modes2 * channels,
        packed_pitch,
        copy_width,
        modes1,
        cudaMemcpyDeviceToDevice,
        stream));
    return mode_major_workspace;
}

torch::Tensor irfft2_mode_major_bs1_skip_bias_out_cuda(
    torch::Tensor mode_major_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(mode_major_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(mode_major_workspace.get_device());

    const int batch = static_cast<int>(output.size(0));
    const int channels = static_cast<int>(output.size(1));
    const int height = static_cast<int>(output.size(2));
    const int width = static_cast<int>(output.size(3));
    TORCH_CHECK(batch == 1, "irfft2_mode_major_bs1_skip_bias_out_cuda requires batch size == 1.");

    cufftHandle inv_plan = get_or_create_c2r_mode_major_bs1_plan(
        mode_major_workspace.get_device(),
        channels,
        height,
        width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(mode_major_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));
    launch_scale_add_skip_bias_gelu_real_output(
        output,
        skip_out,
        skip_bias,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        stream,
        tail_epilogue_impl);
    return output;
}

torch::Tensor pruned_height_cufft_width_skip_bias_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    torch::Tensor width_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    int pruned_height_variant,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(output.size(2));
    const int width = static_cast<int>(output.size(3));
    const int width_half = width / 2 + 1;
    launch_pruned_ifft_height_to_z_variant(
        y_modes,
        z_workspace,
        batch,
        channels,
        height,
        modes1,
        modes2,
        pruned_height_variant,
        torch::Tensor(),
        stream);

    const size_t element_bytes = sizeof(c10::complex<float>);
    CUDA_CHECK(cudaMemsetAsync(
        width_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(width_workspace.numel()) * element_bytes,
        stream));
    CUDA_CHECK(cudaMemcpy2DAsync(
        width_workspace.data_ptr<c10::complex<float>>(),
        static_cast<size_t>(width_half) * element_bytes,
        z_workspace.data_ptr<c10::complex<float>>(),
        static_cast<size_t>(modes2) * element_bytes,
        static_cast<size_t>(modes2) * element_bytes,
        static_cast<size_t>(batch) * channels * height,
        cudaMemcpyDeviceToDevice,
        stream));

    cufftHandle width_plan = get_or_create_c2r_width_plan(
        y_modes.get_device(),
        batch * channels * height,
        width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        width_plan,
        reinterpret_cast<cufftComplex*>(width_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));
    launch_scale_add_skip_bias_gelu_real_output(
        output,
        skip_out,
        skip_bias,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        stream,
        tail_epilogue_impl);
    return output;
}

torch::Tensor highk_separable_irfft2_from_modes_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor output,
    int modes1,
    int modes2) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(height_workspace.size(3));
    const int width = static_cast<int>(output.size(3));
    const int width_half = width / 2 + 1;

    CUDA_CHECK(cudaMemsetAsync(
        height_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(height_workspace.numel()) * sizeof(c10::complex<float>),
        stream));

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t packed_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int packed_blocks = static_cast<int>((packed_total + threads - 1) / threads);
    scatter_modes_to_height_contig_kernel<<<packed_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle height_plan = get_or_create_c2c_1d_plan(y_modes.get_device(), batch * channels * modes2, height);
    CUFFT_CHECK(cufftSetStream(height_plan, stream));
    CUFFT_CHECK(cufftExecC2C(
        height_plan,
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        CUFFT_INVERSE));

    CUDA_CHECK(cudaMemsetAsync(
        width_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(width_workspace.numel()) * sizeof(c10::complex<float>),
        stream));

    const int64_t width_scatter_total = static_cast<int64_t>(batch) * channels * height * modes2;
    const int width_scatter_blocks = static_cast<int>((width_scatter_total + threads - 1) / threads);
    scatter_height_contig_to_width_workspace_kernel<<<width_scatter_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(width_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle width_plan = get_or_create_c2r_width_plan(y_modes.get_device(), batch * channels * height, width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        width_plan,
        reinterpret_cast<cufftComplex*>(width_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_real_output(
        output,
        1.0f / static_cast<float>(height * width),
        stream);
    return output;
}

torch::Tensor highk_separable_irfft2_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(height_workspace.size(3));
    const int width = static_cast<int>(output.size(3));
    const int width_half = width / 2 + 1;

    CUDA_CHECK(cudaMemsetAsync(
        height_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(height_workspace.numel()) * sizeof(c10::complex<float>),
        stream));

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t packed_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int packed_blocks = static_cast<int>((packed_total + threads - 1) / threads);
    scatter_modes_to_height_contig_kernel<<<packed_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle height_plan = get_or_create_c2c_1d_plan(y_modes.get_device(), batch * channels * modes2, height);
    CUFFT_CHECK(cufftSetStream(height_plan, stream));
    CUFFT_CHECK(cufftExecC2C(
        height_plan,
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        CUFFT_INVERSE));

    CUDA_CHECK(cudaMemsetAsync(
        width_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(width_workspace.numel()) * sizeof(c10::complex<float>),
        stream));

    const int64_t width_scatter_total = static_cast<int64_t>(batch) * channels * height * modes2;
    const int width_scatter_blocks = static_cast<int>((width_scatter_total + threads - 1) / threads);
    scatter_height_contig_to_width_workspace_kernel<<<width_scatter_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(width_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle width_plan = get_or_create_c2r_width_plan(y_modes.get_device(), batch * channels * height, width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        width_plan,
        reinterpret_cast<cufftComplex*>(width_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_add_skip_gelu_real_output(
        output,
        skip_out,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        stream,
        tail_epilogue_impl);
    return output;
}

torch::Tensor highk_separable_irfft2_skip_bias_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(height_workspace.size(3));
    const int width = static_cast<int>(output.size(3));
    const int width_half = width / 2 + 1;

    CUDA_CHECK(cudaMemsetAsync(
        height_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(height_workspace.numel()) * sizeof(c10::complex<float>),
        stream));

    constexpr int threads = 256;
    const int packed_modes = 2 * modes1 * modes2;
    const int64_t packed_total = static_cast<int64_t>(packed_modes) * batch * channels;
    const int packed_blocks = static_cast<int>((packed_total + threads - 1) / threads);
    scatter_modes_to_height_contig_kernel<<<packed_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle height_plan = get_or_create_c2c_1d_plan(y_modes.get_device(), batch * channels * modes2, height);
    CUFFT_CHECK(cufftSetStream(height_plan, stream));
    CUFFT_CHECK(cufftExecC2C(
        height_plan,
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftComplex*>(height_workspace.data_ptr<c10::complex<float>>()),
        CUFFT_INVERSE));

    CUDA_CHECK(cudaMemsetAsync(
        width_workspace.data_ptr<c10::complex<float>>(),
        0,
        static_cast<size_t>(width_workspace.numel()) * sizeof(c10::complex<float>),
        stream));

    const int64_t width_scatter_total = static_cast<int64_t>(batch) * channels * height * modes2;
    const int width_scatter_blocks = static_cast<int>((width_scatter_total + threads - 1) / threads);
    scatter_height_contig_to_width_workspace_kernel<<<width_scatter_blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(height_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(width_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        width_half,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    cufftHandle width_plan = get_or_create_c2r_width_plan(y_modes.get_device(), batch * channels * height, width);
    CUFFT_CHECK(cufftSetStream(width_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        width_plan,
        reinterpret_cast<cufftComplex*>(width_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    if (has_skip_bias) {
        launch_scale_add_skip_bias_gelu_real_output(
            output,
            skip_out,
            skip_bias,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    } else {
        launch_scale_add_skip_gelu_real_output(
            output,
            skip_out,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    }
    return output;
}

torch::Tensor highk_add_skip_gelu_out_cuda(
    torch::Tensor output,
    torch::Tensor skip_out,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(output.device());
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    launch_scale_add_skip_gelu_real_output(
        output,
        skip_out,
        1.0f,
        apply_gelu,
        stream,
        tail_epilogue_impl);
    return output;
}

torch::Tensor highk_add_skip_bias_gelu_out_cuda(
    torch::Tensor output,
    torch::Tensor skip_out,
    torch::Tensor skip_bias,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(output.device());
    const auto stream = at::cuda::getCurrentCUDAStream(output.get_device());
    if (has_skip_bias) {
        launch_scale_add_skip_bias_gelu_real_output(
            output,
            skip_out,
            skip_bias,
            1.0f,
            apply_gelu,
            stream,
            tail_epilogue_impl);
    } else {
        launch_scale_add_skip_gelu_real_output(
            output,
            skip_out,
            1.0f,
            apply_gelu,
            stream,
            tail_epilogue_impl);
    }
    return output;
}

torch::Tensor highk_scatter_irfft2_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2,
    int scatter_impl,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int width = static_cast<int>(output.size(3));

    launch_highk_scatter_to_full(
        y_modes,
        full_workspace,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        scatter_impl,
        stream);

    cufftHandle inv_plan = get_or_create_c2r_plan(y_modes.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    launch_scale_add_skip_gelu_real_output(
        output,
        skip_out,
        1.0f / static_cast<float>(height * width),
        apply_gelu,
        stream,
        tail_epilogue_impl);
    return output;
}

torch::Tensor highk_scatter_irfft2_skip_bias_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    int scatter_impl,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int width = static_cast<int>(output.size(3));

    launch_highk_scatter_to_full(
        y_modes,
        full_workspace,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        scatter_impl,
        stream);

    cufftHandle inv_plan = get_or_create_c2r_plan(y_modes.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));

    if (has_skip_bias) {
        launch_scale_add_skip_bias_gelu_real_output(
            output,
            skip_out,
            skip_bias,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    } else {
        launch_scale_add_skip_gelu_real_output(
            output,
            skip_out,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    }
    return output;
}

torch::Tensor highk_scatter_irfft2_inplace_skip_bias_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool apply_gelu) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());
    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int width = static_cast<int>(output.size(3));
    TORCH_CHECK((width % 2) == 0, "in-place pitched tail requires even width.");

    // C2R overwrites the whole complex buffer with a padded real result, so
    // each invocation must rebuild an entirely zeroed one-sided spectrum.
    launch_highk_scatter_to_full(
        y_modes,
        full_workspace,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        kHighkScatterImplZeroFull,
        stream);

    cufftHandle inv_plan = get_or_create_c2r_inplace_plan(
        y_modes.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    auto* inplace_ptr = reinterpret_cast<cufftComplex*>(
        full_workspace.data_ptr<c10::complex<float>>());
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        inplace_ptr,
        reinterpret_cast<cufftReal*>(inplace_ptr)));

    constexpr int threads = 256;
    const int width_vec2 = width / 2;
    const int batch_channels = batch * channels;
    const int64_t total_vec2 =
        static_cast<int64_t>(batch_channels) * height * width_vec2;
    const int blocks = static_cast<int>((total_vec2 + threads - 1) / threads);
    scale_add_skip_bias_gelu_inplace_pitched_vec2_kernel<<<blocks, threads, 0, stream>>>(
        reinterpret_cast<const float2*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(skip_out.data_ptr<float>()),
        skip_bias.data_ptr<float>(),
        reinterpret_cast<float2*>(output.data_ptr<float>()),
        batch_channels,
        channels,
        height,
        width,
        1.0f / static_cast<float>(height * width),
        apply_gelu);
    CUDA_CHECK(cudaGetLastError());
    return output;
}

torch::Tensor highk_scatter_irfft2_skip_bias_callback_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    int scatter_impl,
    bool has_skip_bias,
    bool apply_gelu) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width_half = static_cast<int>(full_workspace.size(3));
    const int width = static_cast<int>(output.size(3));

    launch_highk_scatter_to_full(
        y_modes,
        full_workspace,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2,
        scatter_impl,
        stream);

    const float* bias_ptr = has_skip_bias ? skip_bias.data_ptr<float>() : nullptr;
    cufftHandle inv_plan = get_or_create_c2r_tail_callback_plan(
        y_modes.get_device(),
        batch * channels,
        height,
        width,
        skip_out.data_ptr<float>(),
        bias_ptr,
        channels,
        has_skip_bias,
        apply_gelu);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));
    return output;
}

torch::Tensor highk_irfft2_skip_bias_from_full_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());

    const int batch = static_cast<int>(full_workspace.size(0));
    const int channels = static_cast<int>(full_workspace.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width = static_cast<int>(output.size(3));

    cufftHandle inv_plan = get_or_create_c2r_plan(
        full_workspace.get_device(), batch * channels, height, width);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));
    if (has_skip_bias) {
        launch_scale_add_skip_bias_gelu_real_output(
            output,
            skip_out,
            skip_bias,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    } else {
        launch_scale_add_skip_gelu_real_output(
            output,
            skip_out,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    }
    return output;
}

torch::Tensor highk_irfft2_skip_bias_from_full_load_mask_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    const c10::cuda::CUDAGuard device_guard(full_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_workspace.get_device());

    const int batch = static_cast<int>(full_workspace.size(0));
    const int channels = static_cast<int>(full_workspace.size(1));
    const int height = static_cast<int>(full_workspace.size(2));
    const int width = static_cast<int>(output.size(3));

    cufftHandle inv_plan = get_or_create_c2r_load_mask_plan(
        full_workspace.get_device(), batch * channels, height, width, modes1, modes2);
    CUFFT_CHECK(cufftSetStream(inv_plan, stream));
    CUFFT_CHECK(cufftExecC2R(
        inv_plan,
        reinterpret_cast<cufftComplex*>(full_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cufftReal*>(output.data_ptr<float>())));
    if (has_skip_bias) {
        launch_scale_add_skip_bias_gelu_real_output(
            output,
            skip_out,
            skip_bias,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    } else {
        launch_scale_add_skip_gelu_real_output(
            output,
            skip_out,
            1.0f / static_cast<float>(height * width),
            apply_gelu,
            stream,
            tail_epilogue_impl);
    }
    return output;
}

torch::Tensor highk_direct_idft2_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int height = static_cast<int>(inv_h.size(1));
    const int width = static_cast<int>(inv_w_real.size(1));

    const dim3 block(kTileH, kTileOC, 1);
    const dim3 grid((height + kTileH - 1) / kTileH, (channels + kTileOC - 1) / kTileOC, batch * modes2);
    idft_height_tiled_kernel<kTileH, kTileOC><<<grid, block, 0, stream>>>(
        reinterpret_cast<const float2*>(y_modes.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const float2*>(inv_h.data_ptr<c10::complex<float>>()),
        reinterpret_cast<float2*>(z_workspace.data_ptr<c10::complex<float>>()),
        batch,
        channels,
        height,
        modes1,
        modes2);
    CUDA_CHECK(cudaGetLastError());

    launch_tiled_width(z_workspace, inv_w_real, inv_w_imag, output, batch, channels, height, width, modes2, stream);
    launch_scale_add_skip_gelu_real_output(
        output,
        skip_out,
        1.0f,
        apply_gelu,
        stream);
    return output;
}

torch::Tensor highk_pruned_inverse_fft_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu,
    int pruned_ifft_height_variant) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(y_modes.size(0) / packed_kh);
    const int height = static_cast<int>(inv_h.size(1));
    const int width = static_cast<int>(output.size(3));

    if (try_launch_fused_pruned_ifft2_skip(
            y_modes,
            skip_out,
            output,
            batch,
            channels,
            height,
            width,
            modes1,
            modes2,
            apply_gelu,
            stream)) {
        return output;
    }

    if (pruned_ifft_height_variant == kPrunedIfftHeightVariantBaseline) {
        launch_pruned_ifft_height_to_z(
            y_modes,
            z_workspace,
            batch,
            channels,
            height,
            modes1,
            modes2,
            stream);
    } else {
        launch_pruned_ifft_height_to_z_variant(
            y_modes,
            z_workspace,
            batch,
            channels,
            height,
            modes1,
            modes2,
            pruned_ifft_height_variant,
            torch::Tensor(),
            stream);
    }

    launch_pruned_irfft_width_skip_epilogue(
        z_workspace,
        skip_out,
        output,
        batch,
        channels,
        height,
        width,
        modes2,
        apply_gelu,
        stream);
    return output;
}

torch::Tensor highk_pruned_height_direct_width_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int packed_kh = static_cast<int>(inv_h.size(0));
    const int modes1 = packed_kh / 2;
    const int modes2 = static_cast<int>(inv_w_real.size(0));
    const int height = static_cast<int>(inv_h.size(1));
    const int width = static_cast<int>(inv_w_real.size(1));

    launch_pruned_ifft_height_to_z(
        y_modes,
        z_workspace,
        batch,
        channels,
        height,
        modes1,
        modes2,
        stream);

    launch_tiled_width(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        output,
        batch,
        channels,
        height,
        width,
        modes2,
        stream);
    launch_scale_add_skip_gelu_real_output(
        output,
        skip_out,
        1.0f,
        apply_gelu,
        stream);
    return output;
}

torch::Tensor highk_split_quad_pruned_inverse_fft_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu) {
    const c10::cuda::CUDAGuard device_guard(y_modes.device());
    const auto stream = at::cuda::getCurrentCUDAStream(y_modes.get_device());

    const int batch = static_cast<int>(y_modes.size(1));
    const int channels = static_cast<int>(y_modes.size(2));
    const int packed_modes = static_cast<int>(y_modes.size(0));
    const int width = static_cast<int>(output.size(3));
    const int height = static_cast<int>(output.size(2));
    const int modes2 = static_cast<int>(z_workspace.size(4));
    TORCH_CHECK(modes2 > 0, "split-quad pruned inverse requires modes2 > 0.");
    TORCH_CHECK((packed_modes % modes2) == 0, "y_modes packed mode count must be divisible by modes2.");
    const int packed_kh = packed_modes / modes2;
    TORCH_CHECK((packed_kh % 2) == 0, "split-quad pruned inverse requires packed_kh = 2*modes1.");
    const int modes1 = packed_kh / 2;

    launch_split_quad_pruned_ifft_height(
        y_modes,
        z_workspace,
        batch,
        channels,
        height,
        modes1,
        modes2,
        stream);
    launch_split_quad_pruned_irfft_width_skip_epilogue(
        z_workspace,
        skip_out,
        output,
        batch,
        channels,
        height,
        width,
        modes2,
        apply_gelu,
        stream);
    return output;
}

torch::Tensor width_idft_skip_conv_gelu_out_cuda(
    torch::Tensor z_workspace,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias,
    int variant) {
    const c10::cuda::CUDAGuard device_guard(z_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(z_workspace.get_device());

    const int batch = static_cast<int>(z_workspace.size(0));
    const int out_channels = static_cast<int>(z_workspace.size(1));
    const int height = static_cast<int>(z_workspace.size(2));
    const int modes2 = static_cast<int>(z_workspace.size(3));
    const int width = static_cast<int>(output.size(3));
    const int in_channels = static_cast<int>(input.size(1));

    if ((width % 4) == 0 && out_channels <= 65535) {
        if (in_channels == 64 && (modes2 == 32 || modes2 == 64)) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            const dim3 block(tile_threads, 1, 1);
            const dim3 grid((width + tile_threads * vec - 1) / (tile_threads * vec), batch * height, out_channels);
            if (modes2 == 32) {
                idft_width_skip_conv_gelu_wvec_oc_kernel<tile_threads, vec, 64, 32><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
                    inv_w_real.data_ptr<float>(),
                    inv_w_imag.data_ptr<float>(),
                    input.data_ptr<float>(),
                    skip_weight.data_ptr<float>(),
                    skip_bias.data_ptr<float>(),
                    output.data_ptr<float>(),
                    batch,
                    out_channels,
                    height,
                    width,
                    1.0f / static_cast<float>(height * width),
                    apply_gelu,
                    has_bias);
            } else {
                idft_width_skip_conv_gelu_wvec_oc_kernel<tile_threads, vec, 64, 64><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
                    inv_w_real.data_ptr<float>(),
                    inv_w_imag.data_ptr<float>(),
                    input.data_ptr<float>(),
                    skip_weight.data_ptr<float>(),
                    skip_bias.data_ptr<float>(),
                    output.data_ptr<float>(),
                    batch,
                    out_channels,
                    height,
                    width,
                    1.0f / static_cast<float>(height * width),
                    apply_gelu,
                    has_bias);
            }
            CUDA_CHECK(cudaGetLastError());
            return output;
        }
        if (in_channels == 128 && (modes2 == 32 || modes2 == 64)) {
            constexpr int tile_threads = 32;
            constexpr int vec = 4;
            const dim3 block(tile_threads, 1, 1);
            const dim3 grid((width + tile_threads * vec - 1) / (tile_threads * vec), batch * height, out_channels);
            if (modes2 == 32) {
                idft_width_skip_conv_gelu_wvec_oc_kernel<tile_threads, vec, 128, 32><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
                    inv_w_real.data_ptr<float>(),
                    inv_w_imag.data_ptr<float>(),
                    input.data_ptr<float>(),
                    skip_weight.data_ptr<float>(),
                    skip_bias.data_ptr<float>(),
                    output.data_ptr<float>(),
                    batch,
                    out_channels,
                    height,
                    width,
                    1.0f / static_cast<float>(height * width),
                    apply_gelu,
                    has_bias);
            } else {
                idft_width_skip_conv_gelu_wvec_oc_kernel<tile_threads, vec, 128, 64><<<grid, block, 0, stream>>>(
                    reinterpret_cast<const float2*>(z_workspace.data_ptr<c10::complex<float>>()),
                    inv_w_real.data_ptr<float>(),
                    inv_w_imag.data_ptr<float>(),
                    input.data_ptr<float>(),
                    skip_weight.data_ptr<float>(),
                    skip_bias.data_ptr<float>(),
                    output.data_ptr<float>(),
                    batch,
                    out_channels,
                    height,
                    width,
                    1.0f / static_cast<float>(height * width),
                    apply_gelu,
                    has_bias);
            }
            CUDA_CHECK(cudaGetLastError());
            return output;
        }
    }

    if (variant == kHighKIrfftSkipVariantC64Wvec) {
        TORCH_CHECK(in_channels == 64, "C64Wvec width reconstructed tail requires in_channels == 64");
        TORCH_CHECK((width % 4) == 0, "C64Wvec width reconstructed tail requires width % 4 == 0");
        launch_tiled_width_skip_epilogue_oc_tiled(
            z_workspace,
            inv_w_real,
            inv_w_imag,
            input,
            skip_weight,
            skip_bias,
            output,
            batch,
            out_channels,
            in_channels,
            height,
            width,
            modes2,
            apply_gelu,
            has_bias,
            stream);
        return output;
    }

    if (variant == kHighKIrfftSkipVariantChunkedWvec128 || variant == kHighKIrfftSkipVariantRegBlockOc128) {
        TORCH_CHECK(in_channels == 128, "C128 width reconstructed tail variant requires in_channels == 128");
        launch_tiled_width_skip_epilogue_oc_tiled(
            z_workspace,
            inv_w_real,
            inv_w_imag,
            input,
            skip_weight,
            skip_bias,
            output,
            batch,
            out_channels,
            in_channels,
            height,
            width,
            modes2,
            apply_gelu,
            has_bias,
            stream);
        return output;
    }

    if (variant == kHighKIrfftSkipVariantBigCChunkedOc8Wpack) {
        launch_tiled_width_skip_epilogue_oc_tiled_wpack(
            z_workspace,
            inv_w_real,
            inv_w_imag,
            input,
            skip_weight,
            skip_bias,
            output,
            batch,
            out_channels,
            in_channels,
            height,
            width,
            modes2,
            apply_gelu,
            has_bias,
            stream);
        return output;
    }

    if (variant == kHighKIrfftSkipVariantBigCChunked
        || variant == kHighKIrfftSkipVariantBigCChunked64
        || variant == kHighKIrfftSkipVariantBigCChunkedOc8
        || variant == kHighKIrfftSkipVariantBigCRegblock
        || in_channels >= 128) {
        launch_tiled_width_skip_epilogue_oc_tiled(
            z_workspace,
            inv_w_real,
            inv_w_imag,
            input,
            skip_weight,
            skip_bias,
            output,
            batch,
            out_channels,
            in_channels,
            height,
            width,
            modes2,
            apply_gelu,
            has_bias,
            stream);
        return output;
    }

    launch_tiled_width_skip_epilogue(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        modes2,
        apply_gelu,
        has_bias,
        stream);
    return output;
}

torch::Tensor irfft_skip_epilogue_only_out_cuda(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias,
    int variant) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(spectral_raw.size(1));

    launch_irfft_skip_epilogue_oc_tiled(
        spectral_raw,
        input,
        skip_weight,
        skip_bias,
        output,
        batch,
        out_channels,
        in_channels,
        height,
        width,
        apply_gelu,
        has_bias,
        variant,
        stream);
    return output;
}

torch::Tensor pruned_irfft_width_skip_out_cuda(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu,
    int variant,
    torch::Tensor profile_cycles) {
    const c10::cuda::CUDAGuard device_guard(z_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(z_workspace.get_device());

    const int batch = static_cast<int>(z_workspace.size(0));
    const int channels = static_cast<int>(z_workspace.size(1));
    const int height = static_cast<int>(z_workspace.size(2));
    const int modes2 = static_cast<int>(z_workspace.size(3));
    const int width = static_cast<int>(output.size(3));

    if (profile_cycles.defined() && profile_cycles.numel() > 0) {
        launch_pruned_irfft_width_skip_epilogue_profiled_variant(
            z_workspace,
            skip_out,
            output,
            profile_cycles,
            batch,
            channels,
            height,
            width,
            modes2,
            variant,
            apply_gelu,
            stream);
    } else {
        launch_pruned_irfft_width_skip_epilogue_variant(
            z_workspace,
            skip_out,
            output,
            batch,
            channels,
            height,
            width,
            modes2,
            variant,
            apply_gelu,
            stream);
    }
    return output;
}

pybind11::dict query_highk_gather_kernel_resources_cuda(
    int gather_impl,
    int channels,
    int modes2) {
    return query_highk_gather_kernel_resources_cuda_impl(gather_impl, channels, modes2);
}

pybind11::dict query_highk_scatter_kernel_resources_cuda(
    int scatter_impl,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    return query_highk_scatter_kernel_resources_cuda_impl(
        scatter_impl,
        batch,
        channels,
        height,
        width_half,
        modes1,
        modes2);
}

pybind11::dict query_highk_tail_kernel_resources_cuda(
    bool has_bias,
    int width,
    int tail_epilogue_impl,
    bool rowvec_eligible,
    bool vec4_eligible) {
    return query_highk_tail_kernel_resources_cuda_impl(
        has_bias,
        width,
        tail_epilogue_impl,
        rowvec_eligible,
        vec4_eligible);
}

pybind11::dict query_direct_batched_complex_gemv_bs1_kernel_resources_cuda(
    int in_channels,
    int out_channels) {
    return query_direct_batched_complex_gemv_bs1_kernel_resources_cuda_impl(
        in_channels,
        out_channels);
}
