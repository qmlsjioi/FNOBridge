#include <cuda_runtime.h>
#include <cufftXt.h>

struct FNOBridgeCufftTailParams {
    const float* skip;
    const float* bias;
    unsigned long long spatial_size;
    int channels;
    float norm;
    int apply_gelu;
    int has_bias;
};

struct FNOBridgeCufftLoadMaskParams {
    int height;
    int width_half;
    int modes1;
    int modes2;
    unsigned long long spectrum_size;
};

struct FNOBridgeR2CPackParams {
    cufftComplex* packed;
    unsigned long long spectrum_size;
    int batch;
    int channels;
    int height;
    int width_half;
    int modes1;
    int modes2;
};

extern "C" __device__ cufftComplex fnobridge_cufft_identity_load_callback(
    void* data_in,
    unsigned long long offset,
    void*,
    void*) {
    return static_cast<const cufftComplex*>(data_in)[offset];
}

extern "C" __device__ void fnobridge_cufft_r2c_pack_store_callback(
    void*,
    unsigned long long offset,
    cufftComplex element,
    void* caller_info,
    void*) {
    const auto* params = static_cast<const FNOBridgeR2CPackParams*>(caller_info);
    const unsigned long long transform = offset / params->spectrum_size;
    const unsigned long long local = offset - transform * params->spectrum_size;
    const int b = static_cast<int>(transform / params->channels);
    const int c = static_cast<int>(transform - static_cast<unsigned long long>(b) * params->channels);
    const int h = static_cast<int>(local / params->width_half);
    const int kw = static_cast<int>(local - static_cast<unsigned long long>(h) * params->width_half);
    int packed_h = -1;
    if (h < params->modes1) {
        packed_h = h;
    } else if (h >= params->height - params->modes1) {
        packed_h = params->modes1 + h - (params->height - params->modes1);
    }
    if (packed_h >= 0 && kw < params->modes2) {
        const int p = packed_h * params->modes2 + kw;
        const unsigned long long packed_offset =
            (static_cast<unsigned long long>(p) * params->batch + b) * params->channels + c;
        params->packed[packed_offset] = element;
    }
}

extern "C" __device__ cufftComplex fnobridge_cufft_low_mode_load_callback(
    void* data_in,
    unsigned long long offset,
    void* caller_info,
    void*) {
    const auto* params = static_cast<const FNOBridgeCufftLoadMaskParams*>(caller_info);
    const unsigned long long local = offset % params->spectrum_size;
    const int h = static_cast<int>(local / params->width_half);
    const int kw = static_cast<int>(local - static_cast<unsigned long long>(h) * params->width_half);
    const bool retained_h = h < params->modes1 || h >= params->height - params->modes1;
    cufftComplex value;
    if (retained_h && kw < params->modes2) {
        value = static_cast<const cufftComplex*>(data_in)[offset];
    } else {
        value.x = 0.0f;
        value.y = 0.0f;
    }
    return value;
}

extern "C" __device__ void fnobridge_cufft_tail_store_callback(
    void* data_out,
    unsigned long long offset,
    cufftReal element,
    void* caller_info,
    void*) {
    const auto* params = static_cast<const FNOBridgeCufftTailParams*>(caller_info);
    const int channel = static_cast<int>((offset / params->spatial_size) % params->channels);
    float value = element * params->norm + params->skip[offset];
    if (params->has_bias) {
        value += params->bias[channel];
    }
    if (params->apply_gelu) {
        value = 0.5f * value * (1.0f + erff(value * 0.7071067811865476f));
    }
    static_cast<float*>(data_out)[offset] = value;
}
