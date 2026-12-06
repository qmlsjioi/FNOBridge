#include <ATen/cuda/CUDAContext.h>
#include <ATen/cuda/CUDABlas.h>
#include <c10/cuda/CUDAGuard.h>
#include <cublas_v2.h>
#include <cublasLt.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <mutex>
#include <string>
#include <vector>

namespace py = pybind11;

#define CUDA_RUNTIME_CHECK(EXPR)                                                                                      \
    do {                                                                                                              \
        const cudaError_t cuda_runtime_error__ = (EXPR);                                                              \
        TORCH_CHECK(                                                                                                  \
            cuda_runtime_error__ == cudaSuccess,                                                                      \
            "CUDA runtime error: ",                                                                                  \
            cudaGetErrorString(cuda_runtime_error__));                                                                \
    } while (0)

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
    torch::Tensor output);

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
    torch::Tensor output);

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
    torch::Tensor output);

torch::Tensor direct_rfft_gather_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    int modes1,
    int modes2,
    int gather_impl);

torch::Tensor direct_rfft_gather_cb_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_cb_workspace,
    int modes1,
    int modes2);

torch::Tensor direct_batched_complex_gemm_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemm_bsmall_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemm_bsmall_oc4_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemm_bsmall_cb_out_cuda(
    torch::Tensor x_modes_cb_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_cb_workspace);

torch::Tensor direct_batched_complex_gemm_bsmall_warpgroup_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block);

torch::Tensor lowrank_spectral_core_c64_r16_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor factors_a,
    torch::Tensor factors_b,
    torch::Tensor y_modes_workspace);

torch::Tensor fused_skip_conv_add_bias_gelu_nchw_out_cuda(
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool has_skip_bias,
    bool apply_gelu);

torch::Tensor direct_batched_complex_gemv_bs1_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_oc1_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cache_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int cache_policy);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_unroll_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int unroll_factor);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int unroll_factor,
    int64_t window_bytes,
    double hit_ratio);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int mode_stride);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor mode_group_weight,
    torch::Tensor y_modes_workspace,
    int mode_group);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_padded_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor padded_weight,
    torch::Tensor y_modes_workspace,
    int out_channels);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_persistent_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int blocks_per_sm);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int modes_per_block);

torch::Tensor direct_batched_complex_gemv_bs1_oc4_t32_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int cache_policy);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_t32_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_oc4_modewarp_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block);

torch::Tensor direct_batched_complex_gemv_bs1_warpk_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_warpgroup_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block);

torch::Tensor direct_batched_complex_gemv_bs1_persistent_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int blocks_per_sm);

torch::Tensor direct_batched_complex_gemv_bs1_splitk32_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_splitk8_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_batched_complex_gemv_bs1_splitk32_scatter_full_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2);

torch::Tensor direct_batched_complex_gemv_bs1_scatter_full_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2);

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2);

torch::Tensor gather_full_low_modes_mode_lane_bs1_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor mode_lane_workspace,
    int modes1,
    int modes2);

torch::Tensor direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda(
    torch::Tensor x_mode_lane,
    torch::Tensor weight_mode_lane,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int out_channel_tile);

torch::Tensor direct_full_gather_complex_gemv_bs1_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes1,
    int modes2);

torch::Tensor direct_full_gather_complex_gemv_bs1_scatter_full_out_cuda(
    torch::Tensor full_in_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_out_workspace,
    int modes1,
    int modes2);

torch::Tensor direct_batched_complex_gemv_bs1_transposed_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight_transposed,
    torch::Tensor y_modes_workspace);

torch::Tensor direct_idft_height_out_cuda(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace);

torch::Tensor pruned_ifft_height_out_cuda(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    int variant,
    torch::Tensor profile_cycles);

torch::Tensor direct_fused_cgemm_idft_height_out_cuda(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor z_workspace);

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
    bool has_bias);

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
    bool has_bias);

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
    bool has_bias);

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
    bool has_bias);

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
    bool has_bias);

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
    bool has_bias);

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
    bool has_bias);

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
    int scatter_impl);

torch::Tensor irfft_skip_epilogue_only_out_cuda(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias,
    int variant);

torch::Tensor irfft_skip_cublaslt_epilogue_only_out_cuda(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    torch::Tensor workspace,
    bool apply_gelu,
    bool has_bias,
    bool allow_tf32,
    int sm_count_target);

torch::Tensor pruned_irfft_width_skip_out_cuda(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu,
    int variant,
    torch::Tensor profile_cycles);

torch::Tensor highk_rfft2_low_mode_gather_batched_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2,
    int gather_impl);

torch::Tensor highk_rfft2_full_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace);

torch::Tensor highk_rfft2_low_mode_store_callback_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2);

torch::Tensor rfft2_mode_major_bs1_out_cuda(
    torch::Tensor input,
    torch::Tensor mode_major_workspace);

torch::Tensor gather_mode_major_low_modes_bs1_out_cuda(
    torch::Tensor mode_major_workspace,
    torch::Tensor packed_out,
    int height,
    int modes1,
    int modes2);

torch::Tensor highk_separable_rfft2_low_mode_gather_batched_out_cuda(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2);

torch::Tensor highk_separable_rfft2_low_mode_gather_batched_tiled_out_cuda(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2);

torch::Tensor highk_separable_rfft2_low_mode_mode_major_out_cuda(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2);

torch::Tensor highk_gather_from_full_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2,
    int gather_impl);

torch::Tensor highk_scatter_low_modes_batched_to_full_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int scatter_impl);

torch::Tensor highk_scatter_irfft2_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2,
    int scatter_impl);

torch::Tensor zero_non_low_modes_out_cuda(
    torch::Tensor full_workspace,
    int modes1,
    int modes2);

torch::Tensor highk_scatter_irfft2_cb_out_cuda(
    torch::Tensor y_modes_cb,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2);

torch::Tensor highk_irfft2_from_full_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor output);

torch::Tensor irfft2_mode_major_bs1_out_cuda(
    torch::Tensor mode_major_workspace,
    torch::Tensor output);

torch::Tensor scatter_mode_major_low_modes_bs1_out_cuda(
    torch::Tensor packed_modes,
    torch::Tensor mode_major_workspace,
    int height,
    int modes1,
    int modes2);

torch::Tensor irfft2_mode_major_bs1_skip_bias_out_cuda(
    torch::Tensor mode_major_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl);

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
    int tail_epilogue_impl);

torch::Tensor highk_separable_irfft2_from_modes_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor output,
    int modes1,
    int modes2);

torch::Tensor highk_separable_irfft2_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2,
    bool apply_gelu,
    int tail_epilogue_impl);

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
    int tail_epilogue_impl);

torch::Tensor highk_add_skip_gelu_out_cuda(
    torch::Tensor output,
    torch::Tensor skip_out,
    bool apply_gelu,
    int tail_epilogue_impl);

torch::Tensor highk_add_skip_bias_gelu_out_cuda(
    torch::Tensor output,
    torch::Tensor skip_out,
    torch::Tensor skip_bias,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl);

torch::Tensor highk_scatter_irfft2_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2,
    int scatter_impl,
    bool apply_gelu,
    int tail_epilogue_impl);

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
    int tail_epilogue_impl);

torch::Tensor highk_scatter_irfft2_inplace_skip_bias_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool apply_gelu);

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
    bool apply_gelu);

torch::Tensor highk_irfft2_skip_bias_from_full_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl);

torch::Tensor highk_irfft2_skip_bias_from_full_load_mask_out_cuda(
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl);

torch::Tensor highk_direct_idft2_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu);

torch::Tensor highk_pruned_inverse_fft_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu,
    int pruned_ifft_height_variant);

torch::Tensor highk_split_quad_pruned_inverse_fft_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu);

py::dict query_highk_gather_kernel_resources_cuda(
    int gather_impl,
    int channels,
    int modes2);

py::dict query_highk_scatter_kernel_resources_cuda(
    int scatter_impl,
    int batch,
    int channels,
    int height,
    int width_half,
    int modes1,
    int modes2);

py::dict query_highk_tail_kernel_resources_cuda(
    bool has_bias,
    int width,
    int tail_epilogue_impl,
    bool rowvec_eligible,
    bool vec4_eligible);

py::dict query_direct_batched_complex_gemv_bs1_kernel_resources_cuda(
    int in_channels,
    int out_channels);

torch::Tensor highk_pruned_height_direct_width_skip_out_cuda(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu);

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
    int variant);

namespace {

const char* cublas_status_to_string(cublasStatus_t status) {
    switch (status) {
        case CUBLAS_STATUS_SUCCESS:
            return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED:
            return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED:
            return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE:
            return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH:
            return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR:
            return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED:
            return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR:
            return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED:
            return "CUBLAS_STATUS_NOT_SUPPORTED";
#ifdef CUBLAS_STATUS_LICENSE_ERROR
        case CUBLAS_STATUS_LICENSE_ERROR:
            return "CUBLAS_STATUS_LICENSE_ERROR";
#endif
        default:
            return "CUBLAS_STATUS_UNKNOWN";
    }
}

#define CUBLASLT_CHECK(EXPR)                                                                                          \
    do {                                                                                                              \
        cublasStatus_t err__ = (EXPR);                                                                                \
        TORCH_CHECK(err__ == CUBLAS_STATUS_SUCCESS, "cuBLASLt error: ", cublas_status_to_string(err__));            \
    } while (0)

#define CUBLAS_CHECK(EXPR)                                                                                           \
    do {                                                                                                             \
        cublasStatus_t err__ = (EXPR);                                                                               \
        TORCH_CHECK(err__ == CUBLAS_STATUS_SUCCESS, "cuBLAS error: ", cublas_status_to_string(err__));             \
    } while (0)

#define CUDA_RUNTIME_CHECK(EXPR)                                                                                     \
    do {                                                                                                             \
        cudaError_t err__ = (EXPR);                                                                                  \
        TORCH_CHECK(err__ == cudaSuccess, "CUDA runtime error: ", cudaGetErrorString(err__));                       \
    } while (0)

std::mutex g_cublaslt_mutex;
std::map<int, cublasLtHandle_t> g_cublaslt_handle_cache;

struct CublasLtSkipAlgoEntry {
    cublasLtMatmulAlgo_t algo;
    size_t workspace_size = 0;
    bool valid = false;
};

std::map<std::string, CublasLtSkipAlgoEntry> g_cublaslt_skip_algo_cache;

struct CublasFullIOPointerEntry {
    const cuComplex** x_array = nullptr;
    const cuComplex** weight_array = nullptr;
    cuComplex** output_array = nullptr;
    int packed_modes = 0;
};

std::mutex g_cublas_full_io_mutex;
std::map<std::string, CublasFullIOPointerEntry> g_cublas_full_io_pointer_cache;

CublasFullIOPointerEntry get_or_create_cublas_full_io_pointers(
    int device_idx,
    const cuComplex* full_input,
    const cuComplex* packed_weight,
    cuComplex* full_output,
    int in_channels,
    int out_channels,
    int height,
    int width_half,
    int modes1,
    int modes2) {
    const std::string key =
        std::to_string(device_idx)
        + ":x=" + std::to_string(reinterpret_cast<std::uintptr_t>(full_input))
        + ":w=" + std::to_string(reinterpret_cast<std::uintptr_t>(packed_weight))
        + ":y=" + std::to_string(reinterpret_cast<std::uintptr_t>(full_output))
        + ":cin=" + std::to_string(in_channels)
        + ":cout=" + std::to_string(out_channels)
        + ":h=" + std::to_string(height)
        + ":wh=" + std::to_string(width_half)
        + ":m1=" + std::to_string(modes1)
        + ":m2=" + std::to_string(modes2);
    std::lock_guard<std::mutex> guard(g_cublas_full_io_mutex);
    auto it = g_cublas_full_io_pointer_cache.find(key);
    if (it != g_cublas_full_io_pointer_cache.end()) {
        return it->second;
    }

    const int packed_modes = 2 * modes1 * modes2;
    const long long spectrum_stride = static_cast<long long>(height) * width_half;
    std::vector<const cuComplex*> host_x(packed_modes);
    std::vector<const cuComplex*> host_weight(packed_modes);
    std::vector<cuComplex*> host_output(packed_modes);
    for (int kh_packed = 0; kh_packed < 2 * modes1; ++kh_packed) {
        const int source_h =
            (kh_packed < modes1) ? kh_packed : (height - modes1 + (kh_packed - modes1));
        for (int kw = 0; kw < modes2; ++kw) {
            const int p = kh_packed * modes2 + kw;
            const long long mode_offset = static_cast<long long>(source_h) * width_half + kw;
            host_x[p] = full_input + mode_offset;
            host_weight[p] =
                packed_weight + static_cast<long long>(p) * in_channels * out_channels;
            host_output[p] = full_output + mode_offset;
        }
    }

    CublasFullIOPointerEntry entry;
    entry.packed_modes = packed_modes;
    const size_t const_pointer_bytes = static_cast<size_t>(packed_modes) * sizeof(const cuComplex*);
    const size_t pointer_bytes = static_cast<size_t>(packed_modes) * sizeof(cuComplex*);
    CUDA_RUNTIME_CHECK(cudaMalloc(reinterpret_cast<void**>(&entry.x_array), const_pointer_bytes));
    CUDA_RUNTIME_CHECK(cudaMalloc(reinterpret_cast<void**>(&entry.weight_array), const_pointer_bytes));
    CUDA_RUNTIME_CHECK(cudaMalloc(reinterpret_cast<void**>(&entry.output_array), pointer_bytes));
    CUDA_RUNTIME_CHECK(cudaMemcpy(
        entry.x_array, host_x.data(), const_pointer_bytes, cudaMemcpyHostToDevice));
    CUDA_RUNTIME_CHECK(cudaMemcpy(
        entry.weight_array, host_weight.data(), const_pointer_bytes, cudaMemcpyHostToDevice));
    CUDA_RUNTIME_CHECK(cudaMemcpy(
        entry.output_array, host_output.data(), pointer_bytes, cudaMemcpyHostToDevice));
    g_cublas_full_io_pointer_cache.emplace(key, entry);
    return entry;
}

std::string make_cublaslt_skip_key(
    int device_idx,
    int batch,
    int in_channels,
    int out_channels,
    int hw,
    bool apply_gelu,
    bool has_bias,
    bool allow_tf32,
    size_t workspace_bytes) {
    return std::to_string(device_idx) + ":" + std::to_string(batch) + ":" + std::to_string(in_channels) + ":"
        + std::to_string(out_channels) + ":" + std::to_string(hw) + ":" + std::to_string(static_cast<int>(apply_gelu))
        + ":" + std::to_string(static_cast<int>(has_bias)) + ":" + std::to_string(static_cast<int>(allow_tf32))
        + ":" + std::to_string(workspace_bytes);
}

cublasLtHandle_t get_or_create_cublaslt_handle(int device_idx) {
    std::lock_guard<std::mutex> guard(g_cublaslt_mutex);
    auto it = g_cublaslt_handle_cache.find(device_idx);
    if (it != g_cublaslt_handle_cache.end()) {
        return it->second;
    }
    cublasLtHandle_t handle = nullptr;
    CUBLASLT_CHECK(cublasLtCreate(&handle));
    g_cublaslt_handle_cache.emplace(device_idx, handle);
    return handle;
}

CublasLtSkipAlgoEntry resolve_cublaslt_skip_algo(
    int device_idx,
    cublasLtHandle_t handle,
    int batch,
    int in_channels,
    int out_channels,
    int hw,
    bool apply_gelu,
    bool has_bias,
    bool allow_tf32,
    size_t workspace_bytes) {
    const std::string key = make_cublaslt_skip_key(
        device_idx,
        batch,
        in_channels,
        out_channels,
        hw,
        apply_gelu,
        has_bias,
        allow_tf32,
        workspace_bytes);
    {
        std::lock_guard<std::mutex> guard(g_cublaslt_mutex);
        auto it = g_cublaslt_skip_algo_cache.find(key);
        if (it != g_cublaslt_skip_algo_cache.end()) {
            return it->second;
        }
    }

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    const cublasComputeType_t compute_type = allow_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cudaDataType_t data_type = CUDA_R_32F;
    const cublasOperation_t trans = CUBLAS_OP_N;
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    const int64_t stride_a = 0;
    const int64_t stride_b = static_cast<int64_t>(in_channels) * hw;
    const int64_t stride_c = static_cast<int64_t>(out_channels) * hw;
    const int64_t stride_d = static_cast<int64_t>(out_channels) * hw;
    const int batch_count = batch;

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    if (apply_gelu && has_bias) {
        epilogue = CUBLASLT_EPILOGUE_GELU_BIAS;
    } else if (apply_gelu) {
        epilogue = CUBLASLT_EPILOGUE_GELU;
    } else if (has_bias) {
        epilogue = CUBLASLT_EPILOGUE_BIAS;
    }

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&op_desc, compute_type, data_type));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans, sizeof(trans)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));

    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, data_type, out_channels, in_channels, in_channels));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, data_type, in_channels, hw, hw));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&c_desc, data_type, out_channels, hw, hw));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&d_desc, data_type, out_channels, hw, hw));

    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d)));

    CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    CUBLASLT_CHECK(cublasLtMatmulPreferenceSetAttribute(
        pref,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &workspace_bytes,
        sizeof(workspace_bytes)));

    constexpr int kMaxHeuristics = 8;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxHeuristics];
    int returned_results = 0;
    CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
        handle,
        op_desc,
        a_desc,
        b_desc,
        c_desc,
        d_desc,
        pref,
        kMaxHeuristics,
        heuristics,
        &returned_results));

    CublasLtSkipAlgoEntry entry{};
    for (int i = 0; i < returned_results; ++i) {
        if (heuristics[i].state == CUBLAS_STATUS_SUCCESS) {
            entry.algo = heuristics[i].algo;
            entry.workspace_size = heuristics[i].workspaceSize;
            entry.valid = true;
            break;
        }
    }

    CUBLASLT_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(c_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLASLT_CHECK(cublasLtMatmulDescDestroy(op_desc));

    TORCH_CHECK(
        entry.valid,
        "cuBLASLt skip epilogue heuristic lookup failed for batch=",
        batch,
        ", Cin=",
        in_channels,
        ", Cout=",
        out_channels,
        ", HW=",
        hw,
        ".");

    std::lock_guard<std::mutex> guard(g_cublaslt_mutex);
    g_cublaslt_skip_algo_cache.emplace(key, entry);
    return entry;
}

void check_cuda_contiguous(const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.is_cuda(), name, " must be CUDA.");
    TORCH_CHECK(tensor.is_contiguous(), name, " must be contiguous.");
}

void check_float32(const torch::Tensor& tensor, const char* name) {
    check_cuda_contiguous(tensor, name);
    TORCH_CHECK(tensor.dtype() == torch::kFloat32, name, " must be float32.");
}

void check_complex64(const torch::Tensor& tensor, const char* name) {
    check_cuda_contiguous(tensor, name);
    TORCH_CHECK(tensor.dtype() == torch::kComplexFloat, name, " must be complex64.");
}

void check_complex32(const torch::Tensor& tensor, const char* name) {
    check_cuda_contiguous(tensor, name);
    TORCH_CHECK(tensor.scalar_type() == c10::ScalarType::ComplexHalf, name, " must be complex32/ComplexHalf.");
}

void check_same_device(const torch::Tensor& ref, const torch::Tensor& tensor, const char* name) {
    TORCH_CHECK(tensor.device() == ref.device(), name, " must be on the same device as input.");
}

void check_common(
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
    check_float32(input, "input");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(inv_h, "inv_h");
    check_float32(inv_w_real, "inv_w_real");
    check_float32(inv_w_imag, "inv_w_imag");
    check_complex64(full_workspace, "full_workspace");
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_complex64(z_workspace, "z_workspace");
    check_float32(output, "output");

    check_same_device(input, packed_weight, "packed_weight");
    check_same_device(input, inv_h, "inv_h");
    check_same_device(input, inv_w_real, "inv_w_real");
    check_same_device(input, inv_w_imag, "inv_w_imag");
    check_same_device(input, full_workspace, "full_workspace");
    check_same_device(input, x_modes_workspace, "x_modes_workspace");
    check_same_device(input, y_modes_workspace, "y_modes_workspace");
    check_same_device(input, z_workspace, "z_workspace");
    check_same_device(input, output, "output");

    TORCH_CHECK(input.dim() == 4, "input must have shape [B, Cin, H, W].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(inv_h.dim() == 2, "inv_h must have shape [2*modes1, H].");
    TORCH_CHECK(inv_w_real.dim() == 2, "inv_w_real must have shape [modes2, W].");
    TORCH_CHECK(inv_w_imag.dim() == 2, "inv_w_imag must have shape [modes2, W].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, Cin, H, W/2+1].");
    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");
    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, Cout, H, modes2].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, Cout, H, W].");

    const auto batch = input.size(0);
    const auto in_channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;

    TORCH_CHECK(inv_h.size(0) % 2 == 0, "inv_h leading dimension must equal 2*modes1.");
    const auto packed_kh = inv_h.size(0);
    const auto modes2 = inv_w_real.size(0);
    const auto packed_modes = packed_kh * modes2;
    const auto out_channels = packed_weight.size(2);

    TORCH_CHECK(inv_h.size(1) == height, "inv_h shape mismatch for height.");
    TORCH_CHECK(inv_w_real.sizes() == inv_w_imag.sizes(), "inv_w_real/inv_w_imag shape mismatch.");
    TORCH_CHECK(inv_w_real.size(1) == width, "inv_w_real shape mismatch for width.");
    TORCH_CHECK(packed_weight.size(0) == packed_modes, "packed_weight shape mismatch for packed mode count.");
    TORCH_CHECK(packed_weight.size(1) == in_channels, "packed_weight shape mismatch for in_channels.");

    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, in_channels, height, width_half}),
        "full_workspace shape mismatch.");
    TORCH_CHECK(
        x_modes_workspace.sizes() == torch::IntArrayRef({packed_modes, batch, in_channels}),
        "x_modes_workspace shape mismatch.");
    TORCH_CHECK(
        y_modes_workspace.sizes() == torch::IntArrayRef({packed_modes, batch, out_channels}),
        "y_modes_workspace shape mismatch.");
    TORCH_CHECK(
        z_workspace.sizes() == torch::IntArrayRef({batch, out_channels, height, modes2}),
        "z_workspace shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, out_channels, height, width}),
        "output shape mismatch.");
}

void check_highk_irfft(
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
    bool has_bias) {
    check_float32(input, "input");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(inv_h, "inv_h");
    check_float32(inv_w_real, "inv_w_real");
    check_float32(inv_w_imag, "inv_w_imag");
    check_complex64(full_workspace, "full_workspace");
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_complex64(inverse_workspace, "inverse_workspace");
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_float32(output, "output");

    check_same_device(input, packed_weight, "packed_weight");
    check_same_device(input, inv_h, "inv_h");
    check_same_device(input, inv_w_real, "inv_w_real");
    check_same_device(input, inv_w_imag, "inv_w_imag");
    check_same_device(input, full_workspace, "full_workspace");
    check_same_device(input, x_modes_workspace, "x_modes_workspace");
    check_same_device(input, y_modes_workspace, "y_modes_workspace");
    check_same_device(input, inverse_workspace, "inverse_workspace");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    check_same_device(input, output, "output");

    TORCH_CHECK(input.dim() == 4, "input must have shape [B, Cin, H, W].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(inv_h.dim() == 2, "inv_h must have shape [2*modes1, H].");
    TORCH_CHECK(inv_w_real.dim() == 2, "inv_w_real must have shape [modes2, W].");
    TORCH_CHECK(inv_w_imag.dim() == 2, "inv_w_imag must have shape [modes2, W].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, Cin, H, W/2+1].");
    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");
    TORCH_CHECK(inverse_workspace.dim() == 4, "inverse_workspace must have shape [B, Cout, H, W/2+1].");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, Cout, H, W].");

    const auto batch = input.size(0);
    const auto in_channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;

    TORCH_CHECK(inv_h.size(0) % 2 == 0, "inv_h leading dimension must equal 2*modes1.");
    const auto packed_kh = inv_h.size(0);
    const auto modes2 = inv_w_real.size(0);
    const auto packed_modes = packed_kh * modes2;
    const auto out_channels = packed_weight.size(2);

    TORCH_CHECK(inv_h.size(1) == height, "inv_h shape mismatch for height.");
    TORCH_CHECK(inv_w_real.sizes() == inv_w_imag.sizes(), "inv_w_real/inv_w_imag shape mismatch.");
    TORCH_CHECK(inv_w_real.size(1) == width, "inv_w_real shape mismatch for width.");
    TORCH_CHECK(packed_weight.size(0) == packed_modes, "packed_weight shape mismatch for packed mode count.");
    TORCH_CHECK(packed_weight.size(1) == in_channels, "packed_weight shape mismatch for in_channels.");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, in_channels, height, width_half}),
        "full_workspace shape mismatch.");
    TORCH_CHECK(
        x_modes_workspace.sizes() == torch::IntArrayRef({packed_modes, batch, in_channels}),
        "x_modes_workspace shape mismatch.");
    TORCH_CHECK(
        y_modes_workspace.sizes() == torch::IntArrayRef({packed_modes, batch, out_channels}),
        "y_modes_workspace shape mismatch.");
    TORCH_CHECK(
        inverse_workspace.sizes() == torch::IntArrayRef({batch, out_channels, height, width_half}),
        "inverse_workspace shape mismatch.");
    TORCH_CHECK(skip_weight.size(0) == out_channels, "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == in_channels, "skip_weight input-channel mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, out_channels, height, width}),
        "output shape mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == out_channels, "skip_bias output-channel mismatch.");
    }
}

void check_irfft_skip_epilogue_only(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool has_bias) {
    check_float32(spectral_raw, "spectral_raw");
    check_float32(input, "input");
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_float32(output, "output");

    check_same_device(input, spectral_raw, "spectral_raw");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    check_same_device(input, output, "output");

    TORCH_CHECK(spectral_raw.dim() == 4, "spectral_raw must have shape [B, Cout, H, W].");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, Cin, H, W].");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, Cout, H, W].");

    const auto batch = input.size(0);
    const auto in_channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto out_channels = spectral_raw.size(1);

    TORCH_CHECK(
        spectral_raw.sizes() == torch::IntArrayRef({batch, out_channels, height, width}),
        "spectral_raw shape mismatch.");
    TORCH_CHECK(skip_weight.size(0) == out_channels, "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == in_channels, "skip_weight input-channel mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, out_channels, height, width}),
        "output shape mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == out_channels, "skip_bias output-channel mismatch.");
    }
}

void check_workspace_bytes(
    torch::Tensor workspace,
    const char* name) {
    check_cuda_contiguous(workspace, name);
    TORCH_CHECK(workspace.dtype() == torch::kUInt8, name, " must be uint8.");
    TORCH_CHECK(workspace.numel() >= 0, name, " must be a valid byte buffer.");
}

void check_pruned_irfft_width_skip(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output) {
    check_complex64(z_workspace, "z_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");

    check_same_device(z_workspace, skip_out, "skip_out");
    check_same_device(z_workspace, output, "output");

    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, C, H, modes2].");
    TORCH_CHECK(skip_out.dim() == 4, "skip_out must have shape [B, C, H, W].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");

    const auto batch = z_workspace.size(0);
    const auto channels = z_workspace.size(1);
    const auto height = z_workspace.size(2);
    const auto width = skip_out.size(3);

    TORCH_CHECK(
        skip_out.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "skip_out shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");
}

void check_highk_rfft2_low_mode_gather_batched(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    check_float32(input, "input");
    check_complex64(full_workspace, "full_workspace");
    check_complex64(packed_out, "packed_out");
    check_same_device(input, full_workspace, "full_workspace");
    check_same_device(input, packed_out, "packed_out");

    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(packed_out.dim() == 3, "packed_out must have shape [P, B, C].");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");

    const auto batch = input.size(0);
    const auto channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;
    const auto packed_modes = 2 * modes1 * modes2;

    TORCH_CHECK(modes1 <= height, "modes1 must be <= height.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must be <= width/2+1.");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch.");
    TORCH_CHECK(
        packed_out.sizes() == torch::IntArrayRef({packed_modes, batch, channels}),
        "packed_out shape mismatch.");
}

void check_highk_separable_rfft2_low_mode_gather_batched(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    check_float32(input, "input");
    check_complex64(row_workspace, "row_workspace");
    check_complex64(height_workspace, "height_workspace");
    check_complex64(packed_out, "packed_out");
    check_same_device(input, row_workspace, "row_workspace");
    check_same_device(input, height_workspace, "height_workspace");
    check_same_device(input, packed_out, "packed_out");

    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W].");
    TORCH_CHECK(row_workspace.dim() == 4, "row_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(height_workspace.dim() == 4, "height_workspace must have shape [B, C, modes2, H].");
    TORCH_CHECK(packed_out.dim() == 3, "packed_out must have shape [P, B, C].");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");

    const auto batch = input.size(0);
    const auto channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;
    const auto packed_modes = 2 * modes1 * modes2;

    TORCH_CHECK(2 * modes1 <= height, "2*modes1 must be <= height for packed top/bottom modes.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must be <= width/2+1.");
    TORCH_CHECK(
        row_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "row_workspace shape mismatch.");
    TORCH_CHECK(
        height_workspace.sizes() == torch::IntArrayRef({batch, channels, modes2, height}),
        "height_workspace shape mismatch.");
    TORCH_CHECK(
        packed_out.sizes() == torch::IntArrayRef({packed_modes, batch, channels}),
        "packed_out shape mismatch.");
}

void check_highk_separable_irfft2_from_modes(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor output,
    int modes1,
    int modes2) {
    check_complex64(y_modes, "y_modes");
    check_complex64(height_workspace, "height_workspace");
    check_complex64(width_workspace, "width_workspace");
    check_float32(output, "output");
    check_same_device(y_modes, height_workspace, "height_workspace");
    check_same_device(y_modes, width_workspace, "width_workspace");
    check_same_device(y_modes, output, "output");

    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [P, B, C].");
    TORCH_CHECK(height_workspace.dim() == 4, "height_workspace must have shape [B, C, modes2, H].");
    TORCH_CHECK(width_workspace.dim() == 4, "width_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");

    const auto packed_modes = 2 * modes1 * modes2;
    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = output.size(2);
    const auto width = output.size(3);
    const auto width_half = width / 2 + 1;

    TORCH_CHECK(y_modes.size(0) == packed_modes, "y_modes packed-mode count mismatch.");
    TORCH_CHECK(2 * modes1 <= height, "2*modes1 must be <= height for packed top/bottom modes.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must be <= width/2+1.");
    TORCH_CHECK(
        height_workspace.sizes() == torch::IntArrayRef({batch, channels, modes2, height}),
        "height_workspace shape mismatch.");
    TORCH_CHECK(
        width_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "width_workspace shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");
}

void check_highk_scatter_low_modes_batched_to_full(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    check_complex64(y_modes, "y_modes");
    check_complex64(full_workspace, "full_workspace");
    check_same_device(y_modes, full_workspace, "full_workspace");

    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [P, B, C].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");

    const auto packed_modes = 2 * modes1 * modes2;
    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = full_workspace.size(2);
    const auto width_half = full_workspace.size(3);

    TORCH_CHECK(y_modes.size(0) == packed_modes, "y_modes packed-mode count mismatch.");
    TORCH_CHECK(modes1 <= height, "modes1 must be <= height.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must be <= width/2+1.");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch.");
}

void check_highk_scatter_irfft2(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2) {
    check_complex64(y_modes, "y_modes");
    check_complex64(full_workspace, "full_workspace");
    check_float32(output, "output");
    check_same_device(y_modes, full_workspace, "full_workspace");
    check_same_device(y_modes, output, "output");

    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [P, B, C].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");

    const auto packed_modes = 2 * modes1 * modes2;
    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = full_workspace.size(2);
    const auto width_half = full_workspace.size(3);
    const auto width = output.size(3);

    TORCH_CHECK(y_modes.size(0) == packed_modes, "y_modes packed-mode count mismatch.");
    TORCH_CHECK(modes1 <= height, "modes1 must be <= height.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must be <= width/2+1.");
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");
}

void check_highk_scatter_irfft2_skip(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2) {
    check_highk_scatter_irfft2(y_modes, full_workspace, output, modes1, modes2);
    check_float32(skip_out, "skip_out");
    check_same_device(y_modes, skip_out, "skip_out");
    TORCH_CHECK(skip_out.dim() == 4, "skip_out must have shape [B, C, H, W].");
    TORCH_CHECK(skip_out.sizes() == output.sizes(), "skip_out shape mismatch.");
}

void check_highk_add_skip_gelu(
    torch::Tensor output,
    torch::Tensor skip_out) {
    check_float32(output, "output");
    check_float32(skip_out, "skip_out");
    check_same_device(output, skip_out, "skip_out");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    TORCH_CHECK(skip_out.dim() == 4, "skip_out must have shape [B, C, H, W].");
    TORCH_CHECK(skip_out.sizes() == output.sizes(), "skip_out shape mismatch.");
}

void check_highk_skip_bias(
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool has_skip_bias) {
    if (!has_skip_bias) {
        return;
    }
    check_float32(skip_bias, "skip_bias");
    check_same_device(output, skip_bias, "skip_bias");
    TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [C].");
    TORCH_CHECK(skip_bias.size(0) == output.size(1), "skip_bias channel mismatch.");
}

void check_highk_direct_idft2_skip(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output) {
    check_complex64(y_modes, "y_modes");
    check_complex64(inv_h, "inv_h");
    check_float32(inv_w_real, "inv_w_real");
    check_float32(inv_w_imag, "inv_w_imag");
    check_complex64(z_workspace, "z_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");

    check_same_device(y_modes, inv_h, "inv_h");
    check_same_device(y_modes, inv_w_real, "inv_w_real");
    check_same_device(y_modes, inv_w_imag, "inv_w_imag");
    check_same_device(y_modes, z_workspace, "z_workspace");
    check_same_device(y_modes, skip_out, "skip_out");
    check_same_device(y_modes, output, "output");

    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [P, B, C].");
    TORCH_CHECK(inv_h.dim() == 2, "inv_h must have shape [2*modes1, H].");
    TORCH_CHECK(inv_w_real.dim() == 2, "inv_w_real must have shape [modes2, W].");
    TORCH_CHECK(inv_w_imag.dim() == 2, "inv_w_imag must have shape [modes2, W].");
    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, C, H, modes2].");
    TORCH_CHECK(skip_out.dim() == 4, "skip_out must have shape [B, C, H, W].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");

    TORCH_CHECK(inv_h.size(0) % 2 == 0, "inv_h leading dimension must equal 2*modes1.");
    const auto packed_kh = inv_h.size(0);
    const auto modes2 = inv_w_real.size(0);
    const auto packed_modes = packed_kh * modes2;
    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = inv_h.size(1);
    const auto width = inv_w_real.size(1);

    TORCH_CHECK(y_modes.size(0) == packed_modes, "y_modes packed-mode count mismatch.");
    TORCH_CHECK(inv_w_real.sizes() == inv_w_imag.sizes(), "inv_w_real/inv_w_imag shape mismatch.");
    TORCH_CHECK(
        z_workspace.sizes() == torch::IntArrayRef({batch, channels, height, modes2}),
        "z_workspace shape mismatch.");
    TORCH_CHECK(
        skip_out.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "skip_out shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");
}

void check_highk_pruned_inverse_fft_skip(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output) {
    check_complex64(y_modes, "y_modes");
    check_complex64(inv_h, "inv_h");
    check_complex64(z_workspace, "z_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");

    check_same_device(y_modes, inv_h, "inv_h");
    check_same_device(y_modes, z_workspace, "z_workspace");
    check_same_device(y_modes, skip_out, "skip_out");
    check_same_device(y_modes, output, "output");

    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [P, B, C].");
    TORCH_CHECK(inv_h.dim() == 2, "inv_h must have shape [2*modes1, H].");
    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, C, H, modes2].");
    TORCH_CHECK(skip_out.dim() == 4, "skip_out must have shape [B, C, H, W].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");

    TORCH_CHECK(inv_h.size(0) % 2 == 0, "inv_h leading dimension must equal 2*modes1.");
    const auto packed_kh = inv_h.size(0);
    TORCH_CHECK(y_modes.size(0) % packed_kh == 0, "y_modes packed mode count mismatch with inv_h.");
    const auto modes2 = y_modes.size(0) / packed_kh;
    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = inv_h.size(1);
    const auto width = output.size(3);

    TORCH_CHECK((height & (height - 1)) == 0, "pruned inverse fft template requires power-of-two height.");
    TORCH_CHECK(height <= 1024, "pruned inverse fft template currently supports height <= 1024.");
    TORCH_CHECK((width & (width - 1)) == 0, "pruned inverse fft template requires power-of-two width.");
    TORCH_CHECK(
        z_workspace.sizes() == torch::IntArrayRef({batch, channels, height, modes2}),
        "z_workspace shape mismatch.");
    TORCH_CHECK(
        skip_out.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "skip_out shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");
}

void check_highk_split_quad_pruned_inverse_fft_skip(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output) {
    check_complex64(y_modes, "y_modes");
    check_complex64(z_workspace, "z_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");

    check_same_device(y_modes, z_workspace, "z_workspace");
    check_same_device(y_modes, skip_out, "skip_out");
    check_same_device(y_modes, output, "output");

    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [P, B, C].");
    TORCH_CHECK(z_workspace.dim() == 5, "z_workspace must have shape [B, C, 4, H/2, modes2].");
    TORCH_CHECK(skip_out.dim() == 4, "skip_out must have shape [B, C, H, W].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");

    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = output.size(2);
    const auto width = output.size(3);

    TORCH_CHECK((height & (height - 1)) == 0, "split-quad pruned inverse requires power-of-two height.");
    TORCH_CHECK((width & (width - 1)) == 0, "split-quad pruned inverse requires power-of-two width.");
    TORCH_CHECK(height >= 64 && width >= 64, "split-quad pruned inverse requires H,W >= 64.");

    TORCH_CHECK(
        z_workspace.sizes() == torch::IntArrayRef({batch, channels, 4, height / 2, z_workspace.size(4)}),
        "z_workspace shape mismatch.");
    TORCH_CHECK(
        skip_out.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "skip_out shape mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");

    const auto modes2 = z_workspace.size(4);
    TORCH_CHECK(modes2 > 0, "split-quad pruned inverse requires modes2 > 0.");
    TORCH_CHECK(y_modes.size(0) % modes2 == 0, "y_modes packed mode count mismatch with z_workspace.");
    const auto packed_kh = y_modes.size(0) / modes2;
    TORCH_CHECK((packed_kh % 2) == 0, "split-quad pruned inverse requires packed_kh = 2*modes1.");
    const auto modes1 = packed_kh / 2;
    TORCH_CHECK(modes1 <= height / 4, "split-quad one-level decomposition currently requires modes1 <= H/4.");
    TORCH_CHECK(modes2 <= width / 4, "split-quad one-level decomposition currently requires modes2 <= W/4.");
}

void check_direct_batched_complex_gemm(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_same_device(x_modes_workspace, packed_weight, "packed_weight");
    check_same_device(x_modes_workspace, y_modes_workspace, "y_modes_workspace");

    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");

    TORCH_CHECK(x_modes_workspace.size(0) == packed_weight.size(0), "packed mode count mismatch.");
    TORCH_CHECK(x_modes_workspace.size(2) == packed_weight.size(1), "in_channels mismatch.");
    TORCH_CHECK(y_modes_workspace.size(0) == packed_weight.size(0), "packed mode count mismatch for y_modes_workspace.");
    TORCH_CHECK(y_modes_workspace.size(1) == x_modes_workspace.size(1), "batch mismatch for y_modes_workspace.");
    TORCH_CHECK(y_modes_workspace.size(2) == packed_weight.size(2), "out_channels mismatch for y_modes_workspace.");
}

void check_direct_batched_complex_gemv_bs1_transposed(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight_transposed,
    torch::Tensor y_modes_workspace) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(packed_weight_transposed, "packed_weight_transposed");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_same_device(x_modes_workspace, packed_weight_transposed, "packed_weight_transposed");
    check_same_device(x_modes_workspace, y_modes_workspace, "y_modes_workspace");

    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(packed_weight_transposed.dim() == 3, "packed_weight_transposed must have shape [P, Cout, Cin].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "direct_batched_complex_gemv_bs1_transposed_out requires batch size == 1.");

    TORCH_CHECK(x_modes_workspace.size(0) == packed_weight_transposed.size(0), "packed mode count mismatch.");
    TORCH_CHECK(x_modes_workspace.size(2) == packed_weight_transposed.size(2), "in_channels mismatch.");
    TORCH_CHECK(y_modes_workspace.size(0) == packed_weight_transposed.size(0), "packed mode count mismatch for y_modes_workspace.");
    TORCH_CHECK(y_modes_workspace.size(1) == x_modes_workspace.size(1), "batch mismatch for y_modes_workspace.");
    TORCH_CHECK(y_modes_workspace.size(2) == packed_weight_transposed.size(1), "out_channels mismatch for y_modes_workspace.");
}

void check_direct_batched_complex_gemv_bs1_scatter_full(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(full_workspace, "full_workspace");
    check_same_device(x_modes_workspace, packed_weight, "packed_weight");
    check_same_device(x_modes_workspace, full_workspace, "full_workspace");

    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, Cout, H, W/2+1].");
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "direct_batched_complex_gemv_bs1_scatter_full_out requires batch size == 1.");

    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");
    TORCH_CHECK(x_modes_workspace.size(0) == static_cast<int64_t>(2) * modes1 * modes2, "packed mode count mismatch.");
    TORCH_CHECK(packed_weight.size(0) == x_modes_workspace.size(0), "packed_weight mode count mismatch.");
    TORCH_CHECK(packed_weight.size(1) == x_modes_workspace.size(2), "in_channels mismatch.");
    TORCH_CHECK(full_workspace.size(0) == 1, "full_workspace batch must be 1.");
    TORCH_CHECK(full_workspace.size(1) == packed_weight.size(2), "full_workspace Cout mismatch.");
    TORCH_CHECK(static_cast<int64_t>(2) * modes1 <= full_workspace.size(2), "modes1 must fit non-overlapping top/bottom rows.");
    TORCH_CHECK(modes2 <= full_workspace.size(3), "modes2 must fit width_half.");
}

void check_direct_idft_height(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace) {
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_complex64(inv_h, "inv_h");
    check_complex64(z_workspace, "z_workspace");
    check_same_device(y_modes_workspace, inv_h, "inv_h");
    check_same_device(y_modes_workspace, z_workspace, "z_workspace");

    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");
    TORCH_CHECK(inv_h.dim() == 2, "inv_h must have shape [2*modes1, H].");
    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, Cout, H, modes2].");
    TORCH_CHECK(inv_h.size(0) % 2 == 0, "inv_h leading dimension must equal 2*modes1.");

    const auto packed_kh = inv_h.size(0);
    const auto height = inv_h.size(1);
    TORCH_CHECK(y_modes_workspace.size(0) % packed_kh == 0, "y_modes_workspace packed mode count mismatch with inv_h.");
    const auto modes2 = y_modes_workspace.size(0) / packed_kh;
    const auto batch = y_modes_workspace.size(1);
    const auto out_channels = y_modes_workspace.size(2);

    TORCH_CHECK(
        z_workspace.sizes() == torch::IntArrayRef({batch, out_channels, height, modes2}),
        "z_workspace shape mismatch.");
}

void check_direct_fused_cgemm_idft_height(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor z_workspace) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(inv_h, "inv_h");
    check_complex64(z_workspace, "z_workspace");
    check_same_device(x_modes_workspace, packed_weight, "packed_weight");
    check_same_device(x_modes_workspace, inv_h, "inv_h");
    check_same_device(x_modes_workspace, z_workspace, "z_workspace");

    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(inv_h.dim() == 2, "inv_h must have shape [2*modes1, H].");
    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, Cout, H, modes2].");
    TORCH_CHECK(inv_h.size(0) % 2 == 0, "inv_h leading dimension must equal 2*modes1.");

    const auto packed_kh = inv_h.size(0);
    const auto height = inv_h.size(1);
    TORCH_CHECK(x_modes_workspace.size(0) == packed_weight.size(0), "packed mode count mismatch.");
    TORCH_CHECK(x_modes_workspace.size(2) == packed_weight.size(1), "in_channels mismatch.");
    TORCH_CHECK(x_modes_workspace.size(0) % packed_kh == 0, "x_modes_workspace packed mode count mismatch with inv_h.");
    const auto modes2 = x_modes_workspace.size(0) / packed_kh;
    const auto batch = x_modes_workspace.size(1);
    const auto out_channels = packed_weight.size(2);

    TORCH_CHECK(
        z_workspace.sizes() == torch::IntArrayRef({batch, out_channels, height, modes2}),
        "z_workspace shape mismatch.");
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    return spectral_conv2d_rfft_bmm_idft_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
}

torch::Tensor direct_rfft_gather_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_workspace,
    int modes1,
    int modes2,
    int gather_impl) {
    check_highk_rfft2_low_mode_gather_batched(input, full_workspace, x_modes_workspace, modes1, modes2);
    return direct_rfft_gather_out_cuda(
        input,
        full_workspace,
        x_modes_workspace,
        modes1,
        modes2,
        gather_impl);
}

torch::Tensor direct_rfft_gather_cb_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor x_modes_cb_workspace,
    int modes1,
    int modes2) {
    check_float32(input, "input");
    check_complex64(full_workspace, "full_workspace");
    check_complex64(x_modes_cb_workspace, "x_modes_cb_workspace");
    check_same_device(input, full_workspace, "full_workspace");
    check_same_device(input, x_modes_cb_workspace, "x_modes_cb_workspace");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(x_modes_cb_workspace.dim() == 3, "x_modes_cb_workspace must have shape [P, C, B].");
    const auto batch = input.size(0);
    const auto channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;
    const auto packed_modes = 2 * modes1 * modes2;
    TORCH_CHECK(full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}), "full_workspace shape mismatch.");
    TORCH_CHECK(x_modes_cb_workspace.sizes() == torch::IntArrayRef({packed_modes, channels, batch}), "x_modes_cb_workspace shape mismatch.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must not exceed width_half.");
    TORCH_CHECK(2 * modes1 <= height, "2*modes1 must not exceed height.");
    return direct_rfft_gather_cb_out_cuda(input, full_workspace, x_modes_cb_workspace, modes1, modes2);
}

torch::Tensor direct_batched_complex_gemm_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    return direct_batched_complex_gemm_out_cuda(x_modes_workspace, packed_weight, y_modes_workspace);
}

torch::Tensor direct_full_strided_cublas_batched_scatter_out(
    torch::Tensor full_input_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_output_workspace,
    int modes1,
    int modes2,
    bool zero_output) {
    check_complex64(full_input_workspace, "full_input_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(full_output_workspace, "full_output_workspace");
    check_same_device(full_input_workspace, packed_weight, "packed_weight");
    check_same_device(full_input_workspace, full_output_workspace, "full_output_workspace");
    TORCH_CHECK(full_input_workspace.dim() == 4, "full_input_workspace must have shape [1, Cin, H, W/2+1].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(full_output_workspace.dim() == 4, "full_output_workspace must have shape [1, Cout, H, W/2+1].");
    TORCH_CHECK(full_input_workspace.size(0) == 1, "direct full-I/O cuBLAS path requires batch size == 1.");
    TORCH_CHECK(full_output_workspace.size(0) == 1, "direct full-I/O cuBLAS output requires batch size == 1.");

    const int in_channels = static_cast<int>(full_input_workspace.size(1));
    const int out_channels = static_cast<int>(full_output_workspace.size(1));
    const int height = static_cast<int>(full_input_workspace.size(2));
    const int width_half = static_cast<int>(full_input_workspace.size(3));
    const int packed_modes = 2 * modes1 * modes2;
    TORCH_CHECK(full_output_workspace.size(2) == height, "full input/output height mismatch.");
    TORCH_CHECK(full_output_workspace.size(3) == width_half, "full input/output width mismatch.");
    TORCH_CHECK(packed_weight.size(0) == packed_modes, "packed mode count mismatch.");
    TORCH_CHECK(packed_weight.size(1) == in_channels, "packed weight Cin mismatch.");
    TORCH_CHECK(packed_weight.size(2) == out_channels, "packed weight Cout mismatch.");
    TORCH_CHECK(2 * modes1 <= height, "2*modes1 must not exceed height.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must not exceed W/2+1.");

    const c10::cuda::CUDAGuard device_guard(full_input_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(full_input_workspace.get_device());
    if (zero_output) {
        CUDA_RUNTIME_CHECK(cudaMemsetAsync(
            full_output_workspace.data_ptr<c10::complex<float>>(),
            0,
            static_cast<size_t>(full_output_workspace.numel()) * sizeof(c10::complex<float>),
            stream));
    }

    const auto pointers = get_or_create_cublas_full_io_pointers(
        full_input_workspace.get_device(),
        reinterpret_cast<const cuComplex*>(full_input_workspace.data_ptr<c10::complex<float>>()),
        reinterpret_cast<const cuComplex*>(packed_weight.data_ptr<c10::complex<float>>()),
        reinterpret_cast<cuComplex*>(full_output_workspace.data_ptr<c10::complex<float>>()),
        in_channels,
        out_channels,
        height,
        width_half,
        modes1,
        modes2);

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));
    const cuComplex alpha = make_cuComplex(1.0f, 0.0f);
    const cuComplex beta = make_cuComplex(0.0f, 0.0f);
    const int spectrum_stride = height * width_half;
    CUBLAS_CHECK(cublasCgemmBatched(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_T,
        1,
        out_channels,
        in_channels,
        &alpha,
        pointers.x_array,
        spectrum_stride,
        pointers.weight_array,
        out_channels,
        &beta,
        pointers.output_array,
        spectrum_stride,
        pointers.packed_modes));
    return full_output_workspace;
}

torch::Tensor direct_batched_complex_gemm_cublas_strided_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const cuComplex alpha = make_cuComplex(1.0f, 0.0f);
    const cuComplex beta = make_cuComplex(0.0f, 0.0f);
    const int m = out_channels;
    const int n = batch;
    const int k = in_channels;
    const int lda = out_channels;
    const int ldb = in_channels;
    const int ldc = out_channels;
    const long long stride_a = static_cast<long long>(in_channels) * out_channels;
    const long long stride_b = static_cast<long long>(batch) * in_channels;
    const long long stride_c = static_cast<long long>(batch) * out_channels;

    CUBLAS_CHECK(cublasCgemmStridedBatched(
        handle,
        CUBLAS_OP_N,
        CUBLAS_OP_N,
        m,
        n,
        k,
        &alpha,
        reinterpret_cast<const cuComplex*>(packed_weight.data_ptr<c10::complex<float>>()),
        lda,
        stride_a,
        reinterpret_cast<const cuComplex*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        ldb,
        stride_b,
        &beta,
        reinterpret_cast<cuComplex*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        ldc,
        stride_c,
        packed_modes));
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemv_cublas_strided_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_cublas_strided_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    cublasHandle_t handle = at::cuda::getCurrentCUDABlasHandle();
    CUBLAS_CHECK(cublasSetStream(handle, stream));

    const cuComplex alpha = make_cuComplex(1.0f, 0.0f);
    const cuComplex beta = make_cuComplex(0.0f, 0.0f);
    const int m = out_channels;
    const int n = in_channels;
    const int lda = out_channels;
    const long long stride_a = static_cast<long long>(in_channels) * out_channels;
    const long long stride_x = static_cast<long long>(in_channels);
    const long long stride_y = static_cast<long long>(out_channels);

    CUBLAS_CHECK(cublasCgemvStridedBatched(
        handle,
        CUBLAS_OP_N,
        m,
        n,
        &alpha,
        reinterpret_cast<const cuComplex*>(packed_weight.data_ptr<c10::complex<float>>()),
        lda,
        stride_a,
        reinterpret_cast<const cuComplex*>(x_modes_workspace.data_ptr<c10::complex<float>>()),
        1,
        stride_x,
        &beta,
        reinterpret_cast<cuComplex*>(y_modes_workspace.data_ptr<c10::complex<float>>()),
        1,
        stride_y,
        packed_modes));
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemm_cublaslt_strided_algo_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int64_t algo_index) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    const c10::cuda::CUDAGuard device_guard(x_modes_workspace.device());
    const auto stream = at::cuda::getCurrentCUDAStream(x_modes_workspace.get_device());

    const int device_idx = x_modes_workspace.get_device();
    const int packed_modes = static_cast<int>(x_modes_workspace.size(0));
    const int batch = static_cast<int>(x_modes_workspace.size(1));
    const int in_channels = static_cast<int>(x_modes_workspace.size(2));
    const int out_channels = static_cast<int>(packed_weight.size(2));

    const cublasLtHandle_t handle = get_or_create_cublaslt_handle(device_idx);
    const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    const cudaDataType_t data_type = CUDA_C_32F;
    const cublasOperation_t trans = CUBLAS_OP_N;
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    const int batch_count = packed_modes;
    const int64_t stride_a = static_cast<int64_t>(batch) * in_channels;
    const int64_t stride_b = static_cast<int64_t>(in_channels) * out_channels;
    const int64_t stride_c = static_cast<int64_t>(batch) * out_channels;
    const cuComplex alpha = make_cuComplex(1.0f, 0.0f);
    const cuComplex beta = make_cuComplex(0.0f, 0.0f);

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulPreference_t pref = nullptr;

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&op_desc, compute_type, data_type));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans, sizeof(trans)));

    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, data_type, batch, in_channels, in_channels));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, data_type, in_channels, out_channels, out_channels));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&c_desc, data_type, batch, out_channels, out_channels));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&d_desc, data_type, batch, out_channels, out_channels));

    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)));

    CUBLASLT_CHECK(cublasLtMatmulPreferenceCreate(&pref));
    constexpr int kMaxHeuristics = 16;
    cublasLtMatmulHeuristicResult_t heuristics[kMaxHeuristics];
    int returned_results = 0;
    CUBLASLT_CHECK(cublasLtMatmulAlgoGetHeuristic(
        handle,
        op_desc,
        a_desc,
        b_desc,
        c_desc,
        d_desc,
        pref,
        kMaxHeuristics,
        heuristics,
        &returned_results));
    TORCH_CHECK(returned_results > 0, "cuBLASLt did not return a spectral GEMM algorithm.");
    TORCH_CHECK(
        algo_index >= 0 && algo_index < returned_results,
        "Requested cuBLASLt spectral GEMM algo_index=",
        algo_index,
        ", but cuBLASLt returned ",
        returned_results,
        " heuristics.");

    CUBLASLT_CHECK(cublasLtMatmul(
        handle,
        op_desc,
        &alpha,
        x_modes_workspace.data_ptr<c10::complex<float>>(),
        a_desc,
        packed_weight.data_ptr<c10::complex<float>>(),
        b_desc,
        &beta,
        y_modes_workspace.data_ptr<c10::complex<float>>(),
        c_desc,
        y_modes_workspace.data_ptr<c10::complex<float>>(),
        d_desc,
        &heuristics[algo_index].algo,
        nullptr,
        0,
        stream));

    CUBLASLT_CHECK(cublasLtMatmulPreferenceDestroy(pref));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(c_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLASLT_CHECK(cublasLtMatmulDescDestroy(op_desc));
    return y_modes_workspace;
}

torch::Tensor direct_batched_complex_gemm_cublaslt_strided_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    return direct_batched_complex_gemm_cublaslt_strided_algo_out(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        0);
}

torch::Tensor direct_batched_complex_gemm_bsmall_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) >= 1 && x_modes_workspace.size(1) <= 4,
        "direct_batched_complex_gemm_bsmall_out requires 1 <= batch size <= 4, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemm_bsmall_out_cuda(x_modes_workspace, packed_weight, y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemm_bsmall_oc4_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) >= 1 && x_modes_workspace.size(1) <= 4,
        "direct_batched_complex_gemm_bsmall_oc4_out requires 1 <= batch size <= 4, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemm_bsmall_oc4_out_cuda(x_modes_workspace, packed_weight, y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemm_bsmall_cb_out(
    torch::Tensor x_modes_cb_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_cb_workspace) {
    check_complex64(x_modes_cb_workspace, "x_modes_cb_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(y_modes_cb_workspace, "y_modes_cb_workspace");
    check_same_device(x_modes_cb_workspace, packed_weight, "packed_weight");
    check_same_device(x_modes_cb_workspace, y_modes_cb_workspace, "y_modes_cb_workspace");
    TORCH_CHECK(x_modes_cb_workspace.dim() == 3, "x_modes_cb_workspace must have shape [P, Cin, B].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(y_modes_cb_workspace.dim() == 3, "y_modes_cb_workspace must have shape [P, Cout, B].");
    TORCH_CHECK(x_modes_cb_workspace.size(0) == packed_weight.size(0), "packed mode count mismatch.");
    TORCH_CHECK(x_modes_cb_workspace.size(1) == packed_weight.size(1), "in_channels mismatch.");
    TORCH_CHECK(y_modes_cb_workspace.size(0) == packed_weight.size(0), "packed mode count mismatch for y_modes_cb_workspace.");
    TORCH_CHECK(y_modes_cb_workspace.size(1) == packed_weight.size(2), "out_channels mismatch for y_modes_cb_workspace.");
    TORCH_CHECK(y_modes_cb_workspace.size(2) == x_modes_cb_workspace.size(2), "batch mismatch for y_modes_cb_workspace.");
    TORCH_CHECK(
        x_modes_cb_workspace.size(2) >= 1 && x_modes_cb_workspace.size(2) <= 4,
        "direct_batched_complex_gemm_bsmall_cb_out requires 1 <= batch size <= 4, got ",
        x_modes_cb_workspace.size(2),
        ".");
    return direct_batched_complex_gemm_bsmall_cb_out_cuda(x_modes_cb_workspace, packed_weight, y_modes_cb_workspace);
}

torch::Tensor direct_batched_complex_gemm_bsmall_warpgroup_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) >= 1 && x_modes_workspace.size(1) <= 4,
        "direct_batched_complex_gemm_bsmall_warpgroup_out requires 1 <= batch size <= 4, got ",
        x_modes_workspace.size(1),
        ".");
    TORCH_CHECK(
        modes_per_block == 2 || modes_per_block == 4,
        "direct_batched_complex_gemm_bsmall_warpgroup_out requires modes_per_block 2 or 4.");
    return direct_batched_complex_gemm_bsmall_warpgroup_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        modes_per_block);
}

torch::Tensor lowrank_spectral_core_c64_r16_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor factors_a,
    torch::Tensor factors_b,
    torch::Tensor y_modes_workspace) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(factors_a, "factors_a");
    check_complex64(factors_b, "factors_b");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_same_device(x_modes_workspace, factors_a, "factors_a");
    check_same_device(x_modes_workspace, factors_b, "factors_b");
    check_same_device(x_modes_workspace, y_modes_workspace, "y_modes_workspace");
    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P, B, Cin].");
    TORCH_CHECK(factors_a.dim() == 3, "factors_a must have shape [P, Cin, R].");
    TORCH_CHECK(factors_b.dim() == 3, "factors_b must have shape [P, R, Cout].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");
    const auto packed_modes = x_modes_workspace.size(0);
    const auto batch = x_modes_workspace.size(1);
    const auto in_channels = x_modes_workspace.size(2);
    const auto rank = factors_a.size(2);
    const auto out_channels = factors_b.size(2);
    TORCH_CHECK(in_channels == 64, "lowrank_spectral_core_c64_r16_out requires Cin == 64.");
    TORCH_CHECK(out_channels == 64, "lowrank_spectral_core_c64_r16_out requires Cout == 64.");
    TORCH_CHECK(rank >= 1 && rank <= 16, "lowrank_spectral_core_c64_r16_out requires 1 <= rank <= 16.");
    TORCH_CHECK(factors_a.sizes() == torch::IntArrayRef({packed_modes, in_channels, rank}), "factors_a shape mismatch.");
    TORCH_CHECK(factors_b.sizes() == torch::IntArrayRef({packed_modes, rank, out_channels}), "factors_b shape mismatch.");
    TORCH_CHECK(y_modes_workspace.sizes() == torch::IntArrayRef({packed_modes, batch, out_channels}), "y_modes_workspace shape mismatch.");
    return lowrank_spectral_core_c64_r16_out_cuda(
        x_modes_workspace,
        factors_a,
        factors_b,
        y_modes_workspace);
}

torch::Tensor fused_skip_conv_add_bias_gelu_nchw_out(
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool has_skip_bias,
    bool apply_gelu) {
    check_float32(input, "input");
    check_float32(skip_weight, "skip_weight");
    check_float32(output, "output");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, output, "output");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, Cin, H, W].");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, Cout, H, W].");
    TORCH_CHECK(input.size(1) == skip_weight.size(1), "input Cin and skip_weight Cin mismatch.");
    TORCH_CHECK(output.size(0) == input.size(0), "output batch mismatch.");
    TORCH_CHECK(output.size(1) == skip_weight.size(0), "output Cout and skip_weight Cout mismatch.");
    TORCH_CHECK(output.size(2) == input.size(2), "output height mismatch.");
    TORCH_CHECK(output.size(3) == input.size(3), "output width mismatch.");
    if (has_skip_bias) {
        check_float32(skip_bias, "skip_bias");
        check_same_device(input, skip_bias, "skip_bias");
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == skip_weight.size(0), "skip_bias Cout mismatch.");
    }
    return fused_skip_conv_add_bias_gelu_nchw_out_cuda(
        input.contiguous(),
        skip_weight.contiguous(),
        skip_bias.contiguous(),
        output,
        has_skip_bias,
        apply_gelu);
}

torch::Tensor direct_batched_complex_gemv_bs1_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
      return direct_batched_complex_gemv_bs1_out_cuda(x_modes_workspace, packed_weight, y_modes_workspace);
  }

torch::Tensor direct_batched_complex_gemv_bs1_oc1_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc1_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemv_bs1_oc1_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc2_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemv_bs1_oc2_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cache_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int cache_policy) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc2_cache_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    TORCH_CHECK(cache_policy >= 0 && cache_policy <= 3, "cache_policy must be in [0, 3].");
    return direct_batched_complex_gemv_bs1_oc2_cache_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        cache_policy);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_unroll_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int unroll_factor) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc2_cg_unroll_out requires batch size 1.");
    TORCH_CHECK(
        unroll_factor == 1 || unroll_factor == 2 || unroll_factor == 4
        || unroll_factor == 8 || unroll_factor == 16 || unroll_factor == 32
        || unroll_factor == 64 || unroll_factor == 128,
        "unroll_factor must be 1, 2, 4, 8, 16, or experimental code 32/64/128.");
    return direct_batched_complex_gemv_bs1_oc2_cg_unroll_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        unroll_factor);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int unroll_factor,
    int64_t window_bytes,
    double hit_ratio) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out requires batch size 1.");
    TORCH_CHECK(
        unroll_factor == 1 || unroll_factor == 2 || unroll_factor == 4
        || unroll_factor == 8 || unroll_factor == 16,
        "unroll_factor must be one of 1, 2, 4, 8, or 16.");
    TORCH_CHECK(window_bytes > 0, "window_bytes must be positive.");
    TORCH_CHECK(
        static_cast<size_t>(window_bytes) <= packed_weight.numel() * packed_weight.element_size(),
        "window_bytes cannot exceed packed_weight storage.");
    TORCH_CHECK(hit_ratio > 0.0 && hit_ratio <= 1.0, "hit_ratio must be in (0, 1].");
    return direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        unroll_factor,
        window_bytes,
        hit_ratio);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int mode_stride) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out requires batch size 1.");
    TORCH_CHECK(mode_stride > 0 && (mode_stride & 1) == 1, "mode_stride must be positive and odd.");
    return direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        mode_stride);
}

py::dict configure_l2_persisting_window(
    torch::Tensor tensor,
    int64_t requested_window_bytes,
    double hit_ratio) {
    TORCH_CHECK(tensor.is_cuda(), "tensor must be CUDA.");
    TORCH_CHECK(tensor.is_contiguous(), "tensor must be contiguous.");
    TORCH_CHECK(requested_window_bytes > 0, "requested_window_bytes must be positive.");
    TORCH_CHECK(hit_ratio > 0.0 && hit_ratio <= 1.0, "hit_ratio must be in (0, 1].");
    const c10::cuda::CUDAGuard device_guard(tensor.device());
    const int device_idx = tensor.get_device();
    const auto stream = at::cuda::getCurrentCUDAStream(device_idx);
    cudaDeviceProp prop{};
    CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&prop, device_idx));
    const size_t tensor_bytes = tensor.numel() * tensor.element_size();
    const size_t window_bytes = std::min(
        static_cast<size_t>(requested_window_bytes),
        std::min(tensor_bytes, static_cast<size_t>(prop.accessPolicyMaxWindowSize)));
    const size_t reserve_bytes = std::min(
        window_bytes,
        static_cast<size_t>(prop.persistingL2CacheMaxSize));
    TORCH_CHECK(window_bytes > 0, "device reports no usable L2 access-policy window.");
    TORCH_CHECK(reserve_bytes > 0, "device reports no persisting L2 cache capacity.");
    CUDA_RUNTIME_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, reserve_bytes));
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = tensor.data_ptr();
    attr.accessPolicyWindow.num_bytes = window_bytes;
    attr.accessPolicyWindow.hitRatio = static_cast<float>(hit_ratio);
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CUDA_RUNTIME_CHECK(cudaStreamSetAttribute(
        stream,
        cudaStreamAttributeAccessPolicyWindow,
        &attr));
    py::dict out;
    out["device"] = device_idx;
    out["tensor_bytes"] = static_cast<int64_t>(tensor_bytes);
    out["window_bytes"] = static_cast<int64_t>(window_bytes);
    out["reserve_bytes"] = static_cast<int64_t>(reserve_bytes);
    out["persisting_l2_max_bytes"] = static_cast<int64_t>(prop.persistingL2CacheMaxSize);
    out["access_policy_max_window_bytes"] = static_cast<int64_t>(prop.accessPolicyMaxWindowSize);
    out["hit_ratio"] = hit_ratio;
    return out;
}

namespace {

struct GraphAccessPolicyCounts {
    int64_t graph_count = 0;
    int64_t node_count = 0;
    int64_t kernel_node_count = 0;
    int64_t child_graph_node_count = 0;
};

void apply_graph_access_policy_recursive(
    cudaGraph_t graph,
    const cudaKernelNodeAttrValue& value,
    GraphAccessPolicyCounts* counts) {
    counts->graph_count += 1;
    size_t node_count = 0;
    CUDA_RUNTIME_CHECK(cudaGraphGetNodes(graph, nullptr, &node_count));
    std::vector<cudaGraphNode_t> nodes(node_count);
    if (node_count > 0) {
        CUDA_RUNTIME_CHECK(cudaGraphGetNodes(graph, nodes.data(), &node_count));
    }
    counts->node_count += static_cast<int64_t>(node_count);
    for (size_t index = 0; index < node_count; ++index) {
        cudaGraphNodeType node_type{};
        CUDA_RUNTIME_CHECK(cudaGraphNodeGetType(nodes[index], &node_type));
        if (node_type == cudaGraphNodeTypeKernel) {
            CUDA_RUNTIME_CHECK(cudaGraphKernelNodeSetAttribute(
                nodes[index],
                cudaKernelNodeAttributeAccessPolicyWindow,
                &value));
            counts->kernel_node_count += 1;
        } else if (node_type == cudaGraphNodeTypeGraph) {
            cudaGraph_t child_graph = nullptr;
            CUDA_RUNTIME_CHECK(cudaGraphChildGraphNodeGetGraph(nodes[index], &child_graph));
            counts->child_graph_node_count += 1;
            apply_graph_access_policy_recursive(child_graph, value, counts);
        }
    }
}

}  // namespace

py::dict configure_graph_l2_persisting_window(
    int64_t raw_graph_handle,
    torch::Tensor tensor,
    int64_t requested_window_bytes,
    double hit_ratio) {
    TORCH_CHECK(raw_graph_handle != 0, "raw_graph_handle must be nonzero.");
    TORCH_CHECK(tensor.is_cuda(), "tensor must be CUDA.");
    TORCH_CHECK(tensor.is_contiguous(), "tensor must be contiguous.");
    TORCH_CHECK(requested_window_bytes > 0, "requested_window_bytes must be positive.");
    TORCH_CHECK(hit_ratio > 0.0 && hit_ratio <= 1.0, "hit_ratio must be in (0, 1].");
    const c10::cuda::CUDAGuard device_guard(tensor.device());
    const int device_idx = tensor.get_device();
    cudaDeviceProp prop{};
    CUDA_RUNTIME_CHECK(cudaGetDeviceProperties(&prop, device_idx));
    const size_t tensor_bytes = tensor.numel() * tensor.element_size();
    const size_t window_bytes = std::min(
        static_cast<size_t>(requested_window_bytes),
        std::min(tensor_bytes, static_cast<size_t>(prop.accessPolicyMaxWindowSize)));
    const size_t reserve_bytes = std::min(
        window_bytes,
        static_cast<size_t>(prop.persistingL2CacheMaxSize));
    TORCH_CHECK(window_bytes > 0, "device reports no usable graph L2 access-policy window.");
    TORCH_CHECK(reserve_bytes > 0, "device reports no persisting L2 cache capacity.");
    CUDA_RUNTIME_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, reserve_bytes));

    cudaKernelNodeAttrValue value{};
    value.accessPolicyWindow.base_ptr = tensor.data_ptr();
    value.accessPolicyWindow.num_bytes = window_bytes;
    value.accessPolicyWindow.hitRatio = static_cast<float>(hit_ratio);
    value.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    value.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    auto graph = reinterpret_cast<cudaGraph_t>(static_cast<uintptr_t>(raw_graph_handle));
    GraphAccessPolicyCounts counts{};
    apply_graph_access_policy_recursive(graph, value, &counts);
    TORCH_CHECK(counts.kernel_node_count > 0, "CUDA graph contains no kernel nodes.");

    py::dict out;
    out["device"] = device_idx;
    out["tensor_bytes"] = static_cast<int64_t>(tensor_bytes);
    out["window_bytes"] = static_cast<int64_t>(window_bytes);
    out["reserve_bytes"] = static_cast<int64_t>(reserve_bytes);
    out["hit_ratio"] = hit_ratio;
    out["graph_count"] = counts.graph_count;
    out["node_count"] = counts.node_count;
    out["kernel_node_count"] = counts.kernel_node_count;
    out["child_graph_node_count"] = counts.child_graph_node_count;
    return out;
}

void clear_l2_persisting_window(torch::Tensor tensor, bool reset_cache) {
    TORCH_CHECK(tensor.is_cuda(), "tensor must be CUDA.");
    const c10::cuda::CUDAGuard device_guard(tensor.device());
    const auto stream = at::cuda::getCurrentCUDAStream(tensor.get_device());
    cudaStreamAttrValue attr{};
    attr.accessPolicyWindow.base_ptr = nullptr;
    attr.accessPolicyWindow.num_bytes = 0;
    attr.accessPolicyWindow.hitRatio = 0.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyNormal;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyNormal;
    CUDA_RUNTIME_CHECK(cudaStreamSetAttribute(
        stream,
        cudaStreamAttributeAccessPolicyWindow,
        &attr));
    if (reset_cache) {
        CUDA_RUNTIME_CHECK(cudaCtxResetPersistingL2Cache());
        // Restore the ordinary L2 capacity as well as evicting persisting
        // lines.  Leaving the set-aside limit active contaminates subsequent
        // non-persisting A/B candidates even after their stream window is
        // cleared.
        CUDA_RUNTIME_CHECK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 0));
    }
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor mode_group_weight,
    torch::Tensor y_modes_workspace,
    int mode_group) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(mode_group_weight, "mode_group_weight");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_same_device(x_modes_workspace, mode_group_weight, "mode_group_weight");
    check_same_device(x_modes_workspace, y_modes_workspace, "y_modes_workspace");
    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P,1,Cin].");
    TORCH_CHECK(
        mode_group_weight.dim() == 4,
        "mode_group_weight must have shape [P/G,Cin,G,Cout].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P,1,Cout].");
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "mode-group OC2-CG GEMV requires batch size 1.");
    TORCH_CHECK(
        mode_group == 2 || mode_group == 4 || mode_group == 8 || mode_group == 16,
        "mode_group must be one of 2, 4, 8, or 16.");
    TORCH_CHECK(
        x_modes_workspace.size(0) % mode_group == 0,
        "packed mode count must be divisible by mode_group.");
    TORCH_CHECK(
        mode_group_weight.sizes() == torch::IntArrayRef({
            x_modes_workspace.size(0) / mode_group,
            x_modes_workspace.size(2),
            mode_group,
            y_modes_workspace.size(2)}),
        "mode_group_weight shape mismatch.");
    TORCH_CHECK(y_modes_workspace.size(0) == x_modes_workspace.size(0), "output mode count mismatch.");
    TORCH_CHECK(y_modes_workspace.size(1) == 1, "output batch mismatch.");
    TORCH_CHECK((y_modes_workspace.size(2) % 2) == 0, "mode-group OC2-CG requires even Cout.");
    return direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out_cuda(
        x_modes_workspace,
        mode_group_weight,
        y_modes_workspace,
        mode_group);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_padded_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor padded_weight,
    torch::Tensor y_modes_workspace) {
    check_complex64(x_modes_workspace, "x_modes_workspace");
    check_complex64(padded_weight, "padded_weight");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_same_device(x_modes_workspace, padded_weight, "padded_weight");
    check_same_device(x_modes_workspace, y_modes_workspace, "y_modes_workspace");
    TORCH_CHECK(x_modes_workspace.dim() == 3, "x_modes_workspace must have shape [P,1,Cin].");
    TORCH_CHECK(padded_weight.dim() == 2, "padded_weight must have shape [P,padded_stride].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P,1,Cout].");
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "padded OC2-CG GEMV requires batch size 1.");
    TORCH_CHECK(padded_weight.size(0) == x_modes_workspace.size(0), "padded weight mode count mismatch.");
    TORCH_CHECK(y_modes_workspace.size(0) == x_modes_workspace.size(0), "output mode count mismatch.");
    TORCH_CHECK(y_modes_workspace.size(1) == 1, "padded OC2-CG output batch mismatch.");
    const int64_t matrix_elements =
        x_modes_workspace.size(2) * y_modes_workspace.size(2);
    TORCH_CHECK(padded_weight.size(1) >= matrix_elements, "padded weight stride is too small.");
    TORCH_CHECK((padded_weight.size(1) % 2) == 0, "padded weight stride must preserve float4 alignment.");
    return direct_batched_complex_gemv_bs1_oc2_cg_padded_out_cuda(
        x_modes_workspace,
        padded_weight,
        y_modes_workspace,
        static_cast<int>(y_modes_workspace.size(2)));
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_persistent_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int blocks_per_sm) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "persistent OC2-CG GEMV requires batch size 1.");
    TORCH_CHECK(blocks_per_sm > 0, "blocks_per_sm must be positive.");
    return direct_batched_complex_gemv_bs1_oc2_cg_persistent_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        blocks_per_sm);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int modes_per_block) {
    check_direct_batched_complex_gemv_bs1_scatter_full(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
    TORCH_CHECK(
        modes_per_block == 2 || modes_per_block == 4 || modes_per_block == 8,
        "modes_per_block must be 2, 4, or 8.");
    TORCH_CHECK(
        (modes2 % modes_per_block) == 0,
        "modes2 must be divisible by modes_per_block for coalesced direct placement.");
    return direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out_cuda(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2,
        modes_per_block);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc4_t32_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int cache_policy) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "oc4-t32 GEMV requires batch size == 1.");
    TORCH_CHECK(cache_policy >= -1 && cache_policy <= 1, "cache_policy must be -1, 0, or 1.");
    return direct_batched_complex_gemv_bs1_oc4_t32_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        cache_policy);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_t32_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "oc2-t32 GEMV requires batch size == 1.");
    return direct_batched_complex_gemv_bs1_oc2_t32_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc4_modewarp_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(x_modes_workspace.size(1) == 1, "oc4 mode-warp GEMV requires batch size == 1.");
    TORCH_CHECK(modes_per_block == 2 || modes_per_block == 4, "modes_per_block must be 2 or 4.");
    return direct_batched_complex_gemv_bs1_oc4_modewarp_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        modes_per_block);
}

torch::Tensor direct_batched_complex_gemv_bs1_warpk_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_warpk_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemv_bs1_warpk_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_warpgroup_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes_per_block) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_oc2_warpgroup_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    TORCH_CHECK(
        modes_per_block == 2 || modes_per_block == 4,
        "direct_batched_complex_gemv_bs1_oc2_warpgroup_out requires modes_per_block 2 or 4.");
    return direct_batched_complex_gemv_bs1_oc2_warpgroup_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        modes_per_block);
}

torch::Tensor direct_batched_complex_gemv_bs1_persistent_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int blocks_per_sm) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_persistent_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    TORCH_CHECK(blocks_per_sm > 0, "blocks_per_sm must be positive.");
    return direct_batched_complex_gemv_bs1_persistent_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace,
        blocks_per_sm);
}

torch::Tensor direct_batched_complex_gemv_bs1_splitk32_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_splitk32_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemv_bs1_splitk32_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemv_bs1_splitk8_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemm(x_modes_workspace, packed_weight, y_modes_workspace);
    TORCH_CHECK(
        x_modes_workspace.size(1) == 1,
        "direct_batched_complex_gemv_bs1_splitk8_out requires batch size == 1, got ",
        x_modes_workspace.size(1),
        ".");
    return direct_batched_complex_gemv_bs1_splitk8_out_cuda(
        x_modes_workspace,
        packed_weight,
        y_modes_workspace);
}

torch::Tensor direct_batched_complex_gemv_bs1_splitk32_scatter_full_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    check_direct_batched_complex_gemv_bs1_scatter_full(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
    return direct_batched_complex_gemv_bs1_splitk32_scatter_full_out_cuda(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
}

torch::Tensor direct_batched_complex_gemv_bs1_scatter_full_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    check_direct_batched_complex_gemv_bs1_scatter_full(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
    return direct_batched_complex_gemv_bs1_scatter_full_out_cuda(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
}

torch::Tensor direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    check_direct_batched_complex_gemv_bs1_scatter_full(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
    TORCH_CHECK(
        (packed_weight.size(2) % 2) == 0,
        "direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out requires even Cout.");
    return direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda(
        x_modes_workspace,
        packed_weight,
        full_workspace,
        modes1,
        modes2);
}

torch::Tensor gather_full_low_modes_mode_lane_bs1_out(
    torch::Tensor full_workspace,
    torch::Tensor mode_lane_workspace,
    int modes1,
    int modes2) {
    check_complex64(full_workspace, "full_workspace");
    check_complex64(mode_lane_workspace, "mode_lane_workspace");
    check_same_device(full_workspace, mode_lane_workspace, "mode_lane_workspace");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [1,C,H,W/2+1].");
    TORCH_CHECK(full_workspace.size(0) == 1, "mode-lane gather requires batch size 1.");
    TORCH_CHECK(mode_lane_workspace.dim() == 3, "mode_lane_workspace must have shape [2*K,C,K].");
    TORCH_CHECK(modes1 > 0 && modes2 > 0, "modes must be positive.");
    TORCH_CHECK(2 * modes1 <= full_workspace.size(2), "modes1 does not fit height.");
    TORCH_CHECK(modes2 <= full_workspace.size(3), "modes2 does not fit width_half.");
    TORCH_CHECK(mode_lane_workspace.size(0) == 2 * modes1, "mode-lane packed height mismatch.");
    TORCH_CHECK(mode_lane_workspace.size(1) == full_workspace.size(1), "mode-lane channel mismatch.");
    TORCH_CHECK(mode_lane_workspace.size(2) == modes2, "mode-lane width mismatch.");
    return gather_full_low_modes_mode_lane_bs1_out_cuda(
        full_workspace, mode_lane_workspace, modes1, modes2);
}

torch::Tensor direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out(
    torch::Tensor x_mode_lane,
    torch::Tensor weight_mode_lane,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int out_channel_tile) {
    check_complex64(x_mode_lane, "x_mode_lane");
    check_complex64(weight_mode_lane, "weight_mode_lane");
    check_complex64(full_workspace, "full_workspace");
    check_same_device(x_mode_lane, weight_mode_lane, "weight_mode_lane");
    check_same_device(x_mode_lane, full_workspace, "full_workspace");
    TORCH_CHECK(x_mode_lane.dim() == 3, "x_mode_lane must have shape [2*K,Cin,K].");
    TORCH_CHECK(weight_mode_lane.dim() == 4, "weight_mode_lane must have shape [2*K,Cout,Cin,K].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [1,Cout,H,W/2+1].");
    TORCH_CHECK(full_workspace.size(0) == 1, "mode-lane direct output requires batch size 1.");
    TORCH_CHECK(modes2 > 0 && modes2 <= 64, "mode-lane direct output requires 0 < modes2 <= 64.");
    TORCH_CHECK(x_mode_lane.size(0) == 2 * modes1, "x mode-lane packed height mismatch.");
    TORCH_CHECK(x_mode_lane.size(2) == modes2, "x mode-lane width mismatch.");
    TORCH_CHECK(weight_mode_lane.size(0) == 2 * modes1, "weight mode-lane packed height mismatch.");
    TORCH_CHECK(weight_mode_lane.size(2) == x_mode_lane.size(1), "mode-lane Cin mismatch.");
    TORCH_CHECK(weight_mode_lane.size(3) == modes2, "weight mode-lane width mismatch.");
    TORCH_CHECK(full_workspace.size(1) == weight_mode_lane.size(1), "mode-lane Cout mismatch.");
    TORCH_CHECK((weight_mode_lane.size(1) % 2) == 0, "mode-lane OC2 kernel requires even Cout.");
    TORCH_CHECK(2 * modes1 <= full_workspace.size(2), "modes1 does not fit inverse height.");
    TORCH_CHECK(modes2 <= full_workspace.size(3), "modes2 does not fit inverse width_half.");
    return direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out_cuda(
        x_mode_lane, weight_mode_lane, full_workspace, modes1, modes2, out_channel_tile);
}

torch::Tensor direct_full_gather_complex_gemv_bs1_out(
    torch::Tensor full_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_modes_workspace,
    int modes1,
    int modes2) {
    check_complex64(full_workspace, "full_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(y_modes_workspace, "y_modes_workspace");
    check_same_device(full_workspace, packed_weight, "packed_weight");
    check_same_device(full_workspace, y_modes_workspace, "y_modes_workspace");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, Cin, H, W/2+1].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(y_modes_workspace.dim() == 3, "y_modes_workspace must have shape [P, B, Cout].");
    TORCH_CHECK(full_workspace.size(0) == 1, "direct_full_gather_complex_gemv_bs1_out requires batch size == 1.");
    TORCH_CHECK(y_modes_workspace.size(1) == 1, "y_modes_workspace batch must be 1.");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");
    TORCH_CHECK(y_modes_workspace.size(0) == static_cast<int64_t>(2) * modes1 * modes2, "packed mode count mismatch.");
    TORCH_CHECK(packed_weight.size(0) == y_modes_workspace.size(0), "packed_weight mode count mismatch.");
    TORCH_CHECK(packed_weight.size(1) == full_workspace.size(1), "in_channels mismatch.");
    TORCH_CHECK(packed_weight.size(2) == y_modes_workspace.size(2), "out_channels mismatch.");
    TORCH_CHECK(static_cast<int64_t>(2) * modes1 <= full_workspace.size(2), "modes1 must fit non-overlapping top/bottom rows.");
    TORCH_CHECK(modes2 <= full_workspace.size(3), "modes2 must fit width_half.");
    return direct_full_gather_complex_gemv_bs1_out_cuda(
        full_workspace,
        packed_weight,
        y_modes_workspace,
        modes1,
        modes2);
}

torch::Tensor direct_full_gather_complex_gemv_bs1_scatter_full_out(
    torch::Tensor full_in_workspace,
    torch::Tensor packed_weight,
    torch::Tensor full_out_workspace,
    int modes1,
    int modes2) {
    check_complex64(full_in_workspace, "full_in_workspace");
    check_complex64(packed_weight, "packed_weight");
    check_complex64(full_out_workspace, "full_out_workspace");
    check_same_device(full_in_workspace, packed_weight, "packed_weight");
    check_same_device(full_in_workspace, full_out_workspace, "full_out_workspace");
    TORCH_CHECK(full_in_workspace.dim() == 4, "full_in_workspace must have shape [B, Cin, H, W/2+1].");
    TORCH_CHECK(full_out_workspace.dim() == 4, "full_out_workspace must have shape [B, Cout, H, W/2+1].");
    TORCH_CHECK(packed_weight.dim() == 3, "packed_weight must have shape [P, Cin, Cout].");
    TORCH_CHECK(full_in_workspace.size(0) == 1, "direct_full_gather_complex_gemv_bs1_scatter_full_out requires batch size == 1.");
    TORCH_CHECK(full_out_workspace.size(0) == 1, "full_out_workspace batch must be 1.");
    TORCH_CHECK(full_in_workspace.size(2) == full_out_workspace.size(2), "height mismatch.");
    TORCH_CHECK(full_in_workspace.size(3) == full_out_workspace.size(3), "width_half mismatch.");
    TORCH_CHECK(modes1 > 0, "modes1 must be positive.");
    TORCH_CHECK(modes2 > 0, "modes2 must be positive.");
    TORCH_CHECK(packed_weight.size(0) == static_cast<int64_t>(2) * modes1 * modes2, "packed mode count mismatch.");
    TORCH_CHECK(packed_weight.size(1) == full_in_workspace.size(1), "in_channels mismatch.");
    TORCH_CHECK(packed_weight.size(2) == full_out_workspace.size(1), "out_channels mismatch.");
    TORCH_CHECK(static_cast<int64_t>(2) * modes1 <= full_in_workspace.size(2), "modes1 must fit non-overlapping top/bottom rows.");
    TORCH_CHECK(modes2 <= full_in_workspace.size(3), "modes2 must fit width_half.");
    return direct_full_gather_complex_gemv_bs1_scatter_full_out_cuda(
        full_in_workspace,
        packed_weight,
        full_out_workspace,
        modes1,
        modes2);
}

torch::Tensor direct_batched_complex_gemv_bs1_transposed_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight_transposed,
    torch::Tensor y_modes_workspace) {
    check_direct_batched_complex_gemv_bs1_transposed(x_modes_workspace, packed_weight_transposed, y_modes_workspace);
    return direct_batched_complex_gemv_bs1_transposed_out_cuda(
        x_modes_workspace,
        packed_weight_transposed,
        y_modes_workspace);
}

torch::Tensor direct_idft_height_out(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace) {
    check_direct_idft_height(y_modes_workspace, inv_h, z_workspace);
    return direct_idft_height_out_cuda(y_modes_workspace, inv_h, z_workspace);
}

torch::Tensor pruned_ifft_height_out(
    torch::Tensor y_modes_workspace,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    int variant,
    torch::Tensor profile_cycles) {
    check_direct_idft_height(y_modes_workspace, inv_h, z_workspace);
    if (profile_cycles.defined() && profile_cycles.numel() > 0) {
        check_same_device(y_modes_workspace, profile_cycles, "profile_cycles");
        TORCH_CHECK(profile_cycles.dtype() == torch::kInt64, "profile_cycles must be int64.");
    }
    return pruned_ifft_height_out_cuda(y_modes_workspace, inv_h, z_workspace, variant, profile_cycles);
}

torch::Tensor direct_fused_cgemm_idft_height_out(
    torch::Tensor x_modes_workspace,
    torch::Tensor packed_weight,
    torch::Tensor inv_h,
    torch::Tensor z_workspace) {
    check_direct_fused_cgemm_idft_height(x_modes_workspace, packed_weight, inv_h, z_workspace);
    return direct_fused_cgemm_idft_height_out_cuda(x_modes_workspace, packed_weight, inv_h, z_workspace);
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    return spectral_conv2d_rfft_bmm_idft_tiled_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
}

torch::Tensor spectral_conv2d_rfft_cgemm_idft_height_fused_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    return spectral_conv2d_rfft_cgemm_idft_height_fused_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(skip_weight.size(0) == packed_weight.size(2), "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == input.size(1), "skip_weight input-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(skip_weight.size(0) == packed_weight.size(2), "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == input.size(1), "skip_weight input-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(skip_weight.size(0) == packed_weight.size(2), "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == input.size(1), "skip_weight input-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_wpack_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight_t, "skip_weight_t");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight_t, "skip_weight_t");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight_t.dim() == 2, "skip_weight_t must have shape [Cin, Cout].");
    TORCH_CHECK(skip_weight_t.size(0) == input.size(1), "skip_weight_t input-channel mismatch.");
    TORCH_CHECK(skip_weight_t.size(1) == packed_weight.size(2), "skip_weight_t output-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_wpack_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight_t,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_wpack_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight_t, "skip_weight_t");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight_t, "skip_weight_t");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight_t.dim() == 2, "skip_weight_t must have shape [Cin, Cout].");
    TORCH_CHECK(skip_weight_t.size(0) == input.size(1), "skip_weight_t input-channel mismatch.");
    TORCH_CHECK(skip_weight_t.size(1) == packed_weight.size(2), "skip_weight_t output-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_wpack_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight_t,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_wvec_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(skip_weight.size(0) == packed_weight.size(2), "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == input.size(1), "skip_weight input-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_wvec_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_fixed32x12_out(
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
    check_common(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        output);
    check_float32(skip_weight, "skip_weight");
    check_float32(skip_bias, "skip_bias");
    check_same_device(input, skip_weight, "skip_weight");
    check_same_device(input, skip_bias, "skip_bias");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin].");
    TORCH_CHECK(skip_weight.size(0) == packed_weight.size(2), "skip_weight output-channel mismatch.");
    TORCH_CHECK(skip_weight.size(1) == input.size(1), "skip_weight input-channel mismatch.");
    if (has_bias) {
        TORCH_CHECK(skip_bias.dim() == 1, "skip_bias must have shape [Cout].");
        TORCH_CHECK(skip_bias.size(0) == packed_weight.size(2), "skip_bias output-channel mismatch.");
    }
    return spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_fixed32x12_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        z_workspace,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias);
}

torch::Tensor spectral_conv2d_rfft_bmm_scatter_irfft_skip_epilogue_out(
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
    check_highk_irfft(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        inverse_workspace,
        skip_weight,
        skip_bias,
        output,
        has_bias);
    return spectral_conv2d_rfft_bmm_scatter_irfft_skip_epilogue_out_cuda(
        input,
        packed_weight,
        inv_h,
        inv_w_real,
        inv_w_imag,
        full_workspace,
        x_modes_workspace,
        y_modes_workspace,
        inverse_workspace,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias,
        variant,
        gather_impl,
        scatter_impl);
}

torch::Tensor irfft_skip_epilogue_only_out(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    bool apply_gelu,
    bool has_bias,
    int variant) {
    check_irfft_skip_epilogue_only(
        spectral_raw,
        input,
        skip_weight,
        skip_bias,
        output,
        has_bias);
    return irfft_skip_epilogue_only_out_cuda(
        spectral_raw,
        input,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias,
        variant);
}

torch::Tensor irfft_skip_cublaslt_epilogue_only_out_cuda(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    torch::Tensor workspace,
    bool apply_gelu,
    bool has_bias,
    bool allow_tf32,
    int sm_count_target) {
    const c10::cuda::CUDAGuard device_guard(input.device());
    const auto stream = at::cuda::getCurrentCUDAStream(input.get_device());

    const int device_idx = input.get_device();
    const int batch = static_cast<int>(input.size(0));
    const int in_channels = static_cast<int>(input.size(1));
    const int height = static_cast<int>(input.size(2));
    const int width = static_cast<int>(input.size(3));
    const int out_channels = static_cast<int>(spectral_raw.size(1));
    const int hw = height * width;
    const size_t workspace_bytes = static_cast<size_t>(workspace.numel());

    const cublasLtHandle_t handle = get_or_create_cublaslt_handle(device_idx);
    const CublasLtSkipAlgoEntry algo_entry = resolve_cublaslt_skip_algo(
        device_idx,
        handle,
        batch,
        in_channels,
        out_channels,
        hw,
        apply_gelu,
        has_bias,
        allow_tf32,
        workspace_bytes);

    cublasLtMatmulDesc_t op_desc = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;

    const cublasComputeType_t compute_type = allow_tf32 ? CUBLAS_COMPUTE_32F_FAST_TF32 : CUBLAS_COMPUTE_32F;
    const cudaDataType_t data_type = CUDA_R_32F;
    const cublasOperation_t trans = CUBLAS_OP_N;
    cublasLtOrder_t order = CUBLASLT_ORDER_ROW;
    const int batch_count = batch;
    const int64_t stride_a = 0;
    const int64_t stride_b = static_cast<int64_t>(in_channels) * hw;
    const int64_t stride_c = static_cast<int64_t>(out_channels) * hw;
    const int64_t stride_d = static_cast<int64_t>(out_channels) * hw;
    const float alpha = 1.0f;
    const float beta = 1.0f / static_cast<float>(hw);

    cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_DEFAULT;
    if (apply_gelu && has_bias) {
        epilogue = CUBLASLT_EPILOGUE_GELU_BIAS;
    } else if (apply_gelu) {
        epilogue = CUBLASLT_EPILOGUE_GELU;
    } else if (has_bias) {
        epilogue = CUBLASLT_EPILOGUE_BIAS;
    }

    CUBLASLT_CHECK(cublasLtMatmulDescCreate(&op_desc, compute_type, data_type));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSA, &trans, sizeof(trans)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_TRANSB, &trans, sizeof(trans)));
    CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(op_desc, CUBLASLT_MATMUL_DESC_EPILOGUE, &epilogue, sizeof(epilogue)));
    if (sm_count_target > 0) {
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
            op_desc,
            CUBLASLT_MATMUL_DESC_SM_COUNT_TARGET,
            &sm_count_target,
            sizeof(sm_count_target)));
    }
    if (has_bias) {
        void* bias_ptr = skip_bias.data_ptr<float>();
        CUBLASLT_CHECK(cublasLtMatmulDescSetAttribute(
            op_desc,
            CUBLASLT_MATMUL_DESC_BIAS_POINTER,
            &bias_ptr,
            sizeof(bias_ptr)));
    }

    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&a_desc, data_type, out_channels, in_channels, in_channels));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&b_desc, data_type, in_channels, hw, hw));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&c_desc, data_type, out_channels, hw, hw));
    CUBLASLT_CHECK(cublasLtMatrixLayoutCreate(&d_desc, data_type, out_channels, hw, hw));

    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_ORDER, &order, sizeof(order)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &batch_count, sizeof(batch_count)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_a, sizeof(stride_a)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_b, sizeof(stride_b)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(c_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_c, sizeof(stride_c)));
    CUBLASLT_CHECK(cublasLtMatrixLayoutSetAttribute(d_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d)));

    void* workspace_ptr = nullptr;
    size_t launch_workspace_bytes = std::min(workspace_bytes, algo_entry.workspace_size);
    if (launch_workspace_bytes > 0) {
        workspace_ptr = workspace.data_ptr<uint8_t>();
    }

    CUBLASLT_CHECK(cublasLtMatmul(
        handle,
        op_desc,
        &alpha,
        skip_weight.data_ptr<float>(),
        a_desc,
        input.data_ptr<float>(),
        b_desc,
        &beta,
        spectral_raw.data_ptr<float>(),
        c_desc,
        output.data_ptr<float>(),
        d_desc,
        &algo_entry.algo,
        workspace_ptr,
        launch_workspace_bytes,
        stream));

    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(d_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(c_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(b_desc));
    CUBLASLT_CHECK(cublasLtMatrixLayoutDestroy(a_desc));
    CUBLASLT_CHECK(cublasLtMatmulDescDestroy(op_desc));
    return output;
}

torch::Tensor irfft_skip_cublaslt_epilogue_only_out(
    torch::Tensor spectral_raw,
    torch::Tensor input,
    torch::Tensor skip_weight,
    torch::Tensor skip_bias,
    torch::Tensor output,
    torch::Tensor workspace,
    bool apply_gelu,
    bool has_bias,
    bool allow_tf32,
    int sm_count_target) {
    check_irfft_skip_epilogue_only(
        spectral_raw,
        input,
        skip_weight,
        skip_bias,
        output,
        has_bias);
    check_workspace_bytes(workspace, "workspace");
    check_same_device(input, workspace, "workspace");
    TORCH_CHECK(sm_count_target >= 0, "sm_count_target must be non-negative.");
    return irfft_skip_cublaslt_epilogue_only_out_cuda(
        spectral_raw,
        input,
        skip_weight,
        skip_bias,
        output,
        workspace,
        apply_gelu,
        has_bias,
        allow_tf32,
        sm_count_target);
}

torch::Tensor pruned_irfft_width_skip_out(
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu,
    int variant,
    torch::Tensor profile_cycles) {
    check_pruned_irfft_width_skip(z_workspace, skip_out, output);
    if (profile_cycles.defined() && profile_cycles.numel() > 0) {
        check_same_device(z_workspace, profile_cycles, "profile_cycles");
        TORCH_CHECK(profile_cycles.dtype() == torch::kInt64, "profile_cycles must be int64.");
    }
    return pruned_irfft_width_skip_out_cuda(
        z_workspace,
        skip_out,
        output,
        apply_gelu,
        variant,
        profile_cycles);
}

torch::Tensor highk_rfft2_low_mode_gather_batched_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2,
    int gather_impl) {
    check_highk_rfft2_low_mode_gather_batched(input, full_workspace, packed_out, modes1, modes2);
    return highk_rfft2_low_mode_gather_batched_out_cuda(
        input,
        full_workspace,
        packed_out,
        modes1,
        modes2,
        gather_impl);
}

torch::Tensor highk_rfft2_full_out(
    torch::Tensor input,
    torch::Tensor full_workspace) {
    check_float32(input, "input");
    check_complex64(full_workspace, "full_workspace");
    check_same_device(input, full_workspace, "full_workspace");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, C, H, W].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    const auto batch = input.size(0);
    const auto channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;
    TORCH_CHECK(
        full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}),
        "full_workspace shape mismatch.");
    return highk_rfft2_full_out_cuda(input, full_workspace);
}

torch::Tensor highk_rfft2_low_mode_store_callback_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    check_highk_rfft2_low_mode_gather_batched(input, full_workspace, packed_out, modes1, modes2);
    return highk_rfft2_low_mode_store_callback_out_cuda(
        input,
        full_workspace,
        packed_out,
        modes1,
        modes2);
}

torch::Tensor rfft2_mode_major_bs1_out(
    torch::Tensor input,
    torch::Tensor mode_major_workspace) {
    check_float32(input, "input");
    check_complex64(mode_major_workspace, "mode_major_workspace");
    check_same_device(input, mode_major_workspace, "mode_major_workspace");
    TORCH_CHECK(input.dim() == 4, "input must have shape [1, C, H, W].");
    TORCH_CHECK(input.size(0) == 1, "input batch size must be 1.");
    TORCH_CHECK(mode_major_workspace.dim() == 3, "mode_major_workspace must have shape [H*(W/2+1), 1, C].");
    const auto channels = input.size(1);
    const auto height = input.size(2);
    const auto width = input.size(3);
    const auto width_half = width / 2 + 1;
    TORCH_CHECK(
        mode_major_workspace.sizes() == torch::IntArrayRef({height * width_half, 1, channels}),
        "mode_major_workspace shape mismatch.");
    return rfft2_mode_major_bs1_out_cuda(input, mode_major_workspace);
}

torch::Tensor gather_mode_major_low_modes_bs1_out(
    torch::Tensor mode_major_workspace,
    torch::Tensor packed_out,
    int height,
    int modes1,
    int modes2) {
    check_complex64(mode_major_workspace, "mode_major_workspace");
    check_complex64(packed_out, "packed_out");
    check_same_device(mode_major_workspace, packed_out, "packed_out");
    TORCH_CHECK(mode_major_workspace.dim() == 3, "mode_major_workspace must have shape [H*(W/2+1), 1, C].");
    TORCH_CHECK(packed_out.dim() == 3, "packed_out must have shape [2*K1*K2, 1, C].");
    TORCH_CHECK(height > 0 && mode_major_workspace.size(0) % height == 0, "invalid mode-major height.");
    const auto width_half = mode_major_workspace.size(0) / height;
    const auto channels = mode_major_workspace.size(2);
    TORCH_CHECK(mode_major_workspace.size(1) == 1 && packed_out.size(1) == 1, "mode-major gather requires B=1.");
    TORCH_CHECK(packed_out.size(0) == 2 * modes1 * modes2, "packed_out mode count mismatch.");
    TORCH_CHECK(packed_out.size(2) == channels, "packed_out channel mismatch.");
    TORCH_CHECK(modes1 > 0 && 2 * modes1 <= height, "mode-major gather requires 0 < 2*modes1 <= H.");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "mode-major gather requires 0 < modes2 <= W/2+1.");
    return gather_mode_major_low_modes_bs1_out_cuda(
        mode_major_workspace, packed_out, height, modes1, modes2);
}

torch::Tensor highk_separable_rfft2_low_mode_gather_batched_out(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    check_highk_separable_rfft2_low_mode_gather_batched(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        modes1,
        modes2);
    return highk_separable_rfft2_low_mode_gather_batched_out_cuda(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        modes1,
        modes2);
}

torch::Tensor highk_separable_rfft2_low_mode_gather_batched_tiled_out(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    check_highk_separable_rfft2_low_mode_gather_batched(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        modes1,
        modes2);
    return highk_separable_rfft2_low_mode_gather_batched_tiled_out_cuda(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        modes1,
        modes2);
}

torch::Tensor highk_separable_rfft2_low_mode_mode_major_out(
    torch::Tensor input,
    torch::Tensor row_workspace,
    torch::Tensor height_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2) {
    check_highk_separable_rfft2_low_mode_gather_batched(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        modes1,
        modes2);
    return highk_separable_rfft2_low_mode_mode_major_out_cuda(
        input,
        row_workspace,
        height_workspace,
        packed_out,
        modes1,
        modes2);
}

torch::Tensor highk_gather_from_full_out(
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int modes1,
    int modes2,
    int gather_impl) {
    check_complex64(full_workspace, "full_workspace");
    check_complex64(packed_out, "packed_out");
    check_same_device(full_workspace, packed_out, "packed_out");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(packed_out.dim() == 3, "packed_out must have shape [P, B, C].");
    const auto batch = full_workspace.size(0);
    const auto channels = full_workspace.size(1);
    const auto height = full_workspace.size(2);
    const auto width_half = full_workspace.size(3);
    const auto packed_modes = 2 * modes1 * modes2;
    TORCH_CHECK(
        packed_out.sizes() == torch::IntArrayRef({packed_modes, batch, channels}),
        "packed_out shape mismatch.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must not exceed width_half.");
    TORCH_CHECK(2 * modes1 <= height, "2*modes1 must not exceed height.");
    return highk_gather_from_full_out_cuda(
        full_workspace,
        packed_out,
        modes1,
        modes2,
        gather_impl);
}

torch::Tensor highk_scatter_low_modes_batched_to_full_out(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    int modes1,
    int modes2,
    int scatter_impl) {
    check_highk_scatter_low_modes_batched_to_full(y_modes, full_workspace, modes1, modes2);
    return highk_scatter_low_modes_batched_to_full_out_cuda(
        y_modes,
        full_workspace,
        modes1,
        modes2,
        scatter_impl);
}

torch::Tensor highk_irfft2_from_full_out(
    torch::Tensor full_workspace,
    torch::Tensor output) {
    check_complex64(full_workspace, "full_workspace");
    check_float32(output, "output");
    check_same_device(full_workspace, output, "output");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    const auto batch = full_workspace.size(0);
    const auto channels = full_workspace.size(1);
    const auto height = full_workspace.size(2);
    const auto width_half = full_workspace.size(3);
    const auto width = output.size(3);
    TORCH_CHECK(width_half == width / 2 + 1, "full_workspace/output width mismatch.");
    TORCH_CHECK(
        output.sizes() == torch::IntArrayRef({batch, channels, height, width}),
        "output shape mismatch.");
    return highk_irfft2_from_full_out_cuda(full_workspace, output);
}

torch::Tensor irfft2_mode_major_bs1_out(
    torch::Tensor mode_major_workspace,
    torch::Tensor output) {
    check_complex64(mode_major_workspace, "mode_major_workspace");
    check_float32(output, "output");
    check_same_device(mode_major_workspace, output, "output");
    TORCH_CHECK(output.dim() == 4, "output must have shape [1, C, H, W].");
    TORCH_CHECK(output.size(0) == 1, "output batch size must be 1.");
    TORCH_CHECK(mode_major_workspace.dim() == 3, "mode_major_workspace must have shape [H*(W/2+1), 1, C].");
    const auto channels = output.size(1);
    const auto height = output.size(2);
    const auto width = output.size(3);
    const auto width_half = width / 2 + 1;
    TORCH_CHECK(
        mode_major_workspace.sizes() == torch::IntArrayRef({height * width_half, 1, channels}),
        "mode_major_workspace shape mismatch.");
    return irfft2_mode_major_bs1_out_cuda(mode_major_workspace, output);
}

torch::Tensor scatter_mode_major_low_modes_bs1_out(
    torch::Tensor packed_modes,
    torch::Tensor mode_major_workspace,
    int height,
    int modes1,
    int modes2) {
    check_complex64(packed_modes, "packed_modes");
    check_complex64(mode_major_workspace, "mode_major_workspace");
    check_same_device(packed_modes, mode_major_workspace, "mode_major_workspace");
    TORCH_CHECK(packed_modes.dim() == 3, "packed_modes must have shape [2*K1*K2, 1, C].");
    TORCH_CHECK(mode_major_workspace.dim() == 3, "mode_major_workspace must have shape [H*(W/2+1), 1, C].");
    TORCH_CHECK(height > 0 && mode_major_workspace.size(0) % height == 0, "invalid mode-major height.");
    const auto width_half = mode_major_workspace.size(0) / height;
    const auto channels = mode_major_workspace.size(2);
    TORCH_CHECK(packed_modes.size(1) == 1 && mode_major_workspace.size(1) == 1, "mode-major scatter requires B=1.");
    TORCH_CHECK(packed_modes.size(0) == 2 * modes1 * modes2, "packed_modes mode count mismatch.");
    TORCH_CHECK(packed_modes.size(2) == channels, "packed_modes channel mismatch.");
    TORCH_CHECK(modes1 > 0 && 2 * modes1 <= height, "mode-major scatter requires 0 < 2*modes1 <= H.");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "mode-major scatter requires 0 < modes2 <= W/2+1.");
    return scatter_mode_major_low_modes_bs1_out_cuda(
        packed_modes, mode_major_workspace, height, modes1, modes2);
}

torch::Tensor irfft2_mode_major_bs1_skip_bias_out(
    torch::Tensor mode_major_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_complex64(mode_major_workspace, "mode_major_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");
    check_float32(skip_bias, "skip_bias");
    check_same_device(mode_major_workspace, skip_out, "skip_out");
    check_same_device(mode_major_workspace, output, "output");
    check_same_device(mode_major_workspace, skip_bias, "skip_bias");
    TORCH_CHECK(output.dim() == 4 && output.size(0) == 1, "output must have shape [1, C, H, W].");
    TORCH_CHECK(skip_out.sizes() == output.sizes(), "skip_out shape mismatch.");
    TORCH_CHECK(skip_bias.dim() == 1 && skip_bias.size(0) == output.size(1), "skip_bias shape mismatch.");
    const auto full_modes = output.size(2) * (output.size(3) / 2 + 1);
    TORCH_CHECK(
        mode_major_workspace.sizes() == torch::IntArrayRef({full_modes, 1, output.size(1)}),
        "mode_major_workspace shape mismatch.");
    return irfft2_mode_major_bs1_skip_bias_out_cuda(
        mode_major_workspace,
        skip_out,
        output,
        skip_bias,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor pruned_height_cufft_width_skip_bias_out(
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
    check_complex64(y_modes, "y_modes");
    check_complex64(z_workspace, "z_workspace");
    check_complex64(width_workspace, "width_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");
    check_float32(skip_bias, "skip_bias");
    check_same_device(y_modes, z_workspace, "z_workspace");
    check_same_device(y_modes, width_workspace, "width_workspace");
    check_same_device(y_modes, skip_out, "skip_out");
    check_same_device(y_modes, output, "output");
    check_same_device(y_modes, skip_bias, "skip_bias");
    TORCH_CHECK(y_modes.dim() == 3, "y_modes must have shape [2*K1*K2, B, C].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    const auto batch = y_modes.size(1);
    const auto channels = y_modes.size(2);
    const auto height = output.size(2);
    const auto width = output.size(3);
    const auto width_half = width / 2 + 1;
    TORCH_CHECK(y_modes.size(0) == 2 * modes1 * modes2, "y_modes mode count mismatch.");
    TORCH_CHECK(z_workspace.sizes() == torch::IntArrayRef({batch, channels, height, modes2}), "z_workspace shape mismatch.");
    TORCH_CHECK(width_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}), "width_workspace shape mismatch.");
    TORCH_CHECK(skip_out.sizes() == output.sizes(), "skip_out shape mismatch.");
    TORCH_CHECK(skip_bias.dim() == 1 && skip_bias.size(0) == channels, "skip_bias shape mismatch.");
    TORCH_CHECK(height > 0 && (height & (height - 1)) == 0 && height <= 1024, "height must be a supported power of two.");
    TORCH_CHECK(modes1 > 0 && 2 * modes1 <= height, "requires 0 < 2*modes1 <= H.");
    TORCH_CHECK(modes2 > 0 && modes2 <= width_half, "requires 0 < modes2 <= W/2+1.");
    return pruned_height_cufft_width_skip_bias_out_cuda(
        y_modes,
        z_workspace,
        width_workspace,
        skip_out,
        output,
        skip_bias,
        modes1,
        modes2,
        pruned_height_variant,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_separable_irfft2_from_modes_out(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor output,
    int modes1,
    int modes2) {
    check_highk_separable_irfft2_from_modes(
        y_modes,
        height_workspace,
        width_workspace,
        output,
        modes1,
        modes2);
    return highk_separable_irfft2_from_modes_out_cuda(
        y_modes,
        height_workspace,
        width_workspace,
        output,
        modes1,
        modes2);
}

torch::Tensor highk_separable_irfft2_skip_out(
    torch::Tensor y_modes,
    torch::Tensor height_workspace,
    torch::Tensor width_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_highk_separable_irfft2_from_modes(
        y_modes,
        height_workspace,
        width_workspace,
        output,
        modes1,
        modes2);
    check_highk_add_skip_gelu(output, skip_out);
    return highk_separable_irfft2_skip_out_cuda(
        y_modes,
        height_workspace,
        width_workspace,
        skip_out,
        output,
        modes1,
        modes2,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_separable_irfft2_skip_bias_out(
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
    check_highk_separable_irfft2_from_modes(
        y_modes,
        height_workspace,
        width_workspace,
        output,
        modes1,
        modes2);
    check_highk_add_skip_gelu(output, skip_out);
    check_highk_skip_bias(output, skip_bias, has_skip_bias);
    return highk_separable_irfft2_skip_bias_out_cuda(
        y_modes,
        height_workspace,
        width_workspace,
        skip_out,
        output,
        skip_bias,
        modes1,
        modes2,
        has_skip_bias,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_scatter_irfft2_out(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2,
    int scatter_impl) {
    check_highk_scatter_irfft2(y_modes, full_workspace, output, modes1, modes2);
    return highk_scatter_irfft2_out_cuda(
        y_modes,
        full_workspace,
        output,
        modes1,
        modes2,
        scatter_impl);
}

torch::Tensor zero_non_low_modes_out(
    torch::Tensor full_workspace,
    int modes1,
    int modes2) {
    check_complex64(full_workspace, "full_workspace");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(2 * modes1 <= full_workspace.size(2), "2*modes1 must not exceed height.");
    TORCH_CHECK(modes2 <= full_workspace.size(3), "modes2 must not exceed W/2+1.");
    return zero_non_low_modes_out_cuda(full_workspace, modes1, modes2);
}

torch::Tensor highk_scatter_irfft2_cb_out(
    torch::Tensor y_modes_cb,
    torch::Tensor full_workspace,
    torch::Tensor output,
    int modes1,
    int modes2) {
    check_complex64(y_modes_cb, "y_modes_cb");
    check_complex64(full_workspace, "full_workspace");
    check_float32(output, "output");
    check_same_device(y_modes_cb, full_workspace, "full_workspace");
    check_same_device(y_modes_cb, output, "output");
    TORCH_CHECK(y_modes_cb.dim() == 3, "y_modes_cb must have shape [P, C, B].");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    const auto packed_modes = 2 * modes1 * modes2;
    const auto channels = y_modes_cb.size(1);
    const auto batch = y_modes_cb.size(2);
    const auto height = full_workspace.size(2);
    const auto width_half = full_workspace.size(3);
    const auto width = output.size(3);
    TORCH_CHECK(y_modes_cb.size(0) == packed_modes, "packed mode count mismatch.");
    TORCH_CHECK(full_workspace.sizes() == torch::IntArrayRef({batch, channels, height, width_half}), "full_workspace shape mismatch.");
    TORCH_CHECK(output.sizes() == torch::IntArrayRef({batch, channels, height, width}), "output shape mismatch.");
    TORCH_CHECK(width_half == width / 2 + 1, "full_workspace/output width mismatch.");
    TORCH_CHECK(modes2 <= width_half, "modes2 must not exceed width_half.");
    TORCH_CHECK(2 * modes1 <= height, "2*modes1 must not exceed height.");
    return highk_scatter_irfft2_cb_out_cuda(y_modes_cb, full_workspace, output, modes1, modes2);
}

torch::Tensor highk_add_skip_gelu_out(
    torch::Tensor output,
    torch::Tensor skip_out,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_highk_add_skip_gelu(output, skip_out);
    return highk_add_skip_gelu_out_cuda(
        output,
        skip_out,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_add_skip_bias_gelu_out(
    torch::Tensor output,
    torch::Tensor skip_out,
    torch::Tensor skip_bias,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_highk_add_skip_gelu(output, skip_out);
    check_highk_skip_bias(output, skip_bias, has_skip_bias);
    return highk_add_skip_bias_gelu_out_cuda(
        output,
        skip_out,
        skip_bias,
        has_skip_bias,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_scatter_irfft2_skip_out(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    int modes1,
    int modes2,
    int scatter_impl,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_highk_scatter_irfft2_skip(y_modes, full_workspace, skip_out, output, modes1, modes2);
    return highk_scatter_irfft2_skip_out_cuda(
        y_modes,
        full_workspace,
        skip_out,
        output,
        modes1,
        modes2,
        scatter_impl,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_scatter_irfft2_skip_bias_out(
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
    check_highk_scatter_irfft2_skip(y_modes, full_workspace, skip_out, output, modes1, modes2);
    check_highk_skip_bias(output, skip_bias, has_skip_bias);
    return highk_scatter_irfft2_skip_bias_out_cuda(
        y_modes,
        full_workspace,
        skip_out,
        output,
        skip_bias,
        modes1,
        modes2,
        scatter_impl,
        has_skip_bias,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_scatter_irfft2_inplace_skip_bias_out(
    torch::Tensor y_modes,
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool apply_gelu) {
    check_highk_scatter_irfft2_skip(y_modes, full_workspace, skip_out, output, modes1, modes2);
    check_highk_skip_bias(output, skip_bias, true);
    TORCH_CHECK((output.size(3) % 2) == 0, "in-place C2R requires an even output width.");
    TORCH_CHECK(
        full_workspace.size(3) == output.size(3) / 2 + 1,
        "in-place C2R workspace/output width mismatch.");
    TORCH_CHECK(
        2 * modes1 <= full_workspace.size(2),
        "in-place C2R retained top/bottom mode slabs must not overlap.");
    return highk_scatter_irfft2_inplace_skip_bias_out_cuda(
        y_modes,
        full_workspace,
        skip_out,
        output,
        skip_bias,
        modes1,
        modes2,
        apply_gelu);
}

torch::Tensor highk_scatter_irfft2_skip_bias_callback_out(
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
    check_highk_scatter_irfft2_skip(y_modes, full_workspace, skip_out, output, modes1, modes2);
    check_highk_skip_bias(output, skip_bias, has_skip_bias);
    return highk_scatter_irfft2_skip_bias_callback_out_cuda(
        y_modes,
        full_workspace,
        skip_out,
        output,
        skip_bias,
        modes1,
        modes2,
        scatter_impl,
        has_skip_bias,
        apply_gelu);
}

torch::Tensor highk_irfft2_skip_bias_from_full_out(
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_complex64(full_workspace, "full_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");
    check_same_device(full_workspace, skip_out, "skip_out");
    check_same_device(full_workspace, output, "output");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    TORCH_CHECK(skip_out.sizes() == output.sizes(), "skip_out/output shape mismatch.");
    TORCH_CHECK(full_workspace.size(0) == output.size(0), "full/output batch mismatch.");
    TORCH_CHECK(full_workspace.size(1) == output.size(1), "full/output channel mismatch.");
    TORCH_CHECK(full_workspace.size(2) == output.size(2), "full/output height mismatch.");
    TORCH_CHECK(full_workspace.size(3) == output.size(3) / 2 + 1, "full/output width mismatch.");
    check_highk_skip_bias(output, skip_bias, has_skip_bias);
    return highk_irfft2_skip_bias_from_full_out_cuda(
        full_workspace,
        skip_out,
        output,
        skip_bias,
        has_skip_bias,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_irfft2_skip_bias_from_full_load_mask_out(
    torch::Tensor full_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    torch::Tensor skip_bias,
    int modes1,
    int modes2,
    bool has_skip_bias,
    bool apply_gelu,
    int tail_epilogue_impl) {
    check_complex64(full_workspace, "full_workspace");
    check_float32(skip_out, "skip_out");
    check_float32(output, "output");
    check_same_device(full_workspace, skip_out, "skip_out");
    check_same_device(full_workspace, output, "output");
    TORCH_CHECK(full_workspace.dim() == 4, "full_workspace must have shape [B, C, H, W/2+1].");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, C, H, W].");
    TORCH_CHECK(skip_out.sizes() == output.sizes(), "skip_out/output shape mismatch.");
    TORCH_CHECK(full_workspace.size(0) == output.size(0), "full/output batch mismatch.");
    TORCH_CHECK(full_workspace.size(1) == output.size(1), "full/output channel mismatch.");
    TORCH_CHECK(full_workspace.size(2) == output.size(2), "full/output height mismatch.");
    TORCH_CHECK(full_workspace.size(3) == output.size(3) / 2 + 1, "full/output width mismatch.");
    TORCH_CHECK(2 * modes1 <= full_workspace.size(2), "2*modes1 must not exceed height.");
    TORCH_CHECK(modes2 <= full_workspace.size(3), "modes2 must not exceed W/2+1.");
    check_highk_skip_bias(output, skip_bias, has_skip_bias);
    return highk_irfft2_skip_bias_from_full_load_mask_out_cuda(
        full_workspace,
        skip_out,
        output,
        skip_bias,
        modes1,
        modes2,
        has_skip_bias,
        apply_gelu,
        tail_epilogue_impl);
}

torch::Tensor highk_direct_idft2_skip_out(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu) {
    check_highk_direct_idft2_skip(
        y_modes,
        inv_h,
        inv_w_real,
        inv_w_imag,
        z_workspace,
        skip_out,
        output);
    return highk_direct_idft2_skip_out_cuda(
        y_modes,
        inv_h,
        inv_w_real,
        inv_w_imag,
        z_workspace,
        skip_out,
        output,
        apply_gelu);
}

torch::Tensor highk_pruned_inverse_fft_skip_out(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu,
    int pruned_ifft_height_variant) {
    check_highk_pruned_inverse_fft_skip(
        y_modes,
        inv_h,
        z_workspace,
        skip_out,
        output);
    return highk_pruned_inverse_fft_skip_out_cuda(
        y_modes,
        inv_h,
        z_workspace,
        skip_out,
        output,
        apply_gelu,
        pruned_ifft_height_variant);
}

torch::Tensor highk_pruned_height_direct_width_skip_out(
    torch::Tensor y_modes,
    torch::Tensor inv_h,
    torch::Tensor inv_w_real,
    torch::Tensor inv_w_imag,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu) {
    check_highk_direct_idft2_skip(
        y_modes,
        inv_h,
        inv_w_real,
        inv_w_imag,
        z_workspace,
        skip_out,
        output);
    return highk_pruned_height_direct_width_skip_out_cuda(
        y_modes,
        inv_h,
        inv_w_real,
        inv_w_imag,
        z_workspace,
        skip_out,
        output,
        apply_gelu);
}

torch::Tensor width_idft_skip_conv_gelu_out(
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
    TORCH_CHECK(z_workspace.is_cuda(), "z_workspace must be CUDA");
    TORCH_CHECK(inv_w_real.is_cuda(), "inv_w_real must be CUDA");
    TORCH_CHECK(inv_w_imag.is_cuda(), "inv_w_imag must be CUDA");
    TORCH_CHECK(input.is_cuda(), "input must be CUDA");
    TORCH_CHECK(skip_weight.is_cuda(), "skip_weight must be CUDA");
    TORCH_CHECK(output.is_cuda(), "output must be CUDA");
    TORCH_CHECK(z_workspace.scalar_type() == at::kComplexFloat, "z_workspace must be complex64");
    TORCH_CHECK(inv_w_real.scalar_type() == at::kFloat, "inv_w_real must be float32");
    TORCH_CHECK(inv_w_imag.scalar_type() == at::kFloat, "inv_w_imag must be float32");
    TORCH_CHECK(input.scalar_type() == at::kFloat, "input must be float32");
    TORCH_CHECK(skip_weight.scalar_type() == at::kFloat, "skip_weight must be float32");
    TORCH_CHECK(output.scalar_type() == at::kFloat, "output must be float32");
    TORCH_CHECK(z_workspace.dim() == 4, "z_workspace must have shape [B, Cout, H, Kw]");
    TORCH_CHECK(input.dim() == 4, "input must have shape [B, Cin, H, W]");
    TORCH_CHECK(skip_weight.dim() == 2, "skip_weight must have shape [Cout, Cin]");
    TORCH_CHECK(output.dim() == 4, "output must have shape [B, Cout, H, W]");
    TORCH_CHECK(inv_w_real.dim() == 2, "inv_w_real must have shape [Kw, W]");
    TORCH_CHECK(inv_w_imag.dim() == 2, "inv_w_imag must have shape [Kw, W]");
    const auto batch = z_workspace.size(0);
    const auto out_channels = z_workspace.size(1);
    const auto height = z_workspace.size(2);
    const auto modes2 = z_workspace.size(3);
    TORCH_CHECK(input.size(0) == batch, "input batch mismatch");
    TORCH_CHECK(output.size(0) == batch, "output batch mismatch");
    TORCH_CHECK(output.size(1) == out_channels, "output channel mismatch");
    TORCH_CHECK(output.size(2) == height, "output height mismatch");
    TORCH_CHECK(inv_w_real.size(0) == modes2, "inv_w_real Kw mismatch");
    TORCH_CHECK(inv_w_imag.sizes() == inv_w_real.sizes(), "inv_w_real/inv_w_imag shape mismatch");
    TORCH_CHECK(input.size(2) == height, "input height mismatch");
    TORCH_CHECK(input.size(3) == output.size(3), "input/output width mismatch");
    TORCH_CHECK(inv_w_real.size(1) == output.size(3), "inv_w width mismatch");
    TORCH_CHECK(skip_weight.size(0) == out_channels, "skip_weight Cout mismatch");
    TORCH_CHECK(skip_weight.size(1) == input.size(1), "skip_weight Cin mismatch");
    if (has_bias) {
        TORCH_CHECK(skip_bias.defined(), "skip_bias must be defined when has_bias is true");
        TORCH_CHECK(skip_bias.is_cuda(), "skip_bias must be CUDA");
        TORCH_CHECK(skip_bias.scalar_type() == at::kFloat, "skip_bias must be float32");
        TORCH_CHECK(skip_bias.dim() == 1 && skip_bias.size(0) == out_channels, "skip_bias must have shape [Cout]");
    }
    return width_idft_skip_conv_gelu_out_cuda(
        z_workspace,
        inv_w_real,
        inv_w_imag,
        input,
        skip_weight,
        skip_bias,
        output,
        apply_gelu,
        has_bias,
        variant);
}

torch::Tensor highk_split_quad_pruned_inverse_fft_skip_out(
    torch::Tensor y_modes,
    torch::Tensor z_workspace,
    torch::Tensor skip_out,
    torch::Tensor output,
    bool apply_gelu) {
    check_highk_split_quad_pruned_inverse_fft_skip(
        y_modes,
        z_workspace,
        skip_out,
        output);
    return highk_split_quad_pruned_inverse_fft_skip_out_cuda(
        y_modes,
        z_workspace,
        skip_out,
        output,
        apply_gelu);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def(
        "spectral_conv2d_rfft_bmm_idft_out",
        &spectral_conv2d_rfft_bmm_idft_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("output"),
        "Native spectral conv2d op: cuFFT R2C + packed low-mode gather + batched CGEMM + native iDFT (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_idft_tiled_out",
        &spectral_conv2d_rfft_bmm_idft_tiled_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("output"),
        "Native spectral conv2d op: cuFFT R2C + packed low-mode gather + batched CGEMM + tiled iDFT (CUDA)");
    m.def(
        "spectral_conv2d_rfft_cgemm_idft_height_fused_out",
        &spectral_conv2d_rfft_cgemm_idft_height_fused_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("output"),
        "Native spectral conv2d op: cuFFT R2C + packed low-mode gather + fused CGEMM->iDFT-height + tiled iDFT-width (CUDA)");
    m.def(
        "direct_rfft_gather_out",
        &direct_rfft_gather_out,
        py::arg("input"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("gather_impl") = -1,
        "Native direct frontend stage: cuFFT R2C + low-mode gather to packed workspace (CUDA)");
    m.def(
        "direct_rfft_gather_cb_out",
        &direct_rfft_gather_cb_out,
        py::arg("input"),
        py::arg("full_workspace"),
        py::arg("x_modes_cb_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Native direct frontend stage: cuFFT R2C + low-mode gather to [P, C, B] packed workspace (CUDA)");
    m.def(
        "direct_batched_complex_gemm_out",
        &direct_batched_complex_gemm_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        "Native direct frontend stage: packed complex batched GEMM (CUDA)");
    m.def(
        "direct_batched_complex_gemm_cublas_strided_out",
        &direct_batched_complex_gemm_cublas_strided_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        "Experimental packed complex GEMM using direct cuBLAS CgemmStridedBatched (CUDA)");
    m.def(
        "direct_full_strided_cublas_batched_scatter_out",
        &direct_full_strided_cublas_batched_scatter_out,
        py::arg("full_input_workspace"),
        py::arg("packed_weight"),
        py::arg("full_output_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("zero_output") = true,
        "Experimental B=1 pointer-batched cuBLAS path that consumes channel-major R2C modes and writes directly to the full inverse workspace (CUDA)");
    m.def(
        "direct_batched_complex_gemv_cublas_strided_out",
        &direct_batched_complex_gemv_cublas_strided_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        "Experimental packed complex GEMV using direct cuBLAS CgemvStridedBatched for batch-size-1 (CUDA)");
    m.def(
        "direct_batched_complex_gemm_cublaslt_strided_out",
        &direct_batched_complex_gemm_cublaslt_strided_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        "Experimental packed complex GEMM using cuBLASLt row-major strided batched matmul (CUDA)");
    m.def(
        "direct_batched_complex_gemm_cublaslt_strided_algo_out",
        &direct_batched_complex_gemm_cublaslt_strided_algo_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        py::arg("algo_index"),
        "Experimental packed complex GEMM using a selected cuBLASLt heuristic index (CUDA)");
    m.def(
        "direct_batched_complex_gemm_bsmall_out",
        &direct_batched_complex_gemm_bsmall_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        "Experimental packed complex GEMM for low batch-size mode-local matrices (CUDA)");
    m.def(
        "direct_batched_complex_gemm_bsmall_oc4_out",
        &direct_batched_complex_gemm_bsmall_oc4_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        "Experimental low-batch packed complex GEMM with per-lane output-channel tiling (CUDA)");
    m.def(
        "direct_batched_complex_gemm_bsmall_cb_out",
        &direct_batched_complex_gemm_bsmall_cb_out,
        py::arg("x_modes_cb_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_cb_workspace"),
        "Experimental low-batch packed complex GEMM from [P, Cin, B] to [P, Cout, B] (CUDA)");
    m.def(
        "direct_batched_complex_gemm_bsmall_warpgroup_out",
        &direct_batched_complex_gemm_bsmall_warpgroup_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        py::arg("modes_per_block"),
        "Experimental packed complex GEMM for low batch-size matrices with multiple mode-warps per CTA (CUDA)");
    m.def(
        "lowrank_spectral_core_c64_r16_out",
        &lowrank_spectral_core_c64_r16_out,
        py::arg("x_modes_workspace"),
        py::arg("factors_a"),
        py::arg("factors_b"),
        py::arg("y_modes_workspace"),
        "Experimental fused model-aware low-rank spectral core for Cin=Cout=64, rank<=16 (CUDA)");
    m.def(
        "fused_skip_conv_add_bias_gelu_nchw_out",
        &fused_skip_conv_add_bias_gelu_nchw_out,
        py::arg("input"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        "Experimental NCHW fused skip 1x1 conv + add existing output + bias + GELU (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_out",
          &direct_batched_complex_gemv_bs1_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental native direct frontend stage: batch-size-1 packed complex GEMV over packed modes (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc1_out",
          &direct_batched_complex_gemv_bs1_oc1_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental native direct frontend stage: batch-size-1 one-thread-per-output complex GEMV (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_out",
          &direct_batched_complex_gemv_bs1_oc2_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental native direct frontend stage: batch-size-1 two-output-per-thread complex GEMV (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cache_out",
          &direct_batched_complex_gemv_bs1_oc2_cache_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("cache_policy"),
          "Experimental B=1 OC2 complex GEMV with explicit global-cache policy and optional software prefetch (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_unroll_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_unroll_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("unroll_factor"),
          "Exact B=1 OC2-CG complex GEMV with an explicit input-channel unroll factor (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_unroll_l2_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("unroll_factor"),
          py::arg("window_bytes"),
          py::arg("hit_ratio") = 1.0,
          "Exact B=1 OC2-CG GEMV with a graph-capturable per-launch persisting-L2 window");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_u8_swizzle_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("mode_stride"),
          "Exact B=1 OC2-CG unroll-8 GEMV with an odd mode-order permutation (CUDA)");
      m.def(
          "configure_l2_persisting_window",
          &configure_l2_persisting_window,
          py::arg("tensor"),
          py::arg("requested_window_bytes"),
          py::arg("hit_ratio") = 1.0,
          "Configure the current CUDA stream to retain a static tensor window in persisting L2 cache");
      m.def(
          "configure_graph_l2_persisting_window",
          &configure_graph_l2_persisting_window,
          py::arg("raw_graph_handle"),
          py::arg("tensor"),
          py::arg("requested_window_bytes"),
          py::arg("hit_ratio") = 1.0,
          "Apply a persisting-L2 access-policy window to every kernel node in an uninstantiated CUDA graph");
      m.def(
          "clear_l2_persisting_window",
          &clear_l2_persisting_window,
          py::arg("tensor"),
          py::arg("reset_cache") = true,
          "Clear the current CUDA stream L2 access-policy window and optionally reset persisting cache lines");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_mode_group_out,
          py::arg("x_modes_workspace"),
          py::arg("mode_group_weight"),
          py::arg("y_modes_workspace"),
          py::arg("mode_group"),
          "Exact B=1 OC2-CG complex GEMV with statically interleaved neighboring mode weights (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_padded_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_padded_out,
          py::arg("x_modes_workspace"),
          py::arg("padded_weight"),
          py::arg("y_modes_workspace"),
          "Exact B=1 OC2-CG complex GEMV with a padded inter-mode weight stride (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_persistent_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_persistent_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("blocks_per_sm"),
          "Exact B=1 OC2-CG complex GEMV with multiple modes per persistent CTA (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out",
          &direct_batched_complex_gemv_bs1_oc2_cg_group_scatter_slab_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("full_workspace"),
          py::arg("modes1"),
          py::arg("modes2"),
          py::arg("modes_per_block"),
          "Exact grouped B=1 OC2-CG multiply with shared transpose and direct inverse-slab placement (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc4_t32_out",
          &direct_batched_complex_gemv_bs1_oc4_t32_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("cache_policy") = -1,
          "Experimental B=1 one-warp-per-mode OC4 complex GEMV with optional cache policy (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_t32_out",
          &direct_batched_complex_gemv_bs1_oc2_t32_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental B=1 two-output-per-thread complex GEMV with one warp per output tile (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc4_modewarp_out",
          &direct_batched_complex_gemv_bs1_oc4_modewarp_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("modes_per_block"),
          "Experimental B=1 complex GEMV with one mode per warp and four output channels per lane (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_warpk_out",
          &direct_batched_complex_gemv_bs1_warpk_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental native direct frontend stage: batch-size-1 warp-level K-reduction complex GEMV (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_oc2_warpgroup_out",
          &direct_batched_complex_gemv_bs1_oc2_warpgroup_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("modes_per_block"),
          "Experimental native direct frontend stage: batch-size-1 oc2 GEMV with multiple modes per CTA (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_persistent_out",
          &direct_batched_complex_gemv_bs1_persistent_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          py::arg("blocks_per_sm") = 32,
          "Experimental native direct frontend stage: batch-size-1 persistent packed complex GEMV over packed modes (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_splitk32_out",
          &direct_batched_complex_gemv_bs1_splitk32_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental native direct frontend stage: batch-size-1 split-K packed complex GEMV over 32-output tiles (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_splitk8_out",
          &direct_batched_complex_gemv_bs1_splitk8_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("y_modes_workspace"),
          "Experimental native direct frontend stage: batch-size-1 8-way split-K packed complex GEMV over 32-output tiles (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_splitk32_scatter_full_out",
          &direct_batched_complex_gemv_bs1_splitk32_scatter_full_out,
          py::arg("x_modes_workspace"),
          py::arg("packed_weight"),
          py::arg("full_workspace"),
          py::arg("modes1"),
          py::arg("modes2"),
          "Experimental native direct frontend stage: batch-size-1 split-K packed complex GEMV scattered to full inverse workspace (CUDA)");
      m.def(
          "direct_batched_complex_gemv_bs1_scatter_full_out",
          &direct_batched_complex_gemv_bs1_scatter_full_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("full_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental native direct frontend stage: batch-size-1 packed complex GEMV directly scattered to full inverse workspace (CUDA)");
    m.def(
        "direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out",
        &direct_batched_complex_gemv_bs1_oc2_cg_scatter_slab_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("full_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental exact B=1 OC2-CG complex GEMV that writes retained modes and resets only the active inverse slab (CUDA)");
    m.def(
        "gather_full_low_modes_mode_lane_bs1_out",
        &gather_full_low_modes_mode_lane_bs1_out,
        py::arg("full_workspace"),
        py::arg("mode_lane_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Gather B=1 low modes into [2*K,Cin,K] mode-lane organization (CUDA)");
    m.def(
        "direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out",
        &direct_mode_lane_complex_gemv_bs1_oc2_cg_scatter_slab_out,
        py::arg("x_mode_lane"),
        py::arg("weight_mode_lane"),
        py::arg("full_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("out_channel_tile") = 32,
        "Exact B=1 mode-lane OC2-CG spectral multiply with direct coalesced inverse placement (CUDA)");
    m.def(
        "direct_full_gather_complex_gemv_bs1_out",
        &direct_full_gather_complex_gemv_bs1_out,
        py::arg("full_workspace"),
        py::arg("packed_weight"),
        py::arg("y_modes_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental native frontend stage: gather from full R2C workspace and run batch-size-1 complex GEMV into packed y_modes (CUDA)");
    m.def(
        "direct_full_gather_complex_gemv_bs1_scatter_full_out",
        &direct_full_gather_complex_gemv_bs1_scatter_full_out,
        py::arg("full_in_workspace"),
        py::arg("packed_weight"),
        py::arg("full_out_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental native frontend stage: gather from full R2C workspace, run batch-size-1 complex GEMV, and scatter directly to the full inverse workspace (CUDA)");
    m.def(
        "direct_batched_complex_gemv_bs1_transposed_out",
        &direct_batched_complex_gemv_bs1_transposed_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight_transposed"),
        py::arg("y_modes_workspace"),
        "Experimental native direct frontend stage: batch-size-1 packed complex GEMV with [P, Cout, Cin] weights (CUDA)");
    m.def(
        "direct_idft_height_out",
        &direct_idft_height_out,
        py::arg("y_modes_workspace"),
        py::arg("inv_h"),
        py::arg("z_workspace"),
        "Native direct frontend stage: tiled iDFT height synthesis (CUDA)");
    m.def(
        "pruned_ifft_height_out",
        &pruned_ifft_height_out,
        py::arg("y_modes_workspace"),
        py::arg("inv_h"),
        py::arg("z_workspace"),
        py::arg("variant") = 0,
        py::arg("profile_cycles") = torch::Tensor(),
        "Native inverse stage: pruned height inverse FFT to compact Z, with selectable schedule and optional phase profiling (CUDA)");
    m.def(
        "direct_fused_cgemm_idft_height_out",
        &direct_fused_cgemm_idft_height_out,
        py::arg("x_modes_workspace"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("z_workspace"),
        "Native direct frontend stage: fused packed complex GEMM + tiled iDFT height (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_out",
        &spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: tiled iDFT-width + skip conv + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_out",
        &spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: tiled iDFT-width + OC-tiled skip conv + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_wpack_out",
        &spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_oc_tiled_wpack_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight_t"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: tiled iDFT-width + OC-tiled skip conv (weight-packed) + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_out",
        &spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: gather + fused CGEMM->iDFT-height + OC-tiled skip conv + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_wpack_out",
        &spectral_conv2d_rfft_cgemm_idft_height_fused_tiled_skip_epilogue_oc_tiled_wpack_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight_t"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: gather + fused CGEMM->iDFT-height + OC-tiled skip conv (weight-packed) + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_wvec_out",
        &spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_wvec_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: tiled iDFT-width + single-OC width-vectorized skip conv + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_fixed32x12_out",
        &spectral_conv2d_rfft_bmm_idft_tiled_skip_epilogue_fixed32x12_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("z_workspace"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        "Native FNO-layer epilogue op: tiled iDFT-width + fixed32x12 single-OC skip conv + add + GELU (CUDA)");
    m.def(
        "spectral_conv2d_rfft_bmm_scatter_irfft_skip_epilogue_out",
        &spectral_conv2d_rfft_bmm_scatter_irfft_skip_epilogue_out,
        py::arg("input"),
        py::arg("packed_weight"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("full_workspace"),
        py::arg("x_modes_workspace"),
        py::arg("y_modes_workspace"),
        py::arg("inverse_workspace"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        py::arg("variant") = 0,
        py::arg("gather_impl") = -1,
        py::arg("scatter_impl") = -1,
        "Native high-K FNO-layer op: cuFFT R2C + low-mode gather/pack + batched CGEMM + scatter-back + cuFFT C2R + skip conv + add + GELU (CUDA)");
    m.def(
        "irfft_skip_epilogue_only_out",
        &irfft_skip_epilogue_only_out,
        py::arg("spectral_raw"),
        py::arg("input"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        py::arg("variant") = 0,
        "Native high-K kernel-only op: unnormalized irfft output + skip conv + add + GELU (CUDA)");
    m.def(
        "irfft_skip_cublaslt_epilogue_only_out",
        &irfft_skip_cublaslt_epilogue_only_out,
        py::arg("spectral_raw"),
        py::arg("input"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("workspace"),
        py::arg("apply_gelu"),
        py::arg("has_bias"),
        py::arg("allow_tf32") = true,
        py::arg("sm_count_target") = 0,
        "Native high-K kernel-only op: unnormalized irfft output + cuBLASLt skip GEMM + spectral add + optional bias/GELU (CUDA)");
    m.def(
        "pruned_irfft_width_skip_out",
        &pruned_irfft_width_skip_out,
        py::arg("z_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("apply_gelu") = true,
        py::arg("variant") = 0,
        py::arg("profile_cycles") = torch::Tensor(),
        "Native inverse stage: pruned width inverse FFT from compact Z + skip add + optional GELU, with optional phase profiling (CUDA)");
    m.def(
        "highk_rfft2_low_mode_gather_batched_out",
        &highk_rfft2_low_mode_gather_batched_out,
        py::arg("input"),
        py::arg("full_workspace"),
        py::arg("packed_out"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("gather_impl") = 0,
        "Native high-K operator: cuFFT R2C + low-mode gather directly into [P, B, C] layout (CUDA)");
    m.def(
        "highk_rfft2_full_out",
        &highk_rfft2_full_out,
        py::arg("input"),
        py::arg("full_workspace"),
        "Native high-K operator: cuFFT R2C only into preallocated full spectrum workspace (CUDA)");
    m.def(
        "highk_rfft2_low_mode_store_callback_out",
        &highk_rfft2_low_mode_store_callback_out,
        py::arg("input"),
        py::arg("full_workspace"),
        py::arg("packed_out"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental exact cuFFT R2C store callback that writes retained modes directly into [P, B, C] layout (CUDA)");
    m.def(
        "rfft2_mode_major_bs1_out",
        &rfft2_mode_major_bs1_out,
        py::arg("input"),
        py::arg("mode_major_workspace"),
        "Experimental B=1 cuFFT R2C into [H*(W/2+1), 1, C] mode-major workspace (CUDA)");
    m.def(
        "gather_mode_major_low_modes_bs1_out",
        &gather_mode_major_low_modes_bs1_out,
        py::arg("mode_major_workspace"),
        py::arg("packed_out"),
        py::arg("height"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental B=1 pitched-copy gather from a mode-major full spectrum into [P, 1, C] (CUDA)");
    m.def(
        "highk_separable_rfft2_low_mode_gather_batched_out",
        &highk_separable_rfft2_low_mode_gather_batched_out,
        py::arg("input"),
        py::arg("row_workspace"),
        py::arg("height_workspace"),
        py::arg("packed_out"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental exact separable high-K frontend: width R2C + pruned height C2C + low-mode pack (CUDA)");
    m.def(
        "highk_separable_rfft2_low_mode_gather_batched_tiled_out",
        &highk_separable_rfft2_low_mode_gather_batched_tiled_out,
        py::arg("input"),
        py::arg("row_workspace"),
        py::arg("height_workspace"),
        py::arg("packed_out"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental separable frontend with a coalesced shared-memory width-column transpose (CUDA)");
    m.def(
        "highk_separable_rfft2_low_mode_mode_major_out",
        &highk_separable_rfft2_low_mode_mode_major_out,
        py::arg("input"),
        py::arg("row_workspace"),
        py::arg("height_workspace"),
        py::arg("packed_out"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental separable frontend with mode-major height-FFT output and contiguous top/bottom copies (CUDA)");
    m.def(
        "highk_gather_from_full_out",
        &highk_gather_from_full_out,
        py::arg("full_workspace"),
        py::arg("packed_out"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("gather_impl") = 0,
        "Native high-K operator: gather low modes from an existing full spectrum workspace into [P, B, C] layout (CUDA)");
    m.def(
        "highk_scatter_low_modes_batched_to_full_out",
        &highk_scatter_low_modes_batched_to_full_out,
        py::arg("y_modes"),
        py::arg("full_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("scatter_impl") = 0,
        "Native high-K operator: scatter low modes back into full irfft workspace (CUDA)");
    m.def(
        "zero_non_low_modes_out",
        &zero_non_low_modes_out,
        py::arg("full_workspace"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental exact inverse-workspace reset that clears only the complement of the retained low-mode region (CUDA)");
    m.def(
        "highk_scatter_irfft2_out",
        &highk_scatter_irfft2_out,
        py::arg("y_modes"),
        py::arg("full_workspace"),
        py::arg("output"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("scatter_impl") = 0,
        "Native high-K operator: scatter low modes back into full irfft workspace and run cuFFT C2R into preallocated output (CUDA)");
    m.def(
        "highk_scatter_irfft2_cb_out",
        &highk_scatter_irfft2_cb_out,
        py::arg("y_modes_cb"),
        py::arg("full_workspace"),
        py::arg("output"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Native high-K operator: scatter [P, C, B] low modes into full irfft workspace and run cuFFT C2R (CUDA)");
    m.def(
        "highk_irfft2_from_full_out",
        &highk_irfft2_from_full_out,
        py::arg("full_workspace"),
        py::arg("output"),
        "Native high-K operator: cuFFT C2R only from a preallocated full spectrum workspace into preallocated output (CUDA)");
    m.def(
        "irfft2_mode_major_bs1_out",
        &irfft2_mode_major_bs1_out,
        py::arg("mode_major_workspace"),
        py::arg("output"),
        "Experimental B=1 cuFFT C2R from [H*(W/2+1), 1, C] mode-major workspace (CUDA)");
    m.def(
        "scatter_mode_major_low_modes_bs1_out",
        &scatter_mode_major_low_modes_bs1_out,
        py::arg("packed_modes"),
        py::arg("mode_major_workspace"),
        py::arg("height"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental B=1 zero-fill plus pitched-copy scatter into a mode-major inverse workspace (CUDA)");
    m.def(
        "irfft2_mode_major_bs1_skip_bias_out",
        &irfft2_mode_major_bs1_skip_bias_out,
        py::arg("mode_major_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = 0,
        "Experimental B=1 mode-major cuFFT C2R fused with exact scale + skip + bias + GELU tail (CUDA)");
    m.def(
        "pruned_height_cufft_width_skip_bias_out",
        &pruned_height_cufft_width_skip_bias_out,
        py::arg("y_modes"),
        py::arg("z_workspace"),
        py::arg("width_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("pruned_height_variant") = 0,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = 0,
        "Exact pruned-height inverse followed by pitched-copy cuFFT width C2R and fused skip/bias/GELU tail (CUDA)");
    m.def(
        "highk_separable_irfft2_from_modes_out",
        &highk_separable_irfft2_from_modes_out,
        py::arg("y_modes"),
        py::arg("height_workspace"),
        py::arg("width_workspace"),
        py::arg("output"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Experimental exact separable high-K inverse: pruned height C2C inverse + width C2R (CUDA)");
    m.def(
        "highk_separable_irfft2_skip_out",
        &highk_separable_irfft2_skip_out,
        py::arg("y_modes"),
        py::arg("height_workspace"),
        py::arg("width_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Experimental exact separable high-K inverse fused with scale + skip add + optional GELU tail (CUDA)");
    m.def(
        "highk_separable_irfft2_skip_bias_out",
        &highk_separable_irfft2_skip_bias_out,
        py::arg("y_modes"),
        py::arg("height_workspace"),
        py::arg("width_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Experimental exact separable high-K inverse fused with scale + skip add + bias + optional GELU tail (CUDA)");
    m.def(
        "highk_add_skip_gelu_out",
        &highk_add_skip_gelu_out,
        py::arg("output"),
        py::arg("skip_out"),
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Native high-K operator: in-place add skip output and optional GELU on an already scaled irfft result (CUDA)");
    m.def(
        "highk_add_skip_bias_gelu_out",
        &highk_add_skip_bias_gelu_out,
        py::arg("output"),
        py::arg("skip_out"),
        py::arg("skip_bias"),
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Native high-K operator: in-place add skip output, fused per-channel bias, and optional GELU on an already scaled irfft result (CUDA)");
    m.def(
        "highk_scatter_irfft2_skip_out",
        &highk_scatter_irfft2_skip_out,
        py::arg("y_modes"),
        py::arg("full_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("scatter_impl") = 0,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Native high-K operator: scatter low modes, run cuFFT C2R, then fuse normalization + skip add + optional GELU into output (CUDA)");
    m.def(
        "highk_scatter_irfft2_skip_bias_out",
        &highk_scatter_irfft2_skip_bias_out,
        py::arg("y_modes"),
        py::arg("full_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("scatter_impl") = 0,
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Native high-K operator: scatter low modes, run cuFFT C2R, then fuse normalization + skip add + per-channel bias + optional GELU into output (CUDA)");
    m.def(
        "highk_scatter_irfft2_inplace_skip_bias_out",
        &highk_scatter_irfft2_inplace_skip_bias_out,
        py::arg("y_modes"),
        py::arg("full_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("apply_gelu") = true,
        "Experimental exact inverse: zero/scatter low modes, run in-place cuFFT C2R in the complex workspace, then fuse pitched normalization + skip + bias + GELU into contiguous output (CUDA)");
    m.def(
        "highk_scatter_irfft2_skip_bias_callback_out",
        &highk_scatter_irfft2_skip_bias_callback_out,
        py::arg("y_modes"),
        py::arg("full_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("scatter_impl") = 0,
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        "Experimental native high-K operator: scatter low modes and fuse normalization + skip + bias + exact GELU into the cuFFT C2R store callback (CUDA)");
    m.def(
        "highk_irfft2_skip_bias_from_full_out",
        &highk_irfft2_skip_bias_from_full_out,
        py::arg("full_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Experimental native high-K operator: cuFFT C2R from an already populated inverse workspace followed by the fused skip/bias/GELU tail (CUDA)");
    m.def(
        "highk_irfft2_skip_bias_from_full_load_mask_out",
        &highk_irfft2_skip_bias_from_full_load_mask_out,
        py::arg("full_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("skip_bias"),
        py::arg("modes1"),
        py::arg("modes2"),
        py::arg("has_skip_bias") = true,
        py::arg("apply_gelu") = true,
        py::arg("tail_epilogue_impl") = -1,
        "Experimental exact C2R path whose LTO load callback masks all non-retained modes, eliminating inverse-workspace zeroing before the fused spatial tail (CUDA)");
    m.def(
        "highk_direct_idft2_skip_out",
        &highk_direct_idft2_skip_out,
        py::arg("y_modes"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("z_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("apply_gelu") = true,
        "Native high-K operator: direct low-mode iDFT over y_modes, then fuse skip add + optional GELU into output (CUDA)");
    m.def(
        "highk_pruned_inverse_fft_skip_out",
        &highk_pruned_inverse_fft_skip_out,
        py::arg("y_modes"),
        py::arg("inv_h"),
        py::arg("z_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("apply_gelu") = true,
        py::arg("pruned_ifft_height_variant") = 0,
        "Native high-K operator template: height synthesis to compact Z, then shared-memory width inverse FFT + skip add + optional GELU (CUDA)");
    m.def(
        "highk_pruned_height_direct_width_skip_out",
        &highk_pruned_height_direct_width_skip_out,
        py::arg("y_modes"),
        py::arg("inv_h"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("z_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("apply_gelu") = true,
        "Native high-K operator template: pruned height FFT to compact Z, then direct tiled width inverse + skip add + optional GELU (CUDA)");
    m.def(
        "width_idft_skip_conv_gelu_out",
        &width_idft_skip_conv_gelu_out,
        py::arg("z_workspace"),
        py::arg("inv_w_real"),
        py::arg("inv_w_imag"),
        py::arg("input"),
        py::arg("skip_weight"),
        py::arg("skip_bias"),
        py::arg("output"),
        py::arg("apply_gelu") = true,
        py::arg("has_bias") = true,
        py::arg("variant") = 0,
        "Native width-side reconstructed tail: compact Z + tiled width inverse + skip conv + optional GELU (CUDA)");
    m.def(
        "highk_split_quad_pruned_inverse_fft_skip_out",
        &highk_split_quad_pruned_inverse_fft_skip_out,
        py::arg("y_modes"),
        py::arg("z_workspace"),
        py::arg("skip_out"),
        py::arg("output"),
        py::arg("apply_gelu") = true,
        "Experimental native split-quad pruned inverse family: parity split + half-size pruned FFT butterflies + skip add + optional GELU (CUDA)");
    m.def(
        "query_highk_gather_kernel_resources",
        &query_highk_gather_kernel_resources_cuda,
        py::arg("gather_impl"),
        py::arg("channels"),
        py::arg("modes2"),
        "Query theoretical runtime-API resource and occupancy data for the resolved high-k gather kernel.");
    m.def(
        "query_highk_scatter_kernel_resources",
        &query_highk_scatter_kernel_resources_cuda,
        py::arg("scatter_impl"),
        py::arg("batch"),
        py::arg("channels"),
        py::arg("height"),
        py::arg("width_half"),
        py::arg("modes1"),
        py::arg("modes2"),
        "Query theoretical runtime-API resource and occupancy data for the resolved high-k scatter kernel.");
    m.def(
        "query_highk_tail_kernel_resources",
        &query_highk_tail_kernel_resources_cuda,
        py::arg("has_bias"),
        py::arg("width"),
        py::arg("tail_epilogue_impl"),
        py::arg("rowvec_eligible") = true,
        py::arg("vec4_eligible") = true,
        "Query theoretical runtime-API resource and occupancy data for the resolved high-k tail epilogue kernel.");
    m.def(
        "query_direct_batched_complex_gemv_bs1_kernel_resources",
        &query_direct_batched_complex_gemv_bs1_kernel_resources_cuda,
        py::arg("in_channels"),
        py::arg("out_channels"),
        "Query theoretical runtime-API resource and occupancy data for the resolved batch-size-1 complex GEMV kernel.");
}
