#include <torch/extension.h>

#include <ATen/ops/convolution_backward.h>

#include <array>
#include <vector>

torch::Tensor fused_scatter_project_dx_out_cuda(
    torch::Tensor dx_modes,
    torch::Tensor full_spectrum,
    int64_t modes1,
    int64_t modes2,
    int64_t width);

torch::Tensor project_packed_rfft_endpoints_out_cuda(
    torch::Tensor dx_modes,
    torch::Tensor projected_modes,
    int64_t input_modes1,
    int64_t output_modes1,
    int64_t modes2,
    int64_t height,
    int64_t width);

torch::Tensor fused_scatter_project_dx_out(
    torch::Tensor dx_modes,
    torch::Tensor full_spectrum,
    int64_t modes1,
    int64_t modes2,
    int64_t width) {
    TORCH_CHECK(dx_modes.is_cuda(), "dx_modes must be CUDA.");
    TORCH_CHECK(full_spectrum.is_cuda(), "full_spectrum must be CUDA.");
    TORCH_CHECK(dx_modes.scalar_type() == torch::kComplexFloat, "dx_modes must be complex64.");
    TORCH_CHECK(full_spectrum.scalar_type() == torch::kComplexFloat, "full_spectrum must be complex64.");
    TORCH_CHECK(dx_modes.device() == full_spectrum.device(), "dx_modes/full_spectrum device mismatch.");
    TORCH_CHECK(dx_modes.dim() == 3, "dx_modes must have shape [P,B,C].");
    TORCH_CHECK(full_spectrum.dim() == 4, "full_spectrum must have shape [B,C,H,W/2+1].");
    TORCH_CHECK(modes1 > 0 && modes2 > 0 && width > 0, "modes and width must be positive.");

    const int64_t batch = dx_modes.size(1);
    const int64_t channels = dx_modes.size(2);
    const int64_t height = full_spectrum.size(2);
    const int64_t width_half = width / 2 + 1;
    TORCH_CHECK(dx_modes.size(0) == 2 * modes1 * modes2, "packed mode count mismatch.");
    TORCH_CHECK(full_spectrum.size(0) == batch, "batch mismatch.");
    TORCH_CHECK(full_spectrum.size(1) == channels, "channel mismatch.");
    TORCH_CHECK(full_spectrum.size(3) == width_half, "one-sided width mismatch.");
    TORCH_CHECK(2 * modes1 <= height, "top/bottom mode bands overlap.");
    TORCH_CHECK(modes2 <= width_half, "modes2 exceeds one-sided width.");
    return fused_scatter_project_dx_out_cuda(
        dx_modes,
        full_spectrum,
        modes1,
        modes2,
        width);
}

torch::Tensor project_packed_rfft_endpoints_out(
    torch::Tensor dx_modes,
    torch::Tensor projected_modes,
    int64_t input_modes1,
    int64_t output_modes1,
    int64_t modes2,
    int64_t height,
    int64_t width) {
    TORCH_CHECK(dx_modes.is_cuda() && projected_modes.is_cuda(), "packed modes must be CUDA.");
    TORCH_CHECK(
        dx_modes.scalar_type() == torch::kComplexFloat &&
            projected_modes.scalar_type() == torch::kComplexFloat,
        "packed modes must be complex64.");
    TORCH_CHECK(dx_modes.device() == projected_modes.device(), "packed mode device mismatch.");
    TORCH_CHECK(dx_modes.is_contiguous() && projected_modes.is_contiguous(), "packed modes must be contiguous.");
    TORCH_CHECK(dx_modes.dim() == 3 && projected_modes.dim() == 3, "packed modes must be rank 3.");
    TORCH_CHECK(input_modes1 > 0 && output_modes1 > 0 && modes2 > 0, "modes must be positive.");
    TORCH_CHECK(height > 0 && width > 0, "height/width must be positive.");
    TORCH_CHECK(2 * input_modes1 <= height, "input top/bottom bands overlap.");
    TORCH_CHECK(2 * output_modes1 <= height, "output top/bottom bands overlap.");
    TORCH_CHECK(output_modes1 == input_modes1 || output_modes1 == input_modes1 + 1,
                "output_modes1 must equal input_modes1 or input_modes1+1.");
    TORCH_CHECK(modes2 <= width / 2 + 1, "modes2 exceeds one-sided width.");
    TORCH_CHECK(dx_modes.size(0) == 2 * input_modes1 * modes2, "input packed count mismatch.");
    TORCH_CHECK(projected_modes.size(0) == 2 * output_modes1 * modes2,
                "projected packed count mismatch.");
    TORCH_CHECK(dx_modes.size(1) == projected_modes.size(1) &&
                    dx_modes.size(2) == projected_modes.size(2),
                "packed batch/channel mismatch.");
    return project_packed_rfft_endpoints_out_cuda(
        dx_modes,
        projected_modes,
        input_modes1,
        output_modes1,
        modes2,
        height,
        width);
}

void skip_convolution_backward_input_out(
    torch::Tensor grad_output,
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor grad_input) {
    const std::vector<int64_t> bias_sizes{weight.size(0)};
    const std::vector<int64_t> stride{1, 1};
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> dilation{1, 1};
    const std::vector<int64_t> output_padding{0, 0};
    auto gradients = at::convolution_backward(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        false,
        output_padding,
        1,
        std::array<bool, 3>{true, false, false});
    grad_input.copy_(std::get<0>(gradients));
}

void skip_convolution_backward_weight_bias_out(
    torch::Tensor grad_output,
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor grad_weight,
    torch::Tensor grad_bias) {
    const std::vector<int64_t> bias_sizes{weight.size(0)};
    const std::vector<int64_t> stride{1, 1};
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> dilation{1, 1};
    const std::vector<int64_t> output_padding{0, 0};
    auto gradients = at::convolution_backward(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        false,
        output_padding,
        1,
        std::array<bool, 3>{false, true, true});
    grad_weight.copy_(std::get<1>(gradients));
    grad_bias.copy_(std::get<2>(gradients));
}

void skip_convolution_backward_weight_out(
    torch::Tensor grad_output,
    torch::Tensor input,
    torch::Tensor weight,
    torch::Tensor grad_weight) {
    const std::vector<int64_t> bias_sizes{weight.size(0)};
    const std::vector<int64_t> stride{1, 1};
    const std::vector<int64_t> padding{0, 0};
    const std::vector<int64_t> dilation{1, 1};
    const std::vector<int64_t> output_padding{0, 0};
    auto gradients = at::convolution_backward(
        grad_output,
        input,
        weight,
        bias_sizes,
        stride,
        padding,
        dilation,
        false,
        output_padding,
        1,
        std::array<bool, 3>{false, true, false});
    grad_weight.copy_(std::get<1>(gradients));
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, module) {
    module.def(
        "fused_scatter_project_dx_out",
        &fused_scatter_project_dx_out,
        "Fused low-mode dX scatter and RFFT endpoint Hermitian projection (CUDA)");
    module.def(
        "project_packed_rfft_endpoints_out",
        &project_packed_rfft_endpoints_out,
        "Project packed RFFT endpoint modes into a symmetric packed height support (CUDA)");
    module.def(
        "skip_convolution_backward_input_out",
        &skip_convolution_backward_input_out,
        "Static-output 1x1 convolution backward-input through ATen/cuDNN");
    module.def(
        "skip_convolution_backward_weight_bias_out",
        &skip_convolution_backward_weight_bias_out,
        "Static-output 1x1 convolution backward-weight/bias through ATen/cuDNN");
    module.def(
        "skip_convolution_backward_weight_out",
        &skip_convolution_backward_weight_out,
        "Static-output 1x1 convolution backward-weight through ATen/cuDNN");
}
