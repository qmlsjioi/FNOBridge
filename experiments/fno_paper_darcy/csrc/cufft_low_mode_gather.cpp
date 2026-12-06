#include <torch/extension.h>

torch::Tensor rfft2_low_mode_gather_cuda(torch::Tensor input, int64_t modes1, int64_t modes2);
torch::Tensor rfft2_low_mode_gather_batched_cuda(torch::Tensor input, int64_t modes1, int64_t modes2);
void rfft2_low_mode_gather_batched_mul_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_out,
    int64_t modes1,
    int64_t modes2);
void rfft2_low_mode_gather_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int64_t modes1,
    int64_t modes2);
void rfft2_low_mode_gather_batched_out_cuda(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int64_t modes1,
    int64_t modes2);

torch::Tensor rfft2_low_mode_gather(torch::Tensor input, int64_t modes1, int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "rfft2_low_mode_gather: input must be CUDA.");
    return rfft2_low_mode_gather_cuda(input, modes1, modes2);
}

torch::Tensor rfft2_low_mode_gather_batched(torch::Tensor input, int64_t modes1, int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "rfft2_low_mode_gather_batched: input must be CUDA.");
    return rfft2_low_mode_gather_batched_cuda(input, modes1, modes2);
}

torch::Tensor rfft2_low_mode_gather_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int64_t modes1,
    int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "rfft2_low_mode_gather_out: input must be CUDA.");
    TORCH_CHECK(full_workspace.is_cuda(), "rfft2_low_mode_gather_out: full_workspace must be CUDA.");
    TORCH_CHECK(packed_out.is_cuda(), "rfft2_low_mode_gather_out: packed_out must be CUDA.");
    rfft2_low_mode_gather_out_cuda(input, full_workspace, packed_out, modes1, modes2);
    return packed_out;
}

torch::Tensor rfft2_low_mode_gather_batched_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_out,
    int64_t modes1,
    int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "rfft2_low_mode_gather_batched_out: input must be CUDA.");
    TORCH_CHECK(full_workspace.is_cuda(), "rfft2_low_mode_gather_batched_out: full_workspace must be CUDA.");
    TORCH_CHECK(packed_out.is_cuda(), "rfft2_low_mode_gather_batched_out: packed_out must be CUDA.");
    rfft2_low_mode_gather_batched_out_cuda(input, full_workspace, packed_out, modes1, modes2);
    return packed_out;
}

torch::Tensor rfft2_low_mode_gather_batched_mul_out(
    torch::Tensor input,
    torch::Tensor full_workspace,
    torch::Tensor packed_weight,
    torch::Tensor y_out,
    int64_t modes1,
    int64_t modes2) {
    TORCH_CHECK(input.is_cuda(), "rfft2_low_mode_gather_batched_mul_out: input must be CUDA.");
    TORCH_CHECK(full_workspace.is_cuda(), "rfft2_low_mode_gather_batched_mul_out: full_workspace must be CUDA.");
    TORCH_CHECK(packed_weight.is_cuda(), "rfft2_low_mode_gather_batched_mul_out: packed_weight must be CUDA.");
    TORCH_CHECK(y_out.is_cuda(), "rfft2_low_mode_gather_batched_mul_out: y_out must be CUDA.");
    rfft2_low_mode_gather_batched_mul_out_cuda(input, full_workspace, packed_weight, y_out, modes1, modes2);
    return y_out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("rfft2_low_mode_gather", &rfft2_low_mode_gather, "cuFFT R2C + packed low-mode gather (CUDA)");
    m.def(
        "rfft2_low_mode_gather_batched",
        &rfft2_low_mode_gather_batched,
        "cuFFT R2C + low-mode gather directly into batched BMM layout (CUDA)");
    m.def(
        "rfft2_low_mode_gather_out",
        &rfft2_low_mode_gather_out,
        "cuFFT R2C + packed low-mode gather into preallocated workspaces (CUDA)");
    m.def(
        "rfft2_low_mode_gather_batched_out",
        &rfft2_low_mode_gather_batched_out,
        "cuFFT R2C + low-mode gather into preallocated batched BMM-layout workspace (CUDA)");
    m.def(
        "rfft2_low_mode_gather_batched_mul_out",
        &rfft2_low_mode_gather_batched_mul_out,
        "cuFFT R2C + low-mode gather fused with complex spectral multiply into preallocated output workspace (CUDA)");
}
