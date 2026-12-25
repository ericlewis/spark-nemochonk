#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <algorithm>
#include <cstdint>

#include "bounded_radix_topk.cuh"

VLLM_DEFINE_BOUNDED_RADIX_TOPK(512);
VLLM_DEFINE_BOUNDED_RADIX_TOPK(1024);
VLLM_DEFINE_BOUNDED_RADIX_TOPK(2048);

void bounded_radix_topk(
    const torch::Tensor& logits,
    const torch::Tensor& lengths,
    torch::Tensor& output,
    int64_t topk,
    int64_t max_seq_len) {
    TORCH_CHECK(logits.is_cuda(), "logits must be a CUDA tensor");
    TORCH_CHECK(lengths.is_cuda(), "lengths must be a CUDA tensor");
    TORCH_CHECK(output.is_cuda(), "output must be a CUDA tensor");
    TORCH_CHECK(logits.dim() == 2, "logits must be 2D");
    TORCH_CHECK(logits.stride(1) == 1, "logits must have unit inner stride");
    TORCH_CHECK(lengths.scalar_type() == torch::kInt32, "lengths must be int32");
    TORCH_CHECK(lengths.is_contiguous(), "lengths must be contiguous");
    TORCH_CHECK(output.scalar_type() == torch::kInt32, "output must be int32");
    TORCH_CHECK(output.is_contiguous(), "output must be contiguous");
    TORCH_CHECK(topk == 512 || topk == 1024 || topk == 2048,
                "topk must be 512, 1024, or 2048");

    const c10::cuda::CUDAGuard device_guard(logits.device());
    const int64_t num_rows = logits.size(0);
    if (num_rows == 0) {
        return;
    }
    const int64_t stride = logits.stride(0);
    const int64_t clamped = std::min<int64_t>(std::max<int64_t>(max_seq_len, 0), logits.size(1));
    const uint32_t bounded_max_cols = static_cast<uint32_t>(clamped);
    const cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const int32_t* lengths_ptr = lengths.data_ptr<int32_t>();
    int32_t* output_ptr = output.data_ptr<int32_t>();

    if (logits.scalar_type() == torch::kFloat32) {
        const float* input_ptr = logits.data_ptr<float>();
        if (topk == 512) {
            vllm::bounded_radix_topk::launch_bounded_radix_topk<512, float>(
                input_ptr, lengths_ptr, output_ptr, num_rows, stride, bounded_max_cols, stream);
        } else if (topk == 1024) {
            vllm::bounded_radix_topk::launch_bounded_radix_topk<1024, float>(
                input_ptr, lengths_ptr, output_ptr, num_rows, stride, bounded_max_cols, stream);
        } else {
            vllm::bounded_radix_topk::launch_bounded_radix_topk<2048, float>(
                input_ptr, lengths_ptr, output_ptr, num_rows, stride, bounded_max_cols, stream);
        }
    } else if (logits.scalar_type() == torch::kBFloat16) {
        const __nv_bfloat16* input_ptr =
            reinterpret_cast<const __nv_bfloat16*>(logits.data_ptr<at::BFloat16>());
        if (topk == 512) {
            vllm::bounded_radix_topk::launch_bounded_radix_topk<512, __nv_bfloat16>(
                input_ptr, lengths_ptr, output_ptr, num_rows, stride, bounded_max_cols, stream);
        } else if (topk == 1024) {
            vllm::bounded_radix_topk::launch_bounded_radix_topk<1024, __nv_bfloat16>(
                input_ptr, lengths_ptr, output_ptr, num_rows, stride, bounded_max_cols, stream);
        } else {
            vllm::bounded_radix_topk::launch_bounded_radix_topk<2048, __nv_bfloat16>(
                input_ptr, lengths_ptr, output_ptr, num_rows, stride, bounded_max_cols, stream);
        }
    } else {
        TORCH_CHECK(false, "bounded_radix_topk supports float32 and bfloat16 only");
    }
}
