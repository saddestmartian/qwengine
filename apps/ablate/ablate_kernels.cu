#include "ablate_kernels.h"

#include "core/device.h"

#include <cmath>

namespace qwengine::ablate {
namespace {

__global__ void bf16_to_f32_rows_kernel(const __nv_bfloat16* __restrict__ src,
                                        float* __restrict__ dst, int32_t rows, int32_t cols,
                                        const float* __restrict__ gate_logits,
                                        int32_t gate_stride) {
    const std::size_t total = std::size_t(rows) * std::size_t(cols);
    const std::size_t idx =
        std::size_t(blockIdx.x) * std::size_t(blockDim.x) + std::size_t(threadIdx.x);
    const std::size_t stride = std::size_t(gridDim.x) * std::size_t(blockDim.x);
    for (std::size_t i = idx; i < total; i += stride) {
        float v = __bfloat162float(src[i]);
        if (gate_logits != nullptr) {
            const int32_t r = int32_t(i / std::size_t(cols));
            const float g   = gate_logits[std::size_t(r) * std::size_t(gate_stride)];
            v *= 1.0f / (1.0f + expf(-g));
        }
        dst[i] = v;
    }
}

__global__ void bf16_sub_f32_to_bf16_kernel(const __nv_bfloat16* __restrict__ orig,
                                            const float* __restrict__ delta, float scale,
                                            __nv_bfloat16* __restrict__ out, std::size_t n) {
    const std::size_t idx =
        std::size_t(blockIdx.x) * std::size_t(blockDim.x) + std::size_t(threadIdx.x);
    const std::size_t stride = std::size_t(gridDim.x) * std::size_t(blockDim.x);
    for (std::size_t i = idx; i < n; i += stride) {
        const float v = __bfloat162float(orig[i]) - scale * delta[i];
        out[i]        = __float2bfloat16(v);
    }
}

__global__ void scale_f32_kernel(float* __restrict__ data, float scale, std::size_t n) {
    const std::size_t idx =
        std::size_t(blockIdx.x) * std::size_t(blockDim.x) + std::size_t(threadIdx.x);
    const std::size_t stride = std::size_t(gridDim.x) * std::size_t(blockDim.x);
    for (std::size_t i = idx; i < n; i += stride) data[i] *= scale;
}

__global__ void fill_f32_kernel(float* __restrict__ data, float val, std::size_t n) {
    const std::size_t idx =
        std::size_t(blockIdx.x) * std::size_t(blockDim.x) + std::size_t(threadIdx.x);
    const std::size_t stride = std::size_t(gridDim.x) * std::size_t(blockDim.x);
    for (std::size_t i = idx; i < n; i += stride) data[i] = val;
}

inline int grid_for(std::size_t n) {
    const std::size_t blocks = (n + 255) / 256;
    return int(blocks > 4096 ? 4096 : (blocks == 0 ? 1 : blocks));
}

}  // namespace

void bf16_to_f32_rows(const __nv_bfloat16* src, float* dst, int32_t rows, int32_t cols,
                      const float* gate_logits, int32_t gate_stride, cudaStream_t stream) {
    const std::size_t total = std::size_t(rows) * std::size_t(cols);
    if (total == 0) return;
    bf16_to_f32_rows_kernel<<<grid_for(total), 256, 0, stream>>>(
        src, dst, rows, cols, gate_logits, gate_stride);
    CUDA_CHECK(cudaGetLastError());
}

void bf16_sub_f32_to_bf16(const __nv_bfloat16* orig, const float* delta, float scale,
                          __nv_bfloat16* out, std::size_t n, cudaStream_t stream) {
    if (n == 0) return;
    bf16_sub_f32_to_bf16_kernel<<<grid_for(n), 256, 0, stream>>>(orig, delta, scale, out, n);
    CUDA_CHECK(cudaGetLastError());
}

void scale_f32_inplace(float* data, float scale, std::size_t n, cudaStream_t stream) {
    if (n == 0) return;
    scale_f32_kernel<<<grid_for(n), 256, 0, stream>>>(data, scale, n);
    CUDA_CHECK(cudaGetLastError());
}

void fill_f32(float* data, float val, std::size_t n, cudaStream_t stream) {
    if (n == 0) return;
    fill_f32_kernel<<<grid_for(n), 256, 0, stream>>>(data, val, n);
    CUDA_CHECK(cudaGetLastError());
}

}  // namespace qwengine::ablate
