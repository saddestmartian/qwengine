#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace qwengine::ablate {

// Convert BF16 [rows, cols] to FP32 [rows, cols]. If gate_logits != nullptr, multiplies each row r
// by sigmoid(gate_logits[r * gate_stride]).
void bf16_to_f32_rows(const __nv_bfloat16* src, float* dst, int32_t rows, int32_t cols,
                      const float* gate_logits, int32_t gate_stride, cudaStream_t stream);

// Compute out[i] = bf16(float(orig[i]) - scale * delta[i]) for i in [0, n).
void bf16_sub_f32_to_bf16(const __nv_bfloat16* orig, const float* delta, float scale,
                          __nv_bfloat16* out, std::size_t n, cudaStream_t stream);

// Compute data[i] *= scale for i in [0, n).
void scale_f32_inplace(float* data, float scale, std::size_t n, cudaStream_t stream);

// Compute data[i] = val for i in [0, n).
void fill_f32(float* data, float val, std::size_t n, cudaStream_t stream);

}  // namespace qwengine::ablate
