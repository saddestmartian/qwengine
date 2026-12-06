#include "model/state.h"

#include "core/device.h"
#include "core/model_dims.h"

#include <algorithm>
#include <limits>
#include <stdexcept>

namespace qwengine::model {
namespace {

constexpr std::size_t kAlign = 256;
constexpr std::size_t align_up(std::size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }

int32_t round_capacity(int32_t tokens) {
  if (tokens <= 0) throw std::invalid_argument("max_context must be positive");
  const int32_t page = kernels::kQsaKvPageTokens;
  if (tokens > std::numeric_limits<int32_t>::max() - (page - 1))
    throw std::invalid_argument("max_context exceeds the page-aligned position range");
  return (tokens + page - 1) / page * page;
}

struct Layout {
  std::size_t gdn_pool = 0, gdn_records = 0, gdn_control = 0;
  int32_t num_qsa = kQsaCaches;
  std::array<std::size_t, kQsaCaches> kv{}, indexer{};
  std::size_t ple = 0, dflash_ring = 0, dflash_ring_bytes = 0, total = 0;
  std::size_t dmtp_ring = 0, dmtp_ring_bytes = 0, dmtp_full_k = 0, dmtp_full_v = 0, dmtp_full_bytes = 0;
  std::size_t dmtp_full_scales = 0, dmtp_full_scale_bytes = 0;
  std::size_t gdn_pool_bytes = 0, kv_bytes = 0, indexer_bytes = 0;
};

Layout layout(const StateOptions& o) {
  const int32_t cap = round_capacity(o.max_context);
  Layout l;
  l.num_qsa = o.has_mtp ? kQsaCaches : kMtpCache;
  std::size_t off = 0;
  l.gdn_pool_bytes = kernels::gdn_state_pool_bytes(1);
  l.gdn_pool = off;    off = align_up(off + l.gdn_pool_bytes);
  l.gdn_records = off; off = align_up(off + kernels::gdn_records_bytes());
  l.gdn_control = off; off = align_up(off + sizeof(kernels::GdnStepControl));
  l.kv_bytes = kernels::qsa_kv_layer_bytes(o.kv_format, cap);
  l.indexer_bytes = kernels::indexer_state_bytes(cap);
  for (int i = 0; i < l.num_qsa; ++i) {
    l.kv[std::size_t(i)] = off;      off = align_up(off + l.kv_bytes);
    l.indexer[std::size_t(i)] = off; off = align_up(off + l.indexer_bytes);
  }
  l.ple = off; off = align_up(off + std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2);
  if (o.has_dflash) {
    const std::size_t layer_kv_bytes =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim * sizeof(__nv_bfloat16);
    l.dflash_ring = off;
    l.dflash_ring_bytes = std::size_t(kernels::kDflashLayers) * 2 * layer_kv_bytes;
    off = align_up(off + l.dflash_ring_bytes);
  }
  if (o.has_dmtp) {
    constexpr std::size_t row = std::size_t(kernels::kDmtpKvDim) * sizeof(__nv_bfloat16);  // 1 KiB
    l.dmtp_ring = off;
    l.dmtp_ring_bytes = std::size_t(kernels::kDmtpLayers - 1) * 2 * kernels::kDmtpRing * row;
    off = align_up(off + l.dmtp_ring_bytes);
    // Position-addressed full-attention planes last, so position_regions stays in address order.
    // FP8: one E4M3 byte per element, plus FP32 scales [cap][4] (k0 k1 v0 v1).
    l.dmtp_full_bytes = std::size_t(cap) * (o.dmtp_fp8 ? std::size_t(kernels::kDmtpKvDim) : row);
    l.dmtp_full_k = off; off = align_up(off + l.dmtp_full_bytes);
    l.dmtp_full_v = off; off = align_up(off + l.dmtp_full_bytes);
    if (o.dmtp_fp8) {
      l.dmtp_full_scale_bytes = std::size_t(cap) * 4 * sizeof(float);
      l.dmtp_full_scales = off; off = align_up(off + l.dmtp_full_scale_bytes);
    }
  }
  l.total = off;
  return l;
}

}  // namespace

std::size_t ModelState::device_bytes(const StateOptions& options) { return layout(options).total; }

std::vector<PositionRegion> ModelState::position_regions(const StateOptions& options) {
  const Layout l = layout(options);
  const int32_t cap = round_capacity(options.max_context);
  const auto planes = kernels::qsa_kv_planes(options.kv_format, cap);
  std::vector<PositionRegion> regions;
  for (int i = 0; i < l.num_qsa; ++i) {
    for (const auto& p : planes)
      if (p.bytes) regions.push_back({l.kv[std::size_t(i)] + p.offset, p.bytes, p.bytes / std::size_t(cap)});
    // Block keys: one 128-wide bf16 row per 4 tokens, after the 16-entry raw-key ring.
    const std::size_t keys = std::size_t(cap / 4) * 128 * 2;
    regions.push_back({l.indexer[std::size_t(i)] + align_up(16 * 128 * 2), keys, keys / std::size_t(cap)});
  }
  if (options.has_dmtp) {
    const std::size_t per_token = l.dmtp_full_bytes / std::size_t(cap);
    regions.push_back({l.dmtp_full_k, l.dmtp_full_bytes, per_token});
    regions.push_back({l.dmtp_full_v, l.dmtp_full_bytes, per_token});
    if (options.dmtp_fp8) regions.push_back({l.dmtp_full_scales, l.dmtp_full_scale_bytes, 4 * sizeof(float)});
  }
  return regions;
}

ModelState::ModelState(const StateOptions& options, void* memory)
    : options_(options), capacity_(round_capacity(options.max_context)) {
  const Layout l = layout(options);
  bytes_ = l.total;
  if (memory) {
    base_ = static_cast<unsigned char*>(memory);
  } else {
    buffer_ = DeviceBuffer(l.total);
    buffer_.fill(0);
    base_ = static_cast<unsigned char*>(buffer_.p);
  }
  auto* base = base_;
  gdn_pool_bytes_ = l.gdn_pool_bytes;
  gdn_pool_ = kernels::gdn_state_pool_bind(base + l.gdn_pool, l.gdn_pool_bytes, 1);
  gdn_records_ = kernels::gdn_records_bind(base + l.gdn_records, kernels::gdn_records_bytes());
  gdn_control_ = reinterpret_cast<kernels::GdnStepControl*>(base + l.gdn_control);
  num_qsa_caches_ = l.num_qsa;
  for (int i = 0; i < l.num_qsa; ++i) {
    QsaLayerState& q = qsa_[std::size_t(i)];
    q.kv = kernels::qsa_kv_cache_view(options.kv_format, base + l.kv[std::size_t(i)], capacity_);
    auto* ix = base + l.indexer[std::size_t(i)];
    q.ring = reinterpret_cast<__nv_bfloat16*>(ix);
    q.block_keys = reinterpret_cast<__nv_bfloat16*>(ix + align_up(16 * 128 * 2));
    if (align_up(16 * 128 * 2) + std::size_t(capacity_ / 4) * 128 * 2 > l.indexer_bytes)
      throw std::logic_error("indexer state layout does not fit indexer_state_bytes");
  }
  ple_state_ = reinterpret_cast<__nv_bfloat16*>(base + l.ple);
  if (options.has_dflash) {
    dflash_ring_base_ = base + l.dflash_ring;
    dflash_ring_bytes_ = l.dflash_ring_bytes;
    const std::size_t elems =
        std::size_t(kernels::kDflashRingCapacity) * kernels::kDflashKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dflash_ring_base_);
    for (int i = 0; i < kernels::kDflashLayers; ++i) {
      dflash_k_[std::size_t(i)] = p;
      p += elems;
      dflash_v_[std::size_t(i)] = p;
      p += elems;
    }
  }
  if (options.has_dmtp) {
    dmtp_ring_base_ = base + l.dmtp_ring;
    dmtp_ring_bytes_ = l.dmtp_ring_bytes;
    const std::size_t elems = std::size_t(kernels::kDmtpRing) * kernels::kDmtpKvDim;
    auto* p = reinterpret_cast<__nv_bfloat16*>(dmtp_ring_base_);
    for (int i = 0; i + 1 < kernels::kDmtpLayers; ++i) {
      dmtp_k_[std::size_t(i)] = p;
      p += elems;
      dmtp_v_[std::size_t(i)] = p;
      p += elems;
    }
    dmtp_k_[kernels::kDmtpLayers - 1] = reinterpret_cast<__nv_bfloat16*>(base + l.dmtp_full_k);
    dmtp_v_[kernels::kDmtpLayers - 1] = reinterpret_cast<__nv_bfloat16*>(base + l.dmtp_full_v);
    if (options.dmtp_fp8) dmtp_full_scales_ = reinterpret_cast<float*>(base + l.dmtp_full_scales);
  }
}

void ModelState::reset(cudaStream_t stream) {
  std::size_t at = 0;
  for (const PositionRegion& r : position_regions(options_)) {
    if (r.offset > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, r.offset - at, stream));
    at = std::max(at, r.offset + r.bytes);
  }
  if (bytes_ > at) CUDA_CHECK(cudaMemsetAsync(base_ + at, 0, bytes_ - at, stream));
  const kernels::GdnStepControl control{0, 0, 0, 0};
  CUDA_CHECK(cudaMemcpyAsync(gdn_control_, &control, sizeof(control), cudaMemcpyHostToDevice, stream));
  CUDA_CHECK(cudaStreamSynchronize(stream));
}

float* ModelState::gdn_recurrent(int32_t gdn_layer) const {
  return kernels::gdn_recurrent_state(gdn_pool_, 0, gdn_layer);
}

__nv_bfloat16* ModelState::gdn_conv(int32_t gdn_layer) const {
  return kernels::gdn_conv_state(gdn_pool_, 0, gdn_layer);
}

std::vector<ModelState::Region> ModelState::snapshot_regions() const {
  std::vector<Region> r;
  r.reserve(std::size_t(3 + num_qsa_caches_ + (options_.has_dflash ? 1 : 0)));
  r.push_back({gdn_pool_.recurrent, kernels::gdn_state_slot_recurrent_bytes()});
  r.push_back({gdn_pool_.conv, kernels::gdn_state_slot_conv_bytes()});
  r.push_back({ple_state_, std::size_t(dims::kPleConvState) * dims::kStreamHidden * 2});
  for (int i = 0; i < num_qsa_caches_; ++i) {
    r.push_back({qsa_[std::size_t(i)].ring, 16 * 128 * 2});
  }
  if (options_.has_dflash && dflash_ring_bytes_ > 0) {
    r.push_back({dflash_ring_base_, dflash_ring_bytes_});
  }
  if (options_.has_dmtp && dmtp_ring_bytes_ > 0) {
    r.push_back({dmtp_ring_base_, dmtp_ring_bytes_});
  }
  return r;
}

}  // namespace qwengine::model
