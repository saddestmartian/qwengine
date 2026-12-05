#pragma once

// RAM/mmap-backed Per-Layer N-gram Embedding (PLE) row store for Qwen4-35B-A3B.
//
// In RadixArk/Qwen4-35B-A3B-NVFP4, the 160,003,584 x 128 FP8-E4M3 n-gram table is split across
// 128 contiguous shards (`shard_0` .. `shard_127`, each 1,250,028 rows x 128 B = 160 MB, total
// 20.48 GB) with a single FP32 `weight_scale`. Each shard's backing safetensors file is mmap'd
// read-only so the Linux page cache serves lookups directly from system RAM with zero offline
// conversion and zero extra copies.
//
// Hashing (Qwen4MoeTextNGramEmbedding): for token x_t with history
//   h1 = x_{t-1},  h2 = (x_{t-1} == eos) ? eos : x_{t-2}
// (positions before sequence start read as eos):
//   mixed2 = x_t*m0 ^ h1*m1,  mixed3 = mixed2 ^ h2*m2
//   row[h] = mixed2 % size[h] + offset[h]   for heads 0..7   (bigrams)
//   row[h] = mixed3 % size[h] + offset[h]   for heads 8..15  (trigrams)

#include "core/model_dims.h"
#include "core/safetensors.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <thread>
#include <utility>
#include <vector>

namespace qwengine::io {

inline constexpr int kNgramHeads         = dims::kPleHeads;     // 16
inline constexpr int kNgramHeadsPerOrder = 8;
inline constexpr int kNgramRowBytes      = dims::kPleRowBytes;  // 128 B (FP8 E4M3)
inline constexpr int kNgramShards        = 128;

struct PleParams {
    std::int64_t multipliers[3]             = {};
    std::int64_t head_sizes[kNgramHeads]    = {};
    std::int64_t head_offsets[kNgramHeads]  = {};
    std::int32_t eos                        = dims::kEosToken;
    float weight_scale                      = 1.0f;
    std::uint64_t shard_rows                = 0;
    std::uint64_t total_rows                = 0;
};

struct NgramHistory {
    std::int32_t prev1 = dims::kEosToken;  // x_{t-1}
    std::int32_t prev2 = dims::kEosToken;  // x_{t-2}

    static NgramHistory start(std::int32_t eos = dims::kEosToken) { return NgramHistory{eos, eos}; }
    [[nodiscard]] NgramHistory advanced(const std::int32_t* tokens, int n,
                                        std::int32_t eos = dims::kEosToken) const;
};

// Computes global row ids out[T][16] for tokens[0..T) following `history`.
void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out);

class PleStore {
public:
    explicit PleStore(const SafetensorsModel& model, std::int32_t eos = dims::kEosToken);
    ~PleStore();

    PleStore(const PleStore&)            = delete;
    PleStore& operator=(const PleStore&) = delete;

    [[nodiscard]] const PleParams& params() const noexcept { return params_; }
    [[nodiscard]] float weight_scale() const noexcept { return params_.weight_scale; }
    [[nodiscard]] std::uint64_t table_bytes() const noexcept {
        return params_.total_rows * kNgramRowBytes;
    }
    [[nodiscard]] std::uint64_t lookups() const noexcept { return lookups_; }

    // Gathers raw FP8 E4M3 rows [T][16][128] into `staging` (T * 2048 bytes, 16-byte aligned).
    void gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                       std::uint8_t* staging);

private:
    struct MappedFile {
        void* addr         = nullptr;
        std::size_t length = 0;
    };

    // Copies every shard into one anonymous buffer (8 reader threads) and drops their page cache.
    void load_resident(const std::vector<std::pair<const SafetensorsFile*, std::uint64_t>>& sources);

    // qwengine-fast: under WSL the host trims the VM's working set, and a trimmed table page costs
    // a soft fault (~7 us) on the next lookup. This thread touches every page of the resident table
    // once per period so it stays in the working set. On by default under WSL (1000 ms);
    // QWENGINE_PLE_WARM_MS overrides (0 = off).
    void warm_loop(const std::uint8_t* base, std::size_t bytes, int period_ms);

    PleParams params_{};
    std::atomic<bool> warm_stop_{false};
    std::thread warm_;
    std::vector<MappedFile> mappings_;
    std::vector<const std::uint8_t*> shard_base_;  // [128] pointers into mmap'd files
    std::uint64_t lookups_ = 0;
};

}  // namespace qwengine::io
