#include "io/ple_store.h"

#include <spdlog/spdlog.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>

namespace qwengine::io {

NgramHistory NgramHistory::advanced(const std::int32_t* tokens, int n, std::int32_t eos) const {
    if (n <= 0) return *this;
    if (n == 1) return NgramHistory{tokens[0], prev1 == eos ? eos : prev1};
    const std::int32_t p1 = tokens[n - 1];
    const std::int32_t p2 = tokens[n - 2];
    return NgramHistory{p1, p2};
}

void ngram_row_ids(const PleParams& p, const std::int32_t* tokens, int T,
                   const NgramHistory& history, std::uint64_t* out) {
    std::int32_t prev1 = history.prev1;
    std::int32_t prev2 = history.prev2;
    const std::int64_t m0 = p.multipliers[0];
    const std::int64_t m1 = p.multipliers[1];
    const std::int64_t m2 = p.multipliers[2];
    for (int t = 0; t < T; ++t) {
        const std::int32_t x0 = tokens[t];
        const std::int32_t h1 = prev1;
        const std::int32_t h2 = (prev1 == p.eos) ? p.eos : prev2;
        const std::int64_t mixed2 = (static_cast<std::int64_t>(x0) * m0) ^
                                    (static_cast<std::int64_t>(h1) * m1);
        const std::int64_t mixed3 = mixed2 ^ (static_cast<std::int64_t>(h2) * m2);
        std::uint64_t* row = out + static_cast<std::size_t>(t) * kNgramHeads;
        for (int h = 0; h < kNgramHeadsPerOrder; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed2 % p.head_sizes[h] + p.head_offsets[h]);
        }
        for (int h = kNgramHeadsPerOrder; h < kNgramHeads; ++h) {
            row[h] = static_cast<std::uint64_t>(mixed3 % p.head_sizes[h] + p.head_offsets[h]);
        }
        prev2 = prev1;
        prev1 = x0;
    }
}

PleStore::PleStore(const SafetensorsModel& model, std::int32_t eos) {
    constexpr const char* kPrefix = "model.language_model.layers.1.ple.ple_embedding.";
    params_.eos = eos;

    auto read_i64 = [&](const std::string& name, std::int64_t* dst, std::size_t count) {
        const auto ref = model.at(name);
        if (ref->dtype != "I64" || ref->bytes != count * sizeof(std::int64_t)) {
            throw std::runtime_error("PleStore: unexpected dtype/size for " + name);
        }
        ref.file->read(*ref.tensor, dst);
    };
    read_i64(std::string(kPrefix) + "layer_multipliers", params_.multipliers, 3);
    read_i64(std::string(kPrefix) + "ngram_heads_vocab_sizes", params_.head_sizes, kNgramHeads);
    read_i64(std::string(kPrefix) + "ngram_heads_offsets", params_.head_offsets, kNgramHeads);

    {
        const std::string ws_name = std::string(kPrefix) + "ngram_embedding.weight_scale";
        const auto ref = model.at(ws_name);
        if (ref->dtype == "F32" && ref->bytes == sizeof(float)) {
            ref.file->read(*ref.tensor, &params_.weight_scale);
        } else if (ref->dtype == "BF16" && ref->bytes == sizeof(std::uint16_t)) {
            std::uint16_t bits = 0;
            ref.file->read(*ref.tensor, &bits);
            const std::uint32_t u = static_cast<std::uint32_t>(bits) << 16;
            std::memcpy(&params_.weight_scale, &u, sizeof(float));
        } else {
            throw std::runtime_error("PleStore: unexpected weight_scale dtype/size (" + ref->dtype +
                                     ")");
        }
    }

    // qwengine-fast: by default copy the whole table into anonymous RAM at load. The mmap path
    // (QWENGINE_PLE_MMAP=1) faults 4 KB pages from disk under MADV_RANDOM whenever the page cache
    // cannot hold the 20.5 GB table next to the expert files, stalling every prefill chunk and
    // decode round on serial major faults.
    const char* mmap_env = std::getenv("QWENGINE_PLE_MMAP");
    const bool resident  = !(mmap_env && mmap_env[0] == '1');
    std::vector<std::pair<const SafetensorsFile*, std::uint64_t>> sources;

    // mmap every unique safetensors shard that holds ngram_embedding.shard_0..127.
    std::unordered_map<const SafetensorsFile*, const std::uint8_t*> file_map;
    shard_base_.resize(kNgramShards, nullptr);
    try {
        for (int s = 0; s < kNgramShards; ++s) {
            const std::string name = std::string(kPrefix) + "ngram_embedding.shard_" +
                                     std::to_string(s) + ".weight";
            const auto ref = model.at(name);
            if (ref->dtype != "F8_E4M3" || ref->shape.size() != 2 ||
                ref->shape[1] != kNgramRowBytes) {
                throw std::runtime_error("PleStore: unexpected shard tensor " + name);
            }
            const auto rows = static_cast<std::uint64_t>(ref->shape[0]);
            if (s == 0) {
                params_.shard_rows = rows;
            } else if (rows != params_.shard_rows) {
                throw std::runtime_error("PleStore: unequal shard row count in " + name);
            }
            if (resident) {
                sources.emplace_back(ref.file, ref->offset);
                continue;
            }
            auto it = file_map.find(ref.file);
            if (it == file_map.end()) {
                const std::size_t len = static_cast<std::size_t>(ref.file->file_size());
                void* addr = ::mmap(nullptr, len, PROT_READ, MAP_SHARED, ref.file->fd(), 0);
                if (addr == MAP_FAILED) {
                    throw std::runtime_error("PleStore: mmap failed for " +
                                             ref.file->path().string());
                }
                ::madvise(addr, len, MADV_RANDOM);
                mappings_.push_back(MappedFile{addr, len});
                it = file_map.emplace(ref.file, static_cast<const std::uint8_t*>(addr)).first;
            }
            shard_base_[std::size_t(s)] = it->second + ref->offset;
        }
    } catch (...) {
        for (const auto& m : mappings_) {
            if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
        }
        mappings_.clear();
        throw;
    }

    params_.total_rows = params_.shard_rows * kNgramShards;
    if (resident) load_resident(sources);
    for (int h = 0; h < kNgramHeads; ++h) {
        if (params_.head_sizes[h] <= 0 || params_.head_offsets[h] < 0 ||
            static_cast<std::uint64_t>(params_.head_offsets[h] + params_.head_sizes[h]) >
                params_.total_rows) {
            throw std::runtime_error("PleStore: head range exceeds total PLE rows");
        }
    }
}

void PleStore::load_resident(
    const std::vector<std::pair<const SafetensorsFile*, std::uint64_t>>& sources) {
    const std::uint64_t shard_bytes = params_.shard_rows * kNgramRowBytes;
    const std::size_t total         = static_cast<std::size_t>(shard_bytes * sources.size());
    void* buf = ::mmap(nullptr, total, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (buf == MAP_FAILED) throw std::runtime_error("PleStore: cannot allocate resident PLE table");
    ::madvise(buf, total, MADV_HUGEPAGE);
    mappings_.push_back(MappedFile{buf, total});
    auto* base = static_cast<std::uint8_t*>(buf);

    std::atomic<std::size_t> next{0};
    std::exception_ptr failure;
    std::mutex failure_mutex;
    auto worker = [&] {
        for (std::size_t s = next++; s < sources.size(); s = next++) {
            try {
                const auto& [file, offset] = sources[s];
                file->read_range(offset, shard_bytes, base + s * shard_bytes);
                ::posix_fadvise(file->fd(), static_cast<off_t>(offset),
                                static_cast<off_t>(shard_bytes), POSIX_FADV_DONTNEED);
            } catch (...) {
                std::lock_guard lock(failure_mutex);
                if (!failure) failure = std::current_exception();
            }
        }
    };
    std::vector<std::thread> threads;
    for (int t = 0; t < 8; ++t) threads.emplace_back(worker);
    for (auto& t : threads) t.join();
    if (failure) std::rethrow_exception(failure);
    for (std::size_t s = 0; s < sources.size(); ++s) shard_base_[s] = base + s * shard_bytes;
    // Default on under WSL (the host trims the VM's working set); off elsewhere.
    int period_ms = 0;
    if (std::ifstream version("/proc/version"); version) {
        std::string line;
        std::getline(version, line);
        if (line.find("microsoft") != std::string::npos || line.find("WSL") != std::string::npos) {
            period_ms = 1000;
        }
    }
    if (const char* e = std::getenv("QWENGINE_PLE_WARM_MS")) period_ms = std::atoi(e);
    if (period_ms > 0) {
        warm_ = std::thread([this, base, total, period_ms] { warm_loop(base, total, period_ms); });
    }
}

void PleStore::warm_loop(const std::uint8_t* base, std::size_t bytes, int period_ms) {
    constexpr std::size_t kPage = 4096;
    bool first = true;
    while (!warm_stop_.load(std::memory_order_relaxed)) {
        const auto t0 = std::chrono::steady_clock::now();
        std::uint8_t sink = 0;
        for (std::size_t off = 0; off < bytes; off += kPage) {
            sink ^= *static_cast<const volatile std::uint8_t*>(base + off);
            if ((off & ((std::size_t(1) << 30) - 1)) == 0 && warm_stop_.load(std::memory_order_relaxed)) return;
        }
        asm volatile("" : : "r"(sink));
        const auto spent = std::chrono::steady_clock::now() - t0;
        if (first) {
            spdlog::info("PleStore: warm sweep of {:.2f} GiB took {:.0f} ms (period {} ms)",
                         double(bytes) / (1 << 30),
                         std::chrono::duration<double, std::milli>(spent).count(), period_ms);
            first = false;
        }
        const auto wait = std::chrono::milliseconds(period_ms) - spent;
        for (auto left = wait; left > std::chrono::milliseconds(0) &&
                               !warm_stop_.load(std::memory_order_relaxed);
             left -= std::chrono::milliseconds(50)) {
            std::this_thread::sleep_for(std::min<std::chrono::steady_clock::duration>(
                left, std::chrono::milliseconds(50)));
        }
    }
}

PleStore::~PleStore() {
    warm_stop_.store(true);
    if (warm_.joinable()) warm_.join();
    for (const auto& m : mappings_) {
        if (m.addr && m.addr != MAP_FAILED) ::munmap(m.addr, m.length);
    }
}

void PleStore::gather_tokens(const std::int32_t* tokens, int T, const NgramHistory& history,
                             std::uint8_t* staging) {
    if (T <= 0) return;
    constexpr int kStackMaxT = 16;
    std::uint64_t stack_ids[kStackMaxT * kNgramHeads];
    const std::uint8_t* stack_ptrs[kStackMaxT * kNgramHeads];
    std::vector<std::uint64_t> heap_ids;
    std::uint64_t* ids = stack_ids;
    const std::size_t n = static_cast<std::size_t>(T) * kNgramHeads;
    if (T > kStackMaxT) {
        heap_ids.resize(n);
        ids = heap_ids.data();
    }
    ngram_row_ids(params_, tokens, T, history, ids);
    const std::uint64_t sr = params_.shard_rows;
    if (T <= kStackMaxT) {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            const std::uint8_t* src =
                shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes;
            stack_ptrs[i] = src;
            __builtin_prefetch(src, 0, 0);
            __builtin_prefetch(src + 64, 0, 0);
        }
        for (std::size_t i = 0; i < n; ++i) {
            std::memcpy(staging + i * kNgramRowBytes, stack_ptrs[i], kNgramRowBytes);
        }
    } else {
        for (std::size_t i = 0; i < n; ++i) {
            const std::uint64_t row = ids[i];
            const std::uint64_t shard = row / sr;
            const std::uint64_t local = row - shard * sr;
            std::memcpy(staging + i * kNgramRowBytes,
                        shard_base_[static_cast<std::size_t>(shard)] + local * kNgramRowBytes,
                        kNgramRowBytes);
        }
    }
    lookups_ += n;
}

}  // namespace qwengine::io
