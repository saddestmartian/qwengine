// Indexer score + top-512 select: exactness against a CPU oracle and per-kernel timing at depth.
// Includes indexer.cu so the internal kernels can be timed one by one.
#include "kernels/qsa/indexer.cu"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

using namespace qwengine;
using namespace qwengine::kernels;

namespace {

std::uint32_t host_ordered(float v) {
    if (v == 0.0f) v = 0.0f;
    std::uint32_t b;
    std::memcpy(&b, &v, 4);
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}

struct Buffers {
    __nv_bfloat16* keys   = nullptr;
    __nv_bfloat16* q      = nullptr;
    std::int32_t* pos     = nullptr;
    float* scores         = nullptr;
    std::int32_t* sel     = nullptr;
    std::int32_t* counts  = nullptr;
    std::size_t ws_bytes  = 0;
};

// Exact reference: top-512 by (score desc, id asc), emitted ascending.
bool check_select(const std::vector<float>& scores, int ld, const std::vector<int>& pos, int T,
                  int max_blocks, const std::vector<std::int32_t>& sel,
                  const std::vector<std::int32_t>& counts, const char* tag) {
    for (int t = 0; t < T; ++t) {
        const int nb = std::min(max_blocks, (pos[t] + 1) / qsa::kBlock);
        std::vector<int> want;
        if (nb <= qsa::kTopBlocks) {
            for (int i = 0; i < nb; ++i) want.push_back(i);
        } else {
            std::vector<int> ids(nb);
            for (int i = 0; i < nb; ++i) ids[i] = i;
            const float* row = scores.data() + std::size_t(t) * ld;
            std::nth_element(ids.begin(), ids.begin() + qsa::kTopBlocks, ids.end(), [&](int a, int b) {
                const auto ka = host_ordered(row[a]), kb = host_ordered(row[b]);
                return ka != kb ? ka > kb : a < b;
            });
            want.assign(ids.begin(), ids.begin() + qsa::kTopBlocks);
            std::sort(want.begin(), want.end());
        }
        if (counts[t] != static_cast<int>(want.size())) {
            std::printf("FAIL %s token %d: count %d want %zu\n", tag, t, counts[t], want.size());
            return false;
        }
        for (std::size_t i = 0; i < want.size(); ++i) {
            if (sel[std::size_t(t) * qsa::kTopBlocks + i] != want[i]) {
                std::printf("FAIL %s token %d slot %zu: got %d want %d\n", tag, t, i,
                            sel[std::size_t(t) * qsa::kTopBlocks + i], want[i]);
                return false;
            }
        }
    }
    return true;
}

template <class F>
float time_us(F&& launch, int iters) {
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    for (int i = 0; i < 5; ++i) launch();
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i) launch();
    cudaEventRecord(b);
    CUDA_CHECK(cudaEventSynchronize(b));
    float ms = 0;
    cudaEventElapsedTime(&ms, a, b);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
    return 1000.0f * ms / iters;
}

// mode 0: iid normal keys. mode 1: clustered (sink + recent window + a few hot spans score high).
// mode 2: heavy ties (keys quantized so many block scores are equal).
void fill(Buffers& b, int max_blocks, int T, int mode, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<__nv_bfloat16> keys(std::size_t(max_blocks) * qsa::kIdxDim);
    std::vector<float> dir(qsa::kIdxDim);
    for (auto& d : dir) d = nd(rng);
    for (int blk = 0; blk < max_blocks; ++blk) {
        float boost = 0.0f;
        if (mode == 1) {
            if (blk < 8 || blk > max_blocks - 600 || (blk % 9973) < 40) boost = 3.0f;
        }
        // mode 3: hot blocks all in the 128-score chunks one warp of the old select compacted.
        if (mode == 3 && ((blk / 128) % 16) == 0) boost = 3.0f;
        for (int d = 0; d < qsa::kIdxDim; ++d) {
            float v = nd(rng) + boost * dir[d] * 0.3f;
            if (mode == 2) v = std::round(v * 2.0f) / 2.0f;
            keys[std::size_t(blk) * qsa::kIdxDim + d] = __float2bfloat16(v);
        }
    }
    std::vector<__nv_bfloat16> q(std::size_t(T) * qsa::kIdxHeads * qsa::kIdxDim);
    for (std::size_t i = 0; i < q.size(); ++i) {
        float v = nd(rng) + 0.5f * dir[i % qsa::kIdxDim];
        if (mode == 2) v = std::round(v);
        q[i] = __float2bfloat16(v);
    }
    CUDA_CHECK(cudaMemcpy(b.keys, keys.data(), keys.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(b.q, q.data(), q.size() * 2, cudaMemcpyHostToDevice));
}

bool run_case(Buffers& b, int max_blocks, int T, int p0, int mode, bool timing) {
    std::vector<int> pos(T);
    for (int t = 0; t < T; ++t) pos[t] = p0 + t;
    CUDA_CHECK(cudaMemcpy(b.pos, pos.data(), T * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(b.sel, 0xff, std::size_t(T) * qsa::kTopBlocks * 4));
    indexer_score_topk(b.q, b.keys, b.pos, T, max_blocks, b.scores, b.ws_bytes, b.sel, b.counts, nullptr);
    CUDA_CHECK(cudaDeviceSynchronize());
    const int ld = score_ld(max_blocks);
    std::vector<float> scores(std::size_t(T) * ld);
    std::vector<std::int32_t> sel(std::size_t(T) * qsa::kTopBlocks), counts(T);
    CUDA_CHECK(cudaMemcpy(scores.data(), b.scores, scores.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(sel.data(), b.sel, sel.size() * 4, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaMemcpy(counts.data(), b.counts, counts.size() * 4, cudaMemcpyDeviceToHost));
    char tag[96];
    std::snprintf(tag, sizeof tag, "mode%d T=%d p0=%d", mode, T, p0);
    const bool ok = check_select(scores, ld, pos, T, max_blocks, sel, counts, tag);
    if (!timing) return ok;

    const int total_tiles   = (max_blocks + kScoreTileBlocks - 1) / kScoreTileBlocks;
    const int tiles_per_cta = T <= kScoreTokens ? 2 : 8;
    const dim3 sgrid((total_tiles + tiles_per_cta - 1) / tiles_per_cta, (T + kScoreTokens - 1) / kScoreTokens);
    const float us_score = time_us([&] {
        CUDA_CHECK(pdl_launch(indexer_score_kernel, sgrid, dim3(kScoreWarps * 32), 0, nullptr,
                              static_cast<const __nv_bfloat16*>(b.q), static_cast<const __nv_bfloat16*>(b.keys),
                              static_cast<const std::int32_t*>(b.pos), T, max_blocks, tiles_per_cta, b.scores, ld));
    }, 200);
    const float us_select = time_us([&] {
        CUDA_CHECK(pdl_launch(indexer_select_kernel, dim3(T), dim3(kSelectThreads), 0, nullptr,
                              static_cast<const float*>(b.scores), max_blocks, ld,
                              static_cast<const std::int32_t*>(b.pos), b.sel, b.counts));
    }, 200);
    const float us_api = time_us([&] {
        indexer_score_topk(b.q, b.keys, b.pos, T, max_blocks, b.scores, b.ws_bytes, b.sel, b.counts, nullptr);
    }, 200);
    std::printf("%s %-28s nb=%6d score %7.1f us  select %7.1f us  api %7.1f us\n", ok ? "PASS" : "FAIL",
                tag, std::min(max_blocks, (p0 + T) / 4), us_score, us_select, us_api);
    return ok;
}

}  // namespace

int main(int argc, char** argv) {
    const int max_blocks = 266240 / 4;  // served ctx 266240
    const bool timing    = argc < 2 || std::strcmp(argv[1], "--no-timing") != 0;
    Buffers b;
    CUDA_CHECK(cudaMalloc(&b.keys, std::size_t(max_blocks) * qsa::kIdxDim * 2));
    CUDA_CHECK(cudaMalloc(&b.q, std::size_t(16) * qsa::kIdxHeads * qsa::kIdxDim * 2));
    CUDA_CHECK(cudaMalloc(&b.pos, 16 * 4));
    b.ws_bytes = indexer_score_workspace_bytes(16, max_blocks);
    CUDA_CHECK(cudaMalloc(&b.scores, b.ws_bytes));
    CUDA_CHECK(cudaMalloc(&b.sel, std::size_t(16) * qsa::kTopBlocks * 4));
    CUDA_CHECK(cudaMalloc(&b.counts, 16 * 4));
    std::mt19937 rng(7);
    bool ok = true;
    const int depths[] = {1000, 2040, 4096, 16380, 65536, 131072, 196608, 258048, 262136, 262144, 266200};
    for (int mode = 0; mode < 4; ++mode) {
        fill(b, max_blocks, 8, mode, rng);
        for (int T : {8, 1}) {
            for (int p : depths) {
                if (p + T > max_blocks * 4) continue;
                ok &= run_case(b, max_blocks, T, p, mode, timing);
            }
        }
    }
    std::printf(ok ? "ALL PASS\n" : "SOME FAILED\n");
    return ok ? 0 : 1;
}
