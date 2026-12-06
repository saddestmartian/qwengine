// qwengine-fast: DMTP training-feature dump. Prefills each token sequence from position 0 and writes,
// for every row, what the drafter is trained on:
//   ids.bin     int32 [N]               the sequence
//   taps.bin    bf16  [N][10240]        the 5 DMTP target taps (ws.dflash_feat after the chunk)
//   hmtp.bin    bf16  [N][2048]         full MTP layer + MTP final mixer; row t reads target row t and
//                                       token t + 1, predicting token t + 2 (last row of a sequence = 0)
//   top_ids.bin int32 [N][20]           target top-20 token ids of row t (predicting token t + 1)
//   top_lg.bin  f32   [N][20]           their logits, descending
//   lse.bin     f32   [N]               log-sum-exp of the full 248,320 logits of row t
//   index.jsonl                         one line per sequence: id, row0, n, prompt_len
// Input: --gen FILE.jsonl from tools/inference-loop/dmtp_finetune/generate.py. The prompt is
// tokenized by the serving frontend (exact ids); the completion is re-encoded from the returned
// text as reasoning + "</think>" + content (+ "<|im_end|>" when it stopped). The server strips
// whitespace at the start of content, so a few tokens per sequence may differ from what was sampled.
//
//   qwengine-dump --model-dir M --dflash-dir D --gen gen.jsonl --out DIR [--max-context 16384]

#include "core/device.h"
#include "core/model_dims.h"
#include "model/runtime.h"
#include "text/frontend.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <nlohmann/json.hpp>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_set>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

constexpr int kTop      = 20;
constexpr int kTapWidth = k::kDmtpTaps * k::kDmtpHidden;  // 10240

struct Out {
    std::ofstream ids, taps, hmtp, top_ids, top_lg, lse, index;
    explicit Out(const std::filesystem::path& dir) {
        std::filesystem::create_directories(dir);
        auto open = [&](std::ofstream& f, const char* name) {
            f.open(dir / name, std::ios::binary | std::ios::app);
            if (!f) throw std::runtime_error(std::string("cannot open ") + name);
        };
        open(ids, "ids.bin");
        open(taps, "taps.bin");
        open(hmtp, "hmtp.bin");
        open(top_ids, "top_ids.bin");
        open(top_lg, "top_lg.bin");
        open(lse, "lse.bin");
        open(index, "index.jsonl");
    }
};

// Top-20 (descending) and log-sum-exp of one logits row.
void row_stats(const float* row, int32_t* ids, float* vals, float* lse) {
    int n = 0;
    float mx = -INFINITY;
    for (int32_t v = 0; v < dims::kVocab; ++v) {
        const float x = row[v];
        mx            = std::max(mx, x);
        if (n < kTop || x > vals[n - 1]) {
            int i = n < kTop ? n++ : kTop - 1;
            while (i > 0 && vals[i - 1] < x) {
                vals[i] = vals[i - 1];
                ids[i]  = ids[i - 1];
                --i;
            }
            vals[i] = x;
            ids[i]  = v;
        }
    }
    double sum = 0.0;
    for (int32_t v = 0; v < dims::kVocab; ++v) sum += std::exp(double(row[v] - mx));
    *lse = mx + float(std::log(sum));
}

void stats_parallel(const float* rows, int32_t n, std::vector<int32_t>& ids, std::vector<float>& vals,
                    std::vector<float>& lse) {
    ids.resize(std::size_t(n) * kTop);
    vals.resize(std::size_t(n) * kTop);
    lse.resize(std::size_t(n));
    const int threads = std::max(1u, std::thread::hardware_concurrency());
    std::vector<std::thread> pool;
    for (int t = 0; t < threads; ++t) {
        pool.emplace_back([&, t] {
            for (int32_t r = t; r < n; r += threads) {
                row_stats(rows + std::size_t(r) * dims::kVocab, ids.data() + std::size_t(r) * kTop,
                          vals.data() + std::size_t(r) * kTop, lse.data() + r);
            }
        });
    }
    for (auto& th : pool) th.join();
}

template <class T>
void write(std::ofstream& f, const T* p, std::size_t count) {
    f.write(reinterpret_cast<const char*>(p), std::streamsize(count * sizeof(T)));
}

std::filesystem::path tokenizer_dir(const std::filesystem::path& model_dir) {
    for (const char* sub : {"tokenizer-compat", "tokenizer"}) {
        if (std::filesystem::exists(model_dir / sub / "tokenizer.json")) return model_dir / sub;
    }
    return model_dir;
}

// Prompt ids (served chat template, defaults) followed by the re-encoded completion.
std::vector<int32_t> sequence_ids(const text::Frontend& fe, const nlohmann::json& rec, int32_t& prompt_len) {
    PromptInput inp;
    inp.messages.push_back({.role = ChatRole::User, .content = rec.at("prompt").get<std::string>()});
    std::vector<int32_t> ids;
    for (auto t : fe.prepare(std::move(inp)).token_ids) ids.push_back(int32_t(t));
    prompt_len = int32_t(ids.size());
    std::string gen = rec.value("reasoning", "");
    const std::string content = rec.value("content", "");
    const bool stopped = rec.value("finish_reason", "") == "stop";
    if (!content.empty() || stopped) gen += "</think>" + content;
    if (stopped) gen += "<|im_end|>";
    for (auto t : fe.tokenize_text(gen)) ids.push_back(int32_t(t));
    return ids;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("dump", std::move(sink)));
        RuntimeOptions opt;
        opt.max_context   = 16384;
        opt.prefill_chunk = 4096;
        opt.logit_rows    = 256;
        std::filesystem::path seqs_path, out_dir;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) opt.model_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) opt.dflash_dir = argv[++i];
            else if (a == "--gen" && i + 1 < argc) seqs_path = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_dir = argv[++i];
            else if (a == "--max-context" && i + 1 < argc) opt.max_context = std::stoi(argv[++i]);
            else throw std::invalid_argument("unknown arg: " + std::string(a));
        }
        if (opt.dflash_dir.empty() || seqs_path.empty() || out_dir.empty()) {
            throw std::invalid_argument("need --model-dir --dflash-dir --gen --out");
        }
        const auto fe = text::Frontend::load(tokenizer_dir(opt.model_dir),
                                             text::FrontendOptions{{}, std::uint32_t(opt.max_context)});
        ModelRuntime rt(opt);
        if (!rt.has_dmtp()) throw std::runtime_error("--dflash-dir is not a DMTP checkpoint");

        Out out(out_dir);
        std::unordered_set<int64_t> done;
        int64_t row0 = 0;
        {
            std::ifstream idx(out_dir / "index.jsonl");
            for (std::string line; std::getline(idx, line);) {
                if (line.empty()) continue;
                const auto j = nlohmann::json::parse(line);
                done.insert(j.at("id").get<int64_t>());
                row0 = std::max<int64_t>(row0, j.at("row0").get<int64_t>() + j.at("n").get<int64_t>());
            }
        }

        float* host_logits = nullptr;
        CUDA_CHECK(cudaMallocHost(&host_logits, sizeof(float) * std::size_t(opt.logit_rows) * dims::kVocab));
        std::vector<__nv_bfloat16> host_bf16(std::size_t(opt.prefill_chunk) * kTapWidth);
        std::vector<int32_t> top_ids;
        std::vector<float> top_lg, lse;
        const std::vector<__nv_bfloat16> zero_row(k::kDmtpHidden, __float2bfloat16(0.0f));

        int32_t chunk_start = 0, mtp_cols = 0;
        PrefillHooks hooks;
        hooks.on_logits = [&](int32_t, int32_t rows, const float* logits) {
            CUDA_CHECK(cudaMemcpy(host_logits, logits, sizeof(float) * std::size_t(rows) * dims::kVocab,
                                  cudaMemcpyDeviceToHost));
            stats_parallel(host_logits, rows, top_ids, top_lg, lse);
            write(out.top_ids, top_ids.data(), top_ids.size());
            write(out.top_lg, top_lg.data(), top_lg.size());
            write(out.lse, lse.data(), lse.size());
        };
        hooks.on_mtp_hidden = [&](int32_t, int32_t cols, const __nv_bfloat16* h) {
            CUDA_CHECK(cudaMemcpy(host_bf16.data(), h, sizeof(__nv_bfloat16) * std::size_t(cols) * k::kDmtpHidden,
                                  cudaMemcpyDeviceToHost));
            write(out.hmtp, host_bf16.data(), std::size_t(cols) * k::kDmtpHidden);
            mtp_cols = cols;
        };
        hooks.after_chunk = [&](int32_t position) {
            const int32_t T = position - chunk_start;
            for (int32_t r = mtp_cols; r < T; ++r) write(out.hmtp, zero_row.data(), zero_row.size());
            CUDA_CHECK(cudaMemcpy(host_bf16.data(), rt.ws().dflash_feat,
                                  sizeof(__nv_bfloat16) * std::size_t(T) * kTapWidth, cudaMemcpyDeviceToHost));
            write(out.taps, host_bf16.data(), std::size_t(T) * kTapWidth);
            chunk_start = position;
            mtp_cols    = 0;
        };

        std::ifstream in(seqs_path);
        int64_t seqs = 0, tokens = 0;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::string line; std::getline(in, line);) {
            if (line.empty()) continue;
            const auto j  = nlohmann::json::parse(line);
            const int64_t id = j.at("id").get<int64_t>();
            if (done.count(id)) continue;
            int32_t prompt_len = 0;
            const auto ids     = sequence_ids(fe, j, prompt_len);
            if (ids.size() < 2 || int64_t(ids.size()) > opt.max_context) {
                spdlog::warn("skip id {}: {} tokens", id, ids.size());
                continue;
            }
            rt.reset_sequence();
            chunk_start = 0;
            mtp_cols    = 0;
            rt.prefill(ids, &hooks);
            write(out.ids, ids.data(), ids.size());
            out.index << nlohmann::json{{"id", id}, {"row0", row0}, {"n", ids.size()},
                                        {"prompt_len", prompt_len}}.dump()
                      << '\n';
            for (auto* f : {&out.ids, &out.taps, &out.hmtp, &out.top_ids, &out.top_lg, &out.lse, &out.index}) f->flush();
            row0 += int64_t(ids.size());
            ++seqs;
            tokens += int64_t(ids.size());
            const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            spdlog::info("id {} n {} | {} seqs {} tokens {:.0f} tok/s", id, ids.size(), seqs, tokens, tokens / s);
        }
        CUDA_CHECK(cudaFreeHost(host_logits));
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
