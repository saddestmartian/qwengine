// Layer-by-layer CUDA event micro-profiler for Qwen4-35B-A3B decode/verify steps.
// Breaks down exact GPU microseconds per stage (GR, GDN, QSA, MoE, lm_head, MTP) on RTX 5090.

#include "core/device.h"
#include "core/model_dims.h"
#include "kernels/dflash/dflash.h"
#include "kernels/dflash/dmtp.h"
#include "kernels/gdn/gdn.h"
#include "kernels/gr/gr.h"
#include "kernels/head/head.h"
#include "kernels/linear/linear.h"
#include "kernels/moe/moe.h"
#include "kernels/ple/ple.h"
#include "kernels/qsa/qsa.h"
#include "model/runtime.h"
#include "model/step_graph.h"

#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <spdlog/sinks/stdout_color_sinks.h>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

using namespace qwengine;
using namespace qwengine::model;
namespace k = qwengine::kernels;

struct Timer {
    cudaEvent_t a = nullptr, b = nullptr;
    Timer() {
        CUDA_CHECK(cudaEventCreate(&a));
        CUDA_CHECK(cudaEventCreate(&b));
    }
    ~Timer() {
        if (a) cudaEventDestroy(a);
        if (b) cudaEventDestroy(b);
    }
    template <class Fn>
    double measure_us(cudaStream_t s, Fn&& fn) {
        CUDA_CHECK(cudaEventRecord(a, s));
        fn();
        CUDA_CHECK(cudaEventRecord(b, s));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        return double(ms) * 1000.0;
    }
};

// qwengine-fast: real token ids (from --prompt-ids) so verify rows route like real text; the
// original profiler used token 100 everywhere, which sends all rows to the same experts.
std::vector<int32_t> g_ids;
std::size_t g_cursor = 0;
int32_t profile_token(std::size_t offset) {
    if (g_ids.empty()) return 100;
    return g_ids[(g_cursor + offset) % g_ids.size()];
}

// qwengine-fast: DMTP draft stages (context K/V of T verify rows, the whole draft, and the
// block attention alone: full-context layer 4 and one sliding layer).
void profile_dmtp_stages(ModelRuntime& rt, int32_t T, Timer& timer, std::map<std::string, double>& us) {
    cudaStream_t s = rt.stream();
    Workspace& ws  = rt.ws();
    ModelState& st = rt.state();
    Forward& fwd   = rt.forward();
    static k::SamplingConfig* cfg_dev        = nullptr;
    static int32_t* drafts_dev               = nullptr;
    static k::DraftDistribution* dists_dev   = nullptr;
    if (cfg_dev == nullptr) {
        k::SamplingConfig cfg{};
        cfg.temperature = 1.0f;
        cfg.top_p       = 0.95f;
        cfg.seed        = 1;
        CUDA_CHECK(cudaMalloc(&cfg_dev, sizeof(cfg)));
        CUDA_CHECK(cudaMemcpy(cfg_dev, &cfg, sizeof(cfg), cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMalloc(&drafts_dev, sizeof(int32_t) * kStepMaxTokens));
        CUDA_CHECK(cudaMalloc(&dists_dev, sizeof(k::DraftDistribution) * kStepMaxTokens));
    }
    const int32_t h_anchor = profile_token(0), h_pos0 = rt.position();
    CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anchor, 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, &h_pos0, 4, cudaMemcpyHostToDevice));
    us["29_dmtp_ctx_mat"] += timer.measure_us(s, [&] {
        fwd.dmtp_context_materialize(T, ws.positions, nullptr, 0, s);
    });
    us["30_dmtp_draft_total"] += timer.measure_us(s, [&] {
        fwd.dmtp_draft(ws.mix, ws.tokens, ws.positions, nullptr, nullptr, cfg_dev, drafts_dev,
                       dists_dev, s);
    });
    constexpr int32_t B    = k::kDmtpBlock;
    // Tensor-core attention vs the CUDA-core reference on the same (last block layer) inputs.
    static bool checked = false;
    if (!checked) {
        checked = true;
        const std::size_t n = std::size_t(B) * k::kDmtpQHeads * k::kDmtpHeadDim;
        std::vector<__nv_bfloat16> ref(n), got(n);
        // FP8 full layer: random E4M3 bytes + scales in the cache, the reference reads a host
        // dequantized BF16 copy (byte * scale).
        float* scales = st.dmtp_full_scales();
        __nv_bfloat16 *deq_k = nullptr, *deq_v = nullptr;
        if (scales) {
            int32_t frontier = 0;
            CUDA_CHECK(cudaMemcpy(&frontier, ws.dmtp_frontier, 4, cudaMemcpyDeviceToHost));
            const std::size_t rows = std::size_t(frontier) + k::kDmtpBlock;
            const std::size_t elems = rows * k::kDmtpKvDim;
            std::vector<unsigned char> kb(elems), vb(elems);
            std::vector<float> sc(rows * 4);
            std::vector<__nv_bfloat16> kd(elems), vd(elems);
            uint32_t rng = 12345u;
            auto next = [&] { rng = rng * 1664525u + 1013904223u; return rng >> 8; };
            auto byte = [&] { unsigned char b = (unsigned char)(next() & 0xff); return (b & 0x7f) == 0x7f ? (unsigned char)(b & 0xfe) : b; };
            for (auto& x : kb) x = byte();
            for (auto& x : vb) x = byte();
            for (auto& x : sc) x = 0.0005f + float(next() % 1000) * 0.0001f;
            for (std::size_t i = 0; i < elems; ++i) {
                const std::size_t r = i / k::kDmtpKvDim, h = (i % k::kDmtpKvDim) / k::kDmtpHeadDim;
                __nv_fp8_e4m3 fk, fv;
                fk.__x = kb[i];
                fv.__x = vb[i];
                kd[i]  = __float2bfloat16(float(fk) * sc[r * 4 + h]);
                vd[i]  = __float2bfloat16(float(fv) * sc[r * 4 + 2 + h]);
            }
            CUDA_CHECK(cudaMemcpy(st.dmtp_k(4), kb.data(), elems, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(st.dmtp_v(4), vb.data(), elems, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(scales, sc.data(), sc.size() * 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMalloc(&deq_k, elems * 2));
            CUDA_CHECK(cudaMalloc(&deq_v, elems * 2));
            CUDA_CHECK(cudaMemcpy(deq_k, kd.data(), elems * 2, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(deq_v, vd.data(), elems * 2, cudaMemcpyHostToDevice));
        }
        for (int layer : {4, 0}) {
            const bool full     = layer == 4;
            const int32_t look  = full ? -1 : k::kDmtpRing;
            const int32_t mask  = full ? 0x7fffffff : k::kDmtpRing - 1;
            const int32_t split = full ? k::kDmtpFullSplits : k::kDmtpSwaSplits;
            const bool fp8      = full && scales;
            k::dmtp_attention_reference(ws.dmtp_q, ws.dmtp_k, ws.dmtp_v, fp8 ? deq_k : st.dmtp_k(layer),
                                        fp8 ? deq_v : st.dmtp_v(layer), ws.dmtp_frontier, B, look, mask,
                                        split, ws.dmtp_qkvg, ws.dmtp_attn, ws.dmtp_attn_ws, s);
            CUDA_CHECK(cudaMemcpyAsync(ref.data(), ws.dmtp_attn, n * 2, cudaMemcpyDeviceToHost, s));
            k::dmtp_attention(ws.dmtp_q, ws.dmtp_k, ws.dmtp_v, st.dmtp_k(layer), st.dmtp_v(layer),
                              ws.dmtp_frontier, B, look, mask, split, ws.dmtp_qkvg, ws.dmtp_attn,
                              ws.dmtp_attn_ws, s, fp8 ? scales : nullptr);
            CUDA_CHECK(cudaMemcpyAsync(got.data(), ws.dmtp_attn, n * 2, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            double max_diff = 0.0, max_ref = 0.0, sum_diff = 0.0;
            for (std::size_t i = 0; i < n; ++i) {
                const double a = __bfloat162float(ref[i]), b = __bfloat162float(got[i]);
                max_diff = std::max(max_diff, std::abs(a - b));
                max_ref  = std::max(max_ref, std::abs(a));
                sum_diff += std::abs(a - b);
            }
            std::cout << "dmtp attention check layer " << layer << (fp8 ? " (fp8)" : "") << ": max |diff| "
                      << max_diff << " mean |diff| " << sum_diff / double(n) << " max |ref| " << max_ref
                      << '\n';
        }
        if (deq_k) CUDA_CHECK(cudaFree(deq_k));
        if (deq_v) CUDA_CHECK(cudaFree(deq_v));
    }
    constexpr int kRepeats = 50;  // back-to-back launches: per-launch cost without event overhead
    us["31_dmtp_attn_full_L4_per"] += timer.measure_us(s, [&] {
        for (int r = 0; r < kRepeats; ++r) {
            k::dmtp_attention(ws.dmtp_q, ws.dmtp_k, ws.dmtp_v, st.dmtp_k(4), st.dmtp_v(4),
                              ws.dmtp_frontier, B, -1, 0x7fffffff, k::kDmtpFullSplits, ws.dmtp_qkvg,
                              ws.dmtp_attn, ws.dmtp_attn_ws, s, st.dmtp_full_scales());
        }
    }) / kRepeats;
    us["32_dmtp_attn_swa_L0_per"] += timer.measure_us(s, [&] {
        for (int r = 0; r < kRepeats; ++r) {
            k::dmtp_attention(ws.dmtp_q, ws.dmtp_k, ws.dmtp_v, st.dmtp_k(0), st.dmtp_v(0),
                              ws.dmtp_frontier, B, k::kDmtpRing, k::kDmtpRing - 1, k::kDmtpSwaSplits,
                              ws.dmtp_qkvg, ws.dmtp_attn, ws.dmtp_attn_ws, s);
        }
    }) / kRepeats;
    us["34_dmtp_draft_per"] += timer.measure_us(s, [&] {
        for (int r = 0; r < 10; ++r) {
            fwd.dmtp_draft(ws.mix, ws.tokens, ws.positions, nullptr, nullptr, cfg_dev, drafts_dev,
                           dists_dev, s);
        }
    }) / 10;
    us["33_dmtp_lm_head_1+6"] += timer.measure_us(s, [&] {
        fwd.lm_head(ws.mix, 1, ws.logits, s);
        fwd.lm_head(ws.dmtp_out + k::kDmtpHidden, k::kDmtpScored, ws.logits, s);
    });
}

void profile_step_breakdown(ModelRuntime& rt, int32_t T, int iters) {
    cudaStream_t s  = rt.stream();
    Workspace& ws   = rt.ws();
    ModelState& st  = rt.state();
    Forward& fwd    = rt.forward();
    const auto& wts = rt.weights();

    // Prepare T tokens at the current position: real text when --prompt-ids was given.
    std::vector<int32_t> h_toks(T, 100);
    for (int32_t i = 0; i < T; ++i) h_toks[std::size_t(i)] = profile_token(i);
    std::vector<int32_t> h_pos(T);
    for (int32_t i = 0; i < T; ++i) h_pos[i] = rt.position() + i;
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    if (!rt.ple_in_vram()) {
        rt.ple_store().gather_tokens(h_toks.data(), T, rt.ngram_history(), rt.ple_staging_host());
    }

    StepIo io;
    io.T         = T;
    io.tokens    = ws.tokens;
    io.positions = ws.positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;
    io.ple_prev1 = rt.ngram_history().prev1;
    io.ple_prev2 = rt.ngram_history().prev2;

    Timer timer;
    std::map<std::string, double> us;

    // Warmup 2 full passes
    for (int w = 0; w < 2; ++w) {
        fwd.embed(io, s);
        for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
        fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        fwd.lm_head(ws.mix, T, ws.logits, s);
        CUDA_CHECK(cudaStreamSynchronize(s));
    }

    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto bf16 = [](const Bf16Weight& w) -> k::Bf16Weight { return {w.data, w.n, w.k}; };
    auto dense_fp8 = [&](const __nv_bfloat16* x, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, rt.options().fp8_path);
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, const Bf16Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, bf16(w), ep, fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    };

    for (int it = 0; it < iters; ++it) {
        us["01_embed"] += timer.measure_us(s, [&] { fwd.embed(io, s); });

        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const LayerWeights& L = wts.layer(l);
            if (l == dims::kPleLayer) {
                us["02_ple_L1"] += timer.measure_us(s, [&] {
                    const PleWeights& pw = wts.ple();
                    if (fwd.context().ple_device_table.data != nullptr) {
                        k::ple_gather_dequant(fwd.context().ple_device_table, io.tokens, T, nullptr,
                                              io.ple_prev1, io.ple_prev2, ws.E, s);
                    } else {
                        k::ple_dequant(rt.ple_staging_device(), T, rt.ple_store().weight_scale(), ws.E, s);
                    }
                    dense_fp8(ws.E, pw.key, k::linear_store_bf16(ws.K));
                    dense_fp8(ws.E, pw.value, k::linear_store_bf16(ws.V));
                    const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data, pw.conv.data};
                    k::ple_mix(ws.X, ws.K, ws.V, mw, st.ple_conv_state(), ws.c_record, T,
                               io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
                });
            }

            // Attention GR read (split into gr_norm_down vs gr_up)
            us["03a_attn_gr_down_x40"] += timer.measure_us(s, [&] {
                k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            });
            us["03b_attn_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            if (L.qsa) {
                const QsaWeights& qw = L.attn;
                const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                us["06_qsa_qkv_idx_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, qw.qkv, k::linear_store_bf16(ws.qkv));
                    dense_bf16(ws.mix, qw.idx_qk, k::linear_store_bf16(ws.idx));
                });
                us["07_qsa_rope_kv_idxprep_x10"] += timer.measure_us(s, [&] {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s);
                    k::indexer_prepare(ws.idx, io.positions, T, qw.idx_q_norm.data, qw.idx_k_norm.data,
                                       qst.ring, qst.block_keys, ws.q_idx, s);
                });
                us["08_qsa_score_attn_x10"] += timer.measure_us(s, [&] {
                    k::indexer_score_topk(ws.q_idx, qst.block_keys, io.positions, T, st.max_blocks(),
                                          ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s);
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                });
                us["09_qsa_oproj_x10"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.attn, qw.o, k::linear_gr_write(ws.X, ws.inj));
                });
            } else {
                const GdnWeights& gw = L.gdn;
                const int32_t gi = dims::gdn_index(l);
                us["04a_gdn_qkvz_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.mix, gw.qkvz, k::linear_store_bf16(ws.qkvz));
                });
                us["04b_gdn_ab_x30"] += timer.measure_us(s, [&] {
                    dense_bf16(ws.mix, gw.ab, k::linear_store_f32(ws.ab));
                });
                us["05_gdn_conv_rec_norm_x30"] += timer.measure_us(s, [&] {
                    if (T == 1) {
                        k::gdn_conv_decode(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), ws.core, s);
                    } else {
                        k::gdn_conv_record(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.core, s);
                    }
                    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, gw.norm.data, ws.normed, T, s);
                });
                us["05b_gdn_outproj_x30"] += timer.measure_us(s, [&] {
                    dense_fp8(ws.normed, gw.out, k::linear_gr_write(ws.X, ws.inj));
                });
            }

            // MLP GR read (split into gr_norm_down vs gr_up)
            us["10a_mlp_gr_down_x40"] += timer.measure_us(s, [&] {
                k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            });
            us["10b_mlp_gr_up_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.r, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            });

            // MoE breakdown
            us["11a_router_gemv_x40"] += timer.measure_us(s, [&] {
                dense_bf16(ws.mix, L.moe.router, k::linear_store_f32(ws.router));
            });
            us["11b_moe_route_x40"] += timer.measure_us(s, [&] {
                k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts, s);
            });
            us["12_moe_shared_x40"] += timer.measure_us(s, [&] {
                dense_fp8(ws.mix, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dense_fp8(ws.shared_h, L.moe.shared_down,
                          k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
            });
            us["13_moe_up_x40"] += timer.measure_us(s, [&] {
                k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act, false, s);
            });
            us["14_moe_down_x40"] += timer.measure_us(s, [&] {
                k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                           L.experts, ws.y_shared, ws.inj, ws.X, false, s);
            });
        }

        us["15_final_mixer"] += timer.measure_us(s, [&] {
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
        });
        us["16_lm_head"] += timer.measure_us(s, [&] {
            fwd.lm_head(ws.mix, T, ws.logits, s);
        });
        if (wts.draft_head().codes) {
            us["17_draft_head_x3"] += timer.measure_us(s, [&] {
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
                fwd.draft_head(ws.mix, 1, ws.logits, s);
            });
        } else if (rt.options().mtp) {
            us["17_mtp_lm_head_x3"] += timer.measure_us(s, [&] {
                fwd.lm_head(ws.mix, T, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
                fwd.lm_head(ws.mix, 1, ws.logits, s);
            });
        }
        if (rt.has_dflash()) {
            const auto& df  = rt.dflash_weights();
            const auto& cfg = df.config();
            constexpr int32_t B = k::kDflashBlockSize;
            constexpr int32_t S = k::kDflashDraftSlots;
            us["19_df_ctx_mat"] += timer.measure_us(s, [&] {
                fwd.dflash_context_materialize(T, nullptr, nullptr, rt.position(), s);
            });
            // Measure individual DFlash2 block stages
            int32_t h_anc = 100, h_fr = rt.position() + T;
            CUDA_CHECK(cudaMemcpy(ws.tokens, &h_anc, 4, cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(ws.positions, &h_fr, 4, cudaMemcpyHostToDevice));
            us["20_df_embed"] += timer.measure_us(s, [&] {
                k::dflash_embed_block(wts.embedding().device, ws.tokens, cfg.mask_token_id,
                                      df.layer(0).input_layernorm, B, cfg.rms_norm_eps, ws.dflash_x,
                                      ws.dflash_n, ws.positions, nullptr, ws.dflash_frontier, s);
            });
            for (int32_t l = 0; l < k::kDflashLayers; ++l) {
                const auto& L = df.layer(l);
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_n, B, fp8(L.attention_conv.kernel_projection),
                                  k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj,
                                           L.attention_conv.base_kernel, B, ws.dflash_conv_in, s);
                });
                us["22_df_qkv_rope_x5"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_conv_in, B, fp8(L.qkv_proj),
                                  k::linear_store_bf16(ws.dflash_qkv), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_qk_norm_rope(ws.dflash_qkv, L.q_norm, L.k_norm, ws.dflash_frontier, B,
                                           cfg.rms_norm_eps, ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                           s);
                });
                us["23_df_swa_attn_x5"] += timer.measure_us(s, [&] {
                    k::dflash_swa_attention(ws.dflash_q, ws.dflash_k, ws.dflash_v,
                                            st.dflash_k_ring(l), st.dflash_v_ring(l),
                                            ws.dflash_frontier, B, cfg.sliding_window,
                                            k::kDflashRingCapacity, cfg.is_causal,
                                            ws.dflash_attn_out, ws.dflash_attn_ws, s);
                });
                us["24_df_oproj_fin_x5"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_attn_out, B, fp8(L.o_proj),
                                  k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_finish_add_rmsnorm(ws.dflash_sub_out, ws.dflash_conv_proj,
                                                      L.attention_conv.base_kernel, ws.dflash_x,
                                                      L.post_attention_layernorm, B, 0,
                                                      cfg.rms_norm_eps, ws.dflash_n, s);
                });
                us["21_df_conv_prep_x10"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_n, B, fp8(L.mlp_conv.kernel_projection),
                                  k::linear_store_bf16(ws.dflash_conv_proj), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::dflash_conv_prepare(ws.dflash_n, ws.dflash_conv_proj, L.mlp_conv.base_kernel,
                                           B, ws.dflash_conv_in, s);
                });
                us["25_df_mlp_x5"] += timer.measure_us(s, [&] {
                    k::linear_fp8(ws.dflash_conv_in, B, fp8(L.gate_up_proj),
                                  k::linear_swiglu(ws.dflash_mlp_h), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    k::linear_fp8(ws.dflash_mlp_h, B, fp8(L.down_proj),
                                  k::linear_store_bf16(ws.dflash_sub_out), ws.linear_ws,
                                  ws.linear_ws_bytes, s, rt.options().fp8_path);
                    const bool last = (l + 1 == k::kDflashLayers);
                    k::dflash_conv_finish_add_rmsnorm(
                        ws.dflash_sub_out, ws.dflash_conv_proj, L.mlp_conv.base_kernel, ws.dflash_x,
                        last ? df.norm() : df.layer(l + 1).input_layernorm, B, last ? 1 : 0,
                        cfg.rms_norm_eps, ws.dflash_n, s);
                });
            }
            const bool use_short = rt.options().dflash_use_draft_head && wts.draft_head().codes;
            const int32_t vocab  = use_short ? wts.draft_head().n : dims::kVocab;
            us["26_df_head_x7"] += timer.measure_us(s, [&] {
                if (use_short) fwd.draft_head(ws.dflash_n, S, ws.logits, s);
                else fwd.lm_head(ws.dflash_n, S, ws.logits, s);
            });
            us["27_df_topk16_sel"] += timer.measure_us(s, [&] {
                k::dflash_topk16(ws.logits, S, vocab, use_short ? wts.draft_vocab() : nullptr,
                                 ws.dflash_topk_ws, ws.dflash_topk_vals, ws.dflash_topk_ids, s);
                k::linear_bf16(ws.dflash_n, S, bf16(df.selector().hidden_projection),
                               k::linear_store_f32(ws.dflash_g), fwd.context().cublas, ws.linear_ws,
                               ws.linear_ws_bytes, s);
            });
        }
        if (rt.has_dmtp()) profile_dmtp_stages(rt, T, timer, us);
        if (rt.options().mtp) {
            us["18_mtp_layer_x3"] += timer.measure_us(s, [&] {
                StepIo mio = io;
                fwd.mtp_layer(ws.X, mio, s);
                StepIo aio = io;
                aio.T = 1;
                aio.pass = Pass::Decode;
                fwd.mtp_layer(ws.X, aio, s);
                fwd.mtp_layer(ws.X, aio, s);
            });
        }
    }

    double total = 0.0;
    for (auto& [name, val] : us) {
        val /= double(iters);
        total += val;
    }
    std::cout << "\n=== Serialized Stage Breakdown (T=" << T << ", pos=" << rt.position()
              << ", avg over " << iters << " iters) ===\n";
    for (const auto& [name, val] : us) {
        std::cout << "  " << std::left << std::setw(28) << name
                  << std::right << std::fixed << std::setprecision(1) << std::setw(8) << val << " us"
                  << " (" << std::setw(5) << (100.0 * val / total) << "%)\n";
    }
    std::cout << "  " << std::left << std::setw(28) << "SUM (serialized)"
              << std::right << std::setw(8) << total << " us ("
              << std::setprecision(1) << (1e6 / total) << " steps/s)\n";
}

// qwengine-fast: graphed leave-one-out breakdown of one verify pass (no draft). Each stage group
// is timed as (full graph) - (graph without the group), and alone (graph of only the group), so
// launch gaps and per-stage syncs do not inflate the figures. Outputs are wrong by design.
enum VerifyGroup : int {
    kGEmbed, kGPle, kGAttnGrDown, kGAttnGrUp, kGGdnQkvz, kGGdnAb, kGGdnCore, kGGdnOut, kGQsaQkvIdx,
    kGQsaRopePrep, kGQsaScore, kGQsaAttn, kGQsaO, kGMlpGrDown, kGMlpGrUp, kGRouter, kGRoute,
    kGShared, kGMoeUp, kGMoeDown, kGHead, kGCount
};
const char* const kGroupNames[kGCount] = {
    "embed", "ple", "attn_gr_down", "attn_gr_up", "gdn_qkvz", "gdn_ab", "gdn_conv_rec_norm",
    "gdn_out", "qsa_qkv_idx", "qsa_rope_kv_idxprep", "qsa_idx_score_topk", "qsa_attention",
    "qsa_o", "mlp_gr_down", "mlp_gr_up", "router", "moe_route", "moe_shared", "moe_up",
    "moe_down", "final_mixer+lm_head"};

void profile_verify_leave_one_out(ModelRuntime& rt, int32_t T, int trials) {
    cudaStream_t s  = rt.stream();
    Workspace& ws   = rt.ws();
    ModelState& st  = rt.state();
    Forward& fwd    = rt.forward();
    const auto& wts = rt.weights();

    std::vector<int32_t> h_toks(T), h_pos(T);
    for (int32_t i = 0; i < T; ++i) h_toks[std::size_t(i)] = profile_token(i);
    for (int32_t i = 0; i < T; ++i) h_pos[std::size_t(i)] = rt.position() + i;
    CUDA_CHECK(cudaMemcpy(ws.tokens, h_toks.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(ws.positions, h_pos.data(), sizeof(int32_t) * T, cudaMemcpyHostToDevice));
    rt.ple_store().gather_tokens(h_toks.data(), T, rt.ngram_history(), rt.ple_staging_host());
    StepIo io;
    io.T         = T;
    io.tokens    = ws.tokens;
    io.positions = ws.positions;
    io.pass      = T == 1 ? Pass::Decode : Pass::Verify;

    auto fp8 = [](const Fp8Weight& w) -> k::Fp8RowWeight { return {w.codes, w.scales, w.n, w.k}; };
    auto bf16 = [](const Bf16Weight& w) -> k::Bf16Weight { return {w.data, w.n, w.k}; };
    auto dense_fp8 = [&](const __nv_bfloat16* x, const Fp8Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_fp8(x, T, fp8(w), ep, ws.linear_ws, ws.linear_ws_bytes, s, rt.options().fp8_path);
    };
    auto dense_bf16 = [&](const __nv_bfloat16* x, const Bf16Weight& w, const k::LinearEpilogueParams& ep) {
        k::linear_bf16(x, T, bf16(w), ep, fwd.context().cublas, ws.linear_ws, ws.linear_ws_bytes, s);
    };

    // The profiler's serial sequence of one verify pass; `keep(g)` selects the stage groups.
    auto sequence = [&](auto keep) {
        if (keep(kGEmbed)) fwd.embed(io, s);
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            const LayerWeights& L = wts.layer(l);
            if (l == dims::kPleLayer && keep(kGPle)) {
                const PleWeights& pw = wts.ple();
                k::ple_dequant(rt.ple_staging_device(), T, rt.ple_store().weight_scale(), ws.E, s);
                dense_fp8(ws.E, pw.key, k::linear_store_bf16(ws.K));
                dense_fp8(ws.E, pw.value, k::linear_store_bf16(ws.V));
                const k::PleMixWeights mw{pw.norm_key.data, pw.norm_query.data, pw.norm_conv.data, pw.conv.data};
                k::ple_mix(ws.X, ws.K, ws.V, mw, st.ple_conv_state(), ws.c_record, T,
                           io.pass != Pass::Verify, ws.ple_ws, ws.ple_ws_bytes, s);
            }
            if (keep(kGAttnGrDown))
                k::gr_norm_down(ws.X, T, L.attn_gr.hc_norm.data, L.attn_gr.inject.data,
                                L.attn_gr.down.codes, L.attn_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            if (keep(kGAttnGrUp)) dense_fp8(ws.r, L.attn_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            if (L.qsa) {
                const QsaWeights& qw = L.attn;
                const QsaLayerState& qst = st.qsa(dims::qsa_index(l));
                if (keep(kGQsaQkvIdx)) {
                    dense_fp8(ws.mix, qw.qkv, k::linear_store_bf16(ws.qkv));
                    dense_bf16(ws.mix, qw.idx_qk, k::linear_store_bf16(ws.idx));
                }
                if (keep(kGQsaRopePrep)) {
                    k::qsa_qk_norm_rope_kv_append(qst.kv, ws.qkv, qw.q_norm.data, qw.k_norm.data,
                                                  io.positions, T, ws.q, ws.k, s);
                    k::indexer_prepare(ws.idx, io.positions, T, qw.idx_q_norm.data, qw.idx_k_norm.data,
                                       qst.ring, qst.block_keys, ws.q_idx, s);
                }
                if (keep(kGQsaScore))
                    k::indexer_score_topk(ws.q_idx, qst.block_keys, io.positions, T, st.max_blocks(),
                                          ws.score_ws, ws.score_ws_bytes, ws.selected, ws.counts, s);
                if (keep(kGQsaAttn))
                    k::qsa_attention(qst.kv, ws.q, ws.qkv, io.positions, ws.selected, ws.counts, T,
                                     ws.attn_ws, ws.attn_ws_bytes, ws.attn, s);
                if (keep(kGQsaO)) dense_fp8(ws.attn, qw.o, k::linear_gr_write(ws.X, ws.inj));
            } else {
                const GdnWeights& gw = L.gdn;
                const int32_t gi = dims::gdn_index(l);
                if (keep(kGGdnQkvz)) dense_fp8(ws.mix, gw.qkvz, k::linear_store_bf16(ws.qkvz));
                if (keep(kGGdnAb)) dense_bf16(ws.mix, gw.ab, k::linear_store_f32(ws.ab));
                if (keep(kGGdnCore)) {
                    if (T == 1) {
                        k::gdn_conv_decode(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_decode(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), ws.core, s);
                    } else {
                        k::gdn_conv_record(ws.qkvz, gw.conv.data, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.conv_out, s);
                        k::gdn_gating(ws.ab, gw.A_log.data, gw.dt_bias.data, ws.g, ws.beta, T, s);
                        k::gdn_recurrent_record(ws.conv_out, ws.g, ws.beta, st.gdn_pool(), gi, st.gdn_control(), st.gdn_records(), T, ws.core, s);
                    }
                    k::gdn_out_norm(ws.core, ws.qkvz + dims::kGdnConvChannels, dims::kGdnQkvzRows, gw.norm.data, ws.normed, T, s);
                }
                if (keep(kGGdnOut)) dense_fp8(ws.normed, gw.out, k::linear_gr_write(ws.X, ws.inj));
            }
            if (keep(kGMlpGrDown))
                k::gr_norm_down(ws.X, T, L.mlp_gr.hc_norm.data, L.mlp_gr.inject.data,
                                L.mlp_gr.down.codes, L.mlp_gr.down.scales, ws.Xn, ws.inj, ws.r, s);
            if (keep(kGMlpGrUp)) dense_fp8(ws.r, L.mlp_gr.up, k::linear_gr_mix(ws.mix, ws.Xn));
            if (keep(kGRouter)) dense_bf16(ws.mix, L.moe.router, k::linear_store_f32(ws.router));
            if (keep(kGRoute))
                k::moe_route_decode(ws.router, dims::kRouterRows, T, ws.moe_decode.idx, ws.moe_decode.wts, s);
            if (keep(kGShared)) {
                dense_fp8(ws.mix, L.moe.shared_gate_up, k::linear_swiglu(ws.shared_h));
                dense_fp8(ws.shared_h, L.moe.shared_down,
                          k::linear_shared_scale(ws.y_shared, ws.router + dims::kExperts, dims::kRouterRows));
            }
            if (keep(kGMoeUp))
                k::moe_up_decode(ws.mix, T, ws.moe_decode.idx, L.experts, ws.moe_decode.act, true, s);
            if (keep(kGMoeDown))
                k::moe_down_combine_decode(ws.moe_decode.act, T, ws.moe_decode.idx, ws.moe_decode.wts,
                                           L.experts, ws.y_shared, ws.inj, ws.X, true, s);
        }
        if (keep(kGHead)) {
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
            fwd.lm_head(ws.mix, T, ws.logits, s);
        }
    };

    // Expert union per layer (bytes the experts stage must read), from one ungraphed pass.
    double expert_union = 0.0;
    {
        std::vector<int32_t> idx(std::size_t(T) * 8);
        fwd.embed(io, s);
        for (int32_t l = 0; l < dims::kLayers; ++l) {
            fwd.layer(l, io, s);
            CUDA_CHECK(cudaMemcpyAsync(idx.data(), ws.moe_decode.idx, idx.size() * 4, cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            std::vector<int32_t> u(idx);
            std::sort(u.begin(), u.end());
            expert_union += double(std::unique(u.begin(), u.end()) - u.begin());
        }
    }
    constexpr double kExpertBytes = 18.12e9 / (40.0 * 256.0);
    double gb[kGCount] = {};
    auto fb = [](const Fp8Weight& w) { return double(w.n) * w.k; };
    auto bb = [](const Bf16Weight& w) { return 2.0 * w.n * w.k; };
    for (int32_t l = 0; l < dims::kLayers; ++l) {
        const LayerWeights& L = wts.layer(l);
        gb[kGAttnGrDown] += fb(L.attn_gr.down);
        gb[kGAttnGrUp] += fb(L.attn_gr.up);
        gb[kGMlpGrDown] += fb(L.mlp_gr.down);
        gb[kGMlpGrUp] += fb(L.mlp_gr.up);
        gb[kGRouter] += bb(L.moe.router);
        gb[kGShared] += fb(L.moe.shared_gate_up) + fb(L.moe.shared_down);
        if (L.qsa) {
            gb[kGQsaQkvIdx] += fb(L.attn.qkv) + bb(L.attn.idx_qk);
            gb[kGQsaO] += fb(L.attn.o);
        } else {
            gb[kGGdnQkvz] += fb(L.gdn.qkvz);
            gb[kGGdnAb] += bb(L.gdn.ab);
            gb[kGGdnOut] += fb(L.gdn.out);
        }
    }
    gb[kGPle] = fb(wts.ple().key) + fb(wts.ple().value);
    gb[kGMoeUp] = expert_union * kExpertBytes * (2.0 / 3.0);
    gb[kGMoeDown] = expert_union * kExpertBytes * (1.0 / 3.0);
    gb[kGHead] = 0.51e9;

    Timer timer;
    auto time_graph = [&](auto keep) {
        DecodeGraphDefinition def;
        def.capture(s, [&] { sequence(keep); });
        DecodeGraphExecutable exe;
        exe.instantiate(def);
        exe.upload(s);
        for (int w = 0; w < 5; ++w) exe.launch(s);
        CUDA_CHECK(cudaStreamSynchronize(s));
        std::vector<double> v;
        for (int t = 0; t < trials; ++t) {
            v.push_back(timer.measure_us(s, [&] {
                for (int r = 0; r < 20; ++r) exe.launch(s);
            }) / 20.0);
        }
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    auto time_fwd = [&] {
        DecodeGraphDefinition def;
        def.capture(s, [&] {
            fwd.embed(io, s);
            for (int32_t l = 0; l < dims::kLayers; ++l) fwd.layer(l, io, s);
            fwd.final_mixer(wts.mixer(), ws.X, T, ws.mix, s);
            fwd.lm_head(ws.mix, T, ws.logits, s);
        });
        DecodeGraphExecutable exe;
        exe.instantiate(def);
        exe.upload(s);
        for (int w = 0; w < 5; ++w) exe.launch(s);
        std::vector<double> v;
        for (int t = 0; t < trials; ++t)
            v.push_back(timer.measure_us(s, [&] { for (int r = 0; r < 20; ++r) exe.launch(s); }) / 20.0);
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };

    const double fwd_full = time_fwd();
    const double full     = time_graph([](int) { return true; });
    std::cout << "\n=== Graphed verify leave-one-out (T=" << T << ", pos=" << rt.position()
              << ", median of " << trials << " x 20 replays) ===\n"
              << std::fixed << std::setprecision(1)
              << "  forward graph (embed + 40 layers + head, aux streams): " << fwd_full << " us\n"
              << "  serial sequence, all groups:                           " << full << " us\n"
              << "  expert union per layer (mean): " << (expert_union / dims::kLayers) << "\n"
              << "  group                    without(us)  marginal(us)  alone(us)   GB   floor(us)\n";
    double marg_sum = 0.0;
    for (int g = 0; g < kGCount; ++g) {
        const double without = time_graph([g](int x) { return x != g; });
        const double alone   = time_graph([g](int x) { return x == g; });
        const double floor_us = gb[g] / 1652e9 * 1e6;
        marg_sum += full - without;
        std::cout << "  " << std::left << std::setw(24) << kGroupNames[g] << std::right
                  << std::setw(10) << without << std::setw(13) << (full - without)
                  << std::setw(12) << alone << std::setw(7) << std::setprecision(3) << (gb[g] / 1e9)
                  << std::setprecision(1) << std::setw(10) << floor_us << "\n";
    }
    std::cout << "  sum of marginals: " << marg_sum << " us\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        auto sink = std::make_shared<spdlog::sinks::stderr_color_sink_mt>();
        spdlog::set_default_logger(std::make_shared<spdlog::logger>("profile", std::move(sink)));

        RuntimeOptions opt;
        opt.model_dir = "/mnt/data/qwen4/nvfp4";
        opt.max_context = 16384;
        opt.prefill_chunk = 2048;
        int32_t ctx_pos = 256;
        int iters = 10;
        int32_t loo_width = 0;
        bool gather_bench = false;
        for (int i = 1; i < argc; ++i) {
            std::string_view a = argv[i];
            if (a == "--model-dir" && i + 1 < argc) opt.model_dir = argv[++i];
            else if (a == "--dflash-dir" && i + 1 < argc) opt.dflash_dir = argv[++i];
            else if (a == "--dflash-draft-head") opt.dflash_use_draft_head = true;
            else if (a == "--dflash-full-head") opt.dflash_use_draft_head = false;
            else if (a == "--pos" && i + 1 < argc) ctx_pos = std::stoi(argv[++i]);
            else if (a == "--iters" && i + 1 < argc) iters = std::stoi(argv[++i]);
            else if (a == "--no-mtp") opt.mtp = false;
            else if (a == "--loo" && i + 1 < argc) loo_width = std::stoi(argv[++i]);
            else if (a == "--gather-bench") gather_bench = true;
            else if (a == "--prompt-ids" && i + 1 < argc) {
                std::ifstream in(argv[++i]);
                for (int32_t v; in >> v;) g_ids.push_back(v);
                if (g_ids.empty()) throw std::invalid_argument("--prompt-ids: no ids");
            }
            else throw std::invalid_argument("unknown arg: " + std::string(a));
        }
        // qwengine-fast: size the context to the requested depth (was a fixed 16384).
        opt.max_context = std::max<std::int32_t>(opt.max_context, ctx_pos + 1024);

        ModelRuntime rt(opt);
        if (const char* w = std::getenv("QWENGINE_PROFILE_SLEEP_S")) {
            std::this_thread::sleep_for(std::chrono::seconds(std::atoi(w)));
        }
        const bool block_draft = rt.has_dflash() || rt.has_dmtp();
        StepRunner runner(rt, /*use_graphs=*/true, rt.options().mtp && !rt.has_dmtp(), false,
                          block_draft);

        // Prefill `ctx_pos` tokens (real text cycled from --prompt-ids, else token 100)
        std::vector<int32_t> prompt(std::size_t(ctx_pos), 100);
        if (!g_ids.empty()) {
            for (std::size_t i = 0; i < prompt.size(); ++i) prompt[i] = g_ids[i % g_ids.size()];
            g_cursor = prompt.size() % g_ids.size();
        }
        rt.reset_sequence();
        rt.prefill(prompt);
        if (loo_width > 0) {
            profile_verify_leave_one_out(rt, loo_width, iters);
            return 0;
        }
        if (gather_bench) {
            // Host PLE gather for T=8 rows: into the mapped staging buffer vs plain memory.
            std::vector<std::uint8_t> plain(std::size_t(64) * 16 * 128);
            auto bench = [&](std::uint8_t* dst, std::size_t stride) {
                std::vector<double> v;
                for (int i = 0; i < 400; ++i) {
                    const int32_t* toks = g_ids.data() + (std::size_t(i) * stride) % (g_ids.size() - 8);
                    const auto a = std::chrono::steady_clock::now();
                    rt.ple_store().gather_tokens(toks, 8, rt.ngram_history(), dst);
                    v.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() * 1e6);
                }
                std::sort(v.begin(), v.end());
                return std::make_tuple(v[v.size() / 2], v[v.size() * 9 / 10], v.back());
            };
            for (int rep = 0; rep < 2; ++rep) {
                auto [m1, p1, x1] = bench(rt.ple_staging_host(), 7919);
                auto [m2, p2, x2] = bench(plain.data(), 7919);
                auto [m3, p3, x3] = bench(plain.data(), 0);
                std::cout << std::fixed << std::setprecision(1)
                          << "gather T=8 us (median/p90/max): staging " << m1 << "/" << p1 << "/" << x1
                          << "  plain " << m2 << "/" << p2 << "/" << x2
                          << "  plain same-tokens " << m3 << "/" << p3 << "/" << x3 << "\n";
            }
            return 0;
        }

        // 1. Measure actual CUDA-graphed T=1 and T=4 wall-clock step time
        auto r0 = runner.first_token(ctx_pos);
        int32_t anchor = r0.licensed[0];
        // Warmup graphs so GPU settles at steady-state P0 clocks
        for (int i = 0; i < 30; ++i) {
            auto r = runner.step(anchor, {}, false);
            anchor = r.licensed[r.count - 1];
        }
        double sum_t1 = 0.0, gpu_t1 = 0.0;
        for (int i = 0; i < 40; ++i) {
            auto r = runner.step(anchor, {}, false);
            sum_t1 += r.seconds;
            gpu_t1 += r.gpu_seconds;
            anchor = r.licensed[r.count - 1];
        }
        std::cout << std::fixed << std::setprecision(2)
                  << "CUDA-graph T=1 decode: " << (sum_t1 / 40.0 * 1e6) << " us/step ("
                  << (40.0 / sum_t1) << " tok/s)";
        if (gpu_t1 > 0) std::cout << " gpu " << (gpu_t1 / 40.0 * 1e6) << " us";
        std::cout << "\n";

        if (rt.options().mtp || block_draft) {
            const char* tag = rt.has_dmtp() ? "DMTP" : rt.has_dflash() ? "DFlash2" : "MTP";
            auto measure_width = [&](int drafts) {
                std::vector<int32_t> d(std::size_t(drafts), 100);
                auto next_drafts = [&] {
                    for (int j = 0; j < drafts; ++j) d[std::size_t(j)] = profile_token(std::size_t(j));
                    g_cursor += 7919;  // a different stretch of real text each step
                };
                for (int i = 0; i < 8; ++i) {
                    next_drafts();
                    auto r = runner.step(anchor, d, false);
                    anchor = r.licensed[r.count - 1];
                }
                double sum = 0.0, gpu = 0.0, prep = 0.0;
                for (int i = 0; i < 40; ++i) {
                    next_drafts();
                    auto r = runner.step(anchor, d, false);
                    sum += r.seconds;
                    gpu += r.gpu_seconds;
                    prep += r.host_prep_seconds;
                    anchor = r.licensed[r.count - 1];
                }
                std::cout << "CUDA-graph T=" << (drafts + 1) << " verify+" << tag << ": "
                          << (sum / 40.0 * 1e6) << " us/step (" << (40.0 / sum) << " steps/s)";
                if (gpu > 0) std::cout << " gpu " << (gpu / 40.0 * 1e6) << " us prep " << (prep / 40.0 * 1e6) << " us";
                std::cout << "\n";
            };
            measure_width(1);
            measure_width(2);
            measure_width(3);
            measure_width(4);
            if (block_draft) {
                measure_width(5);
                measure_width(6);
                measure_width(7);
            }
        }

        // 2. Stage-by-stage breakdown
        rt.reset_sequence();
        rt.prefill(prompt);
        profile_step_breakdown(rt, block_draft ? 8 : 1, iters);
        if (!block_draft) {
            rt.reset_sequence();
            rt.prefill(prompt);
            profile_step_breakdown(rt, 4, iters);
        }
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << '\n';
        return 1;
    }
}
