// EchoSight Isolated Thin C++ Runner (Gemma 4 12B Unified + ROCm 7 + draft-mtp + mtmd)
// Links against copied prebuilt llama.dll, mtmd.dll, llama-common.dll, ggml-hip.dll.
// Binary stdin -> JSON-lines stdout IPC: zero HTTP, zero JPEG, zero base64.

#include "llama.h"
#include "mtmd.h"
#include "mtmd-helper.h"
#include "common.h"
#include "arg.h"
#include "log.h"
#include "speculative.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#include <memory>
#include <process.h>
#include <random>
#include <string>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#include <intrin.h>
#endif

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

struct TickProfile {
    double tok_ms = 0.0;
    double txt0_ms = 0.0;
    double txt0_mtp_ms = 0.0;
    double img_enc_ms = 0.0;
    double img_dec_ms = 0.0;
    double img_mtp_ms = 0.0;
    double txt_mid_ms = 0.0;
    double txt_mid_mtp_ms = 0.0;
    double aud_enc_ms = 0.0;
    double aud_dec_ms = 0.0;
    double aud_mtp_ms = 0.0;
    double txt1_ms = 0.0;
    double txt1_mtp_ms = 0.0;
    double draft_ms = 0.0;
    double verify_ms = 0.0;
    double argmax_ms = 0.0;
    double seq_rm_ms = 0.0;
    int32_t verify_steps = 0;
    int32_t topk_hits = 0;
    int32_t topk_misses = 0;
    int32_t n_chunks = 0;
    int32_t n_img_tok = 0;
    int32_t n_aud_tok = 0;
};

static void log_to_stderr(ggml_log_level level, const char * text, void *) {
    if (level == GGML_LOG_LEVEL_DEBUG) return;
    std::fputs(text, stderr);
    std::fflush(stderr);
}

static bool read_exact(void * dst, size_t n) {
    uint8_t * p = static_cast<uint8_t *>(dst);
    size_t got = 0;
    while (got < n) {
        size_t r = std::fread(p + got, 1, n - got, stdin);
        if (r == 0) return false;
        got += r;
    }
    return true;
}

static bool read_u32(uint32_t & out) {
    return read_exact(&out, sizeof(uint32_t));
}

static constexpr uint32_t MAX_STR_LEN       = 1u << 20;      // 1 MiB
static constexpr uint32_t MAX_IMAGES        = 8u;
static constexpr uint32_t MAX_IMAGE_DIM     = 4096u;
static constexpr uint32_t MAX_AUDIO_SAMPLES = 16000u * 60u;  // 60 s @ 16 kHz
static constexpr uint32_t MAX_GEN_TOKENS    = 2048u;

static bool read_str(std::string & out) {
    uint32_t len = 0;
    if (!read_u32(len)) return false;
    if (len > MAX_STR_LEN) {
        std::fprintf(stderr, "[echosight_runner] IPC string length %u exceeds limit %u\n", len, MAX_STR_LEN);
        return false;
    }
    out.resize(len);
    if (len == 0) return true;
    return read_exact(out.data(), len);
}

static std::string json_escape(const std::string & s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b";  break;
            case '\f': out += "\\f";  break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

static llama_token argmax_logits(const float * logits, int32_t n_vocab) {
    if (n_vocab <= 0) return 0;
#ifdef __AVX2__
    int32_t i = 0;
    __m256 vmax0 = _mm256_set1_ps(logits[0]);
    __m256 vmax1 = vmax0;
    __m256 vmax2 = vmax0;
    __m256 vmax3 = vmax0;
    for (; i + 32 <= n_vocab; i += 32) {
        vmax0 = _mm256_max_ps(vmax0, _mm256_loadu_ps(logits + i));
        vmax1 = _mm256_max_ps(vmax1, _mm256_loadu_ps(logits + i + 8));
        vmax2 = _mm256_max_ps(vmax2, _mm256_loadu_ps(logits + i + 16));
        vmax3 = _mm256_max_ps(vmax3, _mm256_loadu_ps(logits + i + 24));
    }
    __m256 vmax = _mm256_max_ps(_mm256_max_ps(vmax0, vmax1), _mm256_max_ps(vmax2, vmax3));
    for (; i + 8 <= n_vocab; i += 8) {
        vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(logits + i));
    }
    alignas(32) float lanes[8];
    _mm256_store_ps(lanes, vmax);
    float max_v = lanes[0];
    for (int k = 1; k < 8; ++k) {
        if (lanes[k] > max_v) max_v = lanes[k];
    }
    for (; i < n_vocab; ++i) {
        if (logits[i] > max_v) max_v = logits[i];
    }
    // Locate first index achieving max_v using fast AVX2 equality scan
    const __m256 vtarget = _mm256_set1_ps(max_v);
    int32_t j = 0;
    for (; j + 8 <= n_vocab; j += 8) {
        int mask = _mm256_movemask_ps(_mm256_cmp_ps(_mm256_loadu_ps(logits + j), vtarget, _CMP_EQ_OQ));
        if (mask != 0) {
            unsigned long bit_idx = 0;
            _BitScanForward(&bit_idx, static_cast<unsigned long>(mask));
            return static_cast<llama_token>(j + static_cast<int32_t>(bit_idx));
        }
    }
    for (; j < n_vocab; ++j) {
        if (logits[j] == max_v) return static_cast<llama_token>(j);
    }
    return 0;
#else
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<llama_token>(best);
#endif
}

static llama_token greedy_token_ith(
    llama_context * ctx,
    int32_t ith_topk,
    int32_t ith_fallback,
    int32_t n_vocab,
    bool use_topk,
    TickProfile * prof,
    int32_t ith_topk_alt = -1
) {
    const auto t0 = prof ? Clock::now() : Clock::time_point{};
    llama_token out = 0;
    if (use_topk) {
        const llama_token * ids = nullptr;
        const float * vals = nullptr;
        int32_t nk = llama_get_logits_topk_ith(ctx, ith_topk, &ids, &vals);
        if ((nk < 1 || ids == nullptr) && ith_topk_alt >= 0 && ith_topk_alt != ith_topk) {
            nk = llama_get_logits_topk_ith(ctx, ith_topk_alt, &ids, &vals);
        }
        if (nk >= 1 && ids != nullptr) {
            int32_t best = 0;
            if (nk > 1 && vals != nullptr) {
                for (int32_t j = 1; j < nk; ++j) {
                    if (vals[j] > vals[best]) best = j;
                }
            }
            out = ids[best];
            if (prof) {
                prof->topk_hits++;
                prof->argmax_ms += ms_since(t0);
            }
            return out;
        }
        if (prof) prof->topk_misses++;
    }
    const float * logits = llama_get_logits_ith(ctx, ith_fallback);
    out = logits ? argmax_logits(logits, n_vocab) : 0;
    if (prof) prof->argmax_ms += ms_since(t0);
    return out;
}

static llama_token sample_token_ith(
    llama_context * ctx,
    int32_t ith,
    int32_t n_vocab,
    float temp,
    float top_p,
    int32_t top_k,
    std::mt19937 & rng,
    TickProfile * prof
) {
    const auto t0 = prof ? Clock::now() : Clock::time_point{};
    const float * logits = llama_get_logits_ith(ctx, ith);
    if (!logits || n_vocab <= 0) {
        if (prof) prof->argmax_ms += ms_since(t0);
        return 0;
    }
    const int32_t k = std::min(std::max(top_k > 0 ? top_k : 256, 1), std::min(n_vocab, 256));
    struct Cand { llama_token id; float v; };
    Cand top[256];
    int32_t filled = 0;
    int32_t min_idx = 0;
    float min_v = 0.0f;

    for (int32_t i = 0; i < n_vocab; ++i) {
        const float v = logits[i];
        if (!std::isfinite(v)) continue;
        if (filled < k) {
            top[filled] = { static_cast<llama_token>(i), v };
            if (filled == 0 || v < min_v) {
                min_v = v;
                min_idx = filled;
            }
            filled++;
        } else if (v > min_v) {
            top[min_idx] = { static_cast<llama_token>(i), v };
            min_idx = 0;
            min_v = top[0].v;
            for (int32_t j = 1; j < k; ++j) {
                if (top[j].v < min_v) {
                    min_v = top[j].v;
                    min_idx = j;
                }
            }
        }
    }
    if (filled == 0) {
        if (prof) prof->argmax_ms += ms_since(t0);
        return 0;
    }
    std::sort(top, top + filled, [](const Cand & a, const Cand & b) { return a.v > b.v; });

    const float inv_t = 1.0f / temp;
    const float max_v = top[0].v;
    float probs[256];
    float sum = 0.0f;
    for (int32_t j = 0; j < filled; ++j) {
        const float w = std::exp((top[j].v - max_v) * inv_t);
        probs[j] = w;
        sum += w;
    }
    if (sum <= 0.0f || !std::isfinite(sum)) {
        if (prof) prof->argmax_ms += ms_since(t0);
        return top[0].id;
    }

    int32_t keep = 1;
    float cum = probs[0] / sum;
    float keep_sum = probs[0];
    while (keep < filled && cum < top_p) {
        cum += probs[keep] / sum;
        keep_sum += probs[keep];
        keep++;
    }

    std::uniform_real_distribution<float> dist(0.0f, keep_sum);
    float r = dist(rng);
    float acc = 0.0f;
    llama_token chosen = top[keep - 1].id;
    for (int32_t j = 0; j < keep; ++j) {
        acc += probs[j];
        if (r <= acc) {
            chosen = top[j].id;
            break;
        }
    }
    if (prof) prof->argmax_ms += ms_since(t0);
    return chosen;
}

static bool decode_batch_with_spec(
    llama_context * ctx,
    common_speculative * spec,
    common_batch & batch,
    bool async_mtp,
    bool has_output,
    double * mtp_ms_out = nullptr
) {
    if (spec && async_mtp) {
        common_speculative_sync(spec);
    }
    int32_t ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
    if (ret != 0) {
        return false;
    }
    if (has_output && spec && async_mtp && common_speculative_can_overlap_target(spec)) {
        common_speculative_process_overlap(spec, batch);
        llama_synchronize(ctx);
        common_speculative_finish_target_read(spec);
    } else {
        if (has_output) {
            llama_synchronize(ctx);
        }
        if (spec) {
            const auto tm0 = mtp_ms_out ? Clock::now() : Clock::time_point{};
            if (async_mtp) {
                common_speculative_process_async(spec, batch);
            } else {
                common_speculative_process(spec, batch);
            }
            if (mtp_ms_out) {
                *mtp_ms_out += ms_since(tm0);
            }
        }
    }
    return true;
}

static bool eval_tokens(
    llama_context * ctx,
    common_speculative * spec,
    const llama_token * toks,
    size_t n_toks,
    llama_pos & n_past,
    int32_t n_batch,
    bool logits_last,
    bool async_mtp = false,
    double * mtp_ms_out = nullptr,
    bool force_sync = false,
    int32_t * last_out_idx = nullptr
) {
    if (n_toks == 0) return true;
    size_t off = 0;
    while (off < n_toks) {
        size_t chunk = std::min<size_t>(n_toks - off, static_cast<size_t>(n_batch));
        common_batch batch(ctx);
        bool chunk_has_out = false;
        for (size_t i = 0; i < chunk; ++i) {
            bool is_last = logits_last && (off + i + 1 == n_toks);
            if (is_last) {
                chunk_has_out = true;
                if (last_out_idx) *last_out_idx = static_cast<int32_t>(i);
            }
            batch.add(toks[off + i], n_past + static_cast<llama_pos>(i), 0, is_last);
        }
        if (!decode_batch_with_spec(ctx, spec, batch, async_mtp, chunk_has_out, mtp_ms_out)) {
            return false;
        }
        if (force_sync && !chunk_has_out) {
            llama_synchronize(ctx);
        }
        if (spec && async_mtp && !chunk_has_out) {
            common_speculative_sync(spec);
        }
        n_past += static_cast<llama_pos>(chunk);
        off += chunk;
    }
    return true;
}

struct spec_cb_data {
    common_speculative * spec;
    llama_context * ctx;
    double * mtp_ms_out;
};

static int32_t mtmd_spec_post_decode_cb(const mtmd_helper_embd_batch * b, void * user_data) {
    const auto * data = static_cast<const spec_cb_data *>(user_data);
    if (!data || !data->spec) return 0;
    common_batch batch(data->ctx);
    for (int32_t i = 0; i < b->n_tokens; ++i) {
        llama_pos pos[GGML_MROPE_SECTIONS] = { 0, 0, 0, 0 };
        for (int32_t j = 0; j < b->n_pos; ++j) {
            pos[j] = b->pos[j * b->n_tokens + i];
        }
        batch.add_embd({ b->embd + static_cast<size_t>(i) * b->n_embd, 1, static_cast<size_t>(b->n_embd) }, pos, b->seq_id, false);
    }
    const auto tm0 = data->mtp_ms_out ? Clock::now() : Clock::time_point{};
    const bool ok = common_speculative_process(data->spec, batch);
    if (data->mtp_ms_out) {
        *data->mtp_ms_out += ms_since(tm0);
    }
    return ok ? 0 : 1;
}

static bool eval_mtmd_chunks(
    mtmd_context * mctx,
    llama_context * ctx,
    common_speculative * spec,
    const mtmd_input_chunks * chunks,
    llama_pos & n_past,
    int32_t n_batch,
    bool logits_last,
    int32_t & total_tokens_out,
    bool async_mtp = false,
    TickProfile * prof = nullptr,
    bool prof_sync = false,
    const llama_tokens * prefix_toks = nullptr,
    int32_t * last_out_idx = nullptr
) {
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    if (prof) prof->n_chunks = static_cast<int32_t>(n_chunks);
    total_tokens_out = 0;
    bool seen_media = false;
    bool prefix_consumed = (prefix_toks == nullptr || prefix_toks->empty());
    llama_tokens merged_buf;
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        const bool is_last_chunk = (i + 1 == n_chunks);
        const auto ctype = mtmd_input_chunk_get_type(ch);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_tok = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &n_tok);
            const llama_token * eval_ptr = toks;
            size_t eval_len = n_tok;
            if (!prefix_consumed) {
                merged_buf.clear();
                merged_buf.reserve(prefix_toks->size() + n_tok);
                merged_buf.insert(merged_buf.end(), prefix_toks->begin(), prefix_toks->end());
                merged_buf.insert(merged_buf.end(), toks, toks + n_tok);
                eval_ptr = merged_buf.data();
                eval_len = merged_buf.size();
                prefix_consumed = true;
            }
            double * t_ptr = nullptr;
            double * m_ptr = nullptr;
            if (prof) {
                if (!seen_media) {
                    t_ptr = &prof->txt0_ms;
                    m_ptr = &prof->txt0_mtp_ms;
                } else if (is_last_chunk) {
                    t_ptr = &prof->txt1_ms;
                    m_ptr = &prof->txt1_mtp_ms;
                } else {
                    t_ptr = &prof->txt_mid_ms;
                    m_ptr = &prof->txt_mid_mtp_ms;
                }
            }
            const auto t0 = t_ptr ? Clock::now() : Clock::time_point{};
            if (!eval_tokens(
                    ctx,
                    spec,
                    eval_ptr,
                    eval_len,
                    n_past,
                    n_batch,
                    logits_last && is_last_chunk,
                    async_mtp,
                    m_ptr,
                    prof_sync,
                    (logits_last && is_last_chunk) ? last_out_idx : nullptr
                )) {
                return false;
            }
            if (t_ptr) *t_ptr += ms_since(t0);
            total_tokens_out += static_cast<int32_t>(n_tok);
        } else {
            if (!prefix_consumed) {
                const auto t0 = prof ? Clock::now() : Clock::time_point{};
                if (!eval_tokens(ctx, spec, prefix_toks->data(), prefix_toks->size(), n_past, n_batch, false, async_mtp, prof ? &prof->txt0_mtp_ms : nullptr, prof_sync)) {
                    return false;
                }
                if (prof) prof->txt0_ms += ms_since(t0);
                prefix_consumed = true;
            }
            seen_media = true;
            const bool is_audio = (ctype == MTMD_INPUT_CHUNK_TYPE_AUDIO);
            double * enc_ptr = prof ? (is_audio ? &prof->aud_enc_ms : &prof->img_enc_ms) : nullptr;
            double * dec_ptr = prof ? (is_audio ? &prof->aud_dec_ms : &prof->img_dec_ms) : nullptr;
            double * mtp_ptr = prof ? (is_audio ? &prof->aud_mtp_ms : &prof->img_mtp_ms) : nullptr;
            const auto te0 = enc_ptr ? Clock::now() : Clock::time_point{};
            if (mtmd_encode_chunk(mctx, ch) != 0) {
                std::fprintf(stderr, "[echosight_runner] mtmd_encode_chunk failed on chunk %zu\n", i);
                return false;
            }
            if (enc_ptr) *enc_ptr += ms_since(te0);
            float * embd = mtmd_get_output_embd(mctx);
            if (!embd) {
                std::fprintf(stderr, "[echosight_runner] mtmd_get_output_embd returned null\n");
                return false;
            }
            spec_cb_data cb_data = { spec, ctx, mtp_ptr };
            llama_pos new_n_past = n_past;
            const auto td0 = dec_ptr ? Clock::now() : Clock::time_point{};
            int32_t res = mtmd_helper_decode_image_chunk(
                mctx,
                ctx,
                ch,
                embd,
                n_past,
                0,
                n_batch,
                &new_n_past,
                spec ? mtmd_spec_post_decode_cb : nullptr,
                spec ? &cb_data : nullptr
            );
            if (prof_sync && res == 0) {
                llama_synchronize(ctx);
            }
            if (dec_ptr) *dec_ptr += ms_since(td0);
            if (res != 0) {
                std::fprintf(stderr, "[echosight_runner] mtmd_helper_decode_image_chunk failed: %d\n", res);
                return false;
            }
            const int32_t ch_toks = static_cast<int32_t>(mtmd_input_chunk_get_n_tokens(ch));
            if (prof) {
                if (is_audio) prof->n_aud_tok += ch_toks;
                else prof->n_img_tok += ch_toks;
            }
            total_tokens_out += ch_toks;
            n_past = new_n_past;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    _setmode(_fileno(stdin), _O_BINARY);
    std::setvbuf(stdin, nullptr, _IOFBF, 2u * 1024u * 1024u);

    llama_log_set(log_to_stderr, nullptr);
    mtmd_helper_log_set(log_to_stderr, nullptr);
    common_log_set_stdo(common_log_main(), false);

    common_params params;
    // Sensible defaults for EchoSight stateful SWA runner
    params.swa_full = false;
    params.n_parallel = 1;

    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_SERVER)) {
        std::fprintf(stderr, "[echosight_runner] failed to parse CLI arguments\n");
        return 1;
    }

    llama_backend_init();

    const auto t_load0 = Clock::now();
    auto llama_init = common_init_from_params(params);
    llama_model * model = llama_init->model();
    llama_context * ctx = llama_init->context();
    if (!model || !ctx) {
        std::fprintf(stderr, "[echosight_runner] failed to load model or context\n");
        return 1;
    }

    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t n_batch = static_cast<int32_t>(llama_n_batch(ctx));
    const int32_t n_ctx   = static_cast<int32_t>(llama_n_ctx(ctx));

    // Optional MTP / Speculative Drafter
    common_speculative_init_result_ptr spec_init;
    common_speculative * spec = nullptr;
    int32_t spec_n_max = 0;

    if (!params.speculative.types.empty()) {
        common_params params_dft = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(params_dft, model, ctx);
        if (spec_init && spec_init->context()) {
            params.speculative.draft.ctx_tgt = ctx;
            params.speculative.draft.ctx_dft = spec_init->context();
            spec = common_speculative_init(params.speculative, 1);
            if (spec) {
                spec_n_max = common_speculative_n_max(spec);
                std::fprintf(stderr, "[echosight_runner] speculative enabled: n_max=%d\n", spec_n_max);
            }
        } else {
            std::fprintf(stderr, "[echosight_runner] WARNING: speculative init failed; continuing without MTP\n");
        }
    }

    // Optional multimodal (mmproj) context
    mtmd_context * mctx = nullptr;
    if (!params.mmproj.path.empty()) {
        mtmd_context_params mparams = mtmd_context_params_default();
        mparams.use_gpu = params.mmproj_use_gpu;
        mparams.n_threads = params.cpuparams.n_threads;
        mparams.flash_attn_type = params.flash_attn_type;
        mparams.warmup = true;
        if (params.image_max_tokens > 0) {
            mparams.image_max_tokens = params.image_max_tokens;
        }
        if (params.image_min_tokens > 0) {
            mparams.image_min_tokens = params.image_min_tokens;
        }
        if (!params.devices.empty()) {
            mparams.device = params.devices[0];
        }
        mctx = mtmd_init_from_file(params.mmproj.path.c_str(), model, mparams);
        if (!mctx) {
            std::fprintf(stderr, "[echosight_runner] failed to initialize mmproj: %s\n", params.mmproj.path.c_str());
            return 1;
        }
        std::fprintf(
            stderr,
            "[echosight_runner] mmproj loaded: vision=%d audio=%d sr=%d img_max_tok=%d\n",
            mtmd_support_vision(mctx) ? 1 : 0,
            mtmd_support_audio(mctx) ? 1 : 0,
            mtmd_get_audio_sample_rate(mctx),
            mparams.image_max_tokens
        );
    }

    const char * env_async = std::getenv("ECHOSIGHT_ASYNC_MTP");
    const bool async_mtp_requested = (env_async != nullptr && std::strcmp(env_async, "1") == 0);
    const bool can_mtp_overlap = (spec != nullptr && common_speculative_can_overlap_target(spec));
    const bool async_mtp = async_mtp_requested && can_mtp_overlap;
    const bool mtp_overlap = async_mtp;
    if (async_mtp_requested && !can_mtp_overlap) {
        std::fprintf(
            stderr,
            "[echosight_runner] ECHOSIGHT_ASYNC_MTP=1 requested but target/draft overlap is unsupported; "
            "disabling async_mtp to avoid fallback sync overhead\n"
        );
    }

    const char * env_prof = std::getenv("ECHOSIGHT_PROFILE");
    const bool profile_enabled = (env_prof != nullptr && std::strcmp(env_prof, "1") == 0);

    const char * env_prof_sync = std::getenv("ECHOSIGHT_PROF_SYNC");
    const bool prof_sync_enabled = profile_enabled && (env_prof_sync != nullptr && std::strcmp(env_prof_sync, "1") == 0);

    const char * env_fuse_post = std::getenv("ECHOSIGHT_FUSE_POST_TOKS");
    const bool fuse_post_toks = (env_fuse_post != nullptr && std::strcmp(env_fuse_post, "1") == 0);

    const char * env_temp = std::getenv("ECHOSIGHT_TEMP");
    float sample_temp = 0.0f;
    if (env_temp != nullptr && env_temp[0] != '\0') {
        const float parsed_t = std::strtof(env_temp, nullptr);
        if (std::isfinite(parsed_t) && parsed_t > 0.0f) {
            sample_temp = parsed_t;
        }
    }
    const char * env_top_p = std::getenv("ECHOSIGHT_TOP_P");
    float sample_top_p = 0.95f;
    if (env_top_p != nullptr && env_top_p[0] != '\0') {
        const float parsed_p = std::strtof(env_top_p, nullptr);
        if (std::isfinite(parsed_p) && parsed_p > 0.0f && parsed_p <= 1.0f) {
            sample_top_p = parsed_p;
        }
    }
    const char * env_top_k = std::getenv("ECHOSIGHT_TOP_K");
    int32_t sample_top_k = 40;
    if (env_top_k != nullptr && env_top_k[0] != '\0') {
        sample_top_k = std::atoi(env_top_k);
    }
    const char * env_seed = std::getenv("ECHOSIGHT_SEED");
    uint32_t sample_seed = 0;
    if (env_seed != nullptr && env_seed[0] != '\0') {
        sample_seed = static_cast<uint32_t>(std::strtoul(env_seed, nullptr, 10));
    }
    const bool sampling_enabled = (sample_temp > 0.0f);
    if (sample_seed == 0) {
        sample_seed = static_cast<uint32_t>(Clock::now().time_since_epoch().count() & 0xffffffffu)
                    ^ static_cast<uint32_t>(_getpid());
    }
    std::mt19937 sample_rng(sample_seed);

    const char * env_topk = std::getenv("ECHOSIGHT_LOGITS_TOPK");
    const bool topk_requested = (env_topk != nullptr && std::strcmp(env_topk, "1") == 0);
    bool logits_topk_enabled = false;
    if (topk_requested && sampling_enabled) {
        std::fprintf(
            stderr,
            "[echosight_runner] ECHOSIGHT_TEMP=%.2f > 0 disables ECHOSIGHT_LOGITS_TOPK=1 (full logits needed for sampling)\n",
            sample_temp
        );
    } else if (topk_requested) {
        logits_topk_enabled = llama_set_logits_topk(ctx, 1);
        std::fprintf(
            stderr,
            "[echosight_runner] ECHOSIGHT_LOGITS_TOPK=1 -> llama_set_logits_topk(ctx, 1) returned %s\n",
            logits_topk_enabled ? "true" : "false"
        );
    }
    if (sampling_enabled) {
        std::fprintf(
            stderr,
            "[echosight_runner] opt-in action sampling enabled (post-<|action_start|>): temp=%.2f top_p=%.2f top_k=%d seed=%u\n",
            sample_temp,
            sample_top_p,
            sample_top_k,
            sample_seed
        );
    }

    const double load_ms = ms_since(t_load0);
    std::printf(
        "{\"ok\":true,\"event\":\"READY\",\"load_ms\":%.1f,\"n_ctx\":%d,\"swa_full\":%s,\"n_swa\":%d,\"mtp_n_max\":%d,\"async_mtp\":%s,\"mtp_overlap\":%s,\"logits_topk\":%s,\"fuse_post_toks\":%s,\"sample_temp\":%.2f,\"sample_top_p\":%.2f,\"sample_top_k\":%d,\"img_max_tok\":%d}\n",
        load_ms,
        n_ctx,
        params.swa_full ? "true" : "false",
        llama_model_n_swa(model),
        spec_n_max,
        async_mtp ? "true" : "false",
        mtp_overlap ? "true" : "false",
        logits_topk_enabled ? "true" : "false",
        fuse_post_toks ? "true" : "false",
        sample_temp,
        sample_top_p,
        sample_top_k,
        params.image_max_tokens
    );
    std::fflush(stdout);

    llama_pos zone_a_pos = 0;
    llama_pos n_past = 0;
    llama_tokens zone_a_toks;
    llama_tokens pending_post_toks;
    llama_tokens turn_close_toks = common_tokenize(vocab, "<turn|>\n", false, true);
    llama_tokens thought_close_toks = common_tokenize(vocab, "\n<channel|>", false, true);

    auto logical_n_past = [&]() -> llama_pos {
        return n_past + static_cast<llama_pos>(pending_post_toks.size());
    };

    auto flush_pending_post_toks = [&]() -> bool {
        if (pending_post_toks.empty()) return true;
        const bool ok_f = eval_tokens(ctx, spec, pending_post_toks.data(), pending_post_toks.size(), n_past, n_batch, false, async_mtp);
        pending_post_toks.clear();
        return ok_f;
    };

    auto rollback_kv = [&](llama_pos target_pos) {
        pending_post_toks.clear();
        llama_memory_t mem = llama_get_memory(ctx);
        if (spec && async_mtp) {
            common_speculative_sync(spec);
        }
        llama_memory_seq_rm(mem, 0, target_pos, -1);
        if (spec_init && spec_init->context()) {
            llama_memory_seq_rm(llama_get_memory(spec_init->context()), 0, target_pos, -1);
        }
        n_past = target_pos;
    };

    auto reset_zone_b = [&]() -> bool {
        pending_post_toks.clear();
        llama_memory_t mem = llama_get_memory(ctx);
        if (spec && async_mtp) {
            common_speculative_sync(spec);
        }
        // Under swa_full=false, kv_swa ring-buffer evicts [0..zone_a_pos-1] once n_past > size_swa (2048).
        // llama_memory_seq_pos_min delegates to kv_swa; if != 0, clear and re-eval cached Zone A tokens.
        const llama_pos pos_min = llama_memory_seq_pos_min(mem, 0);
        if (!zone_a_toks.empty() && (pos_min != 0 || zone_a_pos == 0)) {
            llama_memory_clear(mem, false);
            if (spec_init && spec_init->context()) {
                llama_memory_clear(llama_get_memory(spec_init->context()), false);
            }
            n_past = 0;
            if (!eval_tokens(ctx, spec, zone_a_toks.data(), zone_a_toks.size(), n_past, n_batch, false, async_mtp)) {
                llama_memory_clear(mem, false);
                n_past = 0;
                zone_a_pos = 0;
                return false;
            }
            zone_a_pos = n_past;
            return true;
        }
        llama_memory_seq_rm(mem, 0, zone_a_pos, -1);
        if (spec_init && spec_init->context()) {
            llama_memory_seq_rm(llama_get_memory(spec_init->context()), 0, zone_a_pos, -1);
        }
        n_past = zone_a_pos;
        return true;
    };

    int exit_code = 0;
    char cmd[5] = {0};
    std::vector<uint8_t> rgb_scratch;
    std::vector<float> pcm_scratch;
    while (read_exact(cmd, 4)) {
        cmd[4] = '\0';

        if (std::strcmp(cmd, "QUIT") == 0) {
            std::printf("{\"ok\":true,\"cmd\":\"QUIT\"}\n");
            std::fflush(stdout);
            break;
        }

        if (std::strcmp(cmd, "PING") == 0) {
            std::printf(
                "{\"ok\":true,\"cmd\":\"PING\",\"n_past\":%d,\"zone_a_pos\":%d,\"n_ctx\":%d,"
                "\"swa_full\":%s,\"mtp_n_max\":%d,\"async_mtp\":%s,\"mtp_overlap\":%s,\"logits_topk\":%s,\"fuse_post_toks\":%s,\"img_max_tok\":%d}\n",
                logical_n_past(),
                zone_a_pos,
                n_ctx,
                params.swa_full ? "true" : "false",
                spec_n_max,
                async_mtp ? "true" : "false",
                mtp_overlap ? "true" : "false",
                logits_topk_enabled ? "true" : "false",
                fuse_post_toks ? "true" : "false",
                params.image_max_tokens
            );
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "INIT") == 0) {
            std::string sys_text;
            if (!read_str(sys_text)) { exit_code = 1; break; }
            const auto t0 = Clock::now();

            pending_post_toks.clear();
            llama_memory_t mem = llama_get_memory(ctx);
            if (spec && async_mtp) {
                common_speculative_sync(spec);
            }
            llama_memory_clear(mem, false);
            if (spec_init && spec_init->context()) {
                llama_memory_clear(llama_get_memory(spec_init->context()), false);
            }
            n_past = 0;
            zone_a_pos = 0;
            zone_a_toks.clear();

            std::string prompt = "<|turn>system\n" + sys_text + "<turn|>\n";
            llama_tokens toks = common_tokenize(vocab, prompt, true, true);
            if (!eval_tokens(ctx, spec, toks.data(), toks.size(), n_past, n_batch, false, async_mtp)) {
                llama_memory_clear(mem, false);
                n_past = 0;
                zone_a_pos = 0;
                std::printf("{\"ok\":false,\"cmd\":\"INIT\",\"error\":\"eval_failed\"}\n");
                std::fflush(stdout);
                continue;
            }
            zone_a_toks = std::move(toks);
            zone_a_pos = n_past;
            std::printf("{\"ok\":true,\"cmd\":\"INIT\",\"zone_a_pos\":%d,\"ms\":%.2f}\n", zone_a_pos, ms_since(t0));
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "RSTB") == 0) {
            const auto t0 = Clock::now();
            if (!reset_zone_b()) {
                std::printf("{\"ok\":false,\"cmd\":\"RSTB\",\"error\":\"zone_a_reinit_failed\"}\n");
                std::fflush(stdout);
                continue;
            }
            std::printf("{\"ok\":true,\"cmd\":\"RSTB\",\"n_past\":%d,\"ms\":%.2f}\n", n_past, ms_since(t0));
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "PRUN") == 0) {
            uint32_t p0 = 0, p1 = 0, pflags = 0;
            if (!read_u32(p0) || !read_u32(p1) || !read_u32(pflags)) { exit_code = 1; break; }
            const auto t0 = Clock::now();
            if (!flush_pending_post_toks()) {
                std::printf("{\"ok\":false,\"cmd\":\"PRUN\",\"error\":\"pending_flush_failed\"}\n");
                std::fflush(stdout);
                continue;
            }
            if (p0 > static_cast<uint32_t>(INT32_MAX) || p1 > static_cast<uint32_t>(INT32_MAX)) {
                std::printf("{\"ok\":false,\"cmd\":\"PRUN\",\"error\":\"invalid_range\"}\n");
                std::fflush(stdout);
                continue;
            }
            const llama_pos pos0 = static_cast<llama_pos>(p0);
            const llama_pos pos1 = static_cast<llama_pos>(p1);
            if (pos0 < zone_a_pos || pos0 >= pos1 || pos1 > n_past) {
                std::printf("{\"ok\":false,\"cmd\":\"PRUN\",\"error\":\"invalid_range\"}\n");
                std::fflush(stdout);
                continue;
            }
            llama_memory_t mem = llama_get_memory(ctx);
            if (spec && async_mtp) {
                common_speculative_sync(spec);
            }
            const bool tgt_rm = llama_memory_seq_rm(mem, 0, pos0, pos1);
            bool dft_rm = true;
            // Always keep shared-KV draft metadata synchronized unless bit 1 (flags=2) explicitly skips it for debug.
            const bool prune_dft = (pflags & 2u) == 0;
            if (prune_dft && spec_init && spec_init->context()) {
                dft_rm = llama_memory_seq_rm(llama_get_memory(spec_init->context()), 0, pos0, pos1);
            }
            const llama_pos pos_min = llama_memory_seq_pos_min(mem, 0);
            const llama_pos pos_max = llama_memory_seq_pos_max(mem, 0);
            const int32_t n_cells = llama_memory_n_cells_used(mem, nullptr, 0, nullptr);
            std::printf(
                "{\"ok\":%s,\"cmd\":\"PRUN\",\"tgt_rm\":%s,\"dft_rm\":%s,\"pos_min\":%d,\"pos_max\":%d,\"n_cells\":%d,\"can_shift\":%s,\"ms\":%.2f}\n",
                (tgt_rm && dft_rm) ? "true" : "false",
                tgt_rm ? "true" : "false",
                dft_rm ? "true" : "false",
                pos_min,
                pos_max,
                n_cells,
                llama_memory_can_shift(mem) ? "true" : "false",
                ms_since(t0)
            );
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "TICK") == 0) {
            uint32_t flags = 0, max_tokens = 28, n_images = 0, n_audio_samples = 0;
            if (!read_u32(flags) || !read_u32(max_tokens) || !read_u32(n_images)) { exit_code = 1; break; }
            if (n_images > MAX_IMAGES) {
                std::fprintf(stderr, "[echosight_runner] n_images %u exceeds limit %u\n", n_images, MAX_IMAGES);
                exit_code = 1;
                break;
            }
            max_tokens = std::min(max_tokens, MAX_GEN_TOKENS);

            std::vector<mtmd_bitmap *> bitmaps;
            bitmaps.reserve(n_images + 1);
            bool io_ok = true;
            for (uint32_t i = 0; i < n_images; ++i) {
                uint32_t w = 0, h = 0;
                if (!read_u32(w) || !read_u32(h)) { io_ok = false; break; }
                if (w == 0 || h == 0 || w > MAX_IMAGE_DIM || h > MAX_IMAGE_DIM) {
                    std::fprintf(stderr, "[echosight_runner] invalid image dims %ux%u\n", w, h);
                    io_ok = false;
                    break;
                }
                const size_t rgb_bytes = static_cast<size_t>(w) * static_cast<size_t>(h) * 3u;
                if (rgb_scratch.size() < rgb_bytes) {
                    rgb_scratch.resize(rgb_bytes);
                }
                if (!read_exact(rgb_scratch.data(), rgb_bytes)) { io_ok = false; break; }
                mtmd_bitmap * bmp = mtmd_bitmap_init(w, h, rgb_scratch.data());
                if (!bmp) {
                    std::fprintf(stderr, "[echosight_runner] mtmd_bitmap_init returned null\n");
                    io_ok = false;
                    break;
                }
                bitmaps.push_back(bmp);
            }
            if (!io_ok || !read_u32(n_audio_samples)) {
                for (auto * b : bitmaps) mtmd_bitmap_free(b);
                exit_code = 1;
                break;
            }
            if (n_audio_samples > MAX_AUDIO_SAMPLES) {
                std::fprintf(stderr, "[echosight_runner] n_audio_samples %u exceeds limit %u\n", n_audio_samples, MAX_AUDIO_SAMPLES);
                for (auto * b : bitmaps) mtmd_bitmap_free(b);
                exit_code = 1;
                break;
            }
            if (n_audio_samples > 0) {
                if (pcm_scratch.size() < n_audio_samples) {
                    pcm_scratch.resize(n_audio_samples);
                }
                if (!read_exact(pcm_scratch.data(), static_cast<size_t>(n_audio_samples) * sizeof(float))) {
                    for (auto * b : bitmaps) mtmd_bitmap_free(b);
                    exit_code = 1;
                    break;
                }
                mtmd_bitmap * abmp = mtmd_bitmap_init_from_audio(n_audio_samples, pcm_scratch.data());
                if (!abmp) {
                    std::fprintf(stderr, "[echosight_runner] mtmd_bitmap_init_from_audio returned null\n");
                    for (auto * b : bitmaps) mtmd_bitmap_free(b);
                    exit_code = 1;
                    break;
                }
                bitmaps.push_back(abmp);
            }
            std::string user_text, stop_str;
            if (!read_str(user_text) || !read_str(stop_str)) {
                for (auto * b : bitmaps) mtmd_bitmap_free(b);
                exit_code = 1;
                break;
            }

            const auto t_start = Clock::now();
            TickProfile prof_buf;
            TickProfile * prof = profile_enabled ? &prof_buf : nullptr;
            const bool l0_prefill = (flags & 1u) != 0;
            const bool reset_first = (flags & 2u) != 0;

            std::string turn_prompt = "<|turn>user\n";
            const char * marker = mctx ? mtmd_default_marker() : "<__media__>";
            for (size_t i = 0; i < bitmaps.size(); ++i) {
                turn_prompt += marker;
            }
            turn_prompt += user_text;
            turn_prompt += "<turn|>\n<|turn>model\n";
            if (l0_prefill) {
                turn_prompt += "<|channel>thought\n<channel|>";
            }

            // Tokenize BEFORE checking n_ctx margin so exact prompt_tok + max_tokens fits cleanly.
            mtmd_input_chunks * chunks = nullptr;
            llama_tokens text_toks;
            int32_t est_prompt_tok = 0;
            bool tok_ok = true;
            const auto t_tok0 = prof ? Clock::now() : Clock::time_point{};
            if (mctx && !bitmaps.empty()) {
                chunks = mtmd_input_chunks_init();
                mtmd_input_text inp = { turn_prompt.c_str(), turn_prompt.size(), false, true };
                int32_t tok_res = mtmd_tokenize(mctx, chunks, &inp, bitmaps.data(), bitmaps.size());
                if (tok_res != 0) {
                    std::fprintf(stderr, "[echosight_runner] mtmd_tokenize failed: %d\n", tok_res);
                    tok_ok = false;
                } else {
                    const size_t nc = mtmd_input_chunks_size(chunks);
                    for (size_t ci = 0; ci < nc; ++ci) {
                        est_prompt_tok += static_cast<int32_t>(mtmd_input_chunk_get_n_tokens(mtmd_input_chunks_get(chunks, ci)));
                    }
                }
            } else {
                text_toks = common_tokenize(vocab, turn_prompt, false, true);
                est_prompt_tok = static_cast<int32_t>(text_toks.size());
            }
            if (prof) prof->tok_ms = ms_since(t_tok0);

            for (auto * b : bitmaps) mtmd_bitmap_free(b);

            if (!tok_ok) {
                if (chunks) mtmd_input_chunks_free(chunks);
                std::printf("{\"ok\":false,\"cmd\":\"TICK\",\"error\":\"tokenize_failed\"}\n");
                std::fflush(stdout);
                continue;
            }

            if (reset_first || logical_n_past() + est_prompt_tok + static_cast<llama_pos>(max_tokens) + 16 >= n_ctx) {
                if (!reset_zone_b()) {
                    if (chunks) mtmd_input_chunks_free(chunks);
                    std::printf("{\"ok\":false,\"cmd\":\"TICK\",\"error\":\"zone_a_reinit_failed\"}\n");
                    std::fflush(stdout);
                    continue;
                }
            }

            const llama_pos saved_n_past = n_past;
            llama_tokens saved_pending = pending_post_toks;
            int32_t prompt_tok = 0;
            int32_t last_out_idx = -1;
            bool ok = true;
            if (chunks) {
                ok = eval_mtmd_chunks(
                    mctx,
                    ctx,
                    spec,
                    chunks,
                    n_past,
                    n_batch,
                    true,
                    prompt_tok,
                    async_mtp,
                    prof,
                    prof_sync_enabled,
                    pending_post_toks.empty() ? nullptr : &pending_post_toks,
                    &last_out_idx
                );
                mtmd_input_chunks_free(chunks);
            } else {
                prompt_tok = static_cast<int32_t>(text_toks.size());
                const llama_token * eval_ptr = text_toks.data();
                size_t eval_len = text_toks.size();
                llama_tokens merged_text;
                if (!pending_post_toks.empty()) {
                    merged_text.reserve(pending_post_toks.size() + text_toks.size());
                    merged_text.insert(merged_text.end(), pending_post_toks.begin(), pending_post_toks.end());
                    merged_text.insert(merged_text.end(), text_toks.begin(), text_toks.end());
                    eval_ptr = merged_text.data();
                    eval_len = merged_text.size();
                }
                const auto tt0 = prof ? Clock::now() : Clock::time_point{};
                ok = eval_tokens(ctx, spec, eval_ptr, eval_len, n_past, n_batch, true, async_mtp, prof ? &prof->txt0_mtp_ms : nullptr, prof_sync_enabled, &last_out_idx);
                if (prof) prof->txt0_ms = ms_since(tt0);
            }

            if (!ok) {
                rollback_kv(saved_n_past);
                pending_post_toks = std::move(saved_pending);
                std::printf("{\"ok\":false,\"cmd\":\"TICK\",\"error\":\"prefill_failed\"}\n");
                std::fflush(stdout);
                continue;
            }
            pending_post_toks.clear();

            // Sample first token immediately after prefill -> TTFT
            std::string generated;
            llama_tokens gen_toks;
            gen_toks.reserve(max_tokens);
            int32_t draft_acc_total = 0;
            int32_t draft_tot_total = 0;

            llama_token cur_tok = greedy_token_ith(ctx, -1, -1, n_vocab, logits_topk_enabled, prof, last_out_idx);
            bool cur_tok_in_kv = false;
            const double ttft_ms = ms_since(t_start);
            const auto t_dec0 = Clock::now();

            bool hit_stop = false;
            if (llama_vocab_is_eog(vocab, cur_tok)) {
                hit_stop = true;
            } else {
                gen_toks.push_back(cur_tok);
                generated += common_token_to_piece(vocab, cur_tok, true);
                if (!stop_str.empty() && generated.find(stop_str) != std::string::npos) {
                    hit_stop = true;
                }
            }

            llama_tokens draft_tokens;
            llama_memory_t mem = llama_get_memory(ctx);

            while (!hit_stop && gen_toks.size() < max_tokens) {
                draft_tokens.clear();
                const int32_t rem = static_cast<int32_t>(max_tokens - gen_toks.size());

                if (spec && spec_n_max > 0 && rem > 1) {
                    auto & dparams = common_speculative_get_draft_params(spec, 0);
                    dparams.drafting = true;
                    dparams.pos0     = n_past;
                    dparams.id_last  = cur_tok;
                    dparams.n_max    = std::min(spec_n_max, rem - 1);
                    dparams.prompt   = nullptr;
                    dparams.result   = &draft_tokens;
                    dparams.result_q = nullptr;
                    dparams.temp     = 0.0f;
                    const auto td0 = prof ? Clock::now() : Clock::time_point{};
                    common_speculative_draft(spec);
                    if (prof) prof->draft_ms += ms_since(td0);
                }

                common_batch batch(ctx);
                batch.add(cur_tok, n_past, 0, true);
                for (size_t i = 0; i < draft_tokens.size(); ++i) {
                    batch.add(draft_tokens[i], n_past + 1 + static_cast<llama_pos>(i), 0, true);
                }

                const auto tv0 = prof ? Clock::now() : Clock::time_point{};
                if (!decode_batch_with_spec(ctx, spec, batch, async_mtp, true)) {
                    ok = false;
                    break;
                }
                if (prof) {
                    prof->verify_ms += ms_since(tv0);
                    prof->verify_steps++;
                }
                cur_tok_in_kv = true;

                const size_t n_draft = draft_tokens.size();
                draft_tot_total += static_cast<int32_t>(n_draft);

                size_t n_accepted = 0;
                llama_token next_tok = LLAMA_TOKEN_NULL;
                bool matched_all = true;

                for (size_t i = 0; i < n_draft; ++i) {
                    const int32_t idx = static_cast<int32_t>(i);
                    const bool sample_now = sampling_enabled && (generated.find("<|action_start|>") != std::string::npos);
                    llama_token tgt = sample_now
                        ? sample_token_ith(ctx, idx, n_vocab, sample_temp, sample_top_p, sample_top_k, sample_rng, prof)
                        : greedy_token_ith(ctx, idx, idx, n_vocab, logits_topk_enabled, prof);
                    if (tgt == draft_tokens[i]) {
                        if (llama_vocab_is_eog(vocab, tgt)) {
                            hit_stop = true;
                            matched_all = false;
                            break;
                        }
                        n_accepted++;
                        gen_toks.push_back(tgt);
                        generated += common_token_to_piece(vocab, tgt, true);
                        if (!stop_str.empty() && generated.find(stop_str) != std::string::npos) {
                            hit_stop = true;
                            matched_all = false;
                            break;
                        }
                        if (gen_toks.size() >= max_tokens) {
                            hit_stop = true;
                            matched_all = false;
                            break;
                        }
                    } else {
                        next_tok = tgt;
                        matched_all = false;
                        break;
                    }
                }

                if (matched_all) {
                    const int32_t last_idx = static_cast<int32_t>(n_draft);
                    const bool sample_now = sampling_enabled && (generated.find("<|action_start|>") != std::string::npos);
                    next_tok = sample_now
                        ? sample_token_ith(ctx, last_idx, n_vocab, sample_temp, sample_top_p, sample_top_k, sample_rng, prof)
                        : greedy_token_ith(ctx, last_idx, last_idx, n_vocab, logits_topk_enabled, prof);
                }

                if (spec && async_mtp) {
                    common_speculative_sync(spec);
                }

                draft_acc_total += static_cast<int32_t>(n_accepted);
                if (spec) {
                    common_speculative_accept(spec, 0, static_cast<uint16_t>(n_accepted));
                }

                // Trim rejected draft tokens (and any unaccepted EOG) from KV cache
                const llama_pos valid_end = n_past + 1 + static_cast<llama_pos>(n_accepted);
                if (n_draft > n_accepted) {
                    const auto tr0 = prof ? Clock::now() : Clock::time_point{};
                    llama_memory_seq_rm(mem, 0, valid_end, -1);
                    if (prof) prof->seq_rm_ms += ms_since(tr0);
                }
                n_past = valid_end;

                if (hit_stop || next_tok == LLAMA_TOKEN_NULL || llama_vocab_is_eog(vocab, next_tok)) {
                    break;
                }

                gen_toks.push_back(next_tok);
                generated += common_token_to_piece(vocab, next_tok, true);
                cur_tok = next_tok;
                cur_tok_in_kv = false;

                if (!stop_str.empty() && generated.find(stop_str) != std::string::npos) {
                    hit_stop = true;
                    break;
                }
            }

            const double decode_ms = ms_since(t_dec0);
            const double e2e_ms    = ms_since(t_start);

            llama_tokens post_toks;
            if (!ok) {
                rollback_kv(saved_n_past);
                pending_post_toks = std::move(saved_pending);
            } else {
                post_toks.reserve(1 + thought_close_toks.size() + turn_close_toks.size());
                // Commit last token ONLY if it is not already in KV
                if (!gen_toks.empty() && !cur_tok_in_kv && !llama_vocab_is_eog(vocab, cur_tok)) {
                    post_toks.push_back(cur_tok);
                }
                // Close an unclosed thought block if L1/L2 hit max_tokens mid-thought
                if (!l0_prefill
                    && generated.find("<|channel>thought") != std::string::npos
                    && generated.find("<channel|>") == std::string::npos
                    && !thought_close_toks.empty()) {
                    post_toks.insert(post_toks.end(), thought_close_toks.begin(), thought_close_toks.end());
                }
                // Close model turn so next TICK appends cleanly
                if (!turn_close_toks.empty()) {
                    post_toks.insert(post_toks.end(), turn_close_toks.begin(), turn_close_toks.end());
                }
            }

            const llama_pos reported_n_past = ok
                ? (n_past + static_cast<llama_pos>(post_toks.size()))
                : logical_n_past();

            const double tok_s = (decode_ms > 0.01 && gen_toks.size() > 1)
                ? (static_cast<double>(gen_toks.size() - 1) * 1000.0 / decode_ms)
                : 0.0;

            // Emit and flush JSON reply immediately after decoding so Python can start
            // executing the 30 Hz action chunk while we commit closing tokens to KV.
            if (prof) {
                std::printf(
                    "{\"ok\":%s,\"text\":\"%s\",\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"e2e_ms\":%.2f,"
                    "\"prompt_tok\":%d,\"n_past\":%d,\"comp_tok\":%zu,\"tok_s\":%.1f,\"draft_acc\":%d,\"draft_tot\":%d,"
                    "\"prof\":{\"tok\":%.2f,\"txt0\":%.2f,\"txt0_mtp\":%.2f,\"img_enc\":%.2f,\"img_dec\":%.2f,\"img_mtp\":%.2f,"
                    "\"txt_mid\":%.2f,\"txt_mid_mtp\":%.2f,\"aud_enc\":%.2f,\"aud_dec\":%.2f,\"aud_mtp\":%.2f,\"txt1\":%.2f,\"txt1_mtp\":%.2f,"
                    "\"draft\":%.2f,\"verify\":%.2f,\"vsteps\":%d,\"argmax\":%.2f,\"topk_h\":%d,\"topk_m\":%d,"
                    "\"seq_rm\":%.2f,\"n_chunks\":%d,\"n_img\":%d,\"n_aud\":%d}}\n",
                    ok ? "true" : "false",
                    json_escape(generated).c_str(),
                    ttft_ms,
                    decode_ms,
                    e2e_ms,
                    prompt_tok,
                    reported_n_past,
                    gen_toks.size(),
                    tok_s,
                    draft_acc_total,
                    draft_tot_total,
                    prof->tok_ms,
                    prof->txt0_ms,
                    prof->txt0_mtp_ms,
                    prof->img_enc_ms,
                    prof->img_dec_ms,
                    prof->img_mtp_ms,
                    prof->txt_mid_ms,
                    prof->txt_mid_mtp_ms,
                    prof->aud_enc_ms,
                    prof->aud_dec_ms,
                    prof->aud_mtp_ms,
                    prof->txt1_ms,
                    prof->txt1_mtp_ms,
                    prof->draft_ms,
                    prof->verify_ms,
                    prof->verify_steps,
                    prof->argmax_ms,
                    prof->topk_hits,
                    prof->topk_misses,
                    prof->seq_rm_ms,
                    prof->n_chunks,
                    prof->n_img_tok,
                    prof->n_aud_tok
                );
            } else {
                std::printf(
                    "{\"ok\":%s,\"text\":\"%s\",\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"e2e_ms\":%.2f,"
                    "\"prompt_tok\":%d,\"n_past\":%d,\"comp_tok\":%zu,\"tok_s\":%.1f,\"draft_acc\":%d,\"draft_tot\":%d}\n",
                    ok ? "true" : "false",
                    json_escape(generated).c_str(),
                    ttft_ms,
                    decode_ms,
                    e2e_ms,
                    prompt_tok,
                    reported_n_past,
                    gen_toks.size(),
                    tok_s,
                    draft_acc_total,
                    draft_tot_total
                );
            }
            std::fflush(stdout);

            if (ok && !post_toks.empty()) {
                if (fuse_post_toks) {
                    pending_post_toks = std::move(post_toks);
                } else {
                    double post_mtp_ms = 0.0;
                    const auto tp0 = prof ? Clock::now() : Clock::time_point{};
                    if (!eval_tokens(ctx, spec, post_toks.data(), post_toks.size(), n_past, n_batch, false, async_mtp, prof ? &post_mtp_ms : nullptr, prof_sync_enabled)) {
                        std::fprintf(stderr, "[echosight_runner] post-tick KV commit failed; rolling back tick KV\n");
                        rollback_kv(saved_n_past);
                        pending_post_toks = std::move(saved_pending);
                    } else if (prof) {
                        std::fprintf(stderr, "[prof_post] ms=%.2f mtp_ms=%.2f n_tok=%zu n_past=%d\n", ms_since(tp0), post_mtp_ms, post_toks.size(), n_past);
                    }
                }
            }
            continue;
        }

        std::printf("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
        std::fflush(stdout);
    }

    if (profile_enabled) {
        const auto perf = llama_perf_context(ctx);
        std::fprintf(
            stderr,
            "[prof_perf] n_p_eval=%d n_eval=%d n_reused=%d n_reallocs_same=%d n_reallocs_diff=%d\n",
            perf.n_p_eval,
            perf.n_eval,
            perf.n_reused,
            perf.n_reallocs_same,
            perf.n_reallocs_diff
        );
        if (spec) {
            common_speculative_print_stats(spec);
        }
    }
    if (mctx) mtmd_free(mctx);
    if (spec) common_speculative_free(spec);
    llama_backend_free();
    return exit_code;
}
