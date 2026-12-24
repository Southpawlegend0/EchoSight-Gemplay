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
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <io.h>
#include <memory>
#include <string>
#include <vector>

using Clock = std::chrono::steady_clock;

static double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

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

static bool read_str(std::string & out) {
    uint32_t len = 0;
    if (!read_u32(len)) return false;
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
    int32_t best = 0;
    float best_v = logits[0];
    for (int32_t i = 1; i < n_vocab; ++i) {
        if (logits[i] > best_v) {
            best_v = logits[i];
            best = i;
        }
    }
    return static_cast<llama_token>(best);
}

static bool decode_batch_with_spec(
    llama_context * ctx,
    common_speculative * spec,
    common_batch & batch,
    bool async_mtp,
    bool has_output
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
            if (async_mtp) {
                common_speculative_process_async(spec, batch);
            } else {
                common_speculative_process(spec, batch);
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
    bool async_mtp = false
) {
    if (n_toks == 0) return true;
    size_t off = 0;
    while (off < n_toks) {
        size_t chunk = std::min<size_t>(n_toks - off, static_cast<size_t>(n_batch));
        common_batch batch(ctx);
        bool chunk_has_out = false;
        for (size_t i = 0; i < chunk; ++i) {
            bool is_last = logits_last && (off + i + 1 == n_toks);
            if (is_last) chunk_has_out = true;
            batch.add(toks[off + i], n_past + static_cast<llama_pos>(i), 0, is_last);
        }
        if (!decode_batch_with_spec(ctx, spec, batch, async_mtp, chunk_has_out)) {
            return false;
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
    return common_speculative_process(data->spec, batch) ? 0 : 1;
}

static bool eval_mtmd_chunks(
    mtmd_context * mctx,
    llama_context * ctx,
    common_speculative * spec,
    const mtmd_input_chunks * chunks,
    llama_pos & n_past,
    int32_t n_batch,
    bool logits_last,
    int32_t & total_tokens_out
) {
    const size_t n_chunks = mtmd_input_chunks_size(chunks);
    total_tokens_out = 0;
    for (size_t i = 0; i < n_chunks; ++i) {
        const mtmd_input_chunk * ch = mtmd_input_chunks_get(chunks, i);
        const bool is_last_chunk = (i + 1 == n_chunks);
        const auto ctype = mtmd_input_chunk_get_type(ch);
        if (ctype == MTMD_INPUT_CHUNK_TYPE_TEXT) {
            size_t n_tok = 0;
            const llama_token * toks = mtmd_input_chunk_get_tokens_text(ch, &n_tok);
            if (!eval_tokens(ctx, spec, toks, n_tok, n_past, n_batch, logits_last && is_last_chunk)) {
                return false;
            }
            total_tokens_out += static_cast<int32_t>(n_tok);
        } else {
            if (mtmd_encode_chunk(mctx, ch) != 0) {
                std::fprintf(stderr, "[echosight_runner] mtmd_encode_chunk failed on chunk %zu\n", i);
                return false;
            }
            float * embd = mtmd_get_output_embd(mctx);
            if (!embd) {
                std::fprintf(stderr, "[echosight_runner] mtmd_get_output_embd returned null\n");
                return false;
            }
            spec_cb_data cb_data = { spec, ctx };
            llama_pos new_n_past = n_past;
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
            if (res != 0) {
                std::fprintf(stderr, "[echosight_runner] mtmd_helper_decode_image_chunk failed: %d\n", res);
                return false;
            }
            total_tokens_out += static_cast<int32_t>(mtmd_input_chunk_get_n_tokens(ch));
            n_past = new_n_past;
        }
    }
    return true;
}

int main(int argc, char ** argv) {
    _setmode(_fileno(stdin), _O_BINARY);

    llama_log_set(log_to_stderr, nullptr);
    mtmd_helper_log_set(log_to_stderr, nullptr);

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
    const bool async_mtp = (env_async != nullptr && std::strcmp(env_async, "1") == 0);
    const bool mtp_overlap = (spec != nullptr && async_mtp && common_speculative_can_overlap_target(spec));

    const double load_ms = ms_since(t_load0);
    std::printf(
        "{\"ok\":true,\"event\":\"READY\",\"load_ms\":%.1f,\"n_ctx\":%d,\"swa_full\":%s,\"n_swa\":%d,\"mtp_n_max\":%d,\"async_mtp\":%s,\"mtp_overlap\":%s,\"img_max_tok\":%d}\n",
        load_ms,
        n_ctx,
        params.swa_full ? "true" : "false",
        llama_model_n_swa(model),
        spec_n_max,
        async_mtp ? "true" : "false",
        mtp_overlap ? "true" : "false",
        params.image_max_tokens
    );
    std::fflush(stdout);

    llama_pos zone_a_pos = 0;
    llama_pos n_past = 0;
    llama_tokens turn_close_toks = common_tokenize(vocab, "<turn|>\n", false, true);

    char cmd[5] = {0};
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
                "\"swa_full\":%s,\"mtp_n_max\":%d,\"async_mtp\":%s,\"mtp_overlap\":%s,\"img_max_tok\":%d}\n",
                n_past,
                zone_a_pos,
                n_ctx,
                params.swa_full ? "true" : "false",
                spec_n_max,
                async_mtp ? "true" : "false",
                mtp_overlap ? "true" : "false",
                params.image_max_tokens
            );
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "INIT") == 0) {
            std::string sys_text;
            if (!read_str(sys_text)) break;
            const auto t0 = Clock::now();

            llama_memory_t mem = llama_get_memory(ctx);
            llama_memory_clear(mem, false);
            n_past = 0;
            zone_a_pos = 0;

            std::string prompt = "<|turn>system\n" + sys_text + "<turn|>\n";
            llama_tokens toks = common_tokenize(vocab, prompt, true, true);
            if (!eval_tokens(ctx, spec, toks.data(), toks.size(), n_past, n_batch, false)) {
                std::printf("{\"ok\":false,\"cmd\":\"INIT\",\"error\":\"eval_failed\"}\n");
                std::fflush(stdout);
                continue;
            }
            zone_a_pos = n_past;
            std::printf("{\"ok\":true,\"cmd\":\"INIT\",\"zone_a_pos\":%d,\"ms\":%.2f}\n", zone_a_pos, ms_since(t0));
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "RSTB") == 0) {
            const auto t0 = Clock::now();
            llama_memory_t mem = llama_get_memory(ctx);
            llama_memory_seq_rm(mem, 0, zone_a_pos, -1);
            n_past = zone_a_pos;
            std::printf("{\"ok\":true,\"cmd\":\"RSTB\",\"n_past\":%d,\"ms\":%.2f}\n", n_past, ms_since(t0));
            std::fflush(stdout);
            continue;
        }

        if (std::strcmp(cmd, "TICK") == 0) {
            uint32_t flags = 0, max_tokens = 28, n_images = 0, n_audio_samples = 0;
            if (!read_u32(flags) || !read_u32(max_tokens) || !read_u32(n_images)) break;

            std::vector<mtmd_bitmap *> bitmaps;
            bitmaps.reserve(n_images + 1);
            bool io_ok = true;
            for (uint32_t i = 0; i < n_images; ++i) {
                uint32_t w = 0, h = 0;
                if (!read_u32(w) || !read_u32(h)) { io_ok = false; break; }
                std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3);
                if (!rgb.empty() && !read_exact(rgb.data(), rgb.size())) { io_ok = false; break; }
                bitmaps.push_back(mtmd_bitmap_init(w, h, rgb.data()));
            }
            if (!io_ok || !read_u32(n_audio_samples)) {
                for (auto * b : bitmaps) mtmd_bitmap_free(b);
                break;
            }
            if (n_audio_samples > 0) {
                std::vector<float> pcm(n_audio_samples);
                if (!read_exact(pcm.data(), pcm.size() * sizeof(float))) {
                    for (auto * b : bitmaps) mtmd_bitmap_free(b);
                    break;
                }
                bitmaps.push_back(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
            }
            std::string user_text, stop_str;
            if (!read_str(user_text) || !read_str(stop_str)) {
                for (auto * b : bitmaps) mtmd_bitmap_free(b);
                break;
            }

            const auto t_start = Clock::now();
            const bool l0_prefill = (flags & 1u) != 0;
            const bool reset_first = (flags & 2u) != 0;

            if (reset_first || n_past + 512 >= n_ctx) {
                llama_memory_t mem = llama_get_memory(ctx);
                llama_memory_seq_rm(mem, 0, zone_a_pos, -1);
                n_past = zone_a_pos;
            }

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

            int32_t prompt_tok = 0;
            bool ok = true;
            if (mctx && !bitmaps.empty()) {
                mtmd_input_chunks * chunks = mtmd_input_chunks_init();
                mtmd_input_text inp = { turn_prompt.c_str(), turn_prompt.size(), false, true };
                int32_t tok_res = mtmd_tokenize(mctx, chunks, &inp, bitmaps.data(), bitmaps.size());
                if (tok_res != 0) {
                    std::fprintf(stderr, "[echosight_runner] mtmd_tokenize failed: %d\n", tok_res);
                    ok = false;
                } else {
                    ok = eval_mtmd_chunks(mctx, ctx, spec, chunks, n_past, n_batch, true, prompt_tok);
                }
                mtmd_input_chunks_free(chunks);
            } else {
                llama_tokens toks = common_tokenize(vocab, turn_prompt, false, true);
                prompt_tok = static_cast<int32_t>(toks.size());
                ok = eval_tokens(ctx, spec, toks.data(), toks.size(), n_past, n_batch, true);
            }

            for (auto * b : bitmaps) mtmd_bitmap_free(b);

            if (!ok) {
                std::printf("{\"ok\":false,\"cmd\":\"TICK\",\"error\":\"prefill_failed\"}\n");
                std::fflush(stdout);
                continue;
            }

            // Sample first token immediately after prefill -> TTFT
            std::string generated;
            llama_tokens gen_toks;
            gen_toks.reserve(max_tokens);
            int32_t draft_acc_total = 0;
            int32_t draft_tot_total = 0;

            llama_token cur_tok = argmax_logits(llama_get_logits_ith(ctx, -1), n_vocab);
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
                    common_speculative_draft(spec);
                }

                common_batch batch(ctx);
                batch.add(cur_tok, n_past, 0, true);
                for (size_t i = 0; i < draft_tokens.size(); ++i) {
                    batch.add(draft_tokens[i], n_past + 1 + static_cast<llama_pos>(i), 0, true);
                }

                if (!decode_batch_with_spec(ctx, spec, batch, async_mtp, true)) {
                    ok = false;
                    break;
                }

                const size_t n_draft = draft_tokens.size();
                draft_tot_total += static_cast<int32_t>(n_draft);

                size_t n_accepted = 0;
                llama_token next_tok = LLAMA_TOKEN_NULL;
                bool matched_all = true;

                for (size_t i = 0; i < n_draft; ++i) {
                    llama_token tgt = argmax_logits(llama_get_logits_ith(ctx, static_cast<int32_t>(i)), n_vocab);
                    if (tgt == draft_tokens[i]) {
                        n_accepted++;
                        if (llama_vocab_is_eog(vocab, tgt)) {
                            hit_stop = true;
                            matched_all = false;
                            break;
                        }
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
                    next_tok = argmax_logits(llama_get_logits_ith(ctx, static_cast<int32_t>(n_draft)), n_vocab);
                }

                if (spec && async_mtp) {
                    common_speculative_sync(spec);
                }

                draft_acc_total += static_cast<int32_t>(n_accepted);
                if (spec) {
                    common_speculative_accept(spec, 0, static_cast<uint16_t>(n_accepted));
                }

                // Trim rejected draft tokens from KV cache
                const llama_pos valid_end = n_past + 1 + static_cast<llama_pos>(n_accepted);
                if (n_draft > n_accepted) {
                    llama_memory_seq_rm(mem, 0, valid_end, -1);
                }
                n_past = valid_end;

                if (hit_stop || next_tok == LLAMA_TOKEN_NULL || llama_vocab_is_eog(vocab, next_tok)) {
                    break;
                }

                gen_toks.push_back(next_tok);
                generated += common_token_to_piece(vocab, next_tok, true);
                cur_tok = next_tok;

                if (!stop_str.empty() && generated.find(stop_str) != std::string::npos) {
                    hit_stop = true;
                    break;
                }
            }

            const double decode_ms = ms_since(t_dec0);
            const double e2e_ms    = ms_since(t_start);

            // Commit last token (if not yet in KV) + close model turn so next TICK appends cleanly
            if (ok && !gen_toks.empty() && !llama_vocab_is_eog(vocab, cur_tok)) {
                eval_tokens(ctx, spec, &cur_tok, 1, n_past, n_batch, false);
            }
            if (ok && !turn_close_toks.empty()) {
                eval_tokens(ctx, spec, turn_close_toks.data(), turn_close_toks.size(), n_past, n_batch, false);
            }

            const double tok_s = (decode_ms > 0.01 && gen_toks.size() > 1)
                ? (static_cast<double>(gen_toks.size() - 1) * 1000.0 / decode_ms)
                : 0.0;

            std::printf(
                "{\"ok\":%s,\"text\":\"%s\",\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"e2e_ms\":%.2f,"
                "\"prompt_tok\":%d,\"n_past\":%d,\"comp_tok\":%zu,\"tok_s\":%.1f,\"draft_acc\":%d,\"draft_tot\":%d}\n",
                ok ? "true" : "false",
                json_escape(generated).c_str(),
                ttft_ms,
                decode_ms,
                e2e_ms,
                prompt_tok,
                n_past,
                gen_toks.size(),
                tok_s,
                draft_acc_total,
                draft_tot_total
            );
            std::fflush(stdout);
            continue;
        }

        std::printf("{\"ok\":false,\"error\":\"unknown_cmd\"}\n");
        std::fflush(stdout);
    }

    if (mctx) mtmd_free(mctx);
    if (spec) common_speculative_free(spec);
    llama_backend_free();
    return 0;
}
