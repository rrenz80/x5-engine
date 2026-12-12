// Whole-model correctness check for the X5 engine.
//
// Evaluates the given texts and writes, for every position, the true token's
// log-probability and the 256 most probable tokens. Two files produced this way
// are compared with tools/compare.py.
//
// usage: engine_eval model out.bin regime n_tokens file...
//   regime 1  = one token at a time (like generation without drafts)
//   regime bN = N tokens at a time, no rollbacks
//   regime s  = draft-like: two tokens, the second rolled back when the draft is wrong
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static const int NTOP = 256;

static void record(FILE * out, const float * logits, int n_vocab, int truth) {
    static std::vector<int> id;
    id.resize(n_vocab);
    for (int i = 0; i < n_vocab; ++i) id[i] = i;
    std::partial_sort(id.begin(), id.begin() + NTOP, id.end(),
                      [&](int a, int b) { return logits[a] > logits[b]; });
    const double m = logits[id[0]];
    double s = 0;
    for (int i = 0; i < n_vocab; ++i) s += std::exp((double) logits[i] - m);
    const double log_z = m + std::log(s);
    int32_t t = truth;
    float nll = (float) (log_z - logits[truth]);
    fwrite(&t, 4, 1, out);
    fwrite(&nll, 4, 1, out);
    for (int i = 0; i < NTOP; ++i) {
        int32_t k = id[i];
        float lp = (float) (logits[k] - log_z);
        fwrite(&k, 4, 1, out);
        fwrite(&lp, 4, 1, out);
    }
}

int main(int argc, char ** argv) {
    if (argc < 6) { fprintf(stderr, "usage: engine_eval model out.bin regime n_tokens file...\n"); return 1; }
    const char * regime = argv[3];
    const bool speculative = regime[0] == 's';
    const int step = regime[0] == 'b' ? atoi(regime + 1) : 1;
    const int n_tok = atoi(argv[4]);

    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    static llama_model_tensor_buft_override ov[2] = {};
    ov[0].pattern = "per_layer_token_embd";
    ov[0].buft = ggml_backend_cpu_buffer_type();
    mp.tensor_buft_overrides = ov;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 2;
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(vocab);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = getenv("X5_CTX") ? atoi(getenv("X5_CTX")) : 8192;
    cp.n_batch = 1024; cp.n_ubatch = 1024; cp.n_seq_max = 1;
    cp.n_threads = 8; cp.n_threads_batch = 8;
    cp.n_rs_seq = speculative ? 1 : 0;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k = GGML_TYPE_Q8_0; cp.type_v = GGML_TYPE_Q8_0;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 3;
    llama_memory_t mem = llama_get_memory(ctx);

    FILE * out = fopen(argv[2], "wb");
    if (!out) return 4;

    long total = 0, rolled_back = 0;
    uint64_t seed = 12345;
    auto next_random = [&]() {
        seed = seed * 6364136223846793005ULL + 1442695040888963407ULL;
        return (double) (seed >> 33) / (double) (1ULL << 31);
    };
    double decode_seconds = 0;

    for (int f = 5; f < argc; ++f) {
        std::ifstream in(argv[f]);
        std::stringstream ss;
        ss << in.rdbuf();
        std::string text = ss.str();
        std::vector<llama_token> tokens(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), text.size(), tokens.data(), tokens.size(), true, false);
        if (n < 0) return 5;
        n = std::min(n, n_tok);
        llama_memory_clear(mem, true);

        for (int i = 0; i < n - 1;) {
            llama_token batch_tokens[512];
            int k = 1;
            batch_tokens[0] = tokens[i];
            bool draft_hit = false;
            if (speculative) {
                const double r = next_random();
                if (i + 2 < n && r >= 0.05) { // 5% of the time: no draft
                    draft_hit = r < 0.72;
                    batch_tokens[1] = draft_hit ? tokens[i + 1] : (llama_token) (next_random() * 100000.0);
                    if (!draft_hit && batch_tokens[1] == tokens[i + 1]) batch_tokens[1]++;
                    k = 2;
                }
            } else {
                k = std::min(step, n - 1 - i);
                for (int j = 0; j < k; ++j) batch_tokens[j] = tokens[i + j];
            }
            llama_batch batch = llama_batch_init(k, 0, 1);
            for (int j = 0; j < k; ++j) {
                batch.token[j] = batch_tokens[j];
                batch.pos[j] = i + j;
                batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0;
                batch.logits[j] = 1;
            }
            batch.n_tokens = k;
            const auto t0 = std::chrono::steady_clock::now();
            if (llama_decode(ctx, batch)) { fprintf(stderr, "compute error at position %d\n", i); return 6; }
            llama_synchronize(ctx);
            decode_seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (speculative) {
                record(out, llama_get_logits_ith(ctx, 0), n_vocab, tokens[i + 1]);
                total++;
                if (k == 2 && draft_hit) {
                    record(out, llama_get_logits_ith(ctx, 1), n_vocab, tokens[i + 2]);
                    total++;
                    i += 2;
                } else {
                    if (k == 2) {
                        rolled_back++;
                        if (!llama_memory_seq_rm(mem, 0, i + 1, -1)) { fprintf(stderr, "rollback refused at position %d\n", i + 1); return 7; }
                    }
                    i += 1;
                }
            } else {
                for (int j = 0; j < k; ++j) { record(out, llama_get_logits_ith(ctx, j), n_vocab, tokens[i + j + 1]); total++; }
                i += k;
            }
            llama_batch_free(batch);
        }
        fprintf(stderr, "%s: %d tokens\n", argv[f], n);
    }
    fclose(out);
    printf("regime %s: %ld positions, %ld drafts rolled back, %.2f ms per position\n",
           regime, total, rolled_back, 1000.0 * decode_seconds / total);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
