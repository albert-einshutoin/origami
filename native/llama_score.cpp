// llama_score: a persistent JSONL scorer on top of the pinned libllama.
//
// Usage: llama_score <model.gguf> <n_ctx> <n_gpu_layers> <n_threads>
// Reads one JSON object per stdin line and writes one JSON object per stdout line.
//   {"op":"info"}                                  -> {"add_bos":b,"bos":id,"eos":id,"n_vocab":n,"n_ctx":n}
//   {"op":"tokenize","text":s,"add_special":b}     -> {"ids":[...]}
//   {"op":"score","ids":[...],"from":k}            -> {"logprob":x,"n":m,"greedy":b}
// "score" returns the sum of log p(ids[i] | ids[:i]) for i in [from, len), with the
// log-softmax taken in double precision, and whether every scored token was the argmax.
// Errors come back as {"error":"..."} and the process keeps serving.

#include "llama.h"
#include "nlohmann/json.hpp"

#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

constexpr int32_t BATCH = 512;

void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special) {
    int32_t n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, add_special, false);
    if (n < 0) {
        throw std::runtime_error("tokenize overflow");
    }
    std::vector<llama_token> ids(n);
    int32_t got = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), n, add_special, false);
    if (got < 0) {
        throw std::runtime_error("tokenize failed");
    }
    ids.resize(got);
    return ids;
}

struct TokenScore {
    double logprob;
    bool   is_greedy;
};

TokenScore score_row(const float * logits, int32_t n_vocab, llama_token target) {
    double max_logit = logits[0];
    int32_t argmax = 0;
    for (int32_t v = 1; v < n_vocab; ++v) {
        if (logits[v] > max_logit) {
            max_logit = logits[v];
            argmax = v;
        }
    }
    double sum = 0.0;
    for (int32_t v = 0; v < n_vocab; ++v) {
        sum += std::exp((double) logits[v] - max_logit);
    }
    double lp = (double) logits[target] - max_logit - std::log(sum);
    return {lp, argmax == target};
}

json score(llama_context * ctx, int32_t n_vocab, const std::vector<llama_token> & ids, int32_t from) {
    const int32_t n = (int32_t) ids.size();
    if (from < 1 || from > n) {
        throw std::runtime_error("'from' must be in [1, len(ids)]");
    }
    if (n > (int32_t) llama_n_ctx(ctx)) {
        throw std::runtime_error("sequence longer than n_ctx");
    }
    llama_memory_clear(llama_get_memory(ctx), true);

    double total = 0.0;
    bool all_greedy = true;
    llama_batch batch = llama_batch_init(BATCH, 0, 1);
    for (int32_t start = 0; start < n - 1 || start == 0; start += BATCH) {
        const int32_t end = std::min(n - 1, start + BATCH);
        if (end <= start) {
            break;
        }
        batch.n_tokens = end - start;
        for (int32_t i = start; i < end; ++i) {
            const int32_t j = i - start;
            batch.token[j] = ids[i];
            batch.pos[j] = i;
            batch.n_seq_id[j] = 1;
            batch.seq_id[j][0] = 0;
            batch.logits[j] = (i >= from - 1) ? 1 : 0;
        }
        if (llama_decode(ctx, batch) != 0) {
            llama_batch_free(batch);
            throw std::runtime_error("llama_decode failed");
        }
        for (int32_t i = std::max(start, from - 1); i < end; ++i) {
            const float * row = llama_get_logits_ith(ctx, i - start);
            if (row == nullptr) {
                llama_batch_free(batch);
                throw std::runtime_error("missing logits");
            }
            TokenScore s = score_row(row, n_vocab, ids[i + 1]);
            total += s.logprob;
            all_greedy = all_greedy && s.is_greedy;
        }
    }
    llama_batch_free(batch);
    return json{{"logprob", total}, {"n", n - from}, {"greedy", all_greedy}};
}

json handle(const json & req, llama_context * ctx, const llama_vocab * vocab, int32_t n_vocab) {
    const std::string op = req.at("op").get<std::string>();
    if (op == "info") {
        return json{{"add_bos", llama_vocab_get_add_bos(vocab)},
                    {"bos", llama_vocab_bos(vocab)},
                    {"eos", llama_vocab_eos(vocab)},
                    {"n_vocab", n_vocab},
                    {"n_ctx", llama_n_ctx(ctx)}};
    }
    if (op == "tokenize") {
        return json{{"ids", tokenize(vocab, req.at("text").get<std::string>(), req.value("add_special", false))}};
    }
    if (op == "score") {
        return score(ctx, n_vocab, req.at("ids").get<std::vector<llama_token>>(), req.at("from").get<int32_t>());
    }
    throw std::runtime_error("unknown op: " + op);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <model.gguf> <n_ctx> <n_gpu_layers> <n_threads>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = std::stoi(argv[3]);
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = (uint32_t) std::stoi(argv[2]);
    cparams.n_batch = BATCH;
    cparams.n_ubatch = BATCH;
    cparams.n_seq_max = 1;
    cparams.n_threads = std::stoi(argv[4]);
    cparams.n_threads_batch = cparams.n_threads;
    llama_context * ctx = llama_init_from_model(model, cparams);
    if (ctx == nullptr) {
        std::fprintf(stderr, "failed to create context\n");
        llama_model_free(model);
        return 1;
    }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        json out;
        try {
            out = handle(json::parse(line), ctx, vocab, n_vocab);
        } catch (const std::exception & e) {
            out = json{{"error", e.what()}};
        }
        std::cout << out.dump() << '\n' << std::flush;
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
