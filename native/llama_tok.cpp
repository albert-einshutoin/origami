// llama_tok: a persistent JSONL tokenizer on top of the pinned libllama (vocabulary only, no weights used).
//
// Usage: llama_tok <model.gguf>
// Reads one JSON object per stdin line and writes one JSON object per stdout line.
//   {"op":"info"}                                                  -> {"add_bos":b,"bos":id,"n_vocab":n}
//   {"op":"tokenize","text":s,"add_special":b,"parse_special":b}  -> {"ids":[...]}
//   {"op":"pieces","ids":[...]}                                    -> {"hex":["..",...]}
// "pieces" returns each token's raw bytes (llama_token_to_piece with special rendering off, no lstrip),
// hex-encoded so partial UTF-8 characters survive the JSON round trip.
// Errors come back as {"error":"..."} and the process keeps serving.

#include "llama.h"
#include "nlohmann/json.hpp"

#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::json;

namespace {

void quiet_log(enum ggml_log_level level, const char * text, void *) {
    if (level >= GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & text, bool add_special,
                                  bool parse_special) {
    int32_t n = -llama_tokenize(vocab, text.data(), (int32_t) text.size(), nullptr, 0, add_special, parse_special);
    if (n < 0) {
        throw std::runtime_error("tokenize overflow");
    }
    std::vector<llama_token> ids(n);
    int32_t got = llama_tokenize(vocab, text.data(), (int32_t) text.size(), ids.data(), n, add_special, parse_special);
    if (got < 0) {
        throw std::runtime_error("tokenize failed");
    }
    ids.resize(got);
    return ids;
}

std::string to_hex(const std::string & bytes) {
    static const char * digits = "0123456789abcdef";
    std::string out;
    out.reserve(bytes.size() * 2);
    for (unsigned char c : bytes) {
        out.push_back(digits[c >> 4]);
        out.push_back(digits[c & 15]);
    }
    return out;
}

std::string piece(const llama_vocab * vocab, llama_token id) {
    std::vector<char> buf(64);
    int32_t n = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, false);
    if (n < 0) {
        buf.resize(-n);
        n = llama_token_to_piece(vocab, id, buf.data(), (int32_t) buf.size(), 0, false);
    }
    if (n < 0) {
        throw std::runtime_error("token_to_piece failed");
    }
    return std::string(buf.data(), n);
}

json handle(const json & req, const llama_vocab * vocab, int32_t n_vocab) {
    const std::string op = req.at("op").get<std::string>();
    if (op == "info") {
        return json{{"add_bos", llama_vocab_get_add_bos(vocab)}, {"bos", llama_vocab_bos(vocab)}, {"n_vocab", n_vocab}};
    }
    if (op == "tokenize") {
        return json{{"ids", tokenize(vocab, req.at("text").get<std::string>(), req.value("add_special", false),
                                     req.value("parse_special", false))}};
    }
    if (op == "pieces") {
        json hex = json::array();
        for (llama_token id : req.at("ids").get<std::vector<llama_token>>()) {
            if (id < 0 || id >= n_vocab) {
                throw std::runtime_error("token id out of range");
            }
            hex.push_back(to_hex(piece(vocab, id)));
        }
        return json{{"hex", hex}};
    }
    throw std::runtime_error("unknown op: " + op);
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <model.gguf>\n", argv[0]);
        return 2;
    }
    llama_log_set(quiet_log, nullptr);
    llama_backend_init();
    llama_model_params mparams = llama_model_default_params();
    mparams.vocab_only = true;
    llama_model * model = llama_model_load_from_file(argv[1], mparams);
    if (model == nullptr) {
        std::fprintf(stderr, "failed to load %s\n", argv[1]);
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
            out = handle(json::parse(line), vocab, n_vocab);
        } catch (const std::exception & e) {
            out = json{{"error", e.what()}};
        }
        std::cout << out.dump() << '\n' << std::flush;
    }
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
