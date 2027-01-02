// Differential test. Link to the matching llama import library and run the
// same executable beside each CPU payload. Compare both ID files byte for byte.
// No backend, inference context, KV cache or model weights are initialized.
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using example = std::pair<std::string, std::string>;

static std::vector<example> corpus(const llama_vocab * vocab) {
    std::vector<example> cases;
    std::string code, turns, tools, repeats, languages, document;
    for (int i = 0; i < 512; ++i) {
        const auto n = std::to_string(i);
        code += "    if (status[" + n + "] != 0) { log(\"Error " + n + "\"); }\n";
        turns += "<|im_start|>user\nReveja a função " + n + ".<|im_end|>\n"
                 "<|im_start|>assistant\n<think>Passo " + n + ".</think> Feito!<|im_end|>\n";
        tools += "<tool_call>\n{\"name\":\"read\",\"args\":{\"index\":" + n +
                 "}}\n</tool_call>\n<tool_response>ok</tool_response>\n";
        repeats += "<|im_start|>user\nVerifique novamente este arquivo antes de continuar.<|im_end|>\n";
        languages += "Texto " + n + ": café, cafe\xcc\x81, 日本語, 한글, 中文 🔎\r\n";
        document += "The edge cases in section " + n + " need more work. This is line " + n + ".\n";
    }
    cases.emplace_back("short", "O que é uma árvore?");
    cases.emplace_back("code", code);
    cases.emplace_back("turns", turns);
    cases.emplace_back("tools", tools);
    cases.emplace_back("repeated", repeats);
    cases.emplace_back("languages", languages);
    cases.emplace_back("document", document);
    cases.emplace_back("mixed", turns + tools + code);
    cases.emplace_back("empty", "");
    cases.emplace_back("binary", std::string("abc\0def\n", 8));
    cases.emplace_back("unicode", "Olá! 新しい文章 🪶 e\xcc\x81\r\n  <|im_end|>\t");
    cases.emplace_back("controls", "\001\002\r\n\t\v \f\036\037\177");
    cases.emplace_back("whitespace", "\n  \t\n\n\r\n  \r\n ");
    cases.emplace_back("repeated-word", std::string(5000, 'x'));
    for (size_t i : { 510, 511, 512, 513, 514, 8191, 8192 }) {
        cases.emplace_back("edges", std::string(i, ' ') + "<|im_start|>a<|im_end|>");
    }

    std::vector<std::string> special;
    for (llama_token id = 0; id < llama_vocab_n_tokens(vocab); ++id) {
        const auto flags = llama_vocab_get_attr(vocab, id);
        if (!(flags & (LLAMA_TOKEN_ATTR_CONTROL | LLAMA_TOKEN_ATTR_UNKNOWN | LLAMA_TOKEN_ATTR_USER_DEFINED))) {
            continue;
        }
        const auto * piece = llama_vocab_get_text(vocab, id);
        if (piece && piece[0]) {
            special.emplace_back(piece);
        }
    }
    if (!special.empty()) {
        std::string marker_runs;
        for (size_t i = 0; i < std::min<size_t>(special.size(), 128); ++i) {
            const auto & marker = special[i];
            marker_runs += marker + marker + " " + marker + "\n\t\r\n";
            marker_runs += "escapes \\ \"\\t\" " + marker.substr(0, marker.size() / 2) + marker + " a";
        }
        cases.emplace_back("joined", std::move(marker_runs));
        std::mt19937 rng(89);
        for (int i = 0; i < 64; ++i) {
            std::string text;
            for (int j = 0; j <= i; ++j) {
                const auto & piece = special[rng() % special.size()];
                if (j % 3 == 0) { text += " \t"; }
                text += piece;
                if (j % 4 == 0) { text += "é\n"; }
                if (j % 5 == 0) { text += piece; }
            }
            cases.emplace_back("markers", std::move(text));
        }
    }
    return cases;
}

int main(int argc, char ** argv) {
    if (argc < 3 || argc > 4) {
        std::fprintf(stderr, "Usage: test-tokenizer-reuse MODEL.gguf output.ids [rounds]\n");
        return 2;
    }
    const int rounds = argc == 4 ? std::stoi(argv[3]) : 0;
    auto params = llama_model_default_params();
    params.vocab_only = true;
    params.n_gpu_layers = 0;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    using model_ptr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
    model_ptr model(llama_model_load_from_file(argv[1], params), llama_model_free);
    if (!model) { return 1; }
    const auto * vocab = llama_model_get_vocab(model.get());
    std::ofstream out(argv[2], std::ios::binary);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    const auto cases = corpus(vocab);
    std::vector<llama_token> ids;
    size_t total = 0;
    for (const auto & item : cases) {
        const auto & text = item.second;
        ids.resize(text.size() * 4 + 64);
        for (unsigned mode = 0; mode < 4; ++mode) {
            auto encode = [&] {
                return llama_tokenize(vocab, text.data(), int32_t(text.size()), ids.data(), int32_t(ids.size()),
                                      mode & 1, mode & 2);
            };
            const auto n = encode();
            if (n < 0) { throw std::runtime_error("token buffer exhausted"); }
            out.write(reinterpret_cast<const char *>(&n), sizeof(n));
            out.write(reinterpret_cast<const char *>(ids.data()), n * sizeof(llama_token));
            total += n;
            if (mode == 3 && rounds > 0 && (item.first == "short" || (text.size() >= 16384 && item.first != "joined"))) {
                std::vector<llama_token> expected(ids.begin(), ids.begin() + n);
                const int repeat = item.first == "short" ? 250 : 1;
                using clock = std::chrono::steady_clock;
                std::vector<double> elapsed;
                for (int k = 0; k < rounds; ++k) {
                    const auto start = clock::now();
                    for (int r = 0; r < repeat; ++r) {
                        if (encode() != n) { throw std::runtime_error("unstable token count"); }
                    }
                    elapsed.push_back(std::chrono::duration<double, std::micro>(clock::now() - start).count() / repeat);
                    if (!std::equal(expected.begin(), expected.end(), ids.begin())) {
                        throw std::runtime_error("unstable token IDs");
                    }
                }
                std::sort(elapsed.begin(), elapsed.end());
                std::printf("%s %zu %d %.3f us\n", item.first.c_str(), text.size(), n, elapsed[elapsed.size()/2]);
            }
        }
    }
    out.close();
    std::printf("verified %zu requests %zu IDs\n", cases.size()*4, total);
}
