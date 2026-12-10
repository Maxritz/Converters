// Teacher-forced CE and greedy continuation on a fixed CPU workload.
#include "llama.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <vector>

int main(int argc, char ** argv) try {
    if (argc != 4) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("model load failed");
    const auto * vocab = llama_model_get_vocab(model.get());
    int nv = llama_vocab_n_tokens(vocab);
    auto tokenize = [&](const std::string & s) {
        int n = -llama_tokenize(vocab, s.data(), s.size(), nullptr, 0, true, false);
        if (n < 1 || n > 480) throw std::runtime_error("invalid input length");
        std::vector<llama_token> ids(n);
        if (llama_tokenize(vocab, s.data(), s.size(), ids.data(), n, true, false) != n)
            throw std::runtime_error("tokenization failed");
        return ids;
    };
    std::ifstream file(argv[2]);
    if (!file) throw std::runtime_error("cannot open input");
    const auto ids = tokenize(std::string(std::istreambuf_iterator<char>(file), {}));
    auto params = llama_context_default_params();
    params.n_ctx = 512; params.n_batch = params.n_ubatch = 128;
    params.n_threads = params.n_threads_batch = 2;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) throw std::runtime_error("context init failed");
    auto batch = llama_batch_init(128, 0, 1);
    struct Guard { llama_batch b; ~Guard() { llama_batch_free(b); } } guard{batch};
    auto decode = [&](const llama_token * tokens, int n, int pos, bool all) {
        batch.n_tokens = n;
        for (int j = 0; j < n; ++j) {
            batch.token[j] = tokens[j]; batch.pos[j] = pos+j;
            batch.n_seq_id[j] = 1; batch.seq_id[j][0] = 0; batch.logits[j] = all || j == n-1;
        }
        if (llama_decode(ctx.get(), batch)) throw std::runtime_error("decode failed");
    };
    double loss = 0;
    std::vector<int> teacher;
    for (int start = 0; start < int(ids.size())-1; start += 128) {
        int n = std::min(128, int(ids.size())-1-start);
        decode(ids.data()+start, n, start, true);
        for (int j = 0; j < n; ++j) {
            const float * logits = llama_get_logits_ith(ctx.get(), j);
            auto best = std::max_element(logits, logits+nv);
            if (!std::isfinite(*best)) throw std::runtime_error("nonfinite logits");
            double sum = 0;
            for (int k = 0; k < nv; ++k) sum += std::exp(double(logits[k])-*best);
            loss += std::log(sum)+*best-logits[ids[start+j+1]];
            teacher.push_back(best-logits);
        }
    }
    llama_memory_clear(llama_get_memory(ctx.get()), true);
    const auto prompt = tokenize(argv[3]);
    if (prompt.size() > 128) throw std::runtime_error("prompt too long");
    decode(prompt.data(), prompt.size(), 0, false);
    std::string output;
    std::vector<int> generated;
    bool eos = false;
    for (int i = 0; i < 32; ++i) {
        const float * logits = llama_get_logits_ith(ctx.get(), -1);
        llama_token next = std::max_element(logits, logits+nv)-logits;
        if (llama_vocab_is_eog(vocab, next)) { eos = true; break; }
        char piece[4096];
        int n = llama_token_to_piece(vocab, next, piece, sizeof(piece), 0, false);
        if (n < 0) throw std::runtime_error("token piece too long");
        output.append(piece, n);
        generated.push_back(next);
        if (i < 31) decode(&next, 1, prompt.size()+i, false);
    }
    std::cout << "{\"n\":" << teacher.size() << ",\"loss\":" << std::setprecision(12) << loss;
    auto emit = [](const char * key, const auto & values) {
        std::cout << ",\"" << key << "\":[";
        for (size_t i = 0; i < values.size(); ++i) std::cout << (i ? "," : "") << values[i];
        std::cout << ']';
    };
    emit("teacher_argmax", teacher);
    emit("generated", generated);
    std::cout << ",\"eos\":" << (eos ? "true" : "false") << ",\"text_hex\":\"";
    for (unsigned char c : output) std::cout << std::hex << std::setw(2) << std::setfill('0') << int(c);
    std::cout << "\"}\n";
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
