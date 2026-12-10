// Stock llama.cpp tokenizer and teacher-forced logit oracle for graft calibration.
#include "llama.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 4) return 2;
    bool logits = std::string(argv[2]) == "logits";
    if (!logits && std::string(argv[2]) != "tokenize") return 2;
    llama_backend_init();
    auto p = llama_model_default_params();
    p.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(llama_model_load_from_file(argv[1], p), llama_model_free);
    if (!model) return 1;
    const auto * vocab = llama_model_get_vocab(model.get());
    for (int i = 3; i < argc; ++i) {
        std::ifstream input(argv[i]);
        if (!input) return 1;
        std::vector<llama_token> tokens;
        if (logits) {
            for (llama_token t; input >> t;) {
                if (t < 0 || t >= llama_vocab_n_tokens(vocab)) return 1;
                tokens.push_back(t);
            }
            if (!input.eof() || tokens.empty() || tokens.size() > 512) return 1;
            auto cp = llama_context_default_params();
            cp.n_ctx = cp.n_batch = cp.n_ubatch = tokens.size();
            cp.n_threads = cp.n_threads_batch = 4;
            std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
            if (!ctx) return 1;
            auto batch = llama_batch_init(tokens.size(), 0, 1);
            batch.n_tokens = tokens.size();
            for (int j = 0; j < batch.n_tokens; ++j) {
                batch.token[j] = tokens[j]; batch.pos[j] = j; batch.n_seq_id[j] = 1;
                batch.seq_id[j][0] = 0; batch.logits[j] = true;
            }
            int status = llama_decode(ctx.get(), batch);
            llama_batch_free(batch);
            if (status) return 1;
            for (size_t j = 0; j < tokens.size(); ++j) {
                auto * row = llama_get_logits_ith(ctx.get(), j);
                if (!row) return 1;
                std::cout.write(reinterpret_cast<const char *>(row), llama_vocab_n_tokens(vocab) * sizeof(float));
            }
        } else {
            std::string text((std::istreambuf_iterator<char>(input)), {});
            int n = llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, false, false);
            if (n >= 0) return 1;
            tokens.resize(-n);
            if (llama_tokenize(vocab, text.data(), text.size(), tokens.data(), tokens.size(), false, false) != -n) return 1;
            for (auto t : tokens) std::cout << t << ' ';
            std::cout << '\n';
        }
    }
    return std::cout ? 0 : 1;
}
