// llama.cpp router trace recorder. Build against the tested revision in experiments/README.md.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <charconv>
#include <cstdlib>
#include <iostream>
#include <string_view>
#include <vector>

struct Trace { int token = 0; int rows = 0; bool invalid = false; bool latent = false; std::vector<float> hidden; };

static bool record(ggml_tensor * t, bool ask, void * data) {
    auto & trace = *static_cast<Trace *>(data);
    constexpr std::string_view prefix = "ffn_moe_topk-";
    std::string_view name(t->name);
    if (trace.latent) {
        if (ask) return name == "result_norm";
        if (name != "result_norm") return true;
        if (t->type != GGML_TYPE_F32 || ggml_nrows(t) != 1 || t->nb[0] != sizeof(float)) {
            trace.invalid = true;
            return false;
        }
        trace.hidden.resize(t->ne[0]);
        ggml_backend_tensor_get(t, trace.hidden.data(), 0, trace.hidden.size() * sizeof(float));
        return true;
    }
    if (name.substr(0, prefix.size()) != prefix) return !ask;
    int layer = -1;
    const auto end = name.data() + name.size();
    const auto parsed = std::from_chars(name.data() + prefix.size(), end, layer);
    if (ask) return parsed.ptr == end && parsed.ec == std::errc{} && layer >= 0;
    if (t->type != GGML_TYPE_I32 || ggml_nrows(t) != 1 || t->nb[0] != sizeof(int32_t)) {
        trace.invalid = true;
        return false;
    }
    std::vector<int32_t> ids(t->ne[0]);
    ggml_backend_tensor_get(t, ids.data(), 0, ids.size() * sizeof(int32_t));
    std::cout << "{\"token\":" << trace.token << ",\"layer\":" << layer << ",\"experts\":[";
    for (size_t i = 0; i < ids.size(); ++i) std::cout << (i ? "," : "") << ids[i];
    std::cout << "]}\n";
    ++trace.rows;
    return true;
}

int main(int argc, char ** argv) {
    const bool latent = (argc == 5 || argc == 6) && std::string_view(argv[4]) == "--latent";
    if (argc != 4 && !latent) {
        std::cerr << "Usage: trace_experts MODEL PROMPT GENERATED_TOKENS [--latent [SAMPLE_SEED]]\n";
        return 2;
    }
    std::string_view count(argv[3]), prompt(argv[2]);
    int steps = 0;
    auto p = std::from_chars(count.data(), count.data() + count.size(), steps);
    if (p.ptr != count.data() + count.size() || p.ec != std::errc{} || steps < 0) return 2;
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    const auto * vocab = llama_model_get_vocab(model);
    const int needed = llama_tokenize(vocab, prompt.data(), prompt.size(), nullptr, 0, true, false);
    if (needed >= 0 || -int64_t(needed) + steps > int64_t(llama_model_n_ctx_train(model))) {
        std::cerr << "Invalid prompt or sequence exceeds model context\n";
        return 1;
    }
    std::vector<llama_token> tokens(-needed);
    if (llama_tokenize(vocab, prompt.data(), prompt.size(), tokens.data(), tokens.size(), true, false) != -needed) return 1;
    uint32_t seed = 0;
    if (argc == 6) {
        std::string_view arg(argv[5]);
        auto r = std::from_chars(arg.data(), arg.data() + arg.size(), seed);
        if (r.ec != std::errc{} || r.ptr != arg.data() + arg.size()) return 2;
    }
    Trace trace;
    trace.latent = latent;
    auto cp = llama_context_default_params();
    cp.n_ctx = tokens.size() + steps;
    cp.n_batch = cp.n_ubatch = 1;
    cp.n_threads = cp.n_threads_batch = 4;
    cp.cb_eval = record;
    cp.cb_eval_user_data = &trace;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto * sampler = argc == 6 ? llama_sampler_chain_init(llama_sampler_chain_default_params())
                               : llama_sampler_init_greedy();
    if (argc == 6) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(20));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(0.8f));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));
    }
    llama_token next = 0;
    const int length = tokens.size();
    for (trace.token = 0; trace.token < length + steps; ++trace.token) {
        auto token = trace.token < length ? tokens[trace.token] : next;
        if (trace.token >= length && llama_vocab_is_eog(vocab, token)) break;
        trace.hidden.clear();
        if (llama_decode(ctx, llama_batch_get_one(&token, 1)) || trace.invalid) return 1;
        if (trace.token >= length - 1) next = llama_sampler_sample(sampler, ctx, -1);
        if (latent && trace.token >= length - 1) {
            if (trace.hidden.empty()) return 1;
            std::cout << "{\"next\":" << next << ",\"hidden\":[";
            for (size_t i = 0; i < trace.hidden.size(); ++i) {
                std::cout << (i ? "," : "") << trace.hidden[i];
            }
            std::cout << "]}\n";
            ++trace.rows;
        }
    }
    llama_sampler_free(sampler);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    if (!trace.rows) std::cerr << "No requested callbacks captured\n";
    return trace.rows && std::cout ? 0 : 1;
}
