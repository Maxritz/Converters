// Capture real layer-zero Qwen3 MoE FFN inputs, one corpus document per call.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <fstream>
#include <iterator>
#include <memory>
#include <string>
#include <vector>

static bool capture(ggml_tensor * t, bool ask, void * data) {
    const bool match = std::string(t->name) == "ffn_norm-0";
    if (ask) return match;
    if (!match) return true;
    if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    std::vector<char> bytes(ggml_nbytes(t));
    ggml_backend_tensor_get(t, bytes.data(), 0, bytes.size());
    auto & out = *static_cast<std::ofstream *>(data);
    out.write(bytes.data(), bytes.size());
    return bool(out);
}

int main(int argc, char ** argv) {
    if (argc != 4) return 2;
    std::ifstream in(argv[2]);
    std::ofstream out(argv[3], std::ios::binary);
    if (!in || !out) return 2;
    const std::string text((std::istreambuf_iterator<char>(in)), {});
    llama_backend_init();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> m(llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!m) return 1;
    const auto * vocab = llama_model_get_vocab(m.get());
    const int n = -llama_tokenize(vocab, text.data(), text.size(), nullptr, 0, true, false);
    if (n <= 0 || n > 2048) return 2;
    std::vector<llama_token> tokens(n);
    if (llama_tokenize(vocab,text.data(),text.size(),tokens.data(),n,true,false) != n) return 2;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2048;
    cp.n_batch = cp.n_ubatch = 128;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &out;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(m.get(),cp), llama_free);
    if (!ctx) return 1;
    for (int i=0;i<n;i+=128) {
        if (llama_decode(ctx.get(),llama_batch_get_one(tokens.data()+i,std::min(128,n-i)))) return 1;
    }
    return out.tellp() > 0 ? 0 : 1;
}
