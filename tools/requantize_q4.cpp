// Convert a GGUF through llama.cpp's native quantizer.
#include "llama.h"
#include <filesystem>
#include <iostream>
#include <string_view>

int main(int argc, char ** argv) {
    const std::string_view mode = argc == 4 ? argv[3] : "";
    if ((argc != 3 && (argc != 4 || (mode != "--q8-expert-down" && mode != "--q2-k"))) || !std::filesystem::is_regular_file(argv[1]) || std::filesystem::exists(argv[2])) {
        std::cerr << "Usage: requantize_q4 INPUT.gguf NEW_OUTPUT.gguf [--q8-expert-down|--q2-k]\n";
        return 2;
    }
    llama_backend_init();
    auto p = llama_model_quantize_default_params();
    p.nthread = 2;
    p.ftype = mode == "--q2-k" ? LLAMA_FTYPE_MOSTLY_Q2_K : LLAMA_FTYPE_MOSTLY_Q4_0;
    p.allow_requantize = true;
    const llama_model_tensor_override hybrid[] = {
        {R"(^blk\.[0-9]+\.ffn_down_exps\.weight$)", GGML_TYPE_Q8_0},
        {nullptr, GGML_TYPE_COUNT},
    };
    if (mode == "--q8-expert-down") p.tt_overrides = hybrid;
    auto rc = llama_model_quantize(argv[1], argv[2], &p);
    llama_backend_free();
    return rc ? 1 : 0;
}
