// Compare native llama.cpp KV slot allocation with the test ring fast path.
#include "llama.h"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <vector>

int main(int argc,char **argv) {
    if (argc!=4) return 2;
    const int window=std::stoi(argv[2]), steps=std::stoi(argv[3]);
    if (window<128 || steps<1 || window%128) return 2;
    llama_backend_init();
    auto mp=llama_model_default_params(); mp.n_gpu_layers=0;
    auto * model=llama_model_load_from_file(argv[1],mp);
    if(!model) return 1;
    auto cp=llama_context_default_params();
    cp.n_ctx=window; cp.n_batch=cp.n_ubatch=128; cp.n_threads=cp.n_threads_batch=2;
    if (std::getenv("LLAMA_TEST_FLASH")) cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
#ifdef C60_HAVE_ROT4
    if (const char * mode=std::getenv("LLAMA_TEST_KV_ROT4")) {
        cp.type_k=std::string(mode)=="v-only" ? GGML_TYPE_Q8_0 : GGML_TYPE_ROT4_KV;
        cp.type_v=GGML_TYPE_ROT4_KV;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
#endif
    if (std::getenv("LLAMA_TEST_KV_Q8")) {
        cp.type_k=cp.type_v=GGML_TYPE_Q8_0;
        cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    }
    auto * ctx=llama_init_from_model(model,cp);
    if(!ctx) return 1;
    const auto * vocab=llama_model_get_vocab(model);
    const std::string seed="The method is illustrated with an example. A careful comparison tests speed and accuracy. ";
    std::vector<llama_token> prompt(128);
    const int n=llama_tokenize(vocab,seed.data(),seed.size(),prompt.data(),prompt.size(),false,false);
    if(n<1) return 1;
    auto b=llama_batch_init(128,0,1);
    auto append=[&](int i,int pos,llama_token t,bool logits){
        b.token[i]=t;b.pos[i]=pos;b.n_seq_id[i]=1;b.seq_id[i][0]=0;b.logits[i]=logits;
    };
    for(int pos=0;pos<window;pos+=128){
        b.n_tokens=128;
        for(int j=0;j<128;++j) append(j,pos+j,prompt[(pos+j)%n],pos+j==window-1);
        if(llama_decode(ctx,b)) return 1;
    }
    b.n_tokens=1;
    std::vector<llama_token> generated;
    long long evict_ns=0, decode_ns=0;
    bool eog=false;
    for(int i=0;i<steps;++i){
        const auto * logits=llama_get_logits_ith(ctx,-1);
        if(!logits) return 1;
        auto t=std::max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits;
        generated.push_back(t);
        if(llama_vocab_is_eog(vocab,t)){ eog=true; break; }
        append(0,window+i,t,true);
        const auto begin=std::chrono::steady_clock::now();
        if(!llama_memory_seq_rm(llama_get_memory(ctx),0,i,i+1)) return 1;
        const auto mid=std::chrono::steady_clock::now();
        if(llama_decode(ctx,b)) return 1;
        const auto end=std::chrono::steady_clock::now();
        evict_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(mid-begin).count();
        decode_ns+=std::chrono::duration_cast<std::chrono::nanoseconds>(end-mid).count();
    }
    std::cout<<"{\"window\":"<<window<<",\"eog\":"<<(eog?"true":"false")<<",\"evict_ns\":"<<evict_ns<<",\"decode_ns\":"<<decode_ns<<",\"ids\":[";
    for(size_t i=0;i<generated.size();++i) std::cout<<(i?",":"")<<generated[i];
    std::cout<<"]}\n";
    llama_batch_free(b); llama_free(ctx); llama_model_free(model); llama_backend_free();
}
