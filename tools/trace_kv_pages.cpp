// Diagnostic non-flash attention trace, layer zero, no eviction.
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

struct Trace { int pos=0, count=0, rows=0; bool invalid=false; };
static bool trace_page(ggml_tensor * t,bool ask,void * user) {
    const bool match=std::string(t->name)=="kq_soft_max-0";
    if(ask || !match) return match;
    auto & s=*static_cast<Trace *>(user);
    if(t->type!=GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->ne[1]!=s.count || t->ne[3]!=1 || t->ne[0]<s.pos+s.count) {
        s.invalid=true;return false;
    }
    const int keys=t->ne[0], heads=t->ne[2];
    std::vector<float> data(ggml_nelements(t));
    ggml_backend_tensor_get(t,data.data(),0,data.size()*sizeof(float));
    for(int q=0;q<s.count;++q) {
        const int pos=s.pos+q;
        std::vector<double> mass(pos/32+1);
        double total=0;
        for(int h=0;h<heads;++h) for(int k=0;k<keys;++k) {
            const float a=data[(h*s.count+q)*keys+k];
            if(!std::isfinite(a) || a<0 || (k>pos && a!=0)) {s.invalid=true;return false;}
            if(k<=pos) {mass[k/32]+=a;total+=a;}
        }
        if(std::abs(total-heads)>heads*1e-3) {s.invalid=true;return false;}
        std::cout<<"{\"pos\":"<<pos<<",\"mass\":[";
        for(size_t j=0;j<mass.size();++j) std::cout<<(j?",":"")<<mass[j]/total;
        std::cout<<"]}\n";
        ++s.rows;
    }
    return true;
}
int main(int argc,char ** argv) {
    if(argc!=4 || (std::string(argv[3])!="trace" && std::string(argv[3])!="off")) return 2;
    const bool enabled=std::string(argv[3])=="trace";
    std::ifstream in(argv[2]);
    if(!in) return 2;
    const std::string text((std::istreambuf_iterator<char>(in)),{});
    llama_backend_init();
    auto mp=llama_model_default_params();mp.n_gpu_layers=0;
    auto * m=llama_model_load_from_file(argv[1],mp);if(!m)return 1;
    const auto * vocab=llama_model_get_vocab(m);
    int n=-llama_tokenize(vocab,text.data(),text.size(),nullptr,0,true,false);
    if(n<1 || n>4096)return 2;
    std::vector<llama_token> ids(n);
    if(llama_tokenize(vocab,text.data(),text.size(),ids.data(),n,true,false)!=n)return 1;
    Trace s;
    auto cp=llama_context_default_params();
    cp.n_ctx=4096;cp.n_batch=cp.n_ubatch=64;cp.n_threads=cp.n_threads_batch=2;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_DISABLED;
    if(enabled){cp.cb_eval=trace_page;cp.cb_eval_user_data=&s;}
    auto * ctx=llama_init_from_model(m,cp);if(!ctx)return 1;
    std::vector<llama_token> argmax;
    auto b=llama_batch_init(64,0,1);
    const auto start=std::chrono::steady_clock::now();
    for(int i=0;i<n;i+=64){
        s.pos=i;s.count=std::min(64,n-i);b.n_tokens=s.count;
        for(int j=0;j<s.count;++j){b.token[j]=ids[i+j];b.pos[j]=i+j;b.n_seq_id[j]=1;b.seq_id[j][0]=0;b.logits[j]=true;}
        if(llama_decode(ctx,b) || s.invalid)return 1;
        for(int j=0;j<s.count;++j){
            const auto * l=llama_get_logits_ith(ctx,j);if(!l)return 1;
            argmax.push_back(std::max_element(l,l+llama_vocab_n_tokens(vocab))-l);
        }
    }
    const auto ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
    if(enabled && s.rows!=n)return 1;
    std::cout<<"{\"tokens\":"<<n<<",\"elapsed_ms\":"<<ms<<",\"argmax\":[";
    for(int i=0;i<n;++i)std::cout<<(i?",":"")<<argmax[i];
    std::cout<<"]}\n";
    llama_batch_free(b);llama_free(ctx);llama_model_free(m);llama_backend_free();
}
