// Direct packed Q4_0 gate/up dot and fused packed down accumulation.
#include "ggml.h"
#include "ggml-cpu.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

template<class T> void read(std::ifstream & in, std::vector<T> & v) {
    if (!in.read(reinterpret_cast<char *>(v.data()),v.size()*sizeof(T))) throw std::runtime_error("truncated fixture");
}

int main(int argc,char **argv) {
    if (argc!=2) return 2;
    ggml_cpu_init();
    std::ifstream in(argv[1],std::ios::binary);
    std::vector<uint32_t> dims(4); read(in,dims);
    const auto n=dims[0], experts=dims[1], h=dims[2];
    if (!n || n>32 || !experts || experts>64 || !h || h>4096 || h%32 || dims[3]!=96) return 2;
    std::vector<float> x(n*h), p(n*experts); read(in,x); read(in,p);
    const auto * q4=ggml_get_type_traits_cpu(GGML_TYPE_Q4_0);
    const auto * q8=ggml_get_type_traits_cpu(q4->vec_dot_type);
    const size_t stride=ggml_row_size(GGML_TYPE_Q4_0,h), qstride=ggml_row_size(q4->vec_dot_type,h);
    std::vector<float> qx((n*qstride+3)/4);
    for (unsigned i=0;i<n;++i) q8->from_float(x.data()+i*h,reinterpret_cast<uint8_t *>(qx.data())+i*qstride,h);
    std::cout << "active,tile,median_ms,max_abs_vs_tile7\n";
    for (int active:{26,47,68,96}) {
        std::array<std::vector<uint8_t>,3> source;
        for(auto & a:source) { a.resize(n*experts*active*stride); read(in,a); }
        std::vector<float> ref(n*h), y(n*h);
        for (int tile:{7,8,16,32}) {
            // Three contiguous row panels per tile, no padding or work on the tail.
            std::vector<uint8_t> packed(n*experts*active*stride*3);
            for(unsigned ie=0;ie<n*experts;++ie) for(int j=0;j<active;j+=tile) {
                const int len=std::min(tile,active-j);
                for(int t=0;t<3;++t) std::memcpy(packed.data()+(ie*active*3+j*3+t*len)*stride,
                                                source[t].data()+(ie*active+j)*stride,len*stride);
            }
            auto execute=[&] {
                std::fill(y.begin(),y.end(),0.f);
                for(unsigned i=0;i<n;++i) for(unsigned e=0;e<experts;++e) {
                    const auto * token=reinterpret_cast<const uint8_t *>(qx.data())+i*qstride;
                    auto * dst=y.data()+i*h;
                    for(int j=0;j<active;j+=tile) {
                        const int len=std::min(tile,active-j);
                        const auto * w=packed.data()+((i*experts+e)*active*3+j*3)*stride;
                        for(int row=0;row<len;++row) {
                            float g,u;
                            q4->vec_dot(h,&g,0,w+row*stride,0,token,0,1);
                            q4->vec_dot(h,&u,0,w+(len+row)*stride,0,token,0,1);
                            const float a=p[i*experts+e]*(g/(1.f+std::exp(-g)))*u;
                            const auto * d=w+(2*len+row)*stride;
                            for(unsigned k=0;k<h;k+=32,d+=18) {
                                ggml_fp16_t scale; std::memcpy(&scale,d,sizeof(scale));
                                const float gain=a*ggml_fp16_to_fp32(scale);
                                for(int l=0;l<16;++l) {
                                    const unsigned v=d[2+l];
                                    dst[k+l]+=gain*(int(v&15)-8);
                                    dst[k+16+l]+=gain*(int(v>>4)-8);
                                }
                            }
                        }
                    }
                }
            };
            execute();
            if(tile==7) ref=y;
            float err=0; for(size_t i=0;i<y.size();++i) err=std::max(err,std::abs(y[i]-ref[i]));
            if(err!=0) throw std::runtime_error("tile changed results");
            std::array<double,9> ms;
            for(auto & t:ms) {
                const auto start=std::chrono::steady_clock::now();
                for(int i=0;i<10;++i) execute();
                t=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/(10*n);
            }
            std::sort(ms.begin(),ms.end());
            std::cout<<active<<','<<tile<<','<<ms[4]<<','<<err<<'\n';
        }
    }
}
