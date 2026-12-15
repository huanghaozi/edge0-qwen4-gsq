#pragma once
// Edge0 Rapid for Qwen4-35B-A3B-GSQ-RCO-IQ2_S. Each model owns its sidecar.
// The ordinary graph, including prompt processing, keeps its original weights.
#include "llama-model.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include <algorithm>
#include <cstdio>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>

struct edge0_rapid {
    ggml_context * ctx = nullptr;
    std::vector<ggml_backend_buffer_t> bufs;
    std::unordered_map<const ggml_tensor *,ggml_tensor *> weights;
    ggml_tensor * coarse = nullptr;
    ~edge0_rapid() {
        for (auto b : bufs) ggml_backend_buffer_free(b);
        if (ctx) ggml_free(ctx);
    }
    static void check(bool ok, const std::string & msg) {
        if (!ok) throw std::runtime_error("Edge0 Rapid: " + msg);
    }
    // Only the two 248320-element logit vectors cross the device boundary.
    // Scores outside the selected tiles must remain coarse (including ties at cutoff).
    static void screen(ggml_tensor * dst, const ggml_tensor * full, const ggml_tensor * short_head,
                       int ith, int nth, void *) {
        GGML_ASSERT(ggml_is_contiguous(full) && ggml_is_contiguous(short_head) && ggml_is_contiguous(dst));
        const auto f = (const float *)full->data, c = (const float *)short_head->data;
        auto y = (float *)dst->data;
        constexpr int tiles = 248320/8;
        for (int base = ith*256; base < tiles; base += nth*256) {
            const int n = std::min(256,tiles-base);
            float a[256], peaks[256];
            for (int j=0; j<n; ++j) {
                const auto p = c + (base+j)*8;
                a[j]=peaks[j]=*std::max_element(p,p+8);
            }
            const int pivot = n - (n+15)/16;
            std::nth_element(a,a+pivot,a+n);
            for (int j=0; j<n; ++j) {
                int i = 8*(base+j);
                std::memcpy(y+i,(peaks[j] >= a[pivot] ? f : c)+i,8*sizeof(float));
            }
        }
    }
    void load(const llama_model & model, const char * path) {
        check(model.arch==LLM_ARCH_QWEN4EXP && model.hparams.n_expert_used()==8, "expected Qwen4-35B-A3B");
        std::ifstream in(path,std::ios::binary);
        std::string header(65536,0), tag, sha;
        int cnt = 0;
        in.read(&header[0],header.size());
        std::istringstream h(header);
        h >> tag >> sha >> cnt;
        check(in && h && tag=="GSQW4v1" && sha=="d7d93422aa6c6dc9b98aec2e641f4d623c01345e51a7252056694c794e09af11" && cnt==435,"unexpected sidecar header");
        ctx = ggml_init({512*ggml_tensor_overhead(),nullptr,true});
        check(ctx!=nullptr,"ggml_init");
        // Allocate all matrices in the same backend as their original weights.
        // Separate small arenas per buffer type avoid repeated device allocations.
        struct rec { const ggml_tensor * src; ggml_tensor * dst; size_t off; };
        std::vector<rec> rows;
        std::map<ggml_backend_buffer_type_t,std::vector<ggml_tensor *>> groups;
        auto make = [&](const ggml_tensor * w,int k,ggml_type type,const std::string & label){
            ggml_tensor * dst = ggml_new_tensor_2d(ctx,type,k,w->ne[1]);
            ggml_set_name(dst,("rapid."+label).c_str());
            auto buft = ggml_backend_buffer_get_type(w->buffer);
            if (ggml_backend_buft_is_host(buft)) buft=ggml_backend_cpu_buffer_type();
            groups[buft].push_back(dst);
            return dst;
        };
        size_t next = 65536;
        for (int i=0;i<cnt+40;i++) {
            const bool router = i>=cnt;
            int k=2048,m=256,n=1;
            size_t off=0;
            std::string name;
            if (router) name="blk."+std::to_string(i-cnt)+".ffn_gate_inp.weight";
            else h >> name >> k >> m >> n >> off;
            const auto w=model.get_tensor(name.c_str());
            check(h && w && w->buffer && w->ne[0]==k && w->ne[1]==m && n==1 &&
                  w->ne[2]==1 && w->ne[3]==1 && k%32==0 && !weights.count(w), "shape or missing: "+name);
            if (router) check(w->type==GGML_TYPE_F32 && ggml_is_contiguous(w),"expected f32 "+name);
            else {
                check(off==next, "offset "+name);
                next+=size_t((m+7)/8)*(k/32)*144;
            }
            auto dst=make(w,k,router?GGML_TYPE_Q8_0:GGML_TYPE_Q4_0,name);
            rows.push_back({w,dst,off});
            weights[w]=dst;
            if (name=="output.weight") {
                check(k==2048 && m==248320,"unexpected head");
                coarse=make(w,512,GGML_TYPE_Q4_0,"coarse");
            }
        }
        in.seekg(0,std::ios::end);
        check(coarse && size_t(in.tellg())==next, "incomplete sidecar");
        for (auto & group : groups) {
            auto t=group.first;
            const auto align=ggml_backend_buft_get_alignment(t);
            auto size = [=](ggml_tensor * w) {return ((ggml_backend_buft_get_alloc_size(t,w)+align-1)/align)*align;};
            size_t bytes=0;
            for (auto w:group.second) bytes+=size(w);
            auto b=ggml_backend_buft_alloc_buffer(t,bytes);
            check(b!=nullptr,"allocation");
            bufs.push_back(b);
            ggml_backend_buffer_set_usage(b,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            auto p=(uint8_t*)ggml_backend_buffer_get_base(b);
            for (auto w:group.second) {
                check(ggml_backend_tensor_alloc(b,w,p)==GGML_STATUS_SUCCESS,"tensor allocation");
                p+=size(w);
            }
            fprintf(stderr,"Edge0 Rapid: %s %zu tensors %zu bytes\n",ggml_backend_buft_name(t),group.second.size(),bytes);
        }
        for (const auto & row:rows) {
            auto w=row.dst;
            const int m=(int)w->ne[1], nb=(int)w->ne[0]/32;
            std::vector<uint8_t> out(ggml_nbytes(w));
            if (row.off) {
                std::vector<uint8_t> raw(size_t((m+7)/8)*nb*144);
                in.seekg(row.off);in.read((char*)raw.data(),raw.size());
                check(bool(in),"short read");
                for (int r=0;r<m;r++) for (int b=0;b<nb;b++) {
                    const auto src=raw.data()+((r/8)*nb+b)*144;
                    auto dst=out.data()+(r*nb+b)*18;
                    std::memcpy(dst,src+2*(r%8),2);
                    for (int j=0;j<16;j++) dst[2+j]=src[16+32*(j/4)+4*(r%8)+j%4]^0x88;
                }
                if (row.src==model.output) {
                    std::vector<uint8_t> short_head(ggml_nbytes(coarse));
                    for (int r=0;r<m;r++) std::memcpy(short_head.data()+r*288,out.data()+r*nb*18,288);
                    ggml_backend_tensor_set(coarse,short_head.data(),0,short_head.size());
                }
            } else {
                std::vector<float> raw(m*nb*32);
                ggml_backend_tensor_get(row.src,raw.data(),0,raw.size()*4);
                for (int b=0;b<m*nb;b++) {
                    auto p=raw.data()+32*b;
                    float peak=0;
                    for (int j=0;j<32;j++) peak=std::max(peak,std::fabs(p[j]));
                    auto d=ggml_fp32_to_fp16(peak/127.f);
                    float scale=peak?127.f/peak:0;
                    auto dst=out.data()+b*34;
                    std::memcpy(dst,&d,2);
                    for(int j=0;j<32;j++) dst[j+2]=(uint8_t)(int8_t)std::nearbyint(p[j]*scale);
                }
            }
            ggml_backend_tensor_set(w,out.data(),0,out.size());
        }
        fprintf(stderr,"Edge0 Rapid: loaded W4=435 Q8 routers=40 coarse=512/2048; decode only\n");
    }
};
