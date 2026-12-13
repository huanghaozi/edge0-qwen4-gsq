#include "models/edge0_35b/qwen4_mtp.h"
#include "tests/support/check.h"
#include "ggml-cpu.h"
#include "gguf.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>

using namespace edge0;
using namespace edge0::models::edge0_35b;
using Context=std::unique_ptr<ggml_context,decltype(&ggml_free)>;

int main(int argc,char** argv) {
    ggml_cpu_init();
    Context ctx(ggml_init({32*1024*1024,nullptr,false}),ggml_free);
    auto* c=ctx.get(); CHECK(c);
    auto tensor=[&](int width,int rows){return ggml_new_tensor_2d(c,GGML_TYPE_F32,width,rows);};
    auto run=[&](ggml_tensor* output){auto* g=ggml_new_graph(c);ggml_build_forward_expand(g,output);
        CHECK(ggml_graph_compute_with_ctx(c,g,4)==GGML_STATUS_SUCCESS);};
    if (argc==3) {
        ggml_context* wc=nullptr;
        std::unique_ptr<gguf_context,decltype(&gguf_free)> file(gguf_init_from_file(argv[1],{false,&wc}),gguf_free);
        Context owner(wc,ggml_free); CHECK(file && wc);
        const int n=3;
        auto* ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,n);auto* pos=ggml_dup_tensor(c,ids);auto* h=tensor(8192,n);
        for(int i=0;i<n;++i) {ggml_set_i32_1d(ids,i,42+i*13);ggml_set_i32_1d(pos,i,i);}
        for(int i=0;i<8192*n;++i) ggml_set_f32_1d(h,i,i<8192?0.f:((i*13)%127-63)/64.f);
        auto result=qwen4_mtp_reference(c,[&](const std::string& name){return ggml_get_tensor(wc,name.c_str());},ids,h,pos);
        if(!result) std::cerr<<result.error().message<<'\n';
        CHECK(result);run(result.value().logits);
        std::ofstream output(argv[2],std::ios::binary);CHECK(output);
        for(auto* t:{result.value().hidden,result.value().logits}) {
            auto* values=static_cast<float*>(t->data); CHECK(values && std::all_of(values,values+ggml_nelements(t),[](float f){return std::isfinite(f);}));
            output.write(static_cast<const char*>(t->data),ggml_nbytes(t));
        }
        output.close();CHECK(output);return 0;
    }
    CHECK(argc==1);
    auto* e=tensor(2,2);auto* h=tensor(8,2);auto* en=tensor(2,1);auto* hn=tensor(8,1);auto* w=tensor(4,2);
    for(auto* t:{e,h,en,hn,w}) for(int i=0;i<ggml_nelements(t);++i) ggml_set_f32_1d(t,i,0.2f*(i+1));
    auto* y=qwen4_mtp_input(c,e,h,en,hn,w,1e-6f);run(y);
    for(int t=0;t<2;++t) for(int s=0;s<4;++s) for(int o=0;o<2;++o) {
        auto norm=[](ggml_tensor* a,int begin,int n){float ss=0;for(int i=0;i<n;++i){const auto f=ggml_get_f32_1d(a,begin+i);ss+=f*f;}return std::sqrt(ss/n+1e-6f);};
        float v=0;
        for(int i=0;i<2;++i) {
            v+=ggml_get_f32_1d(e,2*t+i)*ggml_get_f32_1d(en,i)/norm(e,2*t,2)*ggml_get_f32_1d(w,4*o+i);
            v+=ggml_get_f32_1d(h,8*t+2*s+i)*ggml_get_f32_1d(hn,2*s+i)/norm(h,8*t,8)*ggml_get_f32_1d(w,4*o+2+i);
        }
        CHECK(std::abs(v-ggml_get_f32_1d(y,8*t+2*s+o))<1e-5f);
    }
    auto* ids=ggml_new_tensor_1d(c,GGML_TYPE_I32,1);
    auto* previous=tensor(8192,1);
    auto missing=qwen4_mtp_reference(c,[](const std::string&){return nullptr;},ids,previous,ids);
    CHECK(!missing && missing.error().category==ErrorCategory::incompatible);
    auto* key=ggml_new_tensor_3d(c,GGML_TYPE_F16,256,2048,2);
    auto* value=ggml_dup_tensor(c,key);
    DraftKV cache{key,value,2048};
    auto overflow=qwen4_mtp_reference(c,[](const std::string&){return nullptr;},ids,previous,ids,&cache);
    CHECK(!overflow && overflow.error().category==ErrorCategory::invalid_argument);

    auto* query=ggml_new_tensor_3d(c,GGML_TYPE_F32,256,1,16);
    auto* keys=ggml_new_tensor_3d(c,GGML_TYPE_F32,256,2,6);
    auto* values=ggml_dup_tensor(c,keys);
    int seed=1;
    for (auto* t:{query,keys,values}) {
        for (int i=0;i<ggml_nelements(t);++i) ggml_set_f32_1d(t,i,((i*seed)%113-56)/57.f);
        seed+=6;
    }
    int offset=0;
    for (int count:{3,1,2}) {
        auto slice=[&](ggml_tensor* t,int start,int n) {
            return ggml_view_3d(c,t,256,2,n,t->nb[1],t->nb[2],start*t->nb[2]);
        };
        auto dense=[&](ggml_tensor* t) {
            return ggml_cont(c,ggml_permute(c,ggml_cast(c,slice(t,0,offset+count),GGML_TYPE_F16),0,2,1,3));
        };
        auto attention=[&](ggml_tensor* k,ggml_tensor* v) {
            auto* att=ggml_flash_attn_ext(c,query,k,v,nullptr,1.f/16,0,0);
            ggml_prec_set_acc(att,GGML_PREC_F32);
            run(att);
            return att;
        };
        auto* actual=attention(qwen4_mtp_history(c,slice(keys,offset,count),key,offset),
                               qwen4_mtp_history(c,slice(values,offset,count),value,offset));
        auto* expected=attention(dense(keys),dense(values));
        for (int i=0;i<ggml_nelements(actual);++i)
            CHECK(ggml_get_f32_1d(actual,i)==ggml_get_f32_1d(expected,i));
        offset+=count;
    }
}
