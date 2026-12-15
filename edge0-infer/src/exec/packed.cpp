#include "exec/packed.h"
#include "platform/mapping.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <sstream>
#include <cstring>
#if defined(__aarch64__) && defined(__ARM_FEATURE_DOTPROD) && defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
#define GSQ_PACKED_ARM
#include <arm_neon.h>
#endif
namespace edge0::exec {
struct Packed::File {
    Budget::Ticket ticket;
    std::unique_ptr<platform::MappedSource> source;
    ggml_backend_buffer_t buffer=nullptr;
    ~File(){ if(buffer)ggml_backend_buffer_free(buffer); }
};
void Packed::load(const std::string& path,const std::string& base_sha,Budget& budget) {
#ifndef GSQ_PACKED_ARM
    (void)path;(void)base_sha;(void)budget;
    throw Error{ErrorCategory::unsupported,"W4 requires ARM DOTPROD and FP16"};
#else
    const auto file=std::filesystem::u8path(path);
    const size_t bytes=std::filesystem::file_size(file);
    constexpr size_t header=65536;
    std::ifstream input(file,std::ios::binary);
    std::string index(header,'\0');
    auto bad=[](){throw Error{ErrorCategory::incompatible,"Invalid W4 sidecar or mismatched base GGUF"};};
    if(bytes<header || !input.read(index.data(),header)) bad();
    std::istringstream table(index);
    int count=0;
    std::string format,hash;
    if(!(table>>format>>hash>>count)||format!="GSQW4v1"||hash!=base_sha||hash.size()!=64||count<=0||count>1024) bad();
    auto f=std::make_shared<File>();
    auto ticket=budget.reserve(bytes,Purpose::resident_weights,"CPU");
    if(!ticket) throw ticket.error();
    f->ticket=ticket.value();
    f->source=std::make_unique<platform::MappedSource>(path,0,bytes);
    f->buffer=ggml_backend_buft_alloc_buffer(f->source->type(),bytes);
    if(!f->buffer)bad();
    const auto* ptr=static_cast<const unsigned char*>(ggml_backend_buffer_get_base(f->buffer));
    int prime=23;
    if(const char* s=std::getenv("EDGE0_W4_PRIME")) {
        char* end=nullptr;
        long value=std::strtol(s,&end,10);
        if(*end || value<1 || value>100) bad();
        prime=static_cast<int>(value);
    }
    size_t offset=header;
    for(int i=0;i<count;++i){
        std::string name;
        int k,m,n;
        size_t at;
        if(!(table>>name>>k>>m>>n>>at)||at!=offset||k<32||k>8192||k%32||m<1||m>248320||
           n!=1||spans.count(name)) bad();
        const size_t stride=size_t((m+7)/8)*(k/32)*144;
        offset+=stride*n;
        if(offset>bytes)bad();
        spans.emplace(name,Matrix{ptr+at,k,m,n,prime,stride});
    }
    if(offset!=bytes)bad();
    files.push_back(f);
#endif
}

ggml_tensor* Packed::apply(ggml_context* c,const std::string& name,ggml_tensor* x,ggml_tensor* ids,const ggml_tensor* weight){
    auto it=spans.find(name);
    if(it==spans.end())return nullptr;
    auto& w=it->second;
    if(ids) return nullptr;
    if(weight->ne[0]!=w.k||weight->ne[1]!=w.m||weight->ne[2]!=w.n||weight->ne[3]!=1||
       x->type!=GGML_TYPE_F32||x->ne[0]!=w.k||x->ne[1]!=1||
       x->ne[2]!=1||x->ne[3]!=1||x->nb[0]!=sizeof(float))
        throw Error{ErrorCategory::incompatible,"W4 shape mismatch: "+name};
    ggml_tensor *args[]={x};
    auto *dst=ggml_custom_4d(c,GGML_TYPE_F32,w.m,1,1,1,args,1,run,GGML_N_TASKS_MAX,&w);
    return ggml_set_name(dst,"gsq.w4");
}

#ifdef GSQ_PACKED_ARM
namespace {
struct alignas(64) Activation {
    float scale[256];
    int8_t q[8192];
    void set(const float* v,int k){
        for(int j=0;j<k;j+=32){
            float32x4_t a=vdupq_n_f32(0),b=a;
            for(int l=0;l<32;l+=8){
                a=vmaxq_f32(a,vabsq_f32(vld1q_f32(v+j+l)));
                b=vmaxq_f32(b,vabsq_f32(vld1q_f32(v+j+l+4)));
            }
            const float peak=vmaxvq_f32(vmaxq_f32(a,b));
            const float inv=peak>0 ? 127.f/peak:0;
            scale[j/32]=peak/(127.f*16);
            for(int l=0;l<32;l+=16){
                const float *p=v+j+l;
                const auto f=[inv](const float *x){return vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x),inv)));};
                vst1q_s8(q+j+l,vcombine_s8(vmovn_s16(vcombine_s16(f(p),f(p+4))),vmovn_s16(vcombine_s16(f(p+8),f(p+12)))));
            }
        }
    }
};
// Each SDOT lane is one output row. The high and low nibble encodings
// both yield signed values scaled by 16; absorb 1/16 in the activation.
static inline void dot8(const unsigned char* p,const Activation& v,int blocks,float* out){
    float32x4_t a=vdupq_n_f32(0), b=a;
    const int8x16_t hi=vdupq_n_s8(-16);
    for(int j=0;j<blocks;j++,p+=144){
        const int8x16_t q0=vld1q_s8(v.q+j*32), q1=vld1q_s8(v.q+j*32+16);
        const float16x8_t scales=vreinterpretq_f16_u8(vld1q_u8(p));
        int32x4_t x=vdupq_n_s32(0),y=x;
#define STEP(i) { \
    const int8x16_t u=vreinterpretq_s8_u8(vld1q_u8(p+16+32*i)); \
    const int8x16_t t=vreinterpretq_s8_u8(vld1q_u8(p+32+32*i)); \
    x=vdotq_laneq_s32(x,vshlq_n_s8(u,4),q0,i); \
    y=vdotq_laneq_s32(y,vshlq_n_s8(t,4),q0,i); \
    x=vdotq_laneq_s32(x,vandq_s8(u,hi),q1,i); \
    y=vdotq_laneq_s32(y,vandq_s8(t,hi),q1,i); \
}
        STEP(0) STEP(1) STEP(2) STEP(3)
#undef STEP
        const float d=v.scale[j];
        a=vfmaq_f32(a,vcvtq_f32_s32(x),vmulq_n_f32(vcvt_f32_f16(vget_low_f16(scales)),d));
        b=vfmaq_f32(b,vcvtq_f32_s32(y),vmulq_n_f32(vcvt_f32_f16(vget_high_f16(scales)),d));
    }
    vst1q_f32(out,a);vst1q_f32(out+4,b);
}
}
#endif
void Packed::run(ggml_tensor* dst,int ith,int nth,void *userdata){
#ifdef GSQ_PACKED_ARM
    const auto& w=*static_cast<const Matrix*>(userdata);
    const auto* x=dst->src[0];
    const int total=(w.m+7)/8;
    auto cut=[&](int i){
        if(nth!=8) return total*i/nth;
        const int weight=i==0?0:i==8?60+2*w.prime:w.prime+(i-1)*10;
        return total*weight/(60+2*w.prime);
    };
    const int stop=cut(ith+1);
    Activation act;
    const int start=cut(ith);
    if(start>=stop) return;
    act.set(static_cast<const float*>(x->data),w.k);
    auto* out=static_cast<float*>(dst->data);
    for(int tile=start;tile<stop;tile++){
        const auto *p=w.base+size_t(tile)*(w.k/32)*144;
        float tmp[8];
        auto* row=8*tile+8<=w.m ? out+8*tile:tmp;
        dot8(p,act,w.k/32,row);
        if(row==tmp) std::memcpy(out+8*tile,tmp,(w.m-8*tile)*sizeof(float));
    }
#else
    (void)dst;(void)ith;(void)nth;(void)userdata;
    GGML_ABORT("requires arm64");
#endif
}
}
