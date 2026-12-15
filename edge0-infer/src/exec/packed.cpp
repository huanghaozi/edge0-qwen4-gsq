#include "exec/execution.h"
#include "exec/packed.h"
#include "platform/mapping.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cmath>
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
    auto enabled=[](const char* key){
        const char* s=std::getenv(key);
        return s && s[0]=='1' && !s[1];
    };
    rapid_=enabled("EDGE0_W4_RAPID");
    inplace_=enabled("EDGE0_W4_INPLACE");
    const int coarse=enabled("EDGE0_W4_SCREEN")?16:0;
    route8=enabled("EDGE0_W4_ROUTER_Q8");
    if(route8)budget_=std::make_unique<Budget>(budget);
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
        auto& a=spans.emplace(name,Matrix{ptr+at,k,m,n,prime,stride,0,{},{}}).first->second;
        if(coarse && name=="output.weight" && m==248320 && k==2048){
            const std::size_t block=144*coarse;
            auto t=budget.reserve(block*(m/8),Purpose::resident_weights,"CPU");
            if(!t)throw t.error();
            a.ticket=t.value();
            a.data.resize(block*(m/8));
            a.coarse=coarse;
            for(int j=0;j<m/8;j++)
                std::memcpy(a.data.data()+block*j,a.base+size_t(j)*(k/32)*144,block);
        }
    }
    if(offset!=bytes)bad();
    files.push_back(f);
#endif
}

ggml_tensor* Packed::apply(ggml_context* c,const std::string& name,ggml_tensor* x,ggml_tensor* ids,const ggml_tensor* weight){
    auto it=spans.find(name);
#ifdef GSQ_PACKED_ARM
    if(it==spans.end() && route8 && !ids && name.find(".ffn_gate_inp.weight")!=std::string::npos &&
       weight->type==GGML_TYPE_F32 && ggml_is_contiguous(weight) && weight->ne[0]==2048 && weight->ne[1]==256 &&
       weight->ne[2]==1 && weight->ne[3]==1 && weight->data){
        // Pack eight router rows together. A 32-column group stores eight
        // FP16 scales followed by eight sets of SDOT lanes (8 x 4 bytes).
        constexpr size_t nbytes=32*64*272;
        auto ticket=budget_->reserve(nbytes,Purpose::resident_weights,"CPU");
        if(!ticket)throw ticket.error();
        Matrix r{nullptr,2048,256,1,22,nbytes,-1,ticket.value(),{}};
        r.data.resize(nbytes);
        const auto* f=static_cast<const float*>(weight->data);
        for(int row=0;row<256;row++)for(int b=0;b<64;b++){
            const auto* src=f+row*2048+b*32;
            auto* dest=r.data.data()+(row/8*64+b)*272;
            float32x4_t v=vdupq_n_f32(0);
            for(int j=0;j<32;j+=4)v=vmaxq_f32(v,vabsq_f32(vld1q_f32(src+j)));
            const float peak=vmaxvq_f32(v);
            const float16_t d=peak/127.f;
            const float scale=peak?127.f/peak:0;
            std::memcpy(dest+2*(row%8),&d,2);
            for(int j=0;j<32;j+=4){
                int16x4_t q=vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(src+j),scale)));
                auto z=vreinterpret_u32_s8(vmovn_s16(vcombine_s16(q,q)));
                auto part=vget_lane_u32(z,0);
                std::memcpy(dest+16+j*8+(row%8)*4,&part,4);
            }
        }
        it=spans.emplace(name,std::move(r)).first;
    }
#endif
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
    if(w.coarse<0){
        for(int i=start;i<stop;i++){
            float32x4_t a=vdupq_n_f32(0),b=a;
            const auto* p=w.data.data()+i*64*272;
            for(int j=0;j<64;j++,p+=272) {
                const float16x8_t scales=vreinterpretq_f16_u8(vld1q_u8(p));
                int32x4_t lo=vdupq_n_s32(0),hi=lo;
                for(int l=0;l<2;l++){
                    const auto u=vld1q_s8(act.q+32*j+16*l);
                    const int8_t* code=reinterpret_cast<const int8_t*>(p+16+128*l);
#define R8(t) lo=vdotq_laneq_s32(lo,vld1q_s8(code+32*t),u,t);hi=vdotq_laneq_s32(hi,vld1q_s8(code+32*t+16),u,t);
                    R8(0) R8(1) R8(2) R8(3)
#undef R8
                }
                const float d=act.scale[j]*16.f;
                a=vfmaq_f32(a,vcvtq_f32_s32(lo),vmulq_n_f32(vcvt_f32_f16(vget_low_f16(scales)),d));
                b=vfmaq_f32(b,vcvtq_f32_s32(hi),vmulq_n_f32(vcvt_f32_f16(vget_high_f16(scales)),d));
            }
            vst1q_f32(out+8*i,a);vst1q_f32(out+8*i+4,b);
        }
        return;
    }
    if(w.coarse>0){
        constexpr int group=256;
        // Give a whole group to one worker. Include the last partial group
        // once. Fully recompute the best 1/16 of eight-row tiles (plus ties).
        const int end=stop==total ? total : group*(stop/group);
        for(int base=group*(start/group);base<end;base+=group){
            const int count=std::min(group,total-base);
            float peaks[group],tmp[group];
            for(int j=0;j<count;j++){
                const int i=base+j;
                dot8(w.data.data()+size_t(i)*w.coarse*144,act,w.coarse,out+8*i);
                peaks[j]=tmp[j]=vmaxvq_f32(vmaxq_f32(vld1q_f32(out+8*i),vld1q_f32(out+8*i+4)));
            }
            const int keep=(count+15)/16;
            std::nth_element(tmp,tmp+count-keep,tmp+count);
            const auto cutoff=tmp[count-keep];
            for(int j=0;j<count;j++)if(peaks[j]>=cutoff){
                const int i=base+j;
                dot8(w.base+size_t(i)*64*144,act,64,out+8*i);
            }
        }
        return;
    }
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

namespace edge0::exec {
#ifdef GSQ_PACKED_ARM
namespace {
inline float sum_delta(float32x4_t (&a)[4]){
    return vaddvq_f32(vaddq_f32(vaddq_f32(a[0],a[2]),vaddq_f32(a[1],a[3])));
}
// The 128 rows in each head are independent. Complete a row, including
// both dot products, while the old state is still in the L1 cache.
void delta_row(ggml_tensor* dst,int ith,int nth,void*){
    auto ptr=[dst](int j){return static_cast<float*>(dst->src[j]->data);};
    constexpr int d=128;
    const int heads=int(dst->ne[1]),keys=int(dst->src[0]->ne[1]);
    const float scale=1.f/std::sqrt(float(d));
    auto cut=[nth,heads](int i){
        const int n=heads*d;
        if(nth!=8)return n*i/nth;
        const int share=i==0?0:i==8?104:22+10*(i-1);
        return 16*((n/16)*share/104);
    };
    const auto* v=ptr(2);
    auto* state=ptr(5);
    auto* result=static_cast<float*>(dst->data);
    const int end=cut(ith+1);
    for(int i=cut(ith);i<end;){
        const int h=i/d,limit=std::min((h+1)*d,end);
        const auto* q=ptr(0)+d*(h%keys);
        const auto* k=ptr(1)+d*(h%keys);
        const float dec=std::exp(ptr(3)[h]),beta=ptr(4)[h];
        for(;i<limit;++i){
            auto* s=state+i*d;
            float32x4_t x[4]={},y[4]={};
            for(int j=0;j<d;j+=16)for(int c=0;c<4;c++){
                const int r=j+4*c;
                const auto t=vmulq_n_f32(vld1q_f32(s+r),dec);
                vst1q_f32(s+r,t);
                x[c]=vfmaq_f32(x[c],t,vld1q_f32(k+r));
            }
            const float delta=(v[i]-sum_delta(x))*beta;
            for(int j=0;j<d;j+=16)for(int c=0;c<4;c++){
                const int r=j+4*c;
                const auto t=vfmaq_n_f32(vld1q_f32(s+r),vld1q_f32(k+r),delta);
                vst1q_f32(s+r,t);
                y[c]=vfmaq_f32(y[c],t,vld1q_f32(q+r));
            }
            result[i]=sum_delta(y)*scale;
        }
    }
}
}
#endif
Result<ggml_tensor*> Graph::delta_step(const std::shared_ptr<StateStorage>& state,ggml_tensor* q,
        ggml_tensor* k,ggml_tensor* v,ggml_tensor* gate,ggml_tensor* beta){
#ifdef GSQ_PACKED_ARM
    auto bound=bind_states(state);
    if(!bound) return bound.error();
    auto* s=bound.value();
    auto& binding=states_.at(s);
    auto matrix=[](const ggml_tensor* t,int a,int b,int c=1){
        return t && t->type==GGML_TYPE_F32 && t->ne[0]==a && t->ne[1]==b &&
               t->ne[2]==c && t->ne[3]==1 && ggml_is_contiguous(t);
    };
    if(phase()!=Phase::decode || ggml_backend_get_default_buffer_type(backend_->handle())!=ggml_backend_cpu_buffer_type()
        || !matrix(s,128,128,32) || !matrix(q,128,16) || !matrix(k,128,16) || !matrix(v,128,32)
        || !matrix(gate,1,32) || !matrix(beta,1,32) || binding.write)
        return Error{ErrorCategory::incompatible,"Invalid single-position delta step"};
    ggml_tensor* args[]={q,k,v,gate,beta,s};
    auto* write=ggml_custom_4d(context_,GGML_TYPE_F32,128,32,1,1,args,6,delta_row,GGML_N_TASKS_MAX,nullptr);
    ggml_set_name(write,"gsq.delta");
    binding.write=write;
    ggml_build_forward_expand(graph_,write);
    return write;
#else
    (void)state;(void)q;(void)k;(void)v;(void)gate;(void)beta;
    return Error{ErrorCategory::unsupported,"Delta step requires ARM NEON"};
#endif
}
}
