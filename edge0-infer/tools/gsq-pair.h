// Included after the ARM GGML quantizers. SMMLA lanes: w0*y0,w0*y1,w1*y0,w1*y1.
#if !defined(__ARM_FEATURE_MATMUL_INT8) || !defined(__AARCH64EL__)
#error GSQ pair kernels require little-endian AArch64 with I8MM
#endif
#ifdef GGML_GSQ_PAIR_STATS
#include <stdio.h>
static uint64_t gsq_pair_bytes[GGML_TYPE_COUNT];
static void __attribute__((destructor)) gsq_pair_report(void) {
    for(int t=0;t<GGML_TYPE_COUNT;t++) {
        uint64_t bytes=__atomic_load_n(&gsq_pair_bytes[t],__ATOMIC_RELAXED);
        if(bytes) fprintf(stderr,"GSQ_PAIR type=%d shared_weight_bytes=%llu\n",t,(unsigned long long)bytes);
    }
}
#define GSQ_ACCOUNT(T) __atomic_fetch_add(&gsq_pair_bytes[type],(uint64_t)rows*(n/QK_K)*sizeof(T),__ATOMIC_RELAXED)
#else
#define GSQ_ACCOUNT(T) ((void)0)
#endif
static inline int32x4_t gsq_mmla16(int32x4_t acc, int8x16_t w0, int8x16_t w1,
                                   const int8_t * y0, const int8_t * y1) {
    const int8x16_t u=vld1q_s8(y0), v=vld1q_s8(y1);
    acc=vmmlaq_s32(acc,vcombine_s8(vget_low_s8(w0),vget_low_s8(w1)),
                      vcombine_s8(vget_low_s8(u),vget_low_s8(v)));
    return vmmlaq_s32(acc,vcombine_s8(vget_high_s8(w0),vget_high_s8(w1)),
                          vcombine_s8(vget_high_s8(u),vget_high_s8(v)));
}

static inline int32x4_t gsq_scales(int a,int b) {
    return vcombine_s32(vdup_n_s32(a),vdup_n_s32(b));
}

static inline int8x16_t gsq_q5_bytes(const block_q5_K * x,int j,int pos) {
    uint8x16_t low=vld1q_u8(x->qs+32*(j/2)+pos);
    low=(j&1)?vshrq_n_u8(low,4):vandq_u8(low,vdupq_n_u8(15));
    const uint8x16_t high=vtstq_u8(vld1q_u8(x->qh+pos),vdupq_n_u8(1u<<j));
    return vreinterpretq_s8_u8(vorrq_u8(low,vandq_u8(high,vdupq_n_u8(16))));
}

static inline void gsq_pair_q5(int nb,const block_q5_K * a,
                               const block_q8_K * u,const block_q8_K * v,float * out,float * next) {
    float first=0,second=0;
    for(int i=0;i<nb;++i) {
        int32x4_t left=vdupq_n_s32(0),right=vdupq_n_s32(0);
        // Eight 6-bit multipliers followed by eight 6-bit minima.
        uint32_t meta[4];memcpy(meta,a[i].scales,12);
        meta[3]=((meta[2]>>4)&0x0f0f0f0f)|(((meta[1]>>6)&0x03030303)<<4);
        uint32_t low=meta[1]&0x3f3f3f3f;
        meta[1]=(meta[2]&0x0f0f0f0f)|(((meta[0]>>6)&0x03030303)<<4);
        meta[2]=low;meta[0]&=0x3f3f3f3f;
        const uint8_t * scales=(const uint8_t *)meta;
#ifdef __clang__
#pragma clang loop unroll(full)
#elif defined(__GNUC__)
#pragma GCC unroll 8
#endif
        for(int j=0;j<8;++j) {
            const int8x16_t x=gsq_q5_bytes(a+i,j,0),y=gsq_q5_bytes(a+i,j,16);
            const int8_t * p=u[i].qs+32*j,*q=v[i].qs+32*j;
            const int32x4_t zero=vdupq_n_s32(0);
            const int sc=scales[j];
            left=vmlaq_n_s32(left,vdotq_s32(vdotq_s32(zero,x,vld1q_s8(p)),y,vld1q_s8(p+16)),sc);
            right=vmlaq_n_s32(right,vdotq_s32(vdotq_s32(zero,x,vld1q_s8(q)),y,vld1q_s8(q+16)),sc);
        }
        const int16x8_t m=vreinterpretq_s16_u16(vmovl_u8(vld1_u8(scales+8)));
        const int16x8_t su=vpaddq_s16(vld1q_s16(u[i].bsums),vld1q_s16(u[i].bsums+8));
        const int16x8_t sv=vpaddq_s16(vld1q_s16(v[i].bsums),vld1q_s16(v[i].bsums+8));
        const int bu=vaddvq_s32(vmlal_high_s16(vmull_s16(vget_low_s16(m),vget_low_s16(su)),m,su));
        const int bv=vaddvq_s32(vmlal_high_s16(vmull_s16(vget_low_s16(m),vget_low_s16(sv)),m,sv));
        const float d=GGML_CPU_FP16_TO_FP32(a[i].d),dm=GGML_CPU_FP16_TO_FP32(a[i].dmin);
        first+=u[i].d*d*vaddvq_s32(left)-u[i].d*dm*bu;
        second+=v[i].d*d*vaddvq_s32(right)-v[i].d*dm*bv;
    }
    *out=first;*next=second;
}

static inline int8x8_t gsq_grid8(int type,const void * block,int i,int * scale) {
    const uint64_t * grid;
    const int8_t * signs;
    uint32_t raw;
    const int j=i/4;
    if(type==GGML_TYPE_IQ2_XXS) {
        const uint8_t * q=(const uint8_t *)((const block_iq2_xxs*)block)->qs+8*j;
        memcpy(&raw,q+4,4);
        grid=iq2xxs_grid+q[i%4];
        signs=keven_signs_q2xs+8*((raw>>(7*(i%4)))&127);
        *scale=1+2*(raw>>28);
    } else if(type==GGML_TYPE_IQ2_XS) {
        const block_iq2_xs * x=block;
        grid=iq2xs_grid+(x->qs[i]&511);
        signs=keven_signs_q2xs+8*(x->qs[i]>>9);
        *scale=1+2*((x->scales[j]>>(i&2?4:0))&15);
    } else {
        const uint8_t * q;
        int high,sg;
        if(type==GGML_TYPE_IQ2_S) {
            const block_iq2_s * x=block;
            high=(x->qh[j]>>(2*(i%4)))&3;
            grid=iq2s_grid+(x->qs[i]+256*high);sg=x->qs[i+32];
            *scale=1+2*((x->scales[j]>>(i&2?4:0))&15);
        } else {
            const block_iq3_s * x=block;
            high=(x->qh[j]>>(2*(i%4)))&3;q=x->qs+2*i;sg=x->signs[i];
            *scale=1+2*((x->scales[j/2]>>(4*(j%2)))&15);
            const uint32x2_t vals={iq3s_grid[q[0]+256*(high&1)],iq3s_grid[q[1]+256*(high>>1)]};
            const uint8x8_t neg=vtst_u8(vdup_n_u8(sg),vcreate_u8(UINT64_C(0x8040201008040201)));
            return vmul_s8(vreinterpret_s8_u32(vals),vreinterpret_s8_u8(vorr_u8(neg,vdup_n_u8(1))));
        }
        const uint8x8_t neg=vtst_u8(vdup_n_u8(sg),vcreate_u8(UINT64_C(0x8040201008040201)));
        return vmul_s8(vld1_s8((const int8_t *)grid),vreinterpret_s8_u8(vorr_u8(neg,vdup_n_u8(1))));
    }
    return vmul_s8(vld1_s8((const int8_t *)grid),vld1_s8(signs));
}

static inline void gsq_pair_iq(int type,int bytes,int nb,const char * a,const char * b,
                               const block_q8_K * u,const block_q8_K * v,float * out,float * next) {
    float sums[4]={0};
    for(int i=0;i<nb;++i,a+=bytes,b+=bytes) {
        int32x4_t dot=vdupq_n_s32(0);
        for(int j=0;j<32;j+=2) {
            int sa,sb,unused;
            int8x16_t x=vcombine_s8(gsq_grid8(type,a,j,&sa),gsq_grid8(type,a,j+1,&unused));
            int8x16_t y=vcombine_s8(gsq_grid8(type,b,j,&sb),gsq_grid8(type,b,j+1,&unused));
            int32x4_t part=gsq_mmla16(vdupq_n_s32(0),x,y,u[i].qs+8*j,v[i].qs+8*j);
            dot=vmlaq_s32(dot,part,gsq_scales(sa,sb));
        }
        ggml_fp16_t da,db; memcpy(&da,a,2);memcpy(&db,b,2);
        int32_t d[4];vst1q_s32(d,dot);
        for(int k=0;k<4;++k) {
            const float scale=(k&1?v:u)[i].d*GGML_CPU_FP16_TO_FP32(k<2?da:db);
            sums[k]+=scale*d[k];
        }
    }
    const float f=type==GGML_TYPE_IQ3_S?1.f:0.125f;
    out[0]=f*sums[0];out[1]=f*sums[2];next[0]=f*sums[1];next[1]=f*sums[3];
}

// Both activation pointers and both destination pointers can be non-adjacent:
// a shared expert rarely has the same top-k rank at the two positions.
bool gsq_pair_rows(int type,int n,int rows,const char * x,size_t stride,const void * u,const void * v,float * out,float * next) {
    if((type!=GGML_TYPE_Q5_K && rows%2) || n%QK_K) return false;
    switch(type) {
        case GGML_TYPE_Q5_K:
            GSQ_ACCOUNT(block_q5_K);
            for(int r=0;r<rows;++r,x+=stride)
                gsq_pair_q5(n/QK_K,(const void *)x,u,v,out+r,next+r);
            return true;
#define GSQ_CASE(T,t) case GGML_TYPE_##T: \
            GSQ_ACCOUNT(block_##t); \
            for(int r=0;r<rows;r+=2,x+=2*stride) \
                gsq_pair_iq(GGML_TYPE_##T,sizeof(block_##t),n/QK_K,x,x+stride,u,v,out+r,next+r); \
            return true
        GSQ_CASE(IQ2_XXS,iq2_xxs);
        GSQ_CASE(IQ2_XS,iq2_xs);
        GSQ_CASE(IQ2_S,iq2_s);
        GSQ_CASE(IQ3_S,iq3_s);
#undef GSQ_CASE
        default:return false;
    }
}
#undef GSQ_ACCOUNT
