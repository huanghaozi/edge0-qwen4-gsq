// Neoverse N2: two 8-byte IQ2 grids or four 4-byte IQ3 grids per 128-bit load.
// The caller checks VL at execution time (Linux allows per-thread changes).
#include <arm_sve.h>

static const uint64_t gsq_signs[256] = { B8(01, ff) };

static inline svint8_t gsq_signed(svuint64_t grid, svuint64_t signs) {
    return svmul_s8_x(svptrue_b8(), svreinterpret_s8_u64(grid), svreinterpret_s8_u64(signs));
}

static inline svint8_t gsq_iq2xs(const uint16_t * q) {
    const svbool_t d = svptrue_b64();
    const svuint64_t packed = svld1uh_u64(d, q);
    const svuint64_t grid = svld1_gather_u64index_u64(d, iq2xs_grid, svand_n_u64_x(d, packed, 511));
    const svuint64_t signs = svld1_gather_u64index_u64(d, (const uint64_t *)keven_signs_q2xs, svlsr_n_u64_x(d, packed, 9));
    return gsq_signed(grid, signs);
}

static inline svint8_t gsq_iq2xxs(const uint8_t * q, uint32_t bits) {
    const svbool_t d = svptrue_b64();
    const svuint64_t grid = svld1_gather_u64index_u64(d, iq2xxs_grid, svld1ub_u64(d, q));
    const svuint64_t idx = svlsr_u64_x(d, svdup_n_u64(bits), svindex_u64(0,7));
    return gsq_signed(grid,svld1_gather_u64index_u64(d, (const uint64_t *)keven_signs_q2xs, svand_n_u64_x(d,idx,127)));
}

static inline svint8_t gsq_iq2s(const uint8_t * q, uint32_t high) {
    const svbool_t d = svptrue_b64();
    const svuint64_t hi = svlsl_u64_x(d, svdup_n_u64(high), svindex_u64(8,-2));
    const svuint64_t idx = svorr_u64_x(d, svld1ub_u64(d,q),svand_n_u64_x(d,hi,768));
    const svuint64_t signs = svld1_gather_u64index_u64(d,gsq_signs,svld1ub_u64(d,q+32));
    return gsq_signed(svld1_gather_u64index_u64(d,iq2s_grid,idx),signs);
}

static inline svint8_t gsq_iq3s(const uint8_t * q, uint32_t high, const uint8_t * sign) {
    const svbool_t w = svptrue_b32();
    const svuint32_t hi = svlsl_u32_x(w,svdup_n_u32(high),svindex_u32(8,-1));
    const svuint32_t idx = svorr_u32_x(w,svld1ub_u32(w,q),svand_n_u32_x(w,hi,256));
    const svuint64_t signs = svld1_gather_u64index_u64(svptrue_b64(),gsq_signs,svld1ub_u64(svptrue_b64(),sign));
    return gsq_signed(svreinterpret_u64_u32(svld1_gather_u32index_u32(w,iq3s_grid,idx)),signs);
}

static inline svint32_t gsq_dot(svint8_t grid, const int8_t * q8) {
    return svdot_s32(svdup_n_s32(0),grid,svld1_s8(svptrue_b8(),q8));
}

// Format is constant at each call site. Accumulate signed integer partials in
// lanes, reducing just once per 256 weights rather than once per subblock.
static inline float gsq_dot_block(int type, const void * data, const int8_t * q8) {
    svint32_t a=svdup_n_s32(0), b=svdup_n_s32(0);
    const svbool_t w=svptrue_b32();
    for(int j=0;j<8;++j,q8+=32) {
        svint8_t p,r;
        int lo,hi;
        if(type==GGML_TYPE_IQ2_XXS) {
            const uint8_t * q=(const uint8_t *)((const block_iq2_xxs *)data)->qs+j*8;
            uint32_t bits; memcpy(&bits,q+4,4);
            p=gsq_iq2xxs(q,bits); r=gsq_iq2xxs(q+2,bits>>14);
            lo=hi=1+2*(bits>>28);
        } else if(type==GGML_TYPE_IQ3_S) {
            const block_iq3_s * x=data;
            p=gsq_iq3s(x->qs+8*j,x->qh[j],x->signs+4*j);
            r=gsq_iq3s(x->qs+8*j+4,x->qh[j]>>4,x->signs+4*j+2);
            lo=hi=1+2*((x->scales[j/2]>>(4*(j&1)))&15);
        } else {
            int sc;
            if(type==GGML_TYPE_IQ2_XS) {
                const block_iq2_xs * x=data;
                p=gsq_iq2xs(x->qs+4*j); r=gsq_iq2xs(x->qs+4*j+2); sc=x->scales[j];
            } else {
                const block_iq2_s * x=data;
                p=gsq_iq2s(x->qs+4*j,x->qh[j]); r=gsq_iq2s(x->qs+4*j+2,x->qh[j]>>4); sc=x->scales[j];
            }
            lo=1+2*(sc&15); hi=1+2*(sc>>4);
        }
        a=svmla_n_s32_x(w,a,gsq_dot(p,q8),lo);
        b=svmla_n_s32_x(w,b,gsq_dot(r,q8+16),hi);
    }
    return (float)svaddv_s32(w,svadd_s32_x(w,a,b));
}

// On N2 the 128-bit gathers beat stock only for the 4-byte IQ3_S grids.
// Keep the all-format microbenchmark independent of the production policy.
#ifdef GGML_GSQ_IQ3_ONLY
#define GSQ_USE_SVE(TYPE) ((TYPE)==GGML_TYPE_IQ3_S && svcntb()==16)
#else
#define GSQ_USE_SVE(TYPE) (svcntb()==16)
#endif
#ifndef GSQ_DOT_HIT
#define GSQ_DOT_HIT(TYPE) ((void)0)
#endif
#define GSQ_TRY_N2(TYPE, FACTOR) do { \
    if (GSQ_USE_SVE(TYPE)) { \
        GSQ_DOT_HIT(TYPE); \
        float sum=0; \
        for(int i=0;i<nb;i++) { \
            const float scale=GGML_CPU_FP16_TO_FP32(x[i].d)*y[i].d; \
            sum+=scale*gsq_dot_block(TYPE,x+i,y[i].qs); \
        } \
        *s=(FACTOR)*sum; return; \
    } \
} while (0)
