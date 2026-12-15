// Linux ARM64 release overlay for ggml-cpu/iqp.cpp. The regular GGML
// decoders still determine every grid value and every sub-block scale.
#include <arm_neon.h>

static inline void gsq_iqp_sign(int8_t * dst, uint64_t a, uint64_t b, uint16_t signs) {
    const uint8x8_t bits = vcreate_u8(UINT64_C(0x8040201008040201));
    const auto mask = vtstq_u8(vcombine_u8(vdup_n_u8(signs), vdup_n_u8(signs >> 8)),
                               vcombine_u8(bits,bits));
    const auto values = vreinterpretq_s8_u64(uint64x2_t{a,b});
    vst1q_s8(dst, vmulq_s8(values, vreinterpretq_s8_u8(vorrq_u8(mask,vdupq_n_u8(1)))));
}

// Four adjacent bytes within each row are one SDOT lane. Transpose
// four rows at a time, so one pair of loads serves four prompt positions.
static inline void gsq_iqp_pack(int8_t * out, const int8_t v[8][256]) {
    for (int j = 0; j < 256; j += 16) {
        for (int r = 0; r < 8; r += 4) {
            auto row = [&](int i) { return vreinterpretq_s32_s8(vld1q_s8(v[r+i]+j)); };
            const auto a = row(0), b = row(1), c = row(2), d = row(3);
            const auto ac0 = vzip1q_s32(a,c), ac1 = vzip2q_s32(a,c);
            const auto bd0 = vzip1q_s32(b,d), bd1 = vzip2q_s32(b,d);
            auto * p = out + j*8 + r*4;
            vst1q_s8(p,    vreinterpretq_s8_s32(vzip1q_s32(ac0,bd0)));
            vst1q_s8(p+32, vreinterpretq_s8_s32(vzip2q_s32(ac0,bd0)));
            vst1q_s8(p+64, vreinterpretq_s8_s32(vzip1q_s32(ac1,bd1)));
            vst1q_s8(p+96, vreinterpretq_s8_s32(vzip2q_s32(ac1,bd1)));
        }
    }
}

struct gsq_min {
    float factor[8];
    int8_t multiplier[8][8];
};

// Write four rows of eight output channels, including scattered MoE rows.
// Keep 16-element scales in the integer domain until the full 256-element
// superblock is accumulated. No additional rounding of model weights.
template<bool Affine = false>
static void gsq_iqp_tile(int nb, float * out, size_t stride, const block_iqp_x8 * weights,
                         const block_q8_K * const x[4], int nc, const gsq_min * mins = nullptr) {
    for (int col = 0; col < nc; col += 8, weights += nb) {
        float32x4_t result[4][2] = {};
        for (int b = 0; b < nb; ++b) {
            const auto & w = weights[b];
            int32x4_t sum[4][2] = {};
            for (int j = 0; j < 16; ++j) {
                const auto sc = vmovl_s8(vld1_s8(w.iscales+8*j));
                const auto sl = vmovl_s16(vget_low_s16(sc)), sh = vmovl_s16(vget_high_s16(sc));
                const auto * q = w.qs+128*j;
                const auto q0 = vld1q_s8(q), q1 = vld1q_s8(q+16);
                const auto q2 = vld1q_s8(q+32), q3 = vld1q_s8(q+48);
                const auto q4 = vld1q_s8(q+64), q5 = vld1q_s8(q+80);
                const auto q6 = vld1q_s8(q+96), q7 = vld1q_s8(q+112);
                for (int m = 0; m < 4; ++m) {
                    const auto y = vld1q_s8(x[m][b].qs+16*j);
                    auto l = vdotq_laneq_s32(vdupq_n_s32(0),q0,y,0);
                    auto h = vdotq_laneq_s32(vdupq_n_s32(0),q1,y,0);
                    l = vdotq_laneq_s32(l,q2,y,1);
                    h = vdotq_laneq_s32(h,q3,y,1);
                    l = vdotq_laneq_s32(l,q4,y,2);
                    h = vdotq_laneq_s32(h,q5,y,2);
                    l = vdotq_laneq_s32(l,q6,y,3);
                    h = vdotq_laneq_s32(h,q7,y,3);
                    sum[m][0] = vmlaq_s32(sum[m][0],l,sl);
                    sum[m][1] = vmlaq_s32(sum[m][1],h,sh);
                }
            }
            for (int m = 0; m < 4; ++m) for (int h = 0; h < 2; ++h) {
                const auto k = vmulq_n_f32(vld1q_f32(w.dfac+4*h), x[m][b].d);
                result[m][h] = vfmaq_f32(result[m][h],vcvtq_f32_s32(sum[m][h]),k);
            }
            if constexpr (Affine) {
                // Q4_K/Q5_K store independent per-group minima. Reuse the
                // signed activation sums already present in GGML's Q8_K.
                int32x4_t corr[4][2] = {};
                for (int j=0; j<8; ++j) {
                    auto c = vmovl_s8(vld1_s8(mins[b].multiplier[j]));
                    for (int m=0; m<4; ++m) {
                        const auto * s = x[m][b].bsums+2*j;
                        const int16_t t = s[0]+s[1];
                        corr[m][0] = vmlal_n_s16(corr[m][0],vget_low_s16(c),t);
                        corr[m][1] = vmlal_n_s16(corr[m][1],vget_high_s16(c),t);
                    }
                }
                for (int m=0; m<4; ++m) for (int h=0; h<2; ++h) {
                    auto d = vmulq_n_f32(vld1q_f32(mins[b].factor+4*h),x[m][b].d);
                    result[m][h] = vfmsq_f32(result[m][h],vcvtq_f32_s32(corr[m][h]),d);
                }
            }
        }
        for (int m = 0; m < 4; ++m) {
            vst1q_f32(out+stride*m+col,result[m][0]);
            vst1q_f32(out+stride*m+col+4,result[m][1]);
        }
    }
}

// The affine path handles one panel of eight dense rows at a time.
template<typename Block>
static void gsq_affine_pack(const char * src, size_t row, int nb, block_iqp_x8 * panel, gsq_min * mins) {
    for (int b=0; b<nb; ++b) {
        int8_t vals[8][256];
        for (int r=0; r<8; ++r) {
            const auto & w = reinterpret_cast<const Block *>(src+row*r)[b];
            auto & p = panel[b];
            ggml_half scale_pair[2];
            std::memcpy(scale_pair,&w,sizeof(scale_pair));
            p.dfac[r] = GGML_CPU_FP16_TO_FP32(scale_pair[0]);
            mins[b].factor[r] = GGML_CPU_FP16_TO_FP32(scale_pair[1]);
            const auto * s = w.scales;
            for (int j=0; j<8; ++j) {
                const int scale = j<4 ? s[j]&63 : (s[j+4]&15) | ((s[j-4]>>6)<<4);
                const int mn = j<4 ? s[j+4]&63 : (s[j+4]>>4) | ((s[j]>>6)<<4);
                p.iscales[16*j+r] = p.iscales[16*j+8+r] = scale;
                mins[b].multiplier[j][r] = mn;
                for (int k=0; k<32; k+=16) {
                    uint8x16_t u = vld1q_u8(w.qs + 32*(j/2) + k);
                    u = (j&1) ? vshrq_n_u8(u,4) : vandq_u8(u,vdupq_n_u8(15));
                    if constexpr (sizeof(Block) == sizeof(block_q5_K)) {
                        const auto bit = vtstq_u8(vld1q_u8(w.qh+k),vdupq_n_u8(1<<j));
                        u = vorrq_u8(u,vandq_u8(bit,vdupq_n_u8(16)));
                    }
                    vst1q_s8(vals[r]+32*j+k,vreinterpretq_s8_u8(u));
                }
            }
        }
        gsq_iqp_pack(panel[b].qs,vals);
    }
}

static void gsq_affine_rows(int nb, float * out, size_t stride, const block_iqp_x8 * panel,
                            const gsq_min * mins, const block_q8_K * x, int64_t count) {
    for (int64_t i=0; i<count; i+=4) {
        const block_q8_K * rows[4];
        for (int m=0; m<4; ++m) rows[m] = x + (i+m<count ? i+m : i)*nb;
        if (i+4<=count) {
            gsq_iqp_tile<true>(nb,out+i*stride,stride,panel,rows,8,mins);
        } else {
            float tmp[32];
            gsq_iqp_tile<true>(nb,tmp,8,panel,rows,8,mins);
            for (int m=0; i+m<count; ++m) std::memcpy(out+(i+m)*stride,tmp+8*m,8*sizeof(float));
        }
    }
}

// Q8_0 uses an independent FP16 scale per 32 entries. Four rows also
// cover the 260-output HC projections without padding the feature axis.
struct gsq_q8_rows {
    float scale[4];
    int8_t q[128];
};

static void gsq_pack_q8(gsq_q8_rows * tile, const block_q8_0 * src, int nb) {
    for (int b=0; b<nb; ++b) {
        for (int r=0; r<4; ++r) {
            const auto & v=src[r*nb+b];
            tile[b].scale[r]=GGML_CPU_FP16_TO_FP32(v.d);
            for (int k=0; k<8; ++k) std::memcpy(tile[b].q+16*k+4*r,v.qs+4*k,4);
        }
    }
}

template<int Count>
static inline void gsq_q8_tile(float * out, size_t stride, const gsq_q8_rows * tile, const block_q8_0 * x, int nb) {
    float32x4_t result[Count]={};
    for (int b=0; b<nb; ++b) {
        const auto scales = vld1q_f32(tile[b].scale);
        const auto * w=tile[b].q;
        const auto a0=vld1q_s8(w), a1=vld1q_s8(w+16), a2=vld1q_s8(w+32), a3=vld1q_s8(w+48);
        const auto b0=vld1q_s8(w+64), b1=vld1q_s8(w+80), b2=vld1q_s8(w+96), b3=vld1q_s8(w+112);
        for (int m=0; m<Count; ++m) {
            const auto & y=x[m*nb+b];
            const auto u=vld1q_s8(y.qs), v=vld1q_s8(y.qs+16);
            auto lo=vdotq_laneq_s32(vdupq_n_s32(0),a0,u,0);
            auto hi=vdotq_laneq_s32(vdupq_n_s32(0),b0,v,0);
            lo=vdotq_laneq_s32(lo,a1,u,1);
            hi=vdotq_laneq_s32(hi,b1,v,1);
            lo=vdotq_laneq_s32(lo,a2,u,2);
            hi=vdotq_laneq_s32(hi,b2,v,2);
            lo=vdotq_laneq_s32(lo,a3,u,3);
            hi=vdotq_laneq_s32(hi,b3,v,3);
            const auto d=vmulq_n_f32(scales,GGML_CPU_FP16_TO_FP32(y.d));
            result[m]=vfmaq_f32(result[m],vcvtq_f32_s32(vaddq_s32(lo,hi)),d);
        }
    }
    for (int m=0; m<Count; ++m) vst1q_f32(out+stride*m,result[m]);
}

static void gsq_q8_rows_run(float * out, size_t stride, const gsq_q8_rows * tile,
                            const block_q8_0 * x, int nb, int64_t count) {
    int64_t i=0;
    for (; i+4<=count; i+=4) gsq_q8_tile<4>(out+i*stride,stride,tile,x+i*nb,nb);
    for (; i<count; i++) gsq_q8_tile<1>(out+i*stride,stride,tile,x+i*nb,nb);
}
