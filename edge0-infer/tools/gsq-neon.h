// Include after the ARM quantizers. One group of 32 weights has one odd
// scale. Separate even/odd SDOT chains and reduce once per 256 weights.
static inline int8x16_t gsq_iq3_16(const uint8_t * q, int h, const uint8_t * sign) {
    const uint32x4_t grid = {iq3s_grid[q[0] | ((h << 8) & 256)],
                             iq3s_grid[q[1] | ((h << 7) & 256)],
                             iq3s_grid[q[2] | ((h << 6) & 256)],
                             iq3s_grid[q[3] | ((h << 5) & 256)]};
    const uint8x8_t bits = vcreate_u8(UINT64_C(0x8040201008040201));
    const uint8x16_t mask = vtstq_u8(vcombine_u8(vdup_n_u8(sign[0]), vdup_n_u8(sign[1])),
                                     vcombine_u8(bits, bits));
    return vmulq_s8(vreinterpretq_s8_u32(grid), vreinterpretq_s8_u8(vorrq_u8(mask, vdupq_n_u8(1))));
}

static inline int32x4_t gsq_iq3_32(const block_iq3_s * x, const int8_t * y, int group) {
    const uint8_t * q = x->qs + group*8;
    const uint8_t * s = x->signs + group*4;
    const int h = x->qh[group];
    const int32x4_t first = vdotq_s32(vdupq_n_s32(0), gsq_iq3_16(q, h, s), vld1q_s8(y));
    return vdotq_s32(first, gsq_iq3_16(q+4, h >> 4, s+2), vld1q_s8(y+16));
}

void gsq_iq3_neon(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void gsq_q5_neon(int, float *, size_t, const void *, size_t, const void *, size_t, int);
void gsq_q8_four(int, float *, const void *, size_t, const void *);
void gsq_iq4_neon(int, float *, size_t, const void *, size_t, const void *, size_t, int);

static inline int32x4_t gsq_iq4_32(const uint8_t * x, const int8_t * y, int8x16_t grid) {
    const uint8x16_t q = vld1q_u8(x);
    const int8x16_t lo = vqtbl1q_s8(grid, vandq_u8(q, vdupq_n_u8(15)));
    const int8x16_t hi = vqtbl1q_s8(grid, vshrq_n_u8(q, 4));
    return vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo,vld1q_s8(y)),hi,vld1q_s8(y+16));
}

// IQ4_XS has one signed six-bit scale per group of 32. Fold signed
// scales into integer lanes before the single horizontal sum per block.
void gsq_iq4_neon(int n, float * out, size_t bs, const void * vx, size_t bx,
                 const void * vy, size_t by, int nrc) {
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const block_iq4_xs * x = vx;
    const block_q8_K * y = vy;
    const int8x16_t grid = vld1q_s8(kvalues_iq4nl);
    float sum = 0;
    for (int i=0; i<n/QK_K; ++i) {
        int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
        for (int j=0; j<4; ++j) {
            const unsigned h = x[i].scales_h >> (4*j), l = x[i].scales_l[j];
            const int even = (int)((l & 15) | ((h & 3) << 4))-32;
            const int odd  = (int)((l >> 4) | ((h & 12) << 2))-32;
            a = vmlaq_n_s32(a,gsq_iq4_32(x[i].qs+32*j,y[i].qs+64*j,grid),even);
            b = vmlaq_n_s32(b,gsq_iq4_32(x[i].qs+32*j+16,y[i].qs+64*j+32,grid),odd);
        }
        sum += GGML_CPU_FP16_TO_FP32(x[i].d)*y[i].d*vaddvq_s32(vaddq_s32(a,b));
    }
    *out = sum;
}

// Four output rows share the same activation loads. Keep the original
// even/odd FP32 FMA chains and lane reduction order for every row.
void gsq_q8_four(int k, float * out, const void * w, size_t stride, const void * act) {
    const block_q8_0 * y = act;
    float32x4_t sum[4][2] = {0};
    for (int i = 0; i < k/32; i += 2) {
        for (int j = 0; j < 2; ++j) {
            const block_q8_0 * a = y+i+j;
            const float dy = GGML_CPU_FP16_TO_FP32(a->d);
            const int8x16_t lo = vld1q_s8(a->qs);
            const int8x16_t hi = vld1q_s8(a->qs+16);
            for (int r = 0; r < 4; ++r) {
                const block_q8_0 * x = (const block_q8_0 *)((const char *)w+r*stride)+i+j;
                int32x4_t v = vdotq_s32(vdupq_n_s32(0),vld1q_s8(x->qs),lo);
                v = vdotq_s32(v,vld1q_s8(x->qs+16),hi);
                sum[r][j] = vmlaq_n_f32(sum[r][j],vcvtq_f32_s32(v),dy*GGML_CPU_FP16_TO_FP32(x->d));
            }
        }
    }
    for (int r = 0; r < 4; ++r) out[r] = vaddvq_f32(sum[r][0])+vaddvq_f32(sum[r][1]);
}

void gsq_iq3_neon(int n, float * out, size_t bs, const void * vx, size_t bx,
                         const void * vy, size_t by, int nrc) {
    UNUSED(bs); UNUSED(bx); UNUSED(by); UNUSED(nrc);
    const block_iq3_s * x = vx;
    const block_q8_K * y = vy;
    float sum = 0;
    for (int i = 0; i < n/QK_K; ++i) {
        int32x4_t a = vdupq_n_s32(0), b = vdupq_n_s32(0);
        for (int j = 0; j < 4; ++j) {
            const uint8_t sc = x[i].scales[j];
            const int8_t * q = y[i].qs + 64*j;
            a = vmlaq_n_s32(a, gsq_iq3_32(x+i, q, 2*j), 1+2*(sc & 15));
            b = vmlaq_n_s32(b, gsq_iq3_32(x+i, q+32, 2*j+1), 1+2*(sc >> 4));
        }
        const float d = GGML_CPU_FP16_TO_FP32(x[i].d) * y[i].d;
        sum += d * vaddvq_s32(vaddq_s32(a, b));
    }
    *out = sum;
}

void gsq_q5_neon(int n, float * out, size_t bs, const void * vx, size_t bx,
                        const void * vy, size_t by, int nrc) {
    gsq_q5_dot(n, out, bs, vx, bx, vy, by, nrc, true);
}


// Q8_K activation packs. The sign of the first absolute maximum matters.
// Fall back on opposite-sign ties, all zero or non-finite values. For other
// blocks FCVTNS matches the reference nearest_int under round-to-nearest-even.
bool gsq_pack_k(const float *, void *, int64_t);
bool gsq_pack_k(const float * x, void * dest, int64_t k) {
    block_q8_K * y = dest;
    if (k%QK_K) return false;
    for (int64_t i=0; i<k/QK_K; ++i, x+=QK_K) {
        float32x4_t hi0 = vdupq_n_f32(0), hi1 = hi0;
        float32x4_t lo0 = hi0, lo1 = hi0;
        for (int j=0; j<QK_K; j+=8) {
            const float32x4_t v = vld1q_f32(x+j), u = vld1q_f32(x+j+4);
            hi0 = vmaxq_f32(hi0,v); hi1 = vmaxq_f32(hi1,u);
            lo0 = vminq_f32(lo0,v); lo1 = vminq_f32(lo1,u);
        }
        const float hi = vmaxvq_f32(vmaxq_f32(hi0,hi1));
        const float lo = vminvq_f32(vminq_f32(lo0,lo1));
        if (hi == -lo || !isfinite(hi) || !isfinite(lo)) return false;
        const float inv = -127.0f / (hi > -lo ? hi : lo);
        if (!isfinite(inv)) return false;
        y[i].d = 1.0f / inv;
        for (int j=0; j<QK_K; j+=16) {
            const int16x4_t a = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+j),inv)));
            const int16x4_t b = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+j+4),inv)));
            const int16x4_t c = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+j+8),inv)));
            const int16x4_t d = vmovn_s32(vcvtnq_s32_f32(vmulq_n_f32(vld1q_f32(x+j+12),inv)));
            const int8x16_t q = vcombine_s8(vmovn_s16(vcombine_s16(a,b)),vmovn_s16(vcombine_s16(c,d)));
            vst1q_s8(y[i].qs+j,q);
            y[i].bsums[j/16] = vaddlvq_s8(q);
        }
    }
    return true;
}
