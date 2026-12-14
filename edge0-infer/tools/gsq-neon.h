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
