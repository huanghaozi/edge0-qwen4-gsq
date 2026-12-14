// Stream raw little-endian F16 blocks from stdin. Output GGML Q8_0 payload.
// The Python driver validates the source GGUF and owns the destination.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#if defined(__aarch64__)
#include <arm_neon.h>
typedef __fp16 half_t;
#elif defined(__F16C__)
#include <immintrin.h>
typedef uint16_t half_t;
#define FROM_HALF(x) _cvtsh_ss(x)
#define TO_HALF(x) _cvtss_sh((x), 0)
#else
typedef _Float16 half_t;
#endif
#ifndef FROM_HALF
#define FROM_HALF(x) ((float)(x))
#define TO_HALF(x) ((half_t)(x))
#endif
enum { CHUNK = 32768 };
static half_t in[CHUNK][32];
static unsigned char out[CHUNK][34];

static int encode(const half_t *src, unsigned char *dst) {
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    float16x8_t v[4], peak = vdupq_n_f16(0);
    for (int j=0; j<4; j++) {
        v[j] = vld1q_f16(src+j*8);
        peak = vmaxq_f16(peak, vabsq_f16(v[j]));
    }
    const float a = (float)vmaxvq_f16(peak);
#else
    float a = 0;
    for (int j=0; j<32; j++) {
        float x = fabsf(FROM_HALF(src[j]));
        if (!isfinite(x)) return 0;
        if (x>a) a=x;
    }
#endif
    if (!isfinite(a)) return 0;
    const float d = a/127.0f, inv = a>0 ? 1.0f/d : 0;
    const half_t scale = TO_HALF(d);
    memcpy(dst, &scale, 2);
#if defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
    for (int j=0; j<4; j++) {
        const int32x4_t lo = vcvtaq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_low_f16(v[j])),inv));
        const int32x4_t hi = vcvtaq_s32_f32(vmulq_n_f32(vcvt_f32_f16(vget_high_f16(v[j])),inv));
        vst1_s8((int8_t *)(dst+2+j*8),vmovn_s16(vcombine_s16(vmovn_s32(lo),vmovn_s32(hi))));
    }
#else
    for (int j=0; j<32; j++) dst[2+j] = (uint8_t)(int8_t)roundf(FROM_HALF(src[j])*inv);
#endif
    return 1;
}

int main(void) {
    for (;;) {
        size_t n=fread(in,1,sizeof(in),stdin);
        if (ferror(stdin) || n%64) return 2;
        if (!n) break;
        for (size_t j=0;j<n/64;j++) if (!encode(in[j],out[j])) return 3;
        if (fwrite(out,34,n/64,stdout)!=n/64) return 4;
    }
    return fflush(stdout)==0 ? 0 : 5;
}
