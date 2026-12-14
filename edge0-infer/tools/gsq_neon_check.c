// Standalone ARMv8.2-A DOTPROD check, no SVE or I8MM required.
#include <time.h>
#include "ggml-cpu/arch/arm/quants.c"
#include "gsq-neon.h"

typedef void (*dot_fn)(int,float*,size_t,const void*,size_t,const void*,size_t,int);
static uint32_t seed = 12345;
static unsigned next8(void) { seed = 1664525u*seed + 1013904223u; return seed >> 24; }

static double timing(dot_fn fn, int loops, int k, const uint8_t * x, size_t stride, const block_q8_K * y) {
    volatile float sink = 0;
    struct timespec a, b;
    clock_gettime(CLOCK_MONOTONIC, &a);
    for (int j = 0; j < loops; ++j) for (int r = 0; r < 512; ++r) {
        float v;
        fn(k, &v, 0, x+r*stride, 0, y, 0, 1);
        sink += v;
    }
    clock_gettime(CLOCK_MONOTONIC, &b);
    return ((b.tv_sec-a.tv_sec)*1e9 + b.tv_nsec-a.tv_nsec)/(512.*loops);
}

int main(int argc, char ** argv) {
    const int loops = argc > 1 ? atoi(argv[1]) : 0;
    if (loops < 0 || loops > 10000) return 2;
    for (int trial=0; trial<1024; ++trial) {
        float data[QK_K];
        const float peak = trial%2 ? -127.0f : 127.0f;
        const float amp = trial<512 ? 1.f : 0.1f/(trial-511);
        for (int j=0; j<QK_K; j++) data[j] = ((int)next8()-128)*0.5f*amp;
        data[trial%QK_K] = peak*amp;
        block_q8_K packed;
        if (!gsq_pack_k(data, &packed, QK_K)) return 5;
        const float inv = -127.f/(peak*amp);
        if (packed.d != 1.f/inv) return 6;
        for (int g=0; g<QK_K/16; ++g) {
            int sum=0;
            for (int j=g*16; j<g*16+16; ++j) {
                int code = (int)nearbyintf(data[j]*inv);
                if (code != packed.qs[j]) return 7;
                sum += code;
            }
            if (sum != packed.bsums[g]) return 8;
        }
        data[(trial+1)%QK_K] = -peak*amp;
        if (gsq_pack_k(data, &packed, QK_K)) return 9;
    }
    puts("Q8_K: 1024 blocks and tie fallbacks passed");

    for (int k=64; k<=8192; k*=2) {
        block_q8_0 data[5][256];
        for (int trial=0; trial<64; ++trial) {
            for (int r=0; r<5; ++r) for (int i=0; i<k/32; ++i) {
                data[r][i].d=0x2400+7*next8();
                for (int j=0; j<32; ++j) data[r][i].qs[j]=(int8_t)next8();
            }
            float out[4], ref;
            gsq_q8_four(k, out, data, sizeof(data[0]), data[4]);
            for (int r=0; r<4; ++r) {
                ggml_vec_dot_q8_0_q8_0(k, &ref, 0, data[r], 0, data[4], 0, 1);
                if (!isfinite(ref) || memcmp(&ref, &out[r], sizeof(ref))) return 4;
            }
        }
    }
    puts("Q8_0: 2048 rows passed");
    for (int iq = 0; iq <= 2; ++iq) for (int nb = 2; nb <= 16; nb *= 2) {
        dot_fn old = iq==2 ? ggml_vec_dot_iq4_xs_q8_K : iq ? ggml_vec_dot_iq3_s_q8_K : ggml_vec_dot_q5_K_q8_K;
        dot_fn opt = iq==2 ? gsq_iq4_neon : iq ? gsq_iq3_neon : gsq_q5_neon;
        const size_t bytes = iq==2 ? sizeof(block_iq4_xs) : iq ? sizeof(block_iq3_s) : sizeof(block_q5_K);
        const size_t stride = bytes*nb;
        block_q8_K y[16] = {0};
        uint8_t * data = malloc(512*stride);
        if (!data) return 3;
        for (int r = 0; r < 512; ++r) {
            uint8_t * x = data+r*stride;
            for (size_t j = 0; j < stride; ++j) x[j] = next8();
            for (int i = 0; i < nb; ++i) {
                uint16_t d = 0x2600 + 7*next8();
                memcpy(x+i*bytes, &d, 2);
                if (!iq) memcpy(x+i*bytes+2, &d, 2);
                y[i].d = (1+next8())*0.00001f;
                for (int j = 0; j < 16; ++j) {
                    int s = 0;
                    for (int k = 0; k < 16; ++k) s += (y[i].qs[16*j+k] = (int8_t)next8());
                    y[i].bsums[j] = s;
                }
            }
            float a, b;
            old(256*nb, &a, 0, x, 0, y, 0, 1);
            opt(256*nb, &b, 0, x, 0, y, 0, 1);
            if (!isfinite(a) || memcmp(&a, &b, sizeof(a))) {
                fprintf(stderr, "mismatch iq=%d k=%d row=%d %a %a\n", iq, 256*nb, r, a, b);
                return 1;
            }
        }
        if (loops) {
            double a = timing(old, loops, nb*256, data, stride, y);
            double b = timing(opt, loops, nb*256, data, stride, y);
            b += timing(opt, loops, nb*256, data, stride, y);
            a += timing(old, loops, nb*256, data, stride, y);
            printf("%s k=%d stock_ns=%.1f candidate_ns=%.1f ratio=%.3f\n", iq==2?"IQ4_XS":iq?"IQ3_S":"Q5_K", nb*256, a/2, b/2, a/b);
        }
        free(data);
    }
    puts("NEON: 6144 rows passed");
    return 0;
}
