// Compile against the same patched GGML file used in the ARM package.
// Verify every element of the interleaved panels against GGML's independent
// dequantizers as well as every output against a scalar integer reduction.
#define GGML_IQP_VERIFY
#include "iqp.cpp"
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

int main() {
    std::mt19937 rng(1403);
    size_t cases = 0;
    for (auto type : {GGML_TYPE_IQ2_XXS, GGML_TYPE_IQ2_XS, GGML_TYPE_IQ2_S, GGML_TYPE_IQ3_XXS,
                      GGML_TYPE_IQ3_S, GGML_TYPE_IQ1_S, GGML_TYPE_IQ1_M, GGML_TYPE_IQ4_XS}) {
        for (int nb : {1,2,8,16}) for (int trial=0; trial<8; trial++) {
            const size_t bytes = ggml_type_size(type);
            std::vector<uint8_t> raw(8*bytes*nb);
            for (auto & v : raw) v = uint8_t(rng());
            // Finite powers of two keep the comparison independent of FMA contraction.
            for (int i=0; i<8*nb; i++) {
                auto * p = raw.data()+i*bytes;
                const uint16_t scale = 0x3000;
                if (type == GGML_TYPE_IQ1_M) {
                    auto * q = reinterpret_cast<block_iq1_m *>(p);
                    for (int j=0; j<4; j++)
                        q->scales[2*j+1] = (q->scales[2*j+1]&15) | (((scale>>(4*j))&15)<<4);
                } else {
                    std::memcpy(p,&scale,2);
                }
            }
            std::vector<block_iqp_x8> panel(nb);
            iqp_decode_panel_8(type, reinterpret_cast<const char *>(raw.data()), nb*bytes, nb, panel.data());
            std::vector<block_q8_K> data(7*nb);
            for (auto & a : data) {
                a.d = -0.25f;
                for (auto & q : a.qs) q = trial ? int(rng()%256)-128 : 0;
            }
            const block_q8_K * rows[4] = {data.data()+6*nb,data.data(),data.data()+3*nb,data.data()+nb};
            float reference[48]={}, actual[48]={};
            iqp_gemm_tile_4_generic(nb,reference,12,panel.data(),rows,8);
            gsq_iqp_tile(nb,actual,12,panel.data(),rows,8);
            for (int i=0; i<48; i++) {
                if (!std::isfinite(actual[i]) || actual[i] != reference[i]) {
                    std::fprintf(stderr,"IQ %d nb=%d lane=%d scalar=%g ARM=%g\n",type,nb,i,reference[i],actual[i]);
                    return 1;
                }
            }
            cases += 32;
        }
    }
    std::printf("ARM IQ panels: %zu outputs and dequantized weights passed\n",cases);
    size_t affine=0;
    for (auto type : {GGML_TYPE_Q4_K,GGML_TYPE_Q5_K}) for (int nb : {1,2,8,16,32}) {
        const size_t bytes = ggml_type_size(type);
        std::vector<uint8_t> raw(8*nb*bytes);
        std::vector<block_iqp_x8> panel(nb);
        std::vector<gsq_min> mins(nb);
        for (auto & v : raw) v = uint8_t(rng());
        for (int i=0; i<8*nb; i++) {
            const uint16_t scales[2] = {0x3000,0x3400};
            std::memcpy(raw.data()+bytes*i,scales,4);
        }
        auto * src = reinterpret_cast<const char *>(raw.data());
        if (type==GGML_TYPE_Q4_K) gsq_affine_pack<block_q4_K>(src,nb*bytes,nb,panel.data(),mins.data());
        else gsq_affine_pack<block_q5_K>(src,nb*bytes,nb,panel.data(),mins.data());
        std::vector<block_q8_K> x(8*nb);
        for (auto & a : x) {
            a.d = -0.25f;
            for (int i=0;i<16;i++) {
                int total=0;
                for (int j=0;j<16;j++) total+=(a.qs[i*16+j]=int(rng()%13)-6);
                a.bsums[i]=total;
            }
        }
        std::vector<float> ref(8*nb*256);
        ggml_get_type_traits(type)->to_float(raw.data(),ref.data(),ref.size());
        for (int n=1;n<=8;n++) {
            float out[8*10]={};
            gsq_affine_rows(nb,out,10,panel.data(),mins.data(),x.data(),n);
            for (int i=0;i<8;i++) for (int r=0;r<10;r++) {
                double sum=0;
                if (i<n && r<8) for (int j=0;j<nb*256;j++) {
                    const auto & a = x[i*nb+j/256];
                    sum+=ref[r*nb*256+j]*a.qs[j%256]*a.d;
                }
                if (sum!=out[i*10+r]) return 2;
            }
            affine+=n*8;
        }
    }
    std::printf("ARM Q4_K/Q5_K panels: %zu outputs, including tails, passed\n",affine);
    size_t dense=0;
    for (int nb : {1,8,64,256}) {
        std::vector<block_q8_0> data(13*nb);
        std::vector<gsq_q8_rows> tile(nb);
        for (int i=0; i<13*nb; ++i) {
            const uint16_t scale=(i&1) ? 0x3000 : 0xb000;
            std::memcpy(&data[i].d,&scale,2);
            for (auto & x : data[i].qs) x=int(rng()%31)-15;
        }
        gsq_pack_q8(tile.data(),data.data(),nb);
        for (int n=1;n<=9;n++) {
            float out[9*5]={};
            gsq_q8_rows_run(out,5,tile.data(),data.data()+4*nb,nb,n);
            for (int i=0;i<9;i++) for (int r=0;r<5;r++) {
                int sum=0;
                if (i<n && r<4) for (int b=0;b<nb;b++) {
                    const auto & w=data[r*nb+b];
                    const auto & a=data[(4+i)*nb+b];
                    const int sign=(((r+i)*nb)&1) ? -1 : 1;
                    for(int j=0;j<32;j++) sum+=sign*w.qs[j]*a.qs[j];
                }
                if (float(sum)/64!=out[i*5+r]) return 3;
            }
            dense+=n*4;
        }
    }
    std::printf("ARM Q8_0 panels: %zu outputs passed\n",dense);
}
