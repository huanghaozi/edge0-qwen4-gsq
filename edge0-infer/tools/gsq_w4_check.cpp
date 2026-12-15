// Build as a standalone check with --gc-sections; shares the production kernel.
#include "exec/packed.cpp"
#include <cmath>
#include <cstdio>
#include <random>

int main() {
    using namespace edge0::exec;
    std::mt19937 rng(268);
    Activation a;
    float input[8192];
    alignas(64) unsigned char packed[256*144];
    int cases=0;
    for(int k:{32,256,512,2048,8192}) for(int trial=0;trial<64;trial++){
        float expected[8]={},result[8];
        for(int i=0;i<k;i++)input[i]=trial ? static_cast<float>(int(rng()%255)-127):0;
        for(int j=0;j<k;j+=32){
            auto* block=packed+j/32*144;
            if(trial)input[j]=(trial&1)?-127:127;
            for(int row=0;row<8;row++) {
                // Exact binary scales in FP16, alternating signs.
                const float16_t d=(row%2?-1:1)*(row+1)/128.f;
                std::memcpy(block+row*2,&d,2);
                int dot=0;
                for(int i=0;i<16;i++){
                    const int lo=int(rng()%16)-8, hi=int(rng()%16)-8;
                    dot+=lo*int(input[j+i])+hi*int(input[j+i+16]);
                    block[16+i/4*32+4*row+i%4]=(lo&15)|((hi&15)<<4);
                }
                expected[row]+=float(d)*dot;
            }
        }
        a.set(input,k);
        for(int i=0;i<k;i++) if(a.q[i]!=int(input[i])) return 1;
        dot8(packed,a,k/32,result);
        for(int r=0;r<8;r++) {
            if(expected[r]!=result[r]){
                std::fprintf(stderr,"K=%d row=%d scalar=%g ARM=%g\n",k,r,expected[r],result[r]);
                return 2;
            }
            cases++;
        }
    }
    std::printf("W4: %d rows passed\n",cases);
}
