// Standalone A/B: the original GGML ARM functions and candidate share compiler flags.
#include <time.h>
#ifdef GSQ_CHECK_POLICY
static unsigned hits[256];
#define GSQ_DOT_HIT(TYPE) (++hits[TYPE])
#define GGML_GSQ_N2 1
#define GGML_GSQ_IQ3_ONLY 1
#endif
#include "ggml-cpu/arch/arm/quants.c"
#if defined(__ARM_FEATURE_SVE2) && !defined(GSQ_CHECK_POLICY)
#undef GSQ_TRY_N2
#include "gsq-sve.h"
#endif
#include "gsq-pair.h"

typedef void (*dot_fn)(int,float*,size_t,const void*,size_t,const void*,size_t,int);
#define PAIR(NAME,TYPE,FACTOR) \
static __attribute__((noinline)) void NAME(int n,float *s,size_t bs,const void *vx,size_t bx,const void *vy,size_t by,int nrc) { \
    const block_##NAME *x=vx; const block_q8_K *y=vy; const int nb=n/QK_K; \
    GSQ_TRY_N2(GGML_TYPE_##TYPE,FACTOR); \
    ggml_vec_dot_##NAME##_q8_K(n,s,bs,vx,bx,vy,by,nrc); \
}
#if defined(__ARM_FEATURE_SVE2) && !defined(GSQ_CHECK_POLICY)
PAIR(iq2_xxs,IQ2_XXS,0.125f)
PAIR(iq2_xs,IQ2_XS,0.125f)
PAIR(iq2_s,IQ2_S,0.125f)
PAIR(iq3_s,IQ3_S,1.0f)
#endif
static void q5_K(int n,float *s,size_t bs,const void *vx,size_t bx,const void *vy,size_t by,int nrc) {
    gsq_q5_dot(n,s,bs,vx,bx,vy,by,nrc,true);
}

static uint32_t seed=1937;
static uint8_t rand8(void) { seed=seed*1664525u+1013904223u;return seed>>24; }
static double run(dot_fn dot,int n,int loops,const uint8_t *weights,int bytes,block_q8_K *y) {
    struct timespec a,b; float s; volatile float sink=0;
    clock_gettime(CLOCK_MONOTONIC,&a);
    for(int k=0;k<loops;++k) for(int row=0;row<512;++row) {
        dot(n,&s,0,weights+row*bytes,0,y,0,1); sink+=s;
    }
    clock_gettime(CLOCK_MONOTONIC,&b);
    return ((b.tv_sec-a.tv_sec)*1e9+(b.tv_nsec-a.tv_nsec))/(loops*512.);
}

int main(int argc,char **argv) {
#ifdef GSQ_CHECK_POLICY
    if(argc!=1) {fprintf(stderr,"policy-check takes no arguments; use dot-check for timing\n");return 2;}
#endif
    int loops=argc>1?atoi(argv[1]):0;
#ifdef __ARM_FEATURE_SVE2
    printf("VL=%lu bits; candidate=%s\n",(unsigned long)svcntb()*8,svcntb()==16?"SVE2":"stock");
#endif
    struct family {const char *name; int bytes;dot_fn old,fast;int type;} types[]={
#define ROW(T,U,V) {#T,sizeof(block_##T),ggml_vec_dot_##T##_q8_K,U,GGML_TYPE_##V}
#if defined(__ARM_FEATURE_SVE2) && !defined(GSQ_CHECK_POLICY)
#define IQ(T,U) ROW(T,T,U)
#else
#define IQ(T,U) ROW(T,ggml_vec_dot_##T##_q8_K,U)
#endif
        IQ(iq2_xxs,IQ2_XXS),IQ(iq2_xs,IQ2_XS),IQ(iq2_s,IQ2_S),IQ(iq3_s,IQ3_S),
        ROW(q5_K,q5_K,Q5_K)
    };
    block_q8_K y[8]={0},z[8]={0};
    const int count=sizeof(types)/sizeof(types[0]);
    for(int t=0;t<count;++t) for(int nb=1;nb<=8;nb*=2) {
        struct family f=types[t]; int bytes=f.bytes*nb;
        uint8_t *weights=malloc(512*bytes); if(!weights) return 2;
        for(int row=0;row<512;++row) {
            memcpy(z,y,sizeof z);
            uint8_t *x=weights+row*bytes;
            for(int j=0;j<bytes;++j)x[j]=rand8();
            for(int i=0;i<nb;++i) {
                uint16_t d=0x2800+(rand8()<<2);memcpy(x+i*f.bytes,&d,2);
                if(f.fast==q5_K) memcpy(x+i*f.bytes+2,&d,2);
                for(int j=0;j<256;++j)y[i].qs[j]=(int8_t)rand8();
                for(int j=0;j<16;++j) {
                    int sum=0;
                    for(int k=0;k<16;++k) sum+=y[i].qs[j*16+k];
                    y[i].bsums[j]=sum;
                }
                y[i].d=(1+rand8())*0.00001f;
            }
            float a,b; f.old(nb*256,&a,0,x,0,y,0,1); f.fast(nb*256,&b,0,x,0,y,0,1);
            if(!isfinite(a)||a!=b){fprintf(stderr,"mismatch %s n=%d row=%d %a vs %a\n",f.name,nb*256,row,a,b);return 1;}
            if(row%2) {
                float results[2][3]={{0,0,42},{0,0,43}};
                if(!gsq_pair_rows(f.type,nb*256,2,(const char*)x-bytes,bytes,y,z,results[0],results[1])) return 3;
                for(int col=0;col<2;++col) for(int r=0;r<2;++r) {
                    float ref; f.old(nb*256,&ref,0,x+(r-1)*bytes,0,col?z:y,0,1);
                    if(results[col][r]!=ref || results[col][2]!=42+col) {
                        fprintf(stderr,"pair %s n=%d row=%d col=%d %a vs %a\n",f.name,nb*256,row,col,results[col][r],ref);return 4;
                    }
                }
            }
        }
        if(loops>0 && (nb==2 || nb==8)) {
            double a=run(f.old,nb*256,loops,weights,bytes,y),b=run(f.fast,nb*256,loops,weights,bytes,y);
            b=(b+run(f.fast,nb*256,loops,weights,bytes,y))/2;
            a=(a+run(f.old,nb*256,loops,weights,bytes,y))/2;
            printf("%s n=%d stock_ns=%.2f candidate_ns=%.2f ratio=%.3f\n",f.name,nb*256,a,b,a/b);
            double ns[2]={0};float dst[2][16];volatile float sink=0;
            for(int pass=0;pass<4;++pass) {
                const int mode=pass==1 || pass==2;
                struct timespec start,end;clock_gettime(CLOCK_MONOTONIC,&start);
                for(int k=0;k<loops;++k) for(int row=0;row<512;row+=16) {
                    const char *x=(const char*)weights+row*bytes;
                    if(mode) gsq_pair_rows(f.type,nb*256,16,x,bytes,y,z,dst[0],dst[1]);
                    else for(int col=0;col<2;col++) for(int r=0;r<16;++r)
                        f.old(nb*256,&dst[col][r],0,x+r*bytes,0,col?z:y,0,1);
                    sink+=dst[0][k%16]+dst[1][k%16];
                }
                clock_gettime(CLOCK_MONOTONIC,&end);
                ns[mode]+=((end.tv_sec-start.tv_sec)*1e9+end.tv_nsec-start.tv_nsec)/(loops*1024.);
            }
            printf("%s n=%d two_dots_ns=%.2f shared_ns=%.2f ratio=%.3f\n",f.name,nb*256,ns[0],ns[1],ns[0]/ns[1]);
        }
        free(weights);
    }
#ifdef GSQ_CHECK_POLICY
    for(int t=0;t<count;++t) {
        const unsigned expected=types[t].type==GGML_TYPE_IQ3_S && svcntb()==16 ? 4*512*4 : 0;
        printf("dispatch %s SVE2 calls=%u expected=%u\n",types[t].name,hits[types[t].type],expected);
        if(hits[types[t].type]!=expected) return 5;
    }
#endif
    printf("%d single and %d shared results passed\n",count*2048,count*4096);return 0;
}
