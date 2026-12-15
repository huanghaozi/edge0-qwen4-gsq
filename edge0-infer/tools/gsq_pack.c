// Convert a stream of checked matrix spans into 8-row interleaved W4.
// Input remains the original, read-only GGUF. Output is a separate sidecar.
#define _GNU_SOURCE
#define _FILE_OFFSET_BITS 64
#include "ggml.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include <fcntl.h>
#include <pthread.h>
#include <unistd.h>
#include <sys/mman.h>
#include <sys/stat.h>

#define THREADS 8
#define MAX_K 8192
struct matrix {
    int type,k,m,n;
    size_t start,out;
    const struct ggml_type_traits * traits;
};
static struct matrix list[1024];
static int count;
static const uint8_t * source;
static uint8_t * output;
static double sums[THREADS][16];

// Fit reciprocal scale to 32 numbers. Round again with the fitted scale.
static float fit(const float *x, int8_t * codes, double *stats) {
    float high=0, low=0;
    for(int i=0;i<32;i++){
        const float v=x[i];
        if(!isfinite(v)) abort();
        if(v>high) high=v;
        if(v<low) low=v;
    }
    if(high==0 && low==0){memset(codes,0,32);return 0;}
    const float mag = high > -low ? high : low;
    float scale=-mag/7.7f;
    for(int t=0;t<2;t++){
        const float inv=1.0f/scale;
        float dot=0, ss=0;
        for(int i=0;i<32;i++){
            float v=nearbyintf(inv*x[i]);
            v = v>7 ? 7 : v < -8 ? -8 : v;
            dot+=x[i]*v; ss+=v*v;
            codes[i]=(int8_t)v;
        }
        scale=dot/ss;
    }
    for(int i=0;i<32;i++){
        float diff=x[i]-scale*codes[i];
        stats[0]+=x[i]*x[i];stats[1]+=diff*diff;
    }
    return scale;
}

static void *worker(void *arg) {
    const int id=(int)(intptr_t)arg;
    float data[8][MAX_K];
    for(int z=0;z<count;++z){
        const struct matrix *t=&list[z];
        const size_t row=t->traits->type_size*(t->k/t->traits->blck_size);
        const size_t tiles=(t->m+7)/8;
        const size_t total=tiles*t->n;
        for(size_t i=total*id/THREADS; i<total*(id+1)/THREADS;i++){
            const size_t first=i/tiles*t->m+(i%tiles)*8;
            for(int r=0;r<8;r++){
                if((i%tiles)*8+r>=(size_t)t->m) memset(data[r],0,t->k*sizeof(float));
                else t->traits->to_float(source+t->start+(first+r)*row,data[r],t->k);
            }
            const int block=144;
            uint8_t *p=output+t->out+i*(t->k/32)*block;
            for(int j=0;j<t->k;j+=32,p+=block) {
                for(int r=0;r<8;r++){
                    int8_t q[32];
                    float d=fit(data[r]+j,q,sums[id]);
                    ggml_fp16_t h=ggml_fp32_to_fp16(d);
                    memcpy(p+2*r,&h,2);
                    for(int u=0;u<16;u++){
                        int ix=16+(u/4)*32+4*r+(u%4);
                        p[ix]=(q[u]&15)|((q[u+16]&15)<<4);
                    }
                }
            }
        }
    }
    return NULL;
}
int main(int argc,char **argv){
    if(argc!=3)return 1;
    int in=open(argv[1],O_RDONLY),out=open(argv[2],O_RDWR);
    struct stat a,b;
    if(in<0||out<0||fstat(in,&a)||fstat(out,&b)||!S_ISREG(a.st_mode)||!S_ISREG(b.st_mode)
       ||(a.st_dev==b.st_dev && a.st_ino==b.st_ino)||b.st_size<65536)return 2;
    struct ggml_init_params init={1024*1024,NULL,true};
    struct ggml_context *c=ggml_init(init);
    if(!c)return 3;
    source=mmap(NULL,a.st_size,PROT_READ,MAP_PRIVATE,in,0);
    output=mmap(NULL,b.st_size,PROT_READ|PROT_WRITE,MAP_SHARED,out,0);
    if(source==MAP_FAILED||output==MAP_FAILED)return 4;
    size_t end=65536;
    for(;;){
        struct matrix t={0};
        int fields=scanf("%d%zu%d%d%d%zu",&t.type,&t.start,&t.k,&t.m,&t.n,&t.out);
        if(fields==EOF)break;
        if(fields!=6||t.type<0||t.type>=GGML_TYPE_COUNT||count>=1024||t.k<=0||t.k>MAX_K||
           t.k%32||t.m<=0||t.m>248320||t.n<=0||t.n>256||t.out!=end||t.start%2)return 5;
        t.traits=ggml_get_type_traits((enum ggml_type)t.type);
        if(!t.traits->to_float||t.traits->blck_size<=0||t.k%t.traits->blck_size)return 6;
        size_t span=(size_t)t.k/t.traits->blck_size*t.traits->type_size*t.m*t.n;
        end+=((size_t)t.m+7)/8*(t.k/32)*144*t.n;
        if(span>(size_t)a.st_size||t.start>(size_t)a.st_size-span||end>(size_t)b.st_size)return 7;
        list[count++]=t;
    }
    if(!count||end!=(size_t)b.st_size)return 8;
    pthread_t th[THREADS];
    for(int j=0;j<THREADS;j++)if(pthread_create(th+j,NULL,worker,(void*)(intptr_t)j))return 9;
    double sq=0,err=0;
    for(int j=0;j<THREADS;j++){pthread_join(th[j],NULL);sq+=sums[j][0];err+=sums[j][1];}
    if(msync(output,b.st_size,MS_SYNC)!=0)return 10;
    fprintf(stderr,"W4 tensors=%d payload=%zu relative_l2=%.8f\n",count,end-65536,sqrt(err/sq));
    ggml_free(c);
    return 0;
}
