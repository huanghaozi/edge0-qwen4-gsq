// Read bandwidth / DOTPROD ceiling for a single decode. No model needed.
#define _GNU_SOURCE
#include <arm_neon.h>
#include <time.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <pthread.h>
#include <string.h>

static pthread_barrier_t bar;
static volatile int64_t checksum[8];
static int shares[8];
static int8_t *memory;
static double now(void){
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec+t.tv_nsec*1e-9;
}
static void *run(void *arg){
    int i=(int)(intptr_t)arg;
    cpu_set_t set;CPU_ZERO(&set);CPU_SET(i,&set);
    if (sched_setaffinity(0,sizeof(set),&set)) abort();
    int a=0,n=0;
    for(int j=0;j<8;j++){if(j<i) a+=shares[j];n+=shares[j];}
    size_t total=(size_t)768<<20;
    size_t start=total*a/n&~127ull,stop=total*(a+shares[i])/n&~127ull;
    memset(memory+start,37+i,stop-start);
    int8x16_t y=vdupq_n_s8(i+1);
    for(int b=0;b<4;b++){
        pthread_barrier_wait(&bar);
        double st=now();
        for(int r=0;r<32;r++){
            int32x4_t sum[8]={0};
            for(size_t j=start;j<stop;j+=128){
                for(int l=0;l<8;l++)sum[l]=vdotq_s32(sum[l],vld1q_s8(memory+j+16*l),y);
            }
            int64_t acc=0;
            for(int l=0;l<8;l++)acc+=vaddlvq_s32(sum[l]);
            checksum[i]=acc;
            pthread_barrier_wait(&bar);
        }
        double len=now()-st;
        if(!i)printf("%d %.2f GB/s\n",b,32.0*total/len*1e-9);
    }
    return NULL;
}
int main(int argc,char **argv){
    if(argc!=2)return 1;
    memory=aligned_alloc(128,768ull<<20);
    if(!memory)return 2;
    pthread_barrier_init(&bar,NULL,8);
    for(int i=0;i<8;i++)shares[i]=i<6?10:atoi(argv[1]);
    if(shares[7]<1||shares[7]>100)return 3;
    pthread_t th[8];
    for(int i=0;i<8;i++)if(pthread_create(th+i,NULL,run,(void *)(intptr_t)i))abort();
    for(int i=0;i<8;i++)pthread_join(th[i],0);
    free(memory);
    return 0;
}
