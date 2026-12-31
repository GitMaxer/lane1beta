#include <stdint.h>
#include <stddef.h>
#include <limits.h>
static inline void update(int s,size_t idx,int *hi,int *lo,size_t *best){if(s>*hi){*lo=*hi;*hi=s;*best=idx;}else if(s>*lo){*lo=s;}}
#define M1(k) (__builtin_popcountll((aq[k]^r[k])&one[k]))
#define M2(k) (2*__builtin_popcountll((aq[k]^r[k])&two[k]))
#define M3(k) (M1(k)+M2(k))
#define LOOP4(M) do { \
 for(size_t i=0;i<na*np;i++){uint64_t aq[4];for(size_t k=0;k<4;k++)aq[k]=a[(i/np)*4+k]^p[(i%np)*4+k]^q[k]; \
 for(size_t j=0;j<nb;j++){const uint64_t *r=b+j*4;int g=base[0]-2*(M(0)+M(1));if(g+base[1]>lo0){int s0=g+base[1]-2*M(2);update(s0,i*nb+j,&hi0,&lo0,&b0);++eval0;}if(g+base[2]>lo1){int s1=g+base[2]-2*M(3);update(s1,i*nb+j,&hi1,&lo1,&b1);++eval1;}}} \
} while(0)
#define LOOP8(M) do { \
 for(size_t i=0;i<na*np;i++){uint64_t aq[8];for(size_t k=0;k<8;k++)aq[k]=a[(i/np)*8+k]^p[(i%np)*8+k]^q[k]; \
 for(size_t j=0;j<nb;j++){const uint64_t *r=b+j*8;int g=base[0]-2*(M(0)+M(1)+M(2)+M(3));if(g+base[1]>lo0){int s0=g+base[1]-2*(M(4)+M(5));update(s0,i*nb+j,&hi0,&lo0,&b0);++eval0;}if(g+base[2]>lo1){int s1=g+base[2]-2*(M(6)+M(7));update(s1,i*nb+j,&hi1,&lo1,&b1);++eval1;}}} \
} while(0)
int packed_dual_top2(const uint64_t *a,const uint64_t *p,const uint64_t *b,size_t na,size_t np,size_t nb,size_t nw,const uint64_t *q,const uint64_t *one,const uint64_t *two,const int *base,int weighted,size_t *winner,int *top,int *second,size_t *evaluated){
 if(!na||!np||!nb||(nw!=4&&nw!=8)||na>SIZE_MAX/np||na*np>SIZE_MAX/nb||na*np*nb<2||weighted<1||weighted>3)return -1;
 int hi0=INT_MIN,hi1=INT_MIN,lo0=INT_MIN,lo1=INT_MIN;size_t b0=0,b1=0,eval0=0,eval1=0;
 if(nw==4){if(weighted==1){LOOP4(M1);}else if(weighted==2){LOOP4(M2);}else{LOOP4(M3);}}
 else{if(weighted==1){LOOP8(M1);}else if(weighted==2){LOOP8(M2);}else{LOOP8(M3);}}
 winner[0]=b0;winner[1]=b1;top[0]=hi0;top[1]=hi1;second[0]=lo0;second[1]=lo1;evaluated[0]=eval0;evaluated[1]=eval1;return 0;
}
