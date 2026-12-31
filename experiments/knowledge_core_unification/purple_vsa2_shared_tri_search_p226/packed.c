#include <stdint.h>
#include <stddef.h>
#include <limits.h>
static inline void update(int s,size_t idx,int *hi,int *lo,size_t *best){if(s>*hi){*lo=*hi;*hi=s;*best=idx;}else if(s>*lo){*lo=s;}}
int packed_dual_top2(const uint64_t *a,const uint64_t *p,const uint64_t *b,size_t na,size_t np,size_t nb,size_t nw,const uint64_t *q,const uint64_t *one,const uint64_t *two,const int *base,int weighted,size_t *winner,int *top,int *second){
 if(!na||!np||!nb||!nw||nw%4||nw>1024||na>SIZE_MAX/np||na*np>SIZE_MAX/nb||na*np*nb<2)return -1;
 size_t ng=nw/2,nr=nw/4; int hi0=INT_MIN,hi1=INT_MIN,lo0=INT_MIN,lo1=INT_MIN;size_t b0=0,b1=0;
 for(size_t i=0;i<na*np;i++){
  uint64_t aq[1024];for(size_t k=0;k<nw;k++)aq[k]=a[(i/np)*nw+k]^p[(i%np)*nw+k]^q[k];
  for(size_t j=0;j<nb;j++){
   const uint64_t *r=b+j*nw;int m0=0,m1=0,m2=0;
   if(weighted==1){for(size_t k=0;k<ng;k++)m0+=__builtin_popcountll((aq[k]^r[k])&one[k]);for(size_t k=ng;k<ng+nr;k++)m1+=__builtin_popcountll((aq[k]^r[k])&one[k]);for(size_t k=ng+nr;k<nw;k++)m2+=__builtin_popcountll((aq[k]^r[k])&one[k]);}
   else if(weighted==2){for(size_t k=0;k<ng;k++)m0+=2*__builtin_popcountll((aq[k]^r[k])&two[k]);for(size_t k=ng;k<ng+nr;k++)m1+=2*__builtin_popcountll((aq[k]^r[k])&two[k]);for(size_t k=ng+nr;k<nw;k++)m2+=2*__builtin_popcountll((aq[k]^r[k])&two[k]);}
   else{for(size_t k=0;k<ng;k++){uint64_t x=aq[k]^r[k];m0+=__builtin_popcountll(x&one[k])+2*__builtin_popcountll(x&two[k]);}for(size_t k=ng;k<ng+nr;k++){uint64_t x=aq[k]^r[k];m1+=__builtin_popcountll(x&one[k])+2*__builtin_popcountll(x&two[k]);}for(size_t k=ng+nr;k<nw;k++){uint64_t x=aq[k]^r[k];m2+=__builtin_popcountll(x&one[k])+2*__builtin_popcountll(x&two[k]);}}
   int g=base[0]-2*m0;update(g+base[1]-2*m1,i*nb+j,&hi0,&lo0,&b0);update(g+base[2]-2*m2,i*nb+j,&hi1,&lo1,&b1);
  }
 }
 winner[0]=b0;winner[1]=b1;top[0]=hi0;top[1]=hi1;second[0]=lo0;second[1]=lo1;return 0;
}
