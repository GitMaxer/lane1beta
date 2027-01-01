/* Exact signed integer Walsh forward/adjoint. No allocation, I/O, source
   logic, retained data, floats or architecture-specific intrinsics.
   Width<=512, n<=256, Q=2^40:
   forward |scratch sum| <=4*n*Q <=2^50;
   adjoint |y| <=4*n*Q, each butterfly <=512*4*n*Q <=2^59,
   final two-term difference <=2^60. Signed int64 has ample margin.
   Caller supplies distinct bounded buffers with exact validated lengths. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#define Q ((int64_t)1 << 40)
static int valid(int w,int n,int s,const uint8_t *sign,const uint16_t *col,const uint16_t *off,const int64_t *in,int64_t *out,int64_t *tmp) {
    if ((w!=256 && w!=512)||n<1||2*n>w||s<1||s>16||s>n||!sign||!col||!off||!in||!out||!tmp||off[0]!=0||off[s]!=3*n) return 1;
    for (int i=0;i<s;i++) {
        unsigned a=off[i],b=off[i+1];
        if (b<=a||b>(unsigned)(3*n)||(b-a)%3) return 2;
        uint64_t seen[8]={0};
        for (unsigned j=a;j<b;j++) {
            unsigned k=col[j];
            if (k>=(unsigned)w) return 3;
            uint64_t mask=UINT64_C(1)<<(k%64);
            if (seen[k/64]&mask) return 4;
            seen[k/64]|=mask;
        }
    }
    return 0;
}
static void fwht(int64_t *a,int w) {
    for (int h=1;h<w;h*=2) {
        for (int j=0;j<w;j+=2*h) {
            for (int k=j;k<j+h;k++) {int64_t u=a[k],v=a[k+h];a[k]=u+v;a[k+h]=u-v;}
        }
    }
}
static int negative(const uint8_t *sg,int k) {return (sg[k/8]>>(7-k%8))&1;}
int purple_forward(int w,int n,int s,const uint8_t *sign,const uint16_t *col,const uint16_t *off,const int64_t *x,int64_t *y,int64_t *tmp) {
    int code=valid(w,n,s,sign,col,off,x,y,tmp);if(code)return code;
    for(int i=0;i<2*n;i++)if(x[i]<-Q||x[i]>Q)return 5;
    memset(y,0,(size_t)w*sizeof(int64_t));
    int pos=0;
    for(int i=0;i<s;i++) {
        memset(tmp,0,(size_t)w*sizeof(int64_t));
        for(unsigned j=off[i];j<off[i+1];j+=3) {
            int64_t a=x[pos++],b=x[pos++];
            tmp[col[j]]=a;tmp[col[j+1]]=b;tmp[col[j+2]]=-a-b;
        }
        fwht(tmp,w);const uint8_t *sg=sign+i*(w/8);
        for(int k=0;k<w;k++)y[k]+=negative(sg,k)?-tmp[k]:tmp[k];
    }
    return pos==2*n?0:6;
}
int purple_adjoint(int w,int n,int s,const uint8_t *sign,const uint16_t *col,const uint16_t *off,const int64_t *y,int64_t *x,int64_t *tmp) {
    int code=valid(w,n,s,sign,col,off,y,x,tmp);if(code)return code;
    int64_t lim=4*(int64_t)n*Q;
    for(int k=0;k<w;k++)if(y[k]<-lim||y[k]>lim)return 5;
    int pos=0;
    for(int i=0;i<s;i++) {
        const uint8_t *sg=sign+i*(w/8);
        for(int k=0;k<w;k++)tmp[k]=negative(sg,k)?-y[k]:y[k];
        fwht(tmp,w);
        for(unsigned j=off[i];j<off[i+1];j+=3) {
            int64_t c=tmp[col[j+2]];x[pos++]=tmp[col[j]]-c;x[pos++]=tmp[col[j+1]]-c;
        }
    }
    return pos==2*n?0:6;
}
