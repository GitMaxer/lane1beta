/* Explicit detached packed lower triangular solve, C99.
 * FP32/FP64 geometry input, double accumulation, caller-owned buffers.
 * Floating candidate only; Python independently certifies exact integer Bx=y. */
#include <stddef.h>
#include <math.h>
#define SOLVE(NAME,T) \
int NAME(const T *L,const double *rhs,double *out,double *scratch,int r){ \
 if(!L||!rhs||!out||!scratch||r<=0||r>512)return 1; \
 for(int i=0;i<r;i++){size_t q=(size_t)i*(i+1)/2;double d=(double)L[q+i],v=rhs[i];if(!isfinite(d)||d<=0||!isfinite(v))return 2;for(int j=0;j<i;j++)v-=(double)L[q+j]*scratch[j];scratch[i]=v/d;if(!isfinite(scratch[i]))return 3;} \
 for(int i=r-1;i>=0;i--){size_t q=(size_t)i*(i+1)/2;double d=(double)L[q+i],v=scratch[i];for(int j=i+1;j<r;j++)v-=(double)L[(size_t)j*(j+1)/2+i]*out[j];out[i]=v/d;if(!isfinite(out[i]))return 4;} \
 return 0; \
}
SOLVE(purple_solve32,float)
SOLVE(purple_solve64,double)
