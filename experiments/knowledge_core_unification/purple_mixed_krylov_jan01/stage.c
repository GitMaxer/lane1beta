/* Explicit detached experiment: fused projected CG stage for FP32 / FP64.
 * Numerical candidate only. No allocations or source values in this file. */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
int purple_normal(double *,const double *,const int8_t *,const int32_t *,const int32_t *,int,int,int,double *,double *);
int purple_normal32(float *,const float *,const int8_t *,const int32_t *,const int32_t *,int,int,int,float *,float *);
#define STAGE(NAME,T,NORMAL) \
int NAME(T *x,const T *b,const int8_t *signs,const int32_t *offsets,const int32_t *cols,int slots,int width,int rank,int cap,double tol,T *scratch,T *signal,T *vectors,int *iterations){ \
    if(!x||!b||!signs||!offsets||!cols||!scratch||!signal||!vectors||!iterations||rank<=0||rank>width||rank%2||cap<=0||cap>144||!isfinite(tol)||tol<=0)return 1; \
    T *r=vectors,*z=vectors+rank,*p=vectors+2*rank,*ap=vectors+3*rank;double norm=0.,rz=0.; \
    memset(x,0,(size_t)rank*sizeof(T)); memcpy(r,b,(size_t)rank*sizeof(T));*iterations=0; \
    for(int i=0;i<rank;i++){double v=fabs((double)r[i]);if(v>norm)norm=v;} \
    double target=tol*(norm>1.?norm:1.);if(norm<=target)return 0; \
    for(int i=0;i<rank;i+=2){z[i]=(T)((2*r[i]-r[i+1])/3);z[i+1]=(T)((2*r[i+1]-r[i])/3);} \
    memcpy(p,z,(size_t)rank*sizeof(T));for(int i=0;i<rank;i++)rz+=(double)r[i]*z[i]; \
    for(int it=1;it<=cap;it++){ *iterations=it; \
        int code=NORMAL(ap,p,signs,offsets,cols,slots,width,rank,scratch,signal);if(code)return 2; \
        double den=0.;for(int i=0;i<rank;i++)den+=(double)p[i]*ap[i];if(!isfinite(den)||den<=0||!isfinite(rz)||rz<=0)return 3; \
        double alpha=rz/den;norm=0.;for(int i=0;i<rank;i++){x[i]=(T)(x[i]+alpha*p[i]);r[i]=(T)(r[i]-alpha*ap[i]);double v=fabs((double)r[i]);if(v>norm)norm=v;} \
        *iterations=it;if(norm<=target)break; \
        for(int i=0;i<rank;i+=2){z[i]=(T)((2*r[i]-r[i+1])/3);z[i+1]=(T)((2*r[i+1]-r[i])/3);} \
        double newrz=0.;for(int i=0;i<rank;i++)newrz+=(double)r[i]*z[i];if(!isfinite(newrz)||newrz<=0)return 4; \
        double beta=newrz/rz;for(int i=0;i<rank;i++)p[i]=(T)(z[i]+beta*p[i]);rz=newrz; \
    } \
    for(int i=0;i<rank;i++){if(!isfinite((double)x[i]))return 5;}return 0; \
}
STAGE(purple_stage64,double,purple_normal)
STAGE(purple_stage32,float,purple_normal32)
