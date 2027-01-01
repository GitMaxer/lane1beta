/* Experimental portable matrix-free Walsh normal operator, C99.
 * No allocations, no source or M content retained. The Python caller supplies
 * exact geometry, bounded arrays and independent integer acceptance. */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
static void fht(double *x, int w) {
    for (int h=1; h<w; h*=2)
        for (int i=0; i<w; i+=2*h)
            for (int j=0; j<h; j++) {
                double a=x[i+j], b=x[i+j+h];
                x[i+j]=a+b; x[i+j+h]=a-b;
            }
}
int purple_normal(double *out, const double *x, const int8_t *signs,
                  const int32_t *offsets, const int32_t *cols,
                  int slots, int width, int rank, double *scratch,
                  double *signal) {
    if (!out || !x || !signs || !offsets || !cols || !scratch || !signal ||
        slots<=0 || slots>16 || (width!=256 && width!=512) ||
        rank<=0 || rank>width || rank%2 || offsets[0]!=0 ||
        offsets[slots]!=(rank/2)*3) return 1;
    memset(signal,0,(size_t)width*sizeof(double));
    int facet=0;
    for (int i=0;i<slots;i++) {
        double *v=scratch+(size_t)i*width;
        int a=offsets[i], b=offsets[i+1];
        if(a<0 || b<a || b>offsets[slots] || (b-a)%3) return 2;
        memset(v,0,(size_t)width*sizeof(double));
        for(int j=a;j<b;j+=3,facet++) {
            int c0=cols[j],c1=cols[j+1],c2=cols[j+2];
            if(c0<0||c0>=width||c1<0||c1>=width||c2<0||c2>=width||c0==c1||c0==c2||c1==c2) return 3;
            double x0=x[2*facet],x1=x[2*facet+1];
            v[c0]=x0;v[c1]=x1;v[c2]=-x0-x1;
        }
        fht(v,width);
        const int8_t *s=signs+(size_t)i*width;
        for(int j=0;j<width;j++) {if(s[j]!=1&&s[j]!=-1)return 4;signal[j]+=v[j]*s[j];}
    }
    if(facet!=rank/2)return 5;
    facet=0;
    for(int i=0;i<slots;i++) {
        double *v=scratch+(size_t)i*width;
        const int8_t *s=signs+(size_t)i*width;
        for(int j=0;j<width;j++)v[j]=signal[j]*s[j];
        fht(v,width);
        for(int j=offsets[i];j<offsets[i+1];j+=3,facet++) {
            out[2*facet]=(v[cols[j]]-v[cols[j+2]])/width;
            out[2*facet+1]=(v[cols[j+1]]-v[cols[j+2]])/width;
        }
    }
    return facet==rank/2?0:6;
}
