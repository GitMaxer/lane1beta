/* Explicit experimental exact integer projected Walsh Gram kernel, C99.
 * No allocations, floating arithmetic, source values or retained matrices.
 * Caller owns all buffers. Full mode marks every projected coordinate;
 * changed mode marks added coordinates and preserves verified shared block. */
#include <stdint.h>
#include <stddef.h>
static int transform(int32_t *x,int w){
    for(int h=1;h<w;h*=2)for(int i=0;i<w;i+=2*h)for(int j=0;j<h;j++){
        int32_t a=x[i+j],b=x[i+j+h];
        /* Input ±1 and max width512 imply exact intermediates ≤512;
         * checked anyway before storing, no signed arithmetic overflow. */
        int32_t u=a+b,v=a-b;if(u < -w || u > w || v < -w || v > w)return 1;x[i+j]=u;x[i+j+h]=v;
    }return 0;
}
int purple_gram(int64_t *G,const int8_t *signs,const int32_t *offsets,
               const int32_t *a,const int32_t *b,const uint8_t *mask,
               int slots,int width,int rank,int32_t *scratch,
               int64_t *written,int32_t *pairs){
    if(!G||!signs||!offsets||!a||!b||!mask||!scratch||!written||!pairs||slots<=0||slots>16||(width!=256&&width!=512)||rank<=0||rank>width||rank%2||offsets[0]!=0||offsets[slots]!=rank)return 1;
    int active[16]={0};*written=0;*pairs=0;
    for(int i=0;i<slots;i++){
        int lo=offsets[i],hi=offsets[i+1];if(lo<0||hi<=lo||hi>rank||(hi-lo)%2)return 2;
        for(int p=lo;p<hi;p++){if(a[p]<0||a[p]>=width||b[p]<0||b[p]>=width||a[p]==b[p]||mask[p]>1)return 3;active[i]|=mask[p];}
        const int8_t *s=signs+(size_t)i*width;for(int u=0;u<width;u++)if(s[u]!=1&&s[u]!=-1)return 4;
    }
    for(int i=0;i<slots;i++)for(int j=i;j<slots;j++){
        if(!active[i]&&!active[j])continue;
        const int8_t *si=signs+(size_t)i*width,*sj=signs+(size_t)j*width;
        for(int k=0;k<width;k++)scratch[k]=(int32_t)si[k]*(int32_t)sj[k];
        if(transform(scratch,width))return 5;
        (*pairs)++;
        for(int r=offsets[i];r<offsets[i+1];r++){
            int start=(i==j?r:offsets[j]);
            for(int c=start;c<offsets[j+1];c++){
                if(!mask[r]&&!mask[c])continue;
                int32_t v=scratch[a[r]^a[c]]-scratch[a[r]^b[c]]-scratch[b[r]^a[c]]+scratch[b[r]^b[c]];
                if(v < -4*width || v > 4*width)return 6;
                G[(size_t)r*rank+c]=(int64_t)v;G[(size_t)c*rank+r]=(int64_t)v;*written+=(r==c?1:2);
            }
        }
    }
    return 0;
}
