/* Research-only original C99: serial accumulation in original ordinal order.
 * Compile with -fno-fast-math -ffp-contract=off -fexcess-precision=standard.
 * Explicit volatile FP32 multiply and addition preserve separate rounding.
 */
#include "ordered_tile.h"
#include <float.h>
#include <math.h>

#if defined(__FAST_MATH__)
#error "Fast math invalidates the FP32 arithmetic contract"
#endif
#if FLT_RADIX != 2 || FLT_MANT_DIG != 24 || FLT_MAX_EXP != 128
#error "IEEE-like binary32 float required"
#endif
#if FLT_EVAL_METHOD != 0
#error "Native-width arithmetic required; qualify compiler/target"
#endif

struct lane_range { uintptr_t start, end; };

static int range(const void *p, size_t n, size_t width, struct lane_range *r) {
    uintptr_t a=(uintptr_t)p;
    /* Each count is geometry-bounded before this call, so multiplication safe. */
    size_t bytes=n*width;
    if (n==0) { r->start=0; r->end=0; return 1; }
    if (!p || a%width!=0u || bytes>UINTPTR_MAX-a) return 0;
    r->start=a; r->end=a+(uintptr_t)bytes;
    return 1;
}

static int overlaps(struct lane_range a,struct lane_range b) {
    return a.start<a.end && b.start<b.end && a.start<b.end && b.start<a.end;
}

int lane_project_tile(uint16_t source_n, uint16_t k,
                      uint16_t dest_start, uint16_t dest_n,
                      const float *source, size_t source_len,
                      const uint16_t *offsets, size_t offsets_len,
                      const uint16_t *ordinals, size_t ordinals_len,
                      const float *weights, size_t weights_len,
                      float *output, size_t output_len) {
    size_t d,i,j;
    /* 4096 possible original source slots -> 512 byte fixed bitset.
       64 temporary outputs -> 256 bytes. No heap/recursion/hidden full W. */
    uint8_t seen[(LANE_TILE_MAX_SOURCE*LANE_TILE_MAX_K+7u)/8u]={0};
    float stage[LANE_TILE_MAX_DEST];
    struct lane_range r[5];

    if (sizeof(float)!=4u || sizeof(uint16_t)!=2u ||
        source_n==0u || source_n>LANE_TILE_MAX_SOURCE ||
        k==0u || k>LANE_TILE_MAX_K || k>source_n ||
        dest_n==0u || dest_n>LANE_TILE_MAX_DEST ||
        dest_start>=source_n || dest_n>(uint16_t)(source_n-dest_start) ||
        source_len!=(size_t)source_n || offsets_len!=(size_t)dest_n+1u ||
        ordinals_len>LANE_TILE_MAX_INCOMING || weights_len!=ordinals_len ||
        output_len!=(size_t)dest_n)
        return LANE_TILE_GEOMETRY;

    if (!range(source,source_len,sizeof(float),&r[0]) ||
        !range(offsets,offsets_len,sizeof(uint16_t),&r[1]) ||
        !range(ordinals,ordinals_len,sizeof(uint16_t),&r[2]) ||
        !range(weights,weights_len,sizeof(float),&r[3]) ||
        !range(output,output_len,sizeof(float),&r[4]))
        return LANE_TILE_ADDRESS;
    for(i=0;i<5u;i++) for(j=i+1u;j<5u;j++)
        if(overlaps(r[i],r[j])) return LANE_TILE_ADDRESS;

    if (offsets[0]!=0u || offsets[dest_n]!=ordinals_len) return LANE_TILE_TOPOLOGY;
    for (d=0;d<dest_n;d++) {
        const size_t start=offsets[d], end=offsets[d+1];
        if(start>end || end>ordinals_len) return LANE_TILE_TOPOLOGY;
        for (i=start;i<end;i++) {
            const size_t o=ordinals[i];
            unsigned mask;
            if (o>=(size_t)source_n*k ||
                (i>start && ordinals[i-1]>=o)) return LANE_TILE_TOPOLOGY;
            mask=1u<<(unsigned)(o&7u);
            if ((unsigned)seen[o>>3u]&mask) return LANE_TILE_TOPOLOGY;
            seen[o>>3u]=(uint8_t)((unsigned)seen[o>>3u]|mask);
        }
    }

    /* Refuse nonfinite x even if it has no incoming edge in this tile.
       Same finite domain across destination partitions. */
    for(i=0;i<source_len;i++) if(!isfinite(source[i])) return LANE_TILE_NONFINITE;
    for(i=0;i<weights_len;i++) {
        if(!isfinite(weights[i])) return LANE_TILE_NONFINITE;
        if(weights[i]<0.0f) return LANE_TILE_WEIGHT;
    }

    for(d=0;d<dest_n;d++) {
        float sum=0.0f;
        for(i=offsets[d];i<offsets[d+1];i++) {
            float x=source[ordinals[i]/k];
            if (x<0.0f) x=0.0f; /* retains -0 as stock clamp_min */
            volatile float product=x*weights[i];
            volatile float rounded=sum+product;
            sum=rounded;
            if(!isfinite(product) || !isfinite(sum)) return LANE_TILE_OVERFLOW;
        }
        stage[d]=sum;
    }
    for(d=0;d<dest_n;d++) output[d]=stage[d];
    return LANE_TILE_OK;
}

#ifdef LANE_HOST_HARNESS
#include <fenv.h>
#include <time.h>

int lane_host_fp32_environment(void) {
    volatile float minnormal=FLT_MIN, half=0.5f, one=1.0f;
    volatile float tiny=minnormal*half, reused=tiny*one;
    volatile float twice=tiny+tiny;
    return sizeof(float)==4u && fegetround()==FE_TONEAREST &&
           tiny>0.0f && tiny<minnormal && reused==tiny && twice==minnormal;
}

double lane_bench_tile(uint32_t repeats, uint16_t source_n, uint16_t k,
                       uint16_t dest_start, uint16_t dest_n,
                       const float *source, size_t source_len,
                       const uint16_t *offsets, size_t offsets_len,
                       const uint16_t *ordinals, size_t ordinals_len,
                       const float *weights, size_t weights_len,
                       float *output, size_t output_len) {
    uint32_t i;
    const clock_t t0=clock();
    clock_t t1;
    if(repeats==0u || t0==(clock_t)-1 || !lane_host_fp32_environment()) return -1.0;
    for(i=0;i<repeats;i++)
        if(lane_project_tile(source_n,k,dest_start,dest_n,source,source_len,
               offsets,offsets_len,ordinals,ordinals_len,weights,weights_len,
               output,output_len)!=LANE_TILE_OK) return -1.0;
    t1=clock();
    if(t1==(clock_t)-1 || t1<t0) return -1.0;
    return 1e6*(double)(t1-t0)/(double)CLOCKS_PER_SEC/(double)repeats;
}
#endif
