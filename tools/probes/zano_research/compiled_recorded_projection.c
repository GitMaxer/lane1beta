/* Detached Wave44/45 ordered reverse-incidence ingredient.
 * Fixed graph, positive-sign finite binary32, B=1 CPU only. The caller
 * retains all native field qualification, recurrence, winners and traces.
 * This kernel only projects raw zonal rows and optionally computes native
 * winner-gated zonal per-contact contributions in the admitted domain.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <float.h>
#include <fenv.h>
#include <xmmintrin.h>

_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 &&
               FLT_MAX_EXP==128 && FLT_EVAL_METHOD==0,"binary32 required");
_Static_assert(sizeof(int64_t)==8,"int64 required");

int zano_recorded_abi(void) {return 4601;}
int zano_recorded_fp_ok(void) {
    return fegetround()==FE_TONEAREST &&
           (_mm_getcsr() & (0x6000u|0x8000u|0x0040u))==0;
}
static uint32_t bits(float v) {uint32_t b; memcpy(&b,&v,4); return b;}
static int geometry(int64_t z,int64_t n,int64_t k) {
    return z>0 && z<=16 && n>0 && n<=1024 && k>0 && k<=8 && k<=n;
}
static int positive_domain(const float *v,int64_t n,float cap) {
    for(int64_t i=0;i<n;i++) {
        uint32_t b=bits(v[i]);
        if ((b&UINT32_C(0x80000000)) ||
            (b&UINT32_C(0x7f800000))==UINT32_C(0x7f800000) || v[i]>cap)
            return 0;
    }
    return 1;
}

/* Ascending original flattened source/slot traversal per destination, even
 * with duplicate targets. Fixed private graph's index built once.
 */
int zano_recorded_index(int64_t z,int64_t n,int64_t k,const int64_t *targets,
                        int64_t *heads,int64_t *next,int64_t *degree) {
    if(!geometry(z,n,k))return -1;
    const int64_t E=n*k;
    for(int64_t e=0;e<z*E;e++)if(targets[e]<0||targets[e]>=n)return -2;
    for(int64_t q=0;q<z;q++) {
        int64_t *h=heads+q*n,*l=next+q*E,*d=degree+q*n;
        const int64_t *t=targets+q*E;
        for(int64_t j=0;j<n;j++){h[j]=-1;d[j]=0;}
        for(int64_t e=E;e-->0;){int64_t j=t[e];l[e]=h[j];h[j]=e;d[j]++;}
    }
    return 0;
}

/* status 1 unsupported values, 2 unsupported FP environment. Neither
 * may modify retained state. stats: 0 full rows, 1 partial rows,
 * 2 reused rows, 3 reprojected contacts, 4 routing contacts,
 * 5 recomputed destinations (including full rows), 6 source comparisons.
 */
int zano_recorded_project(int64_t z,int64_t n,int64_t k,int indexed,int valid,
                           const float *spikes,const int64_t *targets,const float *weights,
                           const int64_t *heads,const int64_t *next,const int64_t *degree,
                           float *previous,float *output,uint8_t *marks,int64_t *dirty,
                           int64_t *stats) {
    if(!geometry(z,n,k)||(indexed!=0&&indexed!=1)||(valid!=0&&valid!=1))return -1;
    if(!zano_recorded_fp_ok())return 2;
    const int64_t E=n*k;
    if(!positive_domain(spikes,z*n,2.0f))return 1;
    /* Weights and targets have been independently validated when the fixed
     * sealed graph is admitted. No external graph callback inside replay. */
    memset(stats,0,7*sizeof(int64_t));
    for(int64_t q=0;q<z;q++) {
        const float *x=spikes+q*n,*w=weights+q*E;
        const int64_t *t=targets+q*E,*h=heads+q*n,*l=next+q*E,*deg=degree+q*n;
        float *prev=previous+q*n,*p=output+q*n;
        if(valid && memcmp(x,prev,(size_t)n*sizeof(float))==0){stats[2]++;continue;}
        int partial=indexed&&valid;
        int64_t changed=0,nd=0,contacts=0,visits=0;
        if(partial) {
            for(int64_t s=0;s<n;s++) {
                stats[6]++;
                if(bits(x[s])==bits(prev[s]))continue;
                changed++;
                if(changed>n/8){partial=0;break;}
                for(int64_t e=s*k;e<(s+1)*k;e++) {
                    int64_t d=t[e];visits++;
                    if(!marks[d]){marks[d]=1;dirty[nd++]=d;contacts+=deg[d];}
                }
                if(contacts>E/3){partial=0;break;}
            }
        }
        if(partial) {
            for(int64_t j=0;j<nd;j++) {
                int64_t d=dirty[j];
                float acc=0.0f;
                for(int64_t e=h[d];e>=0;e=l[e]){
                    float v=x[e/k]*w[e];acc=acc+v;
                }
                p[d]=acc;
            }
            stats[1]++;stats[3]+=contacts;stats[5]+=nd;
        } else {
            memset(p,0,(size_t)n*sizeof(float));
            for(int64_t s=0;s<n;s++) {
                for(int64_t e=s*k;e<(s+1)*k;e++) {
                    float v=x[s]*w[e];
                    p[t[e]]=p[t[e]]+v;
                }
            }
            stats[0]++;stats[3]+=E;stats[5]+=n;
        }
        for(int64_t j=0;j<nd;j++)marks[dirty[j]]=0;
        stats[4]+=visits;
        memcpy(prev,x,(size_t)n*sizeof(float));
    }
    return 0;
}

/* B=1, nonnegative sign-domain: native clamp * selected(0/1) *
 * fixed nonnegative weight, then mean over the singleton batch.
 * Preserve per-contact output; actual native caller applies trace updates.
 */
int zano_recorded_eligibility(int64_t z,int64_t n,int64_t k,
                    const float *spikes,const int64_t *tag,const int64_t *targets,
                    const float *weights,float *out) {
    if(!geometry(z,n,k))return -1;
    if(!zano_recorded_fp_ok())return 2;
    if(!positive_domain(spikes,z*n,2.0f))return 1;
    for(int64_t d=0;d<n;d++)if(tag[d]<-2||tag[d]>=z)return -2;
    const int64_t E=n*k;
    for(int64_t q=0;q<z;q++) {
        for(int64_t s=0;s<n;s++) {
            float pre=spikes[q*n+s];if(pre>1.0f)pre=1.0f;
            for(int64_t e=q*E+s*k;e<q*E+(s+1)*k;e++) {
                float v=tag[targets[e]]==q ? pre*weights[e] : 0.0f;
                out[e]=v;
            }
        }
    }
    return 0;
}
