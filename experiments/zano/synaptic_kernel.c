/* Wave44 research CPU binary32 kernel. Private sealed B=1 replay only.
 * Build flags must disable contraction, reassociation and fast math.
 * All fused input floats have nonnegative sign bits; native Torch handles
 * signed-zero/unsupported runtime cases outside this kernel.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <float.h>
#include <fenv.h>
#include <xmmintrin.h>

_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 &&
               FLT_MAX_EXP==128 && FLT_EVAL_METHOD==0, "binary32 required");
_Static_assert(sizeof(int64_t)==8, "int64 required");

int zano_abi(void) { return 4401; }
int zano_fp_ok(void) {
    /* x86 SSE rounding nearest, no FTZ/DAZ; reject other environments. */
    return fegetround()==FE_TONEAREST && (_mm_getcsr() & (0x6000u|0x8000u|0x0040u))==0;
}

static int geometry(int64_t n, int64_t k) {
    return n>0 && k>0 && n<=INT64_MAX/k && n*k<=INT64_C(16777216);
}

/* Reverse incidence: build by prepending descending ORIGINAL contact ids.
 * Each destination's linked list is ascending, including duplicate edges.
 * O(N+E) construction, no sorting, no per-tick topology scan.
 */
int zano_index(int64_t n, int64_t k, const int64_t *targets,
               int64_t *head, int64_t *next, int64_t *degree) {
    if (!geometry(n,k)) return -1;
    int64_t emax=n*k;
    for (int64_t e=0;e<emax;e++) if (targets[e]<0 || targets[e]>=n) return -2;
    for (int64_t d=0;d<n;d++) { head[d]=-1; degree[d]=0; }
    for (int64_t e=emax;e-- > 0;) {
        int64_t d=targets[e]; next[e]=head[d]; head[d]=e; degree[d]++;
    }
    return 0;
}

/* Move one existing contact; only old and new incoming lists are touched.
 * Insertion preserves original source/slot order. Caller separately edits
 * private graph storage and invalidates the previously accumulated field.
 */
int zano_move(int64_t n, int64_t k, int64_t edge, int64_t old_d, int64_t new_d,
              int64_t *head, int64_t *next, int64_t *degree) {
    if (!geometry(n,k) || edge<0 || edge>=n*k || old_d<0 || old_d>=n ||
        new_d<0 || new_d>=n) return -1;
    if (old_d==new_d) return 0;
    int64_t *old_link=&head[old_d];
    while (*old_link>=0 && *old_link<edge) old_link=&next[*old_link];
    if (*old_link!=edge || degree[old_d]<=0) return -2;
    int64_t *new_link=&head[new_d];
    while (*new_link>=0 && *new_link<edge) new_link=&next[*new_link];
    if (*new_link==edge) return -3;
    *old_link=next[edge]; degree[old_d]--;
    next[edge]=*new_link; *new_link=edge; degree[new_d]++;
    return 0;
}

static uint32_t bits(float v) { uint32_t b; memcpy(&b,&v,4); return b; }

/* stats: projection mode (0 full/1 partial/2 reuse), multiplied contacts,
 * changed sources observed (may early reject), distinct dirty destinations,
 * routing contact visits. Dense fallback includes routing overhead.
 */
int zano_project(int64_t n, int64_t k, int indexed, int valid,
                 const float *x, const int64_t *targets, const float *weights,
                 const int64_t *head, const int64_t *next, const int64_t *degree,
                 float *previous, float *scratch, uint8_t *marks, int64_t *dirty,
                 int64_t *stats) {
    if (!geometry(n,k) || !zano_fp_ok()) return -1;
    int64_t E=n*k, changed=0, nd=0, contacts=0, visits=0;
    int partial=indexed && valid;
    if (partial) {
        for (int64_t s=0;s<n;s++) {
            if (bits(x[s])==bits(previous[s])) continue;
            changed++;
            if (changed>n/8) { partial=0; break; }
            for (int64_t e=s*k;e<(s+1)*k;e++) {
                int64_t d=targets[e]; visits++;
                if (!marks[d]) { marks[d]=1; dirty[nd++]=d; contacts+=degree[d]; }
            }
            if (contacts>E/3) { partial=0; break; }
        }
    }
    if (partial) {
        for (int64_t i=0;i<nd;i++) {
            int64_t d=dirty[i];
            float acc=0.0f;
            for (int64_t e=head[d];e>=0;e=next[e]) {
                const float v=x[e/k]*weights[e];
                acc=acc+v;
            }
            scratch[d]=acc;
        }
        stats[0]=nd ? 1 : 2;
        stats[1]=contacts;
    } else {
        memset(scratch,0,(size_t)n*sizeof(float));
        for (int64_t s=0;s<n;s++) {
            for (int64_t e=s*k;e<(s+1)*k;e++) {
                float v=x[s]*weights[e];
                scratch[targets[e]]=scratch[targets[e]]+v;
            }
        }
        stats[0]=0; stats[1]=E;
    }
    for (int64_t i=0;i<nd;i++) marks[dirty[i]]=0;
    if (indexed && (!partial || nd)) memcpy(previous,x,(size_t)n*sizeof(float));
    stats[2]=changed; stats[3]=nd; stats[4]=visits;
    return 0;
}

static float clip(float x,float upper) { return x>upper ? upper : (x<0.0f ? 0.0f : x); }

/* Fuse population competition and BOTH eligibility loops. All values are
 * nonnegative binary32, so signed-zero and NaN tie semantics cannot differ;
 * B=1 means the native mean reductions are identities in this domain.
 * No expression is reassociated: multiply, add and clamp stay separate.
 */
int zano_fuse(int64_t n, int64_t z, int64_t k, float retention,
              const float *x, const float *projection, const float *winner,
              const int64_t *winner_zone, const int64_t *zt, const float *on,
              const float *off, const int64_t *rt, const float *rw,
              float *ze, float *re, float *activity, int64_t *tag) {
    if (!geometry(n,k) || z<=0 || z>INT64_MAX/(n*k) ||
        z*n*k>INT64_C(16777216) || !zano_fp_ok()) return -1;
    for (int64_t d=0;d<n;d++) {
        float identity=0.85f*x[d];
        float graph=0.15f*projection[d];
        float recurrent=retention*(identity+graph);
        int rec=recurrent>winner[d];
        float a=clip(rec ? recurrent : winner[d],2.0f);
        activity[d]=a;
        tag[d]=a>0.0f ? (rec ? -2 : winner_zone[d]) : -1;
    }
    int64_t E=n*k;
    for (int64_t zone=0;zone<z;zone++) {
        for (int64_t e=zone*E;e<(zone+1)*E;e++) {
            float drive=tag[zt[e]]==zone ? on[e] : off[e];
            float decay=ze[e]*0.85f;
            ze[e]=clip(decay+drive,8.0f);
        }
    }
    for (int64_t s=0;s<n;s++) {
        float pre=clip(x[s],1.0f);
        for (int64_t e=s*k;e<(s+1)*k;e++) {
            int64_t d=rt[e];
            float product=pre*activity[d];
            float gated=product*(tag[d]==-2 ? 1.0f : 0.0f);
            float drive=gated*rw[e];
            float decay=re[e]*0.85f;
            re[e]=clip(decay+drive,8.0f);
        }
    }
    return 0;
}

/* One FFI transition for ordered routing + population + both traces. */
int zano_tick(int64_t n, int64_t z, int64_t k, int indexed, int valid,
              float retention, const float *x, const int64_t *rt, const float *rw,
              const int64_t *head, const int64_t *next, const int64_t *degree,
              float *previous, float *projection, uint8_t *marks, int64_t *dirty,
              int64_t *stats, const float *winner, const int64_t *winner_zone,
              const int64_t *zt, const float *on, const float *off,
              float *ze, float *re, float *activity, int64_t *tag) {
    int r=zano_project(n,k,indexed,valid,x,rt,rw,head,next,degree,
                       previous,projection,marks,dirty,stats);
    if (r) return r;
    return zano_fuse(n,z,k,retention,x,projection,winner,winner_zone,
                     zt,on,off,rt,rw,ze,re,activity,tag);
}
