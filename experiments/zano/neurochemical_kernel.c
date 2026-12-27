/* Wave45: compiled B1 zonal field memory. Wave44 is included byte-for-byte
 * from the independently pinned source at build time. */
#include "synaptic_kernel.c"

int zano_field_abi(void) { return 4501; }

static float chemical_gain(const float *chem, int mode) {
    float atp=clip(chem[0],1.0f);
    float ratio=mode==0 ? chem[1]/0.35f : chem[1]*(1.0f/0.35f);
    float square=ratio*ratio;
    float denom=1.0f+square;
    return atp/denom;
}

int zano_gain_probe(int64_t rows, int mode, const float *chem, float *gain) {
    if (rows<=0 || rows>INT64_C(16777216) || (mode!=0 && mode!=1) || !zano_fp_ok()) return -1;
    for (int64_t r=0;r<rows;r++) gain[r]=chemical_gain(chem+3*r,mode);
    return 0;
}

int zano_zonal_index(int64_t n,int64_t z,int64_t k,const int64_t *targets,
                     int64_t *head,int64_t *next,int64_t *degree) {
    if (!geometry(n,k) || z<=0 || z>INT64_C(16777216)/(n*k)) return -1;
    for (int64_t q=0;q<z;q++) {
        int r=zano_index(n,k,targets+q*n*k,head+q*n,next+q*n*k,degree+q*n);
        if (r) return r;
    }
    return 0;
}

/* Probe only for causal measured arbitration. No claims of zero overhead. */
int64_t zano_changed_rows(int64_t n,int64_t z,int valid,const float *spikes,const float *previous) {
    if (!valid) return z;
    int64_t count=0;
    for (int64_t q=0;q<z;q++)
        count+=memcmp(spikes+q*n,previous+q*n,(size_t)n*sizeof(float))!=0;
    return count;
}

static float qualified_value(float projection,float weight,float gain,float release) {
    float value=projection*weight;
    value=value*gain;
    value=value*1.0f; /* native tonic NE neutral gain */
    return value*release;
}

/* stats indices:
 * 0 projected rows, 1 projected contacts, 2 partial rows, 3 full rows,
 * 4 unchanged rows, 5 routing contact visits, 6 local chemical rows,
 * 7 qualified rows, 8 qualified cells, 9 winner columns,
 * 10 rebuilt table contacts, 11 projection calls, 12 table rows.
 *
 * The per-zone projection uses native ordered dense scatter or Wave44's
 * ordered reverse lists. Qualification touches only affected columns if
 * the gain, weight and release did not change. Winner selection touches
 * their union. All memory is private supplied workspace.
 */
int zano_field_prepare(int64_t n,int64_t z,int64_t k,int indexed,int valid,int tables,
                       int gain_mode,float release,float old_release,
                       const float *spikes,const float *weights,const float *chem,
                       const float *external_gain,const int64_t *targets,const float *edge_weights,
                       const int64_t *head,const int64_t *next,const int64_t *degree,
                       float *previous,float *old_weights,float *old_chem,
                       float *projected,float *qualified,float *local,
                       float *on,float *winner,int64_t *winner_zone,
                       uint8_t *marks,int64_t *dirty,uint8_t *winner_marks,int64_t *winner_dirty,
                       int64_t *stats) {
    if (!geometry(n,k) || z<=0 || z>INT64_C(16777216)/(n*k) ||
        gain_mode<0 || gain_mode>2 || (gain_mode==2 && !external_gain) || !zano_fp_ok()) return -1;
    memset(stats,0,13*sizeof(int64_t));
    int64_t E=n*k,wnd=0;
    int winner_full=!valid;
    for (int64_t q=0;q<z;q++) {
        const float *sp=spikes+q*n,*c=chem+3*q;
        const int64_t *zt=targets+q*E;
        const float *zw=edge_weights+q*E;
        float *prev=previous+q*n,*p=projected+q*n,*qual=qualified+q*n;
        int spike_change=!valid || memcmp(sp,prev,(size_t)n*sizeof(float))!=0;
        int chemical_change=!valid || bits(c[0])!=bits(old_chem[2*q]) ||
                                        bits(c[1])!=bits(old_chem[2*q+1]);
        int gain_change=0;
        if (chemical_change) {
            float g=gain_mode==2 ? external_gain[q] : chemical_gain(c,gain_mode);
            gain_change=!valid || bits(g)!=bits(local[q]);
            local[q]=g; old_chem[2*q]=c[0]; old_chem[2*q+1]=c[1];
            stats[6]++;
        }
        int global_change=!valid || gain_change || bits(weights[q])!=bits(old_weights[q]) ||
                                                bits(release)!=bits(old_release);
        old_weights[q]=weights[q];
        int64_t ps[5]={0,0,0,0,0};
        if (spike_change) {
            if (tables) {
                int row=0;
                for (int64_t s=0;s<n;s++) {
                    if (valid && bits(sp[s])==bits(prev[s])) continue;
                    float pre=clip(sp[s],1.0f);
                    for (int64_t e=s*k;e<(s+1)*k;e++) on[q*E+e]=pre*zw[e];
                    stats[10]+=k; row=1;
                }
                stats[12]+=row;
            }
            int code=zano_project(n,k,indexed,valid,sp,zt,zw,
                                  indexed ? head+q*n : NULL,
                                  indexed ? next+q*E : NULL,
                                  indexed ? degree+q*n : NULL,
                                  prev,p,marks,dirty,ps);
            if (code) return code;
            if (!indexed) memcpy(prev,sp,(size_t)n*sizeof(float));
            stats[0]++; stats[1]+=ps[1]; stats[5]+=ps[4]; stats[11]++;
            stats[ps[0]==1 ? 2 : 3]++;
        } else stats[4]++;
        if (global_change || (spike_change && ps[0]==0)) {
            for (int64_t d=0;d<n;d++) qual[d]=qualified_value(p[d],weights[q],local[q],release);
            stats[7]++; stats[8]+=n; winner_full=1;
        } else if (spike_change && ps[0]==1) {
            for (int64_t i=0;i<ps[3];i++) {
                int64_t d=dirty[i];
                qual[d]=qualified_value(p[d],weights[q],local[q],release);
                if (!winner_full && !winner_marks[d]) { winner_marks[d]=1; winner_dirty[wnd++]=d; }
            }
            stats[7]++; stats[8]+=ps[3];
        }
    }
    int64_t columns=winner_full ? n : wnd;
    for (int64_t i=0;i<columns;i++) {
        int64_t d=winner_full ? i : winner_dirty[i];
        float best=qualified[d]; int64_t bid=0;
        for (int64_t q=1;q<z;q++) {
            float v=qualified[q*n+d];
            if (v>best) { best=v; bid=q; }
        }
        winner[d]=best; winner_zone[d]=best>0.0f ? bid : -1;
    }
    for (int64_t i=0;i<wnd;i++) winner_marks[winner_dirty[i]]=0;
    stats[9]=columns;
    return 0;
}

/* Positive-sign domain lets an inactive zonal contact contribute +0
 * without building a full all-off table. Active drive preserves the
 * B1 native multiply order: clamped spike * 1.0f * weight.
 * The recurrent trace arithmetic is identical to Wave44. */
int zano_fuse_direct(int64_t n,int64_t z,int64_t k,float retention,
                     const float *x,const float *projection,const float *winner,
                     const int64_t *winner_zone,const int64_t *zt,const float *spikes,
                     const float *zw,const int64_t *rt,const float *rw,
                     float *ze,float *re,float *activity,int64_t *tag) {
    if (!geometry(n,k) || z<=0 || z>INT64_C(16777216)/(n*k) || !zano_fp_ok()) return -1;
    for (int64_t d=0;d<n;d++) {
        float identity=0.85f*x[d],graph=0.15f*projection[d];
        float recurrent=retention*(identity+graph);
        int rec=recurrent>winner[d];
        float a=clip(rec ? recurrent : winner[d],2.0f);
        activity[d]=a; tag[d]=a>0.0f ? (rec ? -2 : winner_zone[d]) : -1;
    }
    for (int64_t q=0;q<z;q++) {
        for (int64_t s=0;s<n;s++) {
            float pre=clip(spikes[q*n+s],1.0f);
            int64_t begin=(q*n+s)*k;
            for (int64_t e=begin;e<begin+k;e++) {
                float drive=tag[zt[e]]==q ? pre*zw[e] : 0.0f;
                float decay=ze[e]*0.85f;
                ze[e]=clip(decay+drive,8.0f);
            }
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

int zano_tick_direct(int64_t n,int64_t z,int64_t k,int indexed,int valid,
                     float retention,const float *x,const int64_t *rt,const float *rw,
                     const int64_t *head,const int64_t *next,const int64_t *degree,
                     float *previous,float *projection,uint8_t *marks,int64_t *dirty,
                     int64_t *stats,const float *winner,const int64_t *winner_zone,
                     const int64_t *zt,const float *spikes,const float *zw,
                     float *ze,float *re,float *activity,int64_t *tag) {
    int r=zano_project(n,k,indexed,valid,x,rt,rw,head,next,degree,
                       previous,projection,marks,dirty,stats);
    if (r) return r;
    return zano_fuse_direct(n,z,k,retention,x,projection,winner,winner_zone,
                            zt,spikes,zw,rt,rw,ze,re,activity,tag);
}
