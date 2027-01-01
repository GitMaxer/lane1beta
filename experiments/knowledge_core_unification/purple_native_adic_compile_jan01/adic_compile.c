/* Exact deterministic GF(2)/2-adic modular image plan compiler.
 * Caller owns all generator/plan/work arrays; no dynamic allocation or I/O.
 * Input generator columns are already independently derived signed Walsh
 * B/2 bitplanes, never spectrum y or source contents.
 */
#include <stdint.h>
#include <stddef.h>
#include <string.h>

static uint64_t load_le64(const uint8_t *p) {
    uint64_t z=0;
    for (unsigned j=0;j<8;j++) z |= ((uint64_t)p[j])<<(8*j);
    return z;
}
static void store_le64(uint8_t *p,uint64_t z) {
    for (unsigned j=0;j<8;j++) p[j]=(uint8_t)(z>>(8*j));
}
static int high(const uint64_t *a,size_t nw) {
    for (size_t j=nw;j>0;j--) {
        uint64_t x=a[j-1];if (!x) continue;
        unsigned h=0;while (x>>1) {x>>=1;h++;}
        return (int)(64*(j-1)+h);
    }
    return -1;
}
static unsigned low(uint64_t x) {
    unsigned h=0;while ((x&1u)==0) {x>>=1;h++;}return h;
}
static int bit(const uint64_t *a,unsigned b) {return (int)((a[b/64]>>(b%64))&1u);}
static void flip(uint64_t *a,unsigned b) {a[b/64]^=UINT64_C(1)<<(b%64);}

/* Input has fixed 8 bitplanes per generator column; each plane little-endian.
 * Output matches canonical Python Plan.raw exactly: selected original pivot
 * columns in elimination order, planes low-to-high, level 0..7.
 * Work words: two generator matrices + two row-pivot maps + dep combinations.
 * Bounds: cols<=width<=512, k=8, max plan 1,179,648B, max work 77,824 u64.
 * On malformed initial shape, no output/work write. On unexpected algebra
 * refusal caller discards any partial output; never certifies a fact.
 */
int purple_adic_plan_compile(const uint8_t *input,size_t input_len,
                            uint8_t *out,size_t out_cap,
                            uint16_t *ranks,size_t ranks_len,
                            uint64_t *work,size_t work_words,
                            size_t *written,
                            unsigned width,unsigned k,unsigned cols) {
    if (!input||!out||!ranks||!work||!written||
        (width!=256&&width!=512)||k!=8||!cols||cols>width||ranks_len!=8) return -1;
    const size_t nw=width/64,nb=width/8,stride=8*nw;
    const size_t gn=(size_t)cols*stride,pn=(size_t)width*nw,dn=(size_t)cols*nw;
    const size_t need=2*gn+2*pn+dn,maxraw=(size_t)cols*36*nb;
    if (input_len!=(size_t)cols*8*nb||out_cap<maxraw||work_words<need||
        maxraw>1179648||need>77824) return -2;
    uint64_t *g=work,*next=work+gn,*pv=work+2*gn,*pc=pv+pn,*dm=pc+pn;
    for (size_t j=0;j<gn;j++)g[j]=load_le64(input+8*j);
    size_t pos=0;
    uint16_t pcols[512],deps[512];
    uint64_t v[8],co[8],present[8],tmp[8][8];
    for (unsigned level=0;level<8;level++) {
        const unsigned rem=8-level;
        memset(present,0,sizeof present);size_t np=0,nd=0;
        for (size_t j=0;j<cols;j++) {
            memcpy(v,g+j*stride,nw*sizeof(uint64_t));memset(co,0,nw*sizeof(uint64_t));
            int h;
            while ((h=high(v,nw))>=0) {
                unsigned uh=(unsigned)h;
                if (bit(present,uh)) {
                    for (size_t w=0;w<nw;w++){v[w]^=pv[(size_t)uh*nw+w];co[w]^=pc[(size_t)uh*nw+w];}
                } else {
                    if (np>=cols) return -3;
                    pcols[np]=(uint16_t)j;
                    memcpy(pv+(size_t)uh*nw,v,nw*sizeof(uint64_t));
                    flip(co,(unsigned)np);
                    memcpy(pc+(size_t)uh*nw,co,nw*sizeof(uint64_t));
                    flip(present,uh);np++;break;
                }
            }
            if (h<0) {
                if (nd>=cols) return -3;
                deps[nd]=(uint16_t)j;memcpy(dm+nd*nw,co,nw*sizeof(uint64_t));nd++;
            }
        }
        if (np+nd!=cols||np>width) return -3;
        ranks[level]=(uint16_t)np;
        for (size_t a=0;a<np;a++) {
            const uint64_t *col=g+(size_t)pcols[a]*stride;
            for (unsigned t=0;t<rem;t++)for(size_t w=0;w<nw;w++){
                if(pos+8>out_cap)return -4;
                store_le64(out+pos,col[(size_t)t*nw+w]);pos+=8;
            }
            if (rem>1) memcpy(next+a*stride,col,(size_t)(rem-1)*nw*sizeof(uint64_t));
        }
        if (rem>1) {
            for (size_t d=0;d<nd;d++) {
                const uint64_t *col=g+(size_t)deps[d]*stride;
                for(unsigned t=0;t<rem;t++)memcpy(tmp[t],col+(size_t)t*nw,nw*sizeof(uint64_t));
                for (size_t dw=0;dw<nw;dw++) {
                    uint64_t x=dm[d*nw+dw];
                    while (x) {
                        unsigned b=low(x);size_t a=64*dw+b;x&=x-1;
                        if(a>=np)return -5;
                        const uint64_t *p=g+(size_t)pcols[a]*stride;
                        for(size_t w=0;w<nw;w++){
                            uint64_t borrow=0;
                            for(unsigned t=0;t<rem;t++){
                                uint64_t a0=tmp[t][w],b0=p[(size_t)t*nw+w],s=a0^b0;
                                tmp[t][w]=s^borrow;borrow=((~a0)&b0)|((~s)&borrow);
                            }
                        }
                    }
                }
                for(size_t w=0;w<nw;w++)if(tmp[0][w])return -6;
                for(unsigned t=1;t<rem;t++)memcpy(next+(np+d)*stride+(size_t)(t-1)*nw,tmp[t],nw*sizeof(uint64_t));
            }
            uint64_t *swap=g;g=next;next=swap;
        }
    }
    if(pos>maxraw)return -7;
    *written=pos;
    return 0;
}
