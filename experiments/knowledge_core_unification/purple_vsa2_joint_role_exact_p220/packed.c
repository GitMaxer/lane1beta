#include <stdint.h>
#include <stddef.h>
#include <limits.h>
/* All masks are disjoint. Signed query polarity is encoded by Q. */
int packed_top2(const uint64_t *actor, const uint64_t *patient, const uint64_t *b, size_t nactor, size_t npatient, size_t nb,
                size_t nw, const int *actor_score, const int *patient_score, const uint64_t *q, const uint64_t *one,
                const uint64_t *two, int base, int weighted,
                size_t *winner, int *top, int *second) {
    if (!nactor || !npatient || nactor>SIZE_MAX/npatient) return -1;
    size_t na=nactor*npatient;
    if (!na || !nb || !nw || nw>1024 || na>SIZE_MAX/nb || na*nb<2) return -1;
    int hi=INT_MIN, lo=INT_MIN; size_t best=0;
    for (size_t i=0;i<na;i++) {
        uint64_t aq[1024];
        for (size_t k=0;k<nw;k++) aq[k]=actor[(i/npatient)*nw+k]^patient[(i%npatient)*nw+k]^q[k];
        for (size_t j=0;j<nb;j++) {
            int m=0;
            const uint64_t *r=b+j*nw;
            if (weighted==1) {
                for (size_t k=0;k<nw;k++) m+=__builtin_popcountll((aq[k]^r[k])&one[k]);
            } else if (weighted==2) {
                for (size_t k=0;k<nw;k++) m+=2*__builtin_popcountll((aq[k]^r[k])&two[k]);
            } else {
                for (size_t k=0;k<nw;k++) {uint64_t x=aq[k]^r[k];m+=__builtin_popcountll(x&one[k])+2*__builtin_popcountll(x&two[k]);}
            }
            int s=base-2*m+actor_score[i/npatient]+patient_score[i%npatient];
            if (s>hi) {lo=hi;hi=s;best=i*nb+j;} else if (s>lo) {lo=s;}
        }
    }
    *winner=best;*top=hi;*second=lo;return 0;
}
