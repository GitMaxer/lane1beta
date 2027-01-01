/* Portable, bounded, exact modular image plan candidate decoder.
 * No source values, filesystem, heap allocation, floating point or I/O.
 * Signed spectrum reconstruction and current source proof remain Python.
 */
#include <stdint.h>
#include <stddef.h>

static uint64_t load_le64(const uint8_t *p) {
    uint64_t z=0;
    for (unsigned j=0;j<8;j++) z |= ((uint64_t)p[j]) << (8*j);
    return z;
}

/* Return 0 on success; malformed shapes fail before any output write.
 * Ranks are native-endian caller-owned uint16 values, exactly 8.
 * Plan bytes and descriptor are canonical little-endian lanes.
 * Width 256 or 512, k=8 exclusively: fixed W48 dev-selected policy.
 * All size arithmetic at most width*36*width/8 <= 1,179,648B.
 */
int purple_adic_plan_decode(const uint8_t *raw,size_t raw_len,
                           const uint16_t *ranks,size_t ranks_len,
                           const uint8_t *desc,size_t desc_len,
                           uint8_t *out,size_t out_len,
                           unsigned width,unsigned k) {
    if (!raw || !ranks || !desc || !out || (width!=256 && width!=512)
        || k!=8 || ranks_len!=8 || out_len!=(size_t)width) return -1;
    const size_t nb=width/8, nw=width/64;
    size_t expected=0, bits=0;
    for (unsigned i=0;i<8;i++) {
        if (ranks[i]>width) return -2;
        expected += (size_t)ranks[i]*(8-i)*nb;
        bits += ranks[i];
    }
    if (expected!=raw_len || raw_len>1179648 || desc_len!=(bits+7)/8
        || desc_len>512 || (bits%8 && (desc[desc_len-1]>>(bits%8)))) return -3;
    uint64_t acc[8][8]={{0}};
    size_t pos=0,off=0;
    for (unsigned i=0;i<8;i++) {
        const unsigned rem=8-i;
        const size_t step=(size_t)rem*nb;
        uint64_t val[8][8]={{0}};
        for (size_t j=0;j<ranks[i];j++) {
            size_t b=off+j;
            if (((desc[b/8]>>(b%8))&1u)==0) continue;
            const uint8_t *col=raw+pos+j*step;
            for (size_t w=0;w<nw;w++) {
                uint64_t carry=0;
                for (unsigned t=0;t<rem;t++) {
                    const uint64_t x=val[t][w],y=load_le64(col+(size_t)t*nb+8*w);
                    const uint64_t s=x^y;
                    val[t][w]=s^carry;
                    carry=(x&y)|(s&carry);
                }
            }
        }
        for (size_t w=0;w<nw;w++) {
            uint64_t carry=0;
            for (unsigned t=0;t<rem;t++) {
                const uint64_t x=acc[i+t][w],y=val[t][w],s=x^y;
                acc[i+t][w]=s^carry;
                carry=(x&y)|(s&carry);
            }
        }
        pos += (size_t)ranks[i]*step;off += ranks[i];
    }
    if (pos!=raw_len || off!=bits) return -4;
    for (unsigned j=0;j<width;j++) {
        unsigned z=0;
        for (unsigned i=0;i<8;i++) z |= (unsigned)((acc[i][j/64]>>(j%64))&1u)<<i;
        out[j]=(uint8_t)z;
    }
    return 0;
}
