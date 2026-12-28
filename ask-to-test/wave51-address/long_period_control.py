"""Research-only position binder: fixed disjoint cycles of 17,19,23,5.
No target label, learned weights, RNG, extra physical presentations, or source edits.
Distinct position transforms do not prove collision-free bipolar outputs.
"""
import math
CYCLES=(17,19,23,5)
def position_mapping(pos):
    mapping=[]
    start=0
    for n in CYCLES:
        mapping.extend(start+(j+pos)%n for j in range(n))
        start+=n
    return tuple(mapping)

def bind_request_long_period(vectors):
    if not 1<=len(vectors)<=128:
        raise ValueError("Invalid request address length")
    code=[1.]*64
    for pos,v in enumerate(vectors):
        if len(v)!=64 or not all(math.isfinite(x) for x in v) or not any(x!=0 for x in v):
            raise ValueError("Expected finite nonzero 64-D native token")
        for j,k in enumerate(position_mapping(pos)):
            code[k]*=1. if v[j]>=0 else -1.
    return [x/8. for x in code]

if __name__=="__main__":
    assert math.lcm(*CYCLES)==37145
    assert len({position_mapping(p) for p in range(128)})==128
    assert all(sorted(position_mapping(p))==list(range(64)) for p in range(128))
    assert position_mapping(37145)==position_mapping(0)
    print("Distinct position transforms:128/128; full transform period:37145")
