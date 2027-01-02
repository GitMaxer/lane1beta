"""Synthetic controlled role combinations and independent exact comparator."""
import numpy as np
from ziwago.memory.native_knowledge_core import Event,HarmonicCode,Layout,NativeKnowledgeCore

def combination_bank(seed=8271,n=4,zones=4,width=256,bank_type=NativeKnowledgeCore):
    rng=np.random.default_rng(seed);lay=Layout(width=width);b=bank_type(zones,lay,capacity=n**3,seed=seed)
    bases=[[HarmonicCode.from_fields(lay,[rng.normal(size=d) for d in lay.roles]).fields[i] for _ in range(n)] for i in range(3)]
    codes={};k=0
    for i in range(n):
        for j in range(n):
            for h in range(n):
                c=HarmonicCode(lay,(bases[0][i],bases[1][j],bases[2][h]));key=f'comb-{i:02}-{j:02}-{h:02}'
                z=k%zones;a=b.plan(c,[float(x==z) for x in range(zones)],[0.]*zones,[.5]*4,1,adaptive=False)
                assert b.acquire(key,c,a,Event(c.fingerprint,k+1,z,1,1,.95,True));codes[i,j,h]=c;k+=1
    return b,codes,rng


def full_clauses(s,clauses):
    return tuple(s.read(c.code,c.activation,active=c.active,threshold=c.threshold,limit=c.limit,zones=c.zones,
                        chart=c.chart,delta=c.delta,phase_roles=c.phase_roles) for c in clauses)


def compare(s,result,full):
    exact=s.intersection(*full)
    if tuple(result.confirmed_sources)!=exact.sources:raise AssertionError('intersection source mismatch')
    maps=[{h.source:h for h in r.hits} for r in full]
    for h in result.candidates:
        for i,v in enumerate(h.evidence):
            a=maps[i][h.source]
            if (v.source,v.fields,v.interactions,v.score,v.zap_weight)!=(a.source,a.fields,a.interactions,a.score,a.zap_weight):
                raise AssertionError('restricted evidence differs from exact full clause')
    return exact


