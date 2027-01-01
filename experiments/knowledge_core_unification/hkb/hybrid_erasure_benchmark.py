"""Matched-page erasure, burst and corruption evidence on actual typed HKB source."""
from collections import Counter
from pathlib import Path
from time import perf_counter
import json
import numpy as np
from .body import KnowledgeBody
from .bound_world import world,record,read_packet,HOME
from .contract import Query
from .joint import factual
from .lattice import Field
from .superposition import Slot,address,_probe,values,TOL
from .hybrid_erasure_codec import Config,PageSeal,NAMES,HYBRID,INTERLEAVED,PARITY,direct_positions,physical_order,decode_page,encode_page

SEEDS=(20707,20719,20731)
LOADS=(6,12,15)


def make(seed,n):
    w=world(seed,n)
    slots=[];truth={}
    for who in sorted(w.queries):
        k=address(Query.parse(w.queries[who]));f=factual(w.body,_probe(k));slot=Slot.from_facts(k,f)
        slots.append(slot);truth[k]=f.paired
    return w.body,tuple(slots),truth


def _scenarios(width,n,seed):
    rng=np.random.default_rng(seed+width*7+n)
    yield 'clean',0,(),None
    for eighths in (1,2,3,4):
        k=width*eighths//8
        for trial in range(4):
            yield 'random',eighths,tuple(sorted(map(int,rng.choice(width,k,replace=False)))),None
        for start in (0,width//4,width//2,width-k//2):
            yield 'burst',eighths,tuple(sorted((start+i)%width for i in range(k))),None
    for r in (1,4,n//2,n):
        yield 'prefix-anchor',r,tuple(range(r)),None
    stripe=direct_positions(Config(width,seed,INTERLEAVED,width//3-n),n)
    for r in (1,4,n//2,n):
        yield 'stripe-anchor',r,tuple(map(int,stripe[:r])),None
    yield 'ordinal-prefix',width//3,tuple(range(width//3)),None
    yield 'unmarked',1,(),0
    yield 'unmarked',2,(),width-1
    lost=tuple(sorted(map(int,rng.choice(width,width//8,replace=False))))
    survive=[i for i in range(width) if i not in lost]
    yield 'mixed-corruption',1,lost,survive[0]
    yield 'mixed-corruption',2,lost,survive[-1]
    yield 'alternate-codeword',1,(),None
    yield 'alternate-codeword',2,lost,None


def alt_truth(slots,truth):
    changed=dict(truth);s=slots[0];rows=list(changed[s.key].rows);i,level,p=rows[0];rows[0]=(i,(level+1)%64,p);changed[s.key]=Field(tuple(rows));return changed


def _error(slots,decoded,truth):
    if decoded is None:return None
    if set(decoded)!=set(truth) or any(decoded[s.key].mask!=truth[s.key].mask for s in slots):return float('inf')
    return max(float(np.max(np.abs(values(decoded[s.key])-values(truth[s.key])))) for s in slots)


def panel(seed,load,width):
    body,slots,truth=make(seed,load);n=sum(s.mask.bit_count() for s in slots)
    output={};scenarios=list(_scenarios(width,n,seed))
    for mode,name in NAMES.items():
        t=perf_counter()
        try:seal,signal=PageSeal.capture(body,slots,width,seed,mode)
        except ValueError as e:
            output[name]={'acquisition_refused':str(e)};continue
        acquisition=(perf_counter()-t)*1e3;rows=[];alt=encode_page(slots,seal.config,alt_truth(slots,truth))
        for kind,count,erasures,corrupt in scenarios:
            damaged=alt.copy() if kind=='alternate-codeword' else signal.copy()
            damaged[list(erasures)]=np.nan
            if corrupt is not None:damaged[corrupt]+=.125
            t=perf_counter();geo=decode_page(slots,seal.config,damaged);gt=(perf_counter()-t)*1e3
            t=perf_counter();status,found=seal.recover(damaged);at=(perf_counter()-t)*1e3
            ge=_error(slots,geo,truth);ae=_error(slots,found,truth)
            rows.append(dict(kind=kind,level=count,erasures=len(erasures),geometry_error=ge,admitted_error=ae,status=status,geometry_ms=gt,admission_ms=at))
        output[name]=dict(allocation=seal.allocation(),acquire_ms=acquisition,rows=rows)
    return dict(seed=seed,load=load,facets=n,width=width,codecs=output)


def main():
    results=[];p=Path(__file__).with_name('hybrid_erasure_results.json')
    for width in (256,512):
        for load in LOADS:
            for seed in SEEDS:
                r=panel(seed,load,width);results.append(r);p.write_text(json.dumps(results,indent=2,allow_nan=False)+'\n')
                print(width,load,seed,[(m,sum(x['status']=='recovered' for x in d.get('rows',[])),d.get('acquisition_refused')) for m,d in r['codecs'].items()],flush=True)

if __name__=='__main__':main()
