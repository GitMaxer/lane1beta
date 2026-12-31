"""Measured exact search, metadata bound, optional scalar heap vs cached flat.
Synthetic source-qualified observations. No general speed or semantics claim.
"""
from __future__ import annotations
import argparse,json
from dataclasses import replace
from pathlib import Path
from time import perf_counter_ns
import numpy as np
from .bound_world import world,record,HOME
from .content_search import search,distance
from .content_bound import bounded_search
from .content_scalar import SearchGeometry
from .sealed_read import SealedMemory
from .superposition import Memory,_probe
from .joint import factual
from .lattice import Field

def elapsed(f):
    t=perf_counter_ns();r=f();return r,(perf_counter_ns()-t)/1e6

def run(n,dense,seed):
    w=world(seed,n)
    if dense:
        rng=np.random.default_rng(seed+81)
        for who in w.states:
            state={i:tuple(map(float,rng.dirichlet(np.ones(3)))) for i in (8,9,17,27)}
            record(w.body,"obs-"+who,who,state,1)
    m=Memory.acquire(w.body,("sense",),seed=seed)
    seal,tseal=elapsed(lambda:SealedMemory(m));geometry,tgeo=elapsed(lambda:SearchGeometry(seal))
    keys=sorted(s.key for p in m.pages for s in p.slots)
    table={k:factual(w.body,_probe(k)).paired for k in keys}
    rng=np.random.default_rng(seed+97);cues=[]
    for i in sorted({0,len(keys)//2,len(keys)-1}):
        f=table[keys[i]];cues.extend([f,Field(tuple((j,lev,tuple(.9*np.array(p)+.1/3)) for j,lev,p in f.rows))])
    rows=[]
    for i,cue in enumerate(cues):
        args=(HOME,"sense","agent","patient",cue)
        methods=[lambda:search(m,*args),lambda:bounded_search(seal,*args),
                 lambda:bounded_search(seal,*args,geometry=geometry)]
        times={};results={}
        for j in np.roll(np.arange(3),i%3):
            results[int(j)],times[int(j)]=elapsed(methods[int(j)])
        baseline,meta,scalar=results[0],results[1],results[2]
        for x in (meta,scalar):assert replace(x.result,decoded_pages=baseline.decoded_pages)==baseline
        def flat():
            hits=[]
            for key,field in table.items():
                score,coverage,_=distance(cue,field)
                if coverage>=.5 and score is not None:hits.append((score,-coverage,key))
            return sorted(hits)[:4]
        f,ft=elapsed(flat)
        assert [x.address for x in baseline.hits]==[x[2] for x in f]
        np.testing.assert_allclose([x.distance for x in baseline.hits],[x[0] for x in f],atol=1e-10,rtol=0)
        rows.append(dict(exact=True,baseline_ms=times[0],meta_ms=times[1],scalar_ms=times[2],flat_cached_ms=ft,
                         decoded_baseline=baseline.decoded_pages,decoded_meta=meta.result.decoded_pages,
                         decoded_scalar=scalar.result.decoded_pages,scalar_error=scalar.dual_error_max,
                         scalar_bound_pages=scalar.dual_pages,scalar_pruned=scalar.dual_pruned))
    return dict(seed=seed,n=n,dense=dense,pages=len(m.pages),seal_ms=tseal,geometry_ms=tgeo,
                scalar_metadata_bytes=8*len(geometry._bounds),rows=rows)

def main():
    p=argparse.ArgumentParser();p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    rows=[]
    for n in (192,768):
        for dense in (False,True):
            rows.append(run(n,dense,9719));print(n,dense,"PASS",flush=True)
    a.out.write_text(json.dumps(dict(rows=rows,numpy=np.__version__,native_activation=False),sort_keys=True,indent=2)+"\n")
if __name__=="__main__":main()
