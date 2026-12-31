"""Same HKB memory, same exact query and ranking; optional CPU caches only."""
import json
from dataclasses import replace
from statistics import median
from time import perf_counter_ns
import numpy as np
from ..hkb.bound_world import HOME,FACETS,world,record
from ..hkb.content_bound import bounded_search
from ..hkb.content_scalar import SearchGeometry
from ..hkb.joint import factual
from ..hkb.superposition import Memory,_probe
from ..hkb.sealed_read import SealedMemory
from ..purple_vsa2_factor_search_p107.factor_search import FactorIndex,search

def timed(f):
    t=perf_counter_ns();r=f();return r,(perf_counter_ns()-t)/1e6

def main():
    report=[]
    for seed in (9847,9857):
        for width,n in ((256,192),(512,384)):
            for mode in ("mixed","same_mask"):
                w=world(seed,n)
                if mode=="same_mask":
                    rng=np.random.default_rng(seed+100000)
                    for who in w.states:
                        record(w.body,"obs-"+who,who,{i:tuple(map(float,rng.dirichlet(np.ones(3)))) for i in FACETS[:4]},1)
                m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
                seal=SealedMemory(m)
                scalar,st=timed(lambda:SearchGeometry(seal))
                factor,ft=timed(lambda:FactorIndex.compile(seal))
                times=[[],[],[]];pages=[0,0,0]
                for page in [m.pages[k] for k in (0,len(m.pages)//2)]:
                    cue=factual(w.body,_probe(page.slots[0].key)).paired
                    for k in (1,4):
                        args=(seal,HOME,"sense","agent","patient",cue)
                        args_f=(seal,factor,HOME,"sense","agent","patient",cue)
                        methods=(lambda:bounded_search(*args,top_k=k),
                                 lambda:bounded_search(*args,top_k=k,geometry=scalar),
                                 lambda:search(*args_f,top_k=k,solver="scipy"))
                        out=[None]*3
                        for i in (0,1,2) if k==1 else (2,1,0):
                            r,t=timed(methods[i]);out[i]=r.result;times[i].append(t);pages[i]+=r.result.decoded_pages
                        assert all(replace(x,decoded_pages=out[0].decoded_pages)==out[0] for x in out)
                report.append(dict(seed=seed,width=width,mode=mode,n=n,queries=len(times[0]),
                    scalar_compile_ms=st,factor_compile_ms=ft,scalar_numeric_layout_bytes=8*len(scalar._bounds)+sum(len(x) for x in scalar._layouts),
                    factor_bytes=factor.nbytes(),median_ms=[median(x) for x in times],svd_pages=pages,parity=True))
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=="__main__":main()
