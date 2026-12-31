"""Dense mask and ordinary mixed-mask actual HKB page search workloads."""
from dataclasses import replace
from statistics import median
from time import perf_counter_ns
import importlib.util
import json
import numpy as np
from ..hkb.bound_world import HOME,FACETS,world,record
from ..hkb.content_bound import bounded_search
from ..hkb.joint import factual
from ..hkb.superposition import Memory,_probe
from ..hkb.sealed_read import SealedMemory
from .factor_search import FactorIndex,search,score_error


def run():
    report=[]
    for seed in (9841,9851,9863):
        for width,n in ((256,192),(512,384)):
            for mode in ("mixed","same_mask"):
                w=world(seed,n)
                if mode=="same_mask":
                    rng=np.random.default_rng(seed+100000)
                    for who in w.states:
                        state={i:tuple(map(float,rng.dirichlet(np.ones(3)))) for i in FACETS[:4]}
                        record(w.body,"obs-"+who,who,state,1)
                m=Memory.acquire(w.body,("sense",),width=width,seed=seed)
                seal=SealedMemory(m)
                start=perf_counter_ns();idx=FactorIndex.compile(seal)
                compile_ms=(perf_counter_ns()-start)/1e6
                solver="scipy" if importlib.util.find_spec("scipy") else "numpy"
                rtimes=[];ftimes=[];base_d=[];new_d=[];factored=[];screened=[]
                for page in [m.pages[k] for k in (0,len(m.pages)//3,len(m.pages)*2//3,-1)]:
                    k=page.slots[0].key
                    cue=factual(w.body,_probe(k)).paired
                    for top in (1,4):
                        args=(seal,HOME,"sense","agent","patient",cue)
                        args_f=(seal,idx,HOME,"sense","agent","patient",cue)
                        start=perf_counter_ns();ref=bounded_search(*args,top_k=top);rtimes.append((perf_counter_ns()-start)/1e6)
                        start=perf_counter_ns();out=search(*args_f,top_k=top,solver=solver);ftimes.append((perf_counter_ns()-start)/1e6)
                        assert replace(out.result,decoded_pages=ref.result.decoded_pages)==ref.result
                        base_d.append(ref.result.decoded_pages);new_d.append(out.result.decoded_pages)
                        factored.append(out.factor_pages);screened.append(out.geometry_pruned)
                report.append(dict(seed=seed,width=width,n=n,mode=mode,solver=solver,queries=len(rtimes),
                                   pages=len(m.pages),error_bound=score_error(width),plan_bytes=idx.nbytes(),
                                   compile_ms=compile_ms,base_median_ms=median(rtimes),factor_median_ms=median(ftimes),
                                   base_exact_pages=sum(base_d),factor_exact_pages=sum(new_d),
                                   factor_read_pages=sum(factored),geometry_pruned=sum(screened),parity=True))
    print(json.dumps(report,indent=2,sort_keys=True))

if __name__=="__main__":run()
