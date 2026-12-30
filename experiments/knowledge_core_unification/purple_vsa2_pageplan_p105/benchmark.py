"""Equal exact layout, all-address vs single address service on actual HKB M."""
import json
from time import perf_counter_ns
from statistics import median
import importlib.util
import numpy as np
from ..hkb.bound_world import world
from ..hkb.superposition import Memory,values
from ..hkb.readplan import ReadPlan
from .pageplan import PagePlan

SEEDS=(9791,9793,9803)

def ms(fun,n=12):
    fun()
    t=[]
    for _ in range(n):
        start=perf_counter_ns();fun();t.append((perf_counter_ns()-start)/1e6)
    return median(t)

def main():
    report=[]
    for seed in SEEDS:
        for width,loads in ((256,(4,8,12)),(512,(4,12,24))):
            for n in loads:
                w=world(seed,n)
                memory=Memory.acquire(w.body,("sense",),width=width,seed=seed)
                for page in memory.pages:
                    keys=[s.key for s in page.slots];key=keys[0]
                    start=perf_counter_ns()
                    full=[ReadPlan.compile(memory,k) for k in keys]
                    full_build_ms=(perf_counter_ns()-start)/1e6
                    start=perf_counter_ns()
                    shared=PagePlan.compile(memory,key)
                    shared_build_ms=(perf_counter_ns()-start)/1e6
                    def dense_bulk():
                        assert memory.current() and memory.content_current()
                        return page.unbind(seed)
                    def cached():
                        return {k:p.recover(memory,k)[1] for k,p in zip(keys,full,strict=True)}
                    def factored(solver):
                        status,rows=shared.recover_all(memory,key,solver=solver)
                        assert status=="recovered"
                        return rows
                    expected=dense_bulk()
                    solvers=["numpy"]+(["scipy"] if importlib.util.find_spec("scipy") else [])
                    errors={}
                    for name,v in [("cached",cached())]+[(s,factored(s)) for s in solvers]:
                        errors[name]=max(float(np.max(np.abs(values(val)-values(v[k])))) for k,val in expected.items())
                    assert max(errors.values())<=1e-10
                    row=dict(seed=seed,width=width,slots=len(keys),active_coordinates=shared.n,
                         cache_bytes_all_duals=sum(p.nbytes() for p in full),shared_bytes=shared.nbytes(),
                         single_dual_bytes=full[0].nbytes(),max_error=errors,
                         compile_all_duals_ms=full_build_ms,compile_shared_ms=shared_build_ms,
                         svd_bulk_ms=ms(dense_bulk),cached_bulk_ms=ms(cached),
                         cached_single_ms=ms(lambda:full[0].recover(memory,key)))
                    for s in solvers:
                        row[s+"_bulk_ms"]=ms(lambda:factored(s))
                        row[s+"_single_ms"]=ms(lambda:shared.recover(memory,key,solver=s))
                    report.append(row)
    print(json.dumps(report,indent=2,sort_keys=True))
if __name__=="__main__":main()
