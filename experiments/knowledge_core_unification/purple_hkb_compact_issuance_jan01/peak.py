"""Traced peak allocations (Python allocator, not RSS) and rollback wire."""
from dataclasses import replace
from time import perf_counter
import tracemalloc,json
from ..hkb.bound_world import world,report
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_delta_issuance_jan01.issuance import Gate as Old,Write,Revoke
from ..purple_hkb_delta_issuance_jan01 import directory as od
from .issuance import Gate as New
from . import directory as nd
from .accounting import sizes,wire,pending_wire
from ..purple_hkb_delta_issuance_jan01.inventory import validate_atlas_inventory
from .incidence import compact_inventory
def measure(fn):
    baseline=tracemalloc.get_traced_memory()[0];tracemalloc.reset_peak()
    result=fn();end,peak=tracemalloc.get_traced_memory()
    return result,dict(peak_additional=peak-baseline,retained_delta=end-baseline)
def run(kind,seed=269601,n=512):
    w=world(seed,n)
    m=HybridMemory.acquire(w.body,("sense",),width=512,seed=seed)
    cls=Old if kind=="old" else New
    tracemalloc.start()
    inventory,inv=measure(lambda:(validate_atlas_inventory if kind=="old" else compact_inventory)(w.body))
    del inventory
    g,boot=measure(lambda:cls(m,w.body))
    results=dict(kind=kind,inventory=inv,boot=boot,steps=[],rollback=[])
    names=[f"held-{i}" for i in range(3,27)]
    ops=[Write(report("obs-"+who,g,who,w.states[f"held-{(i+29)%n}"],revision=1),0) for i,who in enumerate(names) for g in ("red","blue")]
    before=wire(g)
    def rollback():
        prior=g.issued
        plan=g.prepare(prior,ops[:-1]+[replace(ops[-1],expected_prior=99)])
        try:g.commit(plan);raise AssertionError("partial commit accepted")
        except ValueError:pass
        assert prior.current()
    _,roll=measure(rollback);after=wire(g)
    assert before==after
    results["rollback"].append(dict(trace=roll,wire_before=before,wire_after=after))
    for label,op in [
        ("wide 48-source revise",ops),
        ("wide 48-source revoke",None),
    ]:
        if op is None:op=[Revoke(_receipt(w.body._active["obs-"+who+"."+grp][0])) for who in names for grp in ("red","blue")]
        delta,commit=measure(lambda:g.commit(g.prepare(g.issued,op)))
        candidate,refresh=measure(lambda:g.issued.memory.refresh())
        pending=pending_wire(g,candidate)
        result,issue=measure(lambda:g.issue(candidate,delta))
        assert result.current()
        root=(od.seal(result.root) if kind=="old" else nd.seal(result.root))
        results["steps"].append(dict(label=label,commit=commit,refresh=refresh,issue=issue,pending_wire=pending,root=root))
        del result,delta,candidate
    tracemalloc.stop();return results
if __name__=="__main__":
    a,b=run("old"),run("new")
    assert [s["root"] for s in a["steps"]]==[s["root"] for s in b["steps"]]
    print(json.dumps([a,b],indent=2))
