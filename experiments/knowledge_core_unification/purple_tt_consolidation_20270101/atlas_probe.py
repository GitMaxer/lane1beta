"""Existing bound_world through genuine HKB/Atlas source path (still synthetic)."""
import json
from .carrier import Snapshot, equivalent
from experiments.knowledge_core_unification.hkb.bound_world import world
from experiments.knowledge_core_unification.hkb.superposition import Memory,_probe
from experiments.knowledge_core_unification.hkb.joint import factual

def run(seed):
    w=world(seed,n=12)
    m=Memory.acquire(w.body,("sense",),width=256,seed=seed)
    slots=[s for p in m.pages for s in p.slots]
    # Preserve scope, context, time, predicate, role and target-role as the
    # context-axis key. Subject and facet have separate axes.
    axes=tuple(tuple(sorted(x)) for x in (
        {s.key[:5]+(s.key[6],) for s in slots},
        {s.key[5] for s in slots}))
    records={}
    support=0
    for slot in slots:
        a=axes[0].index(slot.key[:5]+(slot.key[6],))
        b=axes[1].index(slot.key[5])
        f=factual(w.body,_probe(slot.key)).paired
        status,recovered=m.recover(slot.key)
        assert status=="recovered"
        raw={i: (*weights,level/63) for i,level,weights in f.rows}
        recovered_rows={i: (*weights,level/63) for i,level,weights in recovered.rows}
        assert set(raw)==set(recovered_rows)
        assert all(equivalent(v,recovered_rows[i]) for i,v in raw.items())
        support+=len(raw)
        for i,v in raw.items():
            records[a,b,i]=(slot.proof,v)
    shape=(len(axes[0]),len(axes[1]),64,4)
    results=[]
    facets=tuple(sorted({key[2] for key in records}))
    for mode in ("full","active_facets"):
        candidate=records if mode=="full" else {(a,b,facets.index(i)):v for (a,b,i),v in records.items()}
        dims=shape if mode=="full" else (*shape[:2],len(facets),4)
        for r in (4,8,16,32):
            for budget in (m.allocation()["payload"],1<<17):
                memory=Snapshot.build(dims,candidate,rank_cap=r,byte_cap=budget)
                results.append({"mode":mode,"rank_cap":r,"byte_cap":budget,"admitted":memory is not None,
                                "payload":memory.sizes()["cores"] if memory else None,
                                "correct":sum(st=="observed" and equivalent(v,t)
                                 for (st,v),(_,t) in zip(memory.read_many(((key,p) for key,(p,v) in candidate.items()),0),
                                                          candidate.values(),strict=True)) if memory else 0})
    return {"seed":seed,"slots":len(slots),"observed_facets":support,"shape":shape,
            "axis_catalogue_bytes":len(json.dumps(axes,separators=(",",":")).encode()),
            "active_facets":facets,"hkb":m.allocation(),"hkb_correct":support,"tt_trials":results}

if __name__=="__main__":
    print(json.dumps([run(s) for s in (261101,261103,261107,261109)],indent=2))
