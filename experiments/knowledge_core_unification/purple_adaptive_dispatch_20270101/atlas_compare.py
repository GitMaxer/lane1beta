"""Actual KnowledgeBody/Atlas receipt adapter, verify exact bulk/delta equivalence."""
import json
from .bulk import transact
from ..purple_delta_source_20270101.atlas_probe import Owner,map_receipt,score
from ..purple_delta_source_20270101.source import Source
from ..purple_delta_source_20270101.memory import Pair,Memory
from ..hkb.bound_world import world,report
from ..hkb.superposition import Memory as HKB,_probe
from ..hkb.joint import factual

def run():
    owners=[];events=[]
    for tile,seed in enumerate(range(265310,265334)):
        w=world(seed,reserved=("novel",))
        m=HKB.acquire(w.body,("sense",),width=256,seed=seed)
        owner=Owner(w,m,{who:i for i,who in enumerate(sorted(w.states))}|{"novel":12})
        owners.append(owner)
        for who,receipts in w.receipts.items():
            for receipt in receipts:events.extend(map_receipt(owner,tile,who,receipt))
    source=Source.create("bound-world-bulk",depth=5,shard_cap=64)
    source,_=source.observe(events,source.head)
    pair=Pair(source,Memory.build(source,(13,64,1,4),record_cap=64,overlay_cap=4,strategy="tt"))
    initial=score(pair,owners)
    owner=owners[4];who=next(iter(owner.w.states));tile=4
    facets=owner.w.states[who];newstate={k:(.2,.3,.5) for k in facets}
    chosen=[(tile,owner.index[who],i,0) for i in facets]
    results=[]
    def step(events,label,keys,status):
        nonlocal pair
        a,md=pair.transact(events,pair.source.head)
        b,mb=transact(pair,events,pair.source.head)
        assert a.source.head==b.source.head and a.memory.seal==b.memory.seal
        owner.memory=owner.memory.refresh()
        results.append(dict(label=label,correct=score(b,owners),same_source=True,same_memory=True,
                            target=b.memory.read_many(keys,b.source),delta_hashes=md["source_receipt_hashes"]+md["mmetrics"]["source_receipt_hashes_for_m"],
                            bulk_hashes=mb["source_receipt_hashes"]+mb["mmetrics"]["source_receipt_hashes_for_m"]))
        assert all(st==status for st,v in results[-1]["target"])
        pair=b
    receipts=[]
    for g in ("red","blue"):
        ch=owner.w.body.write(report("obs-"+who,g,who,newstate,revision=1),expected_prior=0)
        receipts.append(ch.receipt)
        step(map_receipt(owner,tile,who,ch.receipt),"actual-correction-"+g,chosen,"uncertain" if g=="red" else "observed")
    owner.fields_before=factual(owner.w.body,_probe(owner.probe(who))).paired.rows
    for g,receipt in zip(("red","blue"),receipts,strict=True):
        owner.w.body.revoke(receipt)
        step(map_receipt(owner,tile,who,receipt,revoke=True,revision=2),"actual-revoke-"+g,chosen,"uncertain" if g=="red" else "revoked")
    fresh="novel";keys=[(tile,owner.index[fresh],i,0) for i in facets]
    for g in ("red","blue"):
        ch=owner.w.body.write(report("obs-"+fresh,g,fresh,newstate,revision=0))
        step(map_receipt(owner,tile,fresh,ch.receipt),"actual-acquire-"+g,keys,"uncertain" if g=="red" else "observed")
    return dict(initial=initial,n_owners=len(owners),final=score(pair,owners),steps=results)
if __name__=="__main__":
    print(json.dumps(run(),indent=2,default=lambda x:x.item()))
