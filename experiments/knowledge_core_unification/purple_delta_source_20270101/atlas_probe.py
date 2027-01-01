"""Actual KnowledgeBody/Atlas source receipt adapter, synthetic bound_world only."""
from dataclasses import dataclass
import json,time
from .source import Source
from .memory import Memory,Pair
from ..purple_tiered_memory_20270101.tiered import digest
from ..purple_tt_consolidation_20270101.carrier import equivalent
from ..hkb.bound_world import world,report,read_packet
from ..hkb.superposition import Memory as HKB, _probe
from ..hkb.joint import factual

@dataclass
class Owner:
    w:object
    memory:object
    index:dict
    def probe(self,who):
        # Bound-world known ordered relation, no missing-label reconstruction.
        return ("lab","north",7,"sense","agent",who,"patient")

def map_receipt(owner,tile,who,receipt,*,revoke=False,revision=None):
    if revoke:
        values={i:(*p,level/63) for i,level,p in owner.fields_before}
        return [((tile,owner.index[who],i,0),receipt[2],revision,None,digest(("revoke",receipt))) for i in values]
    pin,row=owner.w.body._active[receipt[0]]
    assert row.source==receipt[0] and row.revision==receipt[1] and row.group==receipt[2]
    levels=dict(row.after_levels)
    return [((tile,owner.index[who],i,0),row.group,row.revision,(*p,levels[i]/63),digest(receipt))
            for i,p in row.after]

def score(pair,owners):
    keys=[];truth=[]
    for tile,owner in enumerate(owners):
        for who,index in owner.index.items():
            f=factual(owner.w.body,_probe(owner.probe(who))).paired
            by={i:(*p,level/63) for i,level,p in f.rows}
            for facet,v in by.items():
                keys.append((tile,index,facet,0));truth.append(v)
            # HKB page recovery independent check on its own authoritative slots
            if by:
                status,read=owner.memory.recover(owner.probe(who))
                assert status=="recovered"
                reconstructed={i:(*p,level/63) for i,level,p in read.rows}
                assert set(by)==set(reconstructed)
                assert all(equivalent(v,reconstructed[i]) for i,v in by.items())
    readings=pair.memory.read_many(keys,pair.source)
    assert all(s=="observed" and equivalent(v,t) for (s,v),t in zip(readings,truth,strict=True))
    return len(keys)

def run():
    owners=[];events=[]
    for tile,seed in enumerate(range(264100,264124)):
        w=world(seed,reserved=("novel",))
        m=HKB.acquire(w.body,("sense",),width=256,seed=seed)
        owner=Owner(w,m,{who:i for i,who in enumerate(sorted(w.states))}|{"novel":12})
        owners.append(owner)
        for who,receipts in w.receipts.items():
            for receipt in receipts:events.extend(map_receipt(owner,tile,who,receipt))
    source=Source.create("bound-world-import",depth=5,shard_cap=64)
    source,_=source.observe(events,source.head)
    pair=Pair(source,Memory.build(source,(13,64,1,4),record_cap=64,overlay_cap=4,strategy="tt"))
    initial=score(pair,owners)
    owner=owners[3];who=next(iter(owner.w.states)); tile=3
    facets=owner.w.states[who]
    owner.fields_before=factual(owner.w.body,_probe(owner.probe(who))).paired.rows
    newstate={k:(.2,.3,.5) for k in facets}
    chosen=[(tile,owner.index[who],i,0) for i in facets]
    results=[]
    def step(events,label,expected):
        nonlocal pair
        prior=pair;begin=time.perf_counter();pair,metrics=pair.transact(events,pair.source.head)
        elapsed=(time.perf_counter()-begin)*1000
        owner.memory=owner.memory.refresh()
        assert prior.memory.read_many(chosen,pair.source)[0][0]=="stale"
        correct=score(pair,owners)
        statuses=[s for s,v in pair.memory.read_many(expected[0],pair.source)]
        assert all(s==expected[1] for s in statuses)
        assert all(prior.memory.tile(i) is pair.memory.tile(i) and prior.source.tile(i) is pair.source.tile(i)
                   for i in range(len(owners)) if i!=tile)
        results.append(dict(label=label,correct=correct,expected_status=expected[1],all_target_statuses=statuses,
                            changed_only=[tile],local_ms=elapsed,**metrics))
    receipts=[]
    for g in ("red","blue"):
        ch=owner.w.body.write(report("obs-"+who,g,who,newstate,revision=1),expected_prior=0)
        receipts.append(ch.receipt)
        step(map_receipt(owner,tile,who,ch.receipt),"actual-correction-"+g,(chosen,"uncertain" if g=="red" else "observed"))
    owner.fields_before=factual(owner.w.body,_probe(owner.probe(who))).paired.rows
    for g,receipt in zip(("red","blue"),receipts,strict=True):
        owner.w.body.revoke(receipt)
        step(map_receipt(owner,tile,who,receipt,revoke=True,revision=2),"actual-revoke-"+g,
             (chosen,"uncertain" if g=="red" else "revoked"))
    fresh="novel";newkeys=[(tile,owner.index[fresh],i,0) for i in facets]
    for g in ("red","blue"):
        ch=owner.w.body.write(report("obs-"+fresh,g,fresh,newstate,revision=0))
        step(map_receipt(owner,tile,fresh,ch.receipt),"actual-acquire-"+g,
             (newkeys,"uncertain" if g=="red" else "observed"))
    return dict(initial=initial,n_owners=len(owners),source=pair.source.stats(),final=score(pair,owners),results=results)
if __name__=="__main__":
    print(json.dumps(run(),indent=2,default=lambda x:x.item()))
