"""Full rebuild vs incremental source/M: same synthetic receipts, payload, control policy."""
import json,time,sys
from dataclasses import fields,is_dataclass
from collections import Counter
from collections.abc import Mapping
from types import MappingProxyType
import numpy as np
from .source import Source
from .persistent import leaves
from .memory import Memory,Pair
from ..purple_tiered_memory_20270101.tiered import Ledger,Memory as FullMemory
from ..purple_tt_consolidation_20270101.carrier import equivalent

SHAPE=(2,4,8,4)
TILES=32
SEEDS=(263101,263103,263107,263109)
def fixture(seed):
    rng=np.random.default_rng(seed)
    rec={};unknown={}
    for t in range(TILES):
        a,b,c=rng.integers(1,7,2),rng.integers(1,7,4),rng.integers(1,7,8)
        for i,j,k in np.ndindex(SHAPE[:-1]):
            kind=t%4
            if kind==0:v=(.25,.25,.5,20/63)
            elif kind==1 or (kind==3 and i==0):
                p=int(a[i])*int(b[j])*int(c[k])/1000
                v=(.2+p,.3-p/2,.5-p/2,17/63)
            else:v=(*rng.dirichlet(np.ones(3)),int(rng.integers(64))/63)
            (rec if i==0 or j<2 else unknown)[t,i,j,k]=tuple(map(float,v))
    return rec,unknown

def retained_size(x):
    """Approximate CPython retained heap, deduplicate object identity."""
    seen=set()
    def sz(v):
        if id(v) in seen:return 0
        seen.add(id(v));s=sys.getsizeof(v)
        if isinstance(v,np.ndarray):
            return s+(sz(v.base) if v.base is not None else 0)
        if isinstance(v,MappingProxyType):
            # MappingProxyType hides underlying dict object overhead; approximate.
            return s+sys.getsizeof(dict(v))+sum(sz(k)+sz(a) for k,a in v.items())
        if isinstance(v,Mapping):return s+sum(sz(k)+sz(a) for k,a in v.items())
        if isinstance(v,(tuple,list,set,frozenset)):return s+sum(sz(a) for a in v)
        if is_dataclass(v):return s+sz(v.__dict__)
        return s
    return sz(x)

def check(full,mf,pair,expected,not_observed,unknown):
    keys=tuple(expected)+tuple(not_observed)+tuple(unknown)
    truth=tuple(expected.values())
    start=time.perf_counter();a=mf.read_many(keys,full);fa=(time.perf_counter()-start)*1000
    start=time.perf_counter();b=pair.memory.read_many(keys,pair.source);db=(time.perf_counter()-start)*1000
    n=len(expected)
    assert all(sa==sb=="observed" and equivalent(va,truth[i]) and equivalent(vb,truth[i])
               for i,((sa,va),(sb,vb)) in enumerate(zip(a[:n],b[:n],strict=True)))
    assert all(a[n+i][0]==b[n+i][0]==s for i,s in enumerate(not_observed.values()))
    assert all(sa==sb=="unknown" for (sa,va),(sb,vb) in zip(a[n+len(not_observed):],b[n+len(not_observed):],strict=True))
    return dict(correct=n,not_observed=len(not_observed),unknown=len(unknown),full_read_ms=fa,delta_read_ms=db)

def source_pins(source):
    return {k:(st,p) for _,shard in leaves(source.root,source.depth) for k,(st,p,f) in shard.pin_view.items()}

def run(seed):
    facts,unknown=fixture(seed);truth=dict(facts);unobserved={}
    initial=[(k,g,0,v) for k,v in facts.items() for g in ("shared","local-"+str(k[0]))]
    start=time.perf_counter(); full=Ledger.create("lab").observe(initial)
    mf=FullMemory.build(full,SHAPE,record_cap=64,overlay_cap=4,tile_cap=TILES,strategy="tt")
    full_init=(time.perf_counter()-start)*1000
    start=time.perf_counter();src=Source.create("lab",depth=6,shard_cap=64)
    src,_=src.observe(initial,src.head);pair=Pair(src,Memory.build(src,SHAPE,record_cap=64,overlay_cap=4,strategy="tt"))
    delta_init=(time.perf_counter()-start)*1000
    assert {k:(st,p) for k,(st,p,v) in full.resolved().items()}==source_pins(pair.source)
    initial_check=check(full,mf,pair,truth,unobserved,unknown)
    initial_stats=dict(full_retained_est=retained_size((full,mf)),delta_retained_est=retained_size(pair),
                       source=pair.source.stats(),memory=pair.memory.stats())
    events=[]
    protected_count=0
    def step(changes=None,group=None):
        nonlocal full,mf,pair,protected_count
        keys_changed=tuple(k for k,g,r,v in changes) if changes else ()
        old_pair=pair
        old_m_tiles=dict(mf.tiles)
        start=time.perf_counter()
        if group is not None:
            e=[(r.key,group,r.revision+1,None) for r in full.receipts if r.group==group and r.value is not None]
        else:e=changes
        nf=full.observe(e);newmf,_=mf.refresh(nf)
        fm=(time.perf_counter()-start)*1000
        full_hashes=len(nf.receipts)+sum(1 for r in nf.receipts if r.value is not None and nf.resolved()[r.key][0]=="observed")
        start=time.perf_counter()
        if group is not None:new,counts=pair.revoke_group(group,pair.source.head)
        else:new,counts=pair.transact(changes,pair.source.head)
        dm=(time.perf_counter()-start)*1000
        actual=set(new.source.touched)
        assert tuple(sorted(actual))==tuple(sorted({k[0] for k,g,r,v in e}))
        assert all(old_pair.source.tile(i) is new.source.tile(i) and old_pair.memory.tile(i) is new.memory.tile(i)
                   for i in range(TILES) if i not in actual)
        assert old_pair.memory.read_many([next(iter(facts))],new.source)[0][0]=="stale"
        # Independent transaction truth: no prediction promotion, use expected source events.
        decoded=check(nf,newmf,new,truth,unobserved,unknown)
        assert {k:(st,p) for k,(st,p,v) in nf.resolved().items()}==source_pins(new.source)
        unaffected=set(truth)-{k for k,g,r,v in e}
        protected_count+=len(unaffected)
        events.append(dict(epoch=nf.epoch,label=("revoke:"+group if group else "local"),touched=len(actual),
                           unaffected_protected=len(unaffected),full_ms=fm,delta_ms=dm,
                           full_receipts=len(nf.receipts),full_receipt_hashes=full_hashes,
                           full_target_records=sum(st=="observed" for st,p,v in nf.resolved().values()),
                           full_tiles_visited=TILES,
                           full_reverse_scan=len(full.receipts) if group else 0,
                           unchanged_tile_pairs=TILES-len(actual),**counts,**decoded))
        full,mf,pair=nf,newmf,new
    # 5 corrections on one tile; one source then second source, each independent epoch.
    changed_keys=[k for k in facts if k[0]==5][:6]
    for j,k in enumerate(changed_keys):
        v=(.3,.25,.45,(10+j)/63)
        truth.pop(k);unobserved[k]="uncertain"
        step([(k,"shared",1,v)])
        del unobserved[k];truth[k]=v
        step([(k,"local-5",1,v)])
    # New held-out coordinates on tile 5.
    for k in [k for k in unknown if k[0]==5][:3]:
        v=unknown.pop(k);truth[k]=v
        step([(k,g,0,v) for g in ("shared","local-5")])
    # Narrow group revocation across a single tile (expected exactly 48 losses).
    for k in tuple(truth):
        if k[0]==9:truth.pop(k);unobserved[k]="uncertain"
    step(group="local-9")
    # Wide group revocation must touch all 32; previously uncertain tile now revoked.
    for k in tuple(truth):truth.pop(k);unobserved[k]="uncertain"
    for k in tuple(unobserved):
        if k[0]==9:unobserved[k]="revoked"
    step(group="shared")
    return dict(seed=seed,n=len(facts),heldout=512,full_init_ms=full_init,delta_init_ms=delta_init,
                initial=initial_check,initial_stats=initial_stats,events=events,protected_checks=protected_count,
                final_source=pair.source.stats(),final_memory=pair.memory.stats())

if __name__=="__main__":
    print(json.dumps([run(s) for s in SEEDS],indent=2,default=lambda x:x.item()))
