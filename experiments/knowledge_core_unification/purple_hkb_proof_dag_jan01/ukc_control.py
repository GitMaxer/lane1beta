"""Current UKC01 exact observed_path and sparse index control on same authored facts.

Separate projected source ledger with synthetic first cue receipts; outputs
not interchangeable with HKB source pins/frames. No imported model/runtime.
"""
import json,time,statistics,numpy as np
from knowledge_core import KnowledgeCore,Evidence,Cue
from indexed_core import IndexedKnowledge
from fixture import fixture,HOME,SOUTH,ROLES
from paths import Session,Chain,Step

def scope(location,predicate):return "|".join(map(str,(*location,predicate)))
def project(b,seed):
    o=KnowledgeCore(roles=ROLES)
    rng=np.random.default_rng(seed)
    for k in sorted(b._anchors):o.add_anchor(k,rng.normal(size=64))
    for sid,(pin,r) in sorted(b._active.items()):
        s=scope((r.scope,r.context,r.time),r.predicate)
        o.observe(Evidence(s,pin.source_id,r.event,pin.source_id,pin.group,-1,"append",
                           tuple(zip(ROLES,(r.left,r.right))),1 if r.present else -1))
    return o

def input_cue(o,c,idx):
    first=c.steps[0];s=scope(first.location,first.predicate);role=first.from_role
    if c.start not in o.anchors._idx:return None
    query=f"external-query-{idx}"
    receipts=tuple((f"ext-query-{idx}-{i}",f"source-query-{i}") for i in range(2))
    for e,g in receipts:o.observe_cue(s,query,role,c.start,e,g)
    return Cue(role,c.start,receipts,query)
def hops(c):return tuple((scope(s.location,s.predicate),s.from_role,s.to_role) for s in c.steps)

def run(seed,n,hubs):
    b,write,receipts,steps,chains,truth=fixture(seed,n,hubs)
    t=time.perf_counter_ns();o=project(b,seed);projection_ns=time.perf_counter_ns()-t
    a=IndexedKnowledge(o)
    controls=tuple(Chain(k,steps) for k in ("fork","fork2","weak","bad","contradiction","new"))
    # HKB episode policy has no identical UKC index analog. Do not compare it as equal.
    pairs=chains + tuple(Chain(c.start,steps[:2]) for c in chains) + controls
    cues=[input_cue(o,c,i) for i,c in enumerate(pairs)]
    expected=Session(b).query(pairs).outcomes
    for s in {h[0] for c in pairs for h in hops(c)}:a.verify_scope(s)
    rows=[]
    for i,(c,cue,h) in enumerate(zip(pairs,cues,expected)):
        if i%2:
          t=time.perf_counter_ns();ref=o.observed_path(cue,hops(c));refns=time.perf_counter_ns()-t
          t=time.perf_counter_ns();idx=a.observed_path(cue,hops(c));idxns=time.perf_counter_ns()-t
        else:
          t=time.perf_counter_ns();idx=a.observed_path(cue,hops(c));idxns=time.perf_counter_ns()-t
          t=time.perf_counter_ns();ref=o.observed_path(cue,hops(c));refns=time.perf_counter_ns()-t
        assert idx==ref and not idx.execution_permitted
        # Compare actual success/unknown/refusal and endpoint. UKC weak-only
        # unknown vs HKB insufficient is a distinct, documented abstention.
        if h.status=="composed_candidate":
            assert idx.status=="observed_path" and idx.identity==h.selected
            label="positive_endpoint"
        else:
            assert idx.identity is None
            label="both_refuse"
        rows.append(dict(start=c.start,depth=len(c.steps),hkb_status=h.status,ukc_status=idx.status,
                        hkb_selected=h.selected,ukc_identity=idx.identity,full_ukc_equal=True,comparison=label,
                        ref_ns=refns,index_ns=idxns))
    # Revoke the actual independently projected blue witness in b-mid-0; maintain original scope.
    source=receipts["b-mid-0"][0][0];s=scope(HOME,"b")
    old=o.witnesses.latest[s,"b-mid-0",source]
    a.observe(Evidence(s,"ukc-retract-"+source,"b-mid-0",source,old.group,old.rev,"retract"))
    b.revoke(receipts["b-mid-0"][0])
    h=Session(b).query(chains).outcomes
    changed=[]
    for c,cue,hr in zip(chains,cues,h):
        ref=o.observed_path(cue,hops(c));idx=a.observed_path(cue,hops(c))
        assert ref==idx
        assert idx.identity==hr.selected
        changed.append(dict(root=c.start,hkb=hr.status,ukc=idx.status,identity=idx.identity))
    return dict(seed=seed,n=n,hubs=hubs,rows=rows,post_revoke=changed,projection_ns=projection_ns,ukc_index_rebuilds=a.rebuilds)
if __name__=="__main__":
 print(json.dumps([run(seed,n,h) for seed,n,h in ((7403,24,4),(7411,64,4),(7417,128,8))]))
