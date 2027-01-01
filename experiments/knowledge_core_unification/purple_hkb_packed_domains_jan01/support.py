"""Fresh support-selected underpowered fixed domain, actual targeted acquisition.
No held evaluation before all source/admission decisions.
"""
import json
from time import perf_counter
from ..hkb.body import KnowledgeBody
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_fast_tape_jan01.law import train
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_active_calibration_jan01.fixture import pool_addresses,select_addresses,author,acquisition,filter_rule,drift
from ..purple_hkb_active_calibration_jan01.certificate import prepare,certify
from ..purple_hkb_local_tt_jan01.bench import law_facts,actual_read
from ..purple_hkb_long_lifecycle_jan01.policy import candidates,choose
from .domains import DomainGate,DOMAINS
from .global_bank import packed_candidates
from .read import actual_read as domain_read
def run():
    seed=278207;w=World(seed);b=DOMAINS[0];fc=[s.cell for s in w.fit];cc=[s.cell for s in w.cal]
    assert sum(b.contains(c)for c in cc)==11
    addresses=select_addresses(pool_addresses(seed,{s.cell for s in w.fit+w.cal+w.held}),fc,cc,b,"targeted")
    added=[author(w,a,b,"structured")for a in addresses]
    w.fit=[filter_rule(s,b)for s in w.fit];w.cal=[filter_rule(s,b)for s in w.cal];w.held=[filter_rule(s,b)for s in w.held]
    o=KnowledgeBody("packed-support-author",[i for s in w.fit+w.cal+added for i in s.ids],SCHEMA,deep_limit=2048)
    w.install(o,w.fit,(0,1,2),"fit");w.install(o,w.cal,(0,1,2),"cal");w.install(w.prefix,w.held,(0,1),"held-prefix");w.install(w.truth,w.held,(2,),"held-truth")
    PersistentAtlas.attach(o);g=TapeGate(o);_,_,laws,_,_=train(g.tape,seed);base=laws[8];rule=laws.get(17);d=DomainGate(g,base)
    assert d.state.handles[0]is None;unaffected=d.state.handles
    prior=g.tape.roots[0];ops=drift(w,w.fit+w.cal,b,"structured")
    for i in range(0,len(ops),60):d.transact(ops[i:i+60])
    d1=d.update(b,seed+1);assert d.state.handles[0]is None
    old={};pre={}
    for p,fn in (("object",candidates),("packed",packed_candidates)):
        ls,m=fn(g.tape,base,b,prior,seed+1);k=choose(ls,m,0,"strict_local");assert k.endswith("scope-abstain");old[p]=ls[k];pre[p]=dict(chosen=k,methods=m)
    prior=g.tape.roots[0];ops=acquisition(added);ticket=prepare(g.tape,old["object"],prior,addresses,ops);t=perf_counter()
    for i in range(0,len(ops),60):d.transact(ops[i:i+60])
    source_ms=(perf_counter()-t)*1000;cert=certify(g.tape,old["object"],prior,addresses,ticket)
    d2=d.update(b,seed+2);assert d.state.handles[0]is not None and d.state.handles[0].current()
    assert all(h is None or d.state.handles[i]is h and h.current()for i,h in enumerate(unaffected)if i!=0)
    post={}
    for p,fn in (("object",candidates),("packed",packed_candidates)):
        ls,m=fn(g.tape,old[p],b,prior,seed+2);k=choose(ls,m,0,"strict_local");post[p]=dict(chosen=k,methods=m,law=ls[k])
    for op in drift(w,w.held,b,"structured",held=True):w.truth.write(op.packet,expected_prior=op.expected_prior)
    mem=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed);x,p,q,a,rt=law_facts(w,mem)
    for r in post.values():r["actual"]=actual_read(w,mem,r.pop("law"),rule,b,q,rt)
    d2["actual"]=domain_read(w,mem,d,rule,b,q,rt)
    return dict(seed=seed,initial_cal=11,new_fit=16,new_cal=16,source_ops=len(ops),source_ms=source_ms,certificate=cert,
                pre=pre,pre_domain=d1,post=post,post_domain=d2,tape=exact_tape(g.tape,True))
if __name__=="__main__":print(json.dumps(run()),flush=True)
