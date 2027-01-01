"""Fresh incompatible source stages shared by four detached policy arms."""
from dataclasses import replace
from time import perf_counter
import json,resource
import numpy as np
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.gate import TapeGate
from ..purple_hkb_fast_tape_jan01.law import train,rebind
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from ..purple_hkb_local_tt_jan01.bench import law_facts,actual_read
from ..purple_hkb_long_lifecycle_jan01.policy import candidates,choose,detect
from ..purple_hkb_long_lifecycle_jan01.bench import revise,fresh_global
from ..purple_hkb_long_lifecycle_jan01.stress import PLAN as STRESS_PLAN
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from .packed import PackedBank
from .global_bank import packed_candidates
from .domains import DomainGate,DOMAINS,stamps,row_at
from .read import actual_read as domain_read
PLAN=STRESS_PLAN[:9]
POLICIES=("object_bank","packed_bank","scheduled_exact")
def run(seed):
    w=World(seed)
    # Rule17 only unaffected context3; after global revisions explicit
    # semantic rebind, not pretending old provenance is current.
    def filtered(s):
        return s if s.cell[1]==3 else replace(s,states=tuple({f:p for f,p in state.items()if f!=17}for state in s.states))
    w.fit=list(map(filtered,w.fit));w.cal=list(map(filtered,w.cal));w.held=list(map(filtered,w.held));w.initial();w.extend()
    PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration);_,reports,laws,_,_=train(g.tape,seed)
    assert 8 in laws and laws[8].spec.family=="tt" and 27 not in laws and 35 not in laws
    initial=laws[8];rule=laws.get(17);domain=DomainGate(g,initial)
    old={p:initial for p in POLICIES};memory=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    baseline_domain=dict(active=list(domain.active()),heap=domain.size(),domains=[dict(i=i,fit=row_at(domain.state.table,i)[2],cal=row_at(domain.state.table,i)[3])for i in range(len(DOMAINS))])
    rev={};held_rev={};stages=[]
    for stage,(name,declared,mode)in enumerate(PLAN):
        data0,_=g.tape.arrays(8);prior=g.tape.roots[0];prev_handles=domain.state.handles;prev_stamp=stamps(g.tape)
        ops=revise(w,w.fit+w.cal,declared,mode,rev);metrics=[];t=perf_counter()
        for i in range(0,len(ops),60):metrics.append(domain.transact(ops[i:i+60]))
        source_ms=(perf_counter()-t)*1000
        changed={i for i,(a,b)in enumerate(zip(prev_stamp,stamps(g.tape)))if a!=b}
        unaffected=[i for i,h in enumerate(prev_handles)if h is not None and i not in changed]
        assert all(domain.state.handles[i]is prev_handles[i] and prev_handles[i].current()for i in unaffected)
        assert all(prev_handles[i]is None or not prev_handles[i].current()for i in changed)
        if rule is not None:
            if not declared.constraints:assert not rule.current();rule=rebind(rule)
            else:assert rule.current()
        data,_=g.tape.arrays(8);block=detect(*data0["fit"],*data["fit"]);assert block==declared
        dmetric=domain.update(block,seed+stage)
        assert all(domain.state.handles[i]is prev_handles[i]and prev_handles[i].current()for i in unaffected)
        dr=dict(**dmetric,unaffected_handles=len(unaffected),changed_domains=sorted(changed))
        cache={};rows={};selected={}
        for policy in POLICIES:
            base=old[policy];key=(policy=="packed_bank",id(base))
            if base is None:
                if block.constraints:rows[policy]=dict(chosen=None,reason="no current prior capability");selected[policy]=None;continue
                l,m=fresh_global(g.tape,seed+stage);selected[policy]=l;rows[policy]=dict(chosen="global-restart"if l else None,methods={"global-restart":m});continue
            if key not in cache:
                t=perf_counter();ls,mm=(packed_candidates if policy=="packed_bank"else candidates)(g.tape,base,block,prior,seed+stage);cache[key]=(ls,mm,(perf_counter()-t)*1000,heap(tuple(ls.values()),{id(g.tape)}))
            ls,mm,elapsed,trial_heap=cache[key];k=choose(ls,mm,stage,"periodic_exact"if policy=="scheduled_exact"else"strict_local")
            selected[policy]=ls.get(k);rows[policy]=dict(chosen=k,methods=mm,wall_ms=elapsed,tournament_candidate_heap=trial_heap)
            if k:assert selected[policy].current()and mm[k]["domain_outside_exact"]
        for op in revise(w,w.held,declared,mode,held_rev,held=True):w.truth.write(op.packet,expected_prior=op.expected_prior)
        cells,p,q,a,rule_truth=law_facts(w,memory);observed={}
        for policy,l in selected.items():
            key=id(l)
            if key not in observed:
                t=perf_counter();observed[key]=(actual_read(w,memory,l,rule,block,q,rule_truth),(perf_counter()-t)*1000)
            rows[policy]["actual"],rows[policy]["actual_read_ms"]=observed[key]
        t=perf_counter();dr["actual"]=domain_read(w,memory,domain,rule,block,q,rule_truth);dr["actual_read_ms"]=(perf_counter()-t)*1000
        if name=="global-original-ABA":
            assert g.tape.roots[0].sem==initial.semantic and not initial.current()
            assert all(h is None or not h.current()for h in prev_handles)
        stages.append(dict(stage=stage,name=name,source_ops=len(ops),source_ms=source_ms,policies=rows,domain=dr,
                           tape=exact_tape(g.tape,True),rss_hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                           rule_same=None if rule is None else rule.current()))
        old=selected
        import sys
        print(json.dumps(dict(progress=seed,stage=stage,p={p:r["chosen"]for p,r in rows.items()},domain=dr["chosen"],active=dr["active"])),file=sys.stderr,flush=True)
    return dict(seed=seed,baseline_domain=baseline_domain,stages=stages)
if __name__=="__main__":
    import sys
    for seed in (278205,):
        if len(sys.argv)>1 and seed!=int(sys.argv[1]):continue
        print(json.dumps(run(seed)),flush=True)
