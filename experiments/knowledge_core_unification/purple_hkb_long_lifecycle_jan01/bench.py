"""Preregistered twelve-stage actual source lifecycle, no held fitting.
Multiple policy capability states share only authoritative source/tape.
"""
from dataclasses import replace
from hashlib import sha256
from time import perf_counter
import json,resource
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.hybrid_pages import HybridMemory
from ..hkb.body import _receipt
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_deep_law_jan01.models import select
from ..purple_hkb_fast_tape_jan01.gate import TapeGate,Write
from ..purple_hkb_fast_tape_jan01.law import train,admit,rebind
from ..purple_hkb_persistent_atlas_jan01.atlas import PersistentAtlas
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape
from ..purple_hkb_local_tt_jan01.bench import batch,law_facts,actual_read
from ..purple_hkb_patch_bank_jan01.bank import Bank,heap
from ..purple_hkb_local_tt_jan01.patch import Block
from .policy import detect,candidates,choose,PERIODIC
B=lambda *items:Block(tuple(items))
# Stages, domains, rule transform or source restoration. Frozen a priori.
PLAN=(
 ("ctx0-drift",B((1,(0,))),.63),
 ("ctx2-drift",B((1,(2,))),1.17),
 ("phase-context-overlap",B((0,(0,1)),(1,(0,))),-.87),
 ("ctx1-entropy",B((1,(1,))),"random"),
 ("ctx1-restore",B((1,(1,))),"original"),
 ("nested-overlap-restore",B((0,(0,1)),(1,(0,))),.63),
 ("ctx0-restore",B((1,(0,))),"original"),
 ("ctx2-restore",B((1,(2,))),"original"),
 ("ctx0-role-nested",B((1,(0,)),(5,(1,))),1.44),
 ("global-multi-axis",B(),"global"),
 ("global-original-ABA",B(),"original"),
 ("independent-fit-acquisition",B((1,(0,))),"acquire"),
)
POLICIES=("strict_local","periodic_exact","periodic_tolerant")
def coeff(w,s,mode):
    if mode=="random":
        b=int.from_bytes(sha256(str((w.seed,s.cell,"long-drift")).encode()).digest()[:8],"big")
        return .1+.8*b/(2**64-1)
    z=np.array([1.,0.])
    for i,j in enumerate(s.cell):
        m=w.oracle_matrices[i][j]
        ang=({0:.57,2:-.72,4:1.04}.get(i,0.) if mode=="global" else mode if i==1 else 0.)
        R=np.array([[np.cos(ang),-np.sin(ang)],[np.sin(ang),np.cos(ang)]])
        z=z@(R@m)
    return .5+.4*z[0]
def revised(w,s,mode):
    q=dict(s.states[3])
    if mode=="original":return q
    a=coeff(w,s,mode);p=np.asarray(s.states[2][8]);q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
    return q
def revise(w,samples,block,mode,rev,*,held=False):
    out=[]
    for s in samples:
        if not block.contains(s.cell):continue
        old=rev.get(s.tag,0);new=old+1
        after=revised(w,s,mode);g="held-truth"if held else("fit"if s.partition=="fit"else"cal")
        for group in ("red","blue"):
            out.append(Write(paired(s.tag+"-event-2",g+"-"+group,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],after,
                                     place=("lab",s.context,s.time),revision=new),old))
        rev[s.tag]=new
    return out
def acquire(samples):
    out=[]
    for s in samples:
        for i,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
            for grp in ("red","blue"):
                out.append(Write(paired(s.tag+f"-event-{i}","fit-"+grp,"fit",s.ids[i],pred,s.ids[i+1],s.states[i],s.states[i+1],
                                        place=("lab",s.context,s.time-2+i)),None))
    return out
def fresh_global(tape,seed):
    data,groups=tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    s,m=select("tt",fx,fy,cx,cy,seed)
    if s is None or not m["admitted"]:return None,m
    support=tuple(tuple(map(int,np.unique(fx[:,i])))for i in range(fx.shape[1]))
    l=admit(tape,8,s,m["cal_mae"],m["cal_max"],len(fx),len(cx),groups,support)
    m["heap"]=heap(l,{id(tape)});m["domain_outside_exact"]=True;m["domain_outside_cells"]=0
    return l,m
def run(seed,plan=PLAN,policies=POLICIES):
    w=World(seed)
    def filtered(s):
        return s if s.cell[1]==3 else replace(s,states=tuple({f:p for f,p in state.items()if f!=17}for state in s.states))
    w.fit=list(map(filtered,w.fit));w.cal=list(map(filtered,w.cal));w.held=list(map(filtered,w.held))
    reserve=[s for s in w.fit if s.cell[1]==0][:32];reserved={s.tag for s in reserve}
    fit=[s for s in w.fit if s.tag not in reserved]
    # All held owners disjoint; reserve was assigned fit at generation and
    # never used for fit before its actual final source acquisition.
    w.install(w.calibration,fit,(0,1,2),"fit");w.install(w.calibration,w.cal,(0,1,2),"cal")
    w.install(w.prefix,w.held,(0,1),"held-prefix");w.install(w.truth,w.held,(2,),"held-truth")
    PersistentAtlas.attach(w.calibration);g=TapeGate(w.calibration)
    _,reports,laws,_,_=train(g.tape,seed)
    assert 8 in laws and laws[8].spec.family=="tt" and 27 not in laws and 35 not in laws
    initial=laws[8];initial_sem=initial.semantic;rule=laws.get(17);rule_initial=rule
    # This one extra initial capability is only a detached ABA test witness,
    # never used to choose policy. Its extra retained heap is reported.
    old={p:initial for p in policies};memory=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=seed)
    rev={};held_rev={};stages=[]
    for stage,(name,declared,mode)in enumerate(plan):
        data0,_=g.tape.arrays(8);prior=g.tape.roots[0];prior_epoch=g.tape.owner._atlas.epoch
        if mode=="acquire":
            assert all(s.cell not in {tuple(x)for x in data0["fit"][0]}for s in reserve)
            ops=acquire(reserve)
        else:ops=revise(w,fit+w.cal,declared,mode,rev)
        # Intentional failed private transaction at nested stage: first
        # operation valid, second is wrong expected prior. Receipt/tape
        # state and all current old capabilities must remain untouched.
        rolled_back=False
        if name in ("ctx0-role-nested","stress-role-entropy"):
            token=g.tape.token;bad=replace(ops[1],expected_prior=(ops[1].expected_prior or 0)+99)
            try:g.transact([ops[0],bad]);raise AssertionError("fault accepted")
            except ValueError:pass
            assert g.tape.token is token and g.tape.roots[0] is prior and g.tape.owner._atlas.epoch==prior_epoch
            assert all(l is None or l.current()for l in old.values());rolled_back=True
        tx=batch(g,ops)
        if mode=="acquire":fit+=reserve
        now,_=g.tape.arrays(8);block=detect(*data0["fit"],*now["fit"])
        # Exact source proof independently checks detector's exterior.
        assert block==declared,(seed,stage,block,declared)
        assert all(l is None or (not l.current() and l.intact())for l in old.values())
        if rule is not None:
            if not declared.constraints:
                assert not rule.current();previous=rule;rule=rebind(rule);assert rule.spec is previous.spec
            else:assert rule.current()
        cache={};rows={};selected={};started=perf_counter()
        for policy in policies:
            base=old[policy];key=id(base)
            if base is None:
                if block.constraints:rows[policy]=dict(chosen=None,reason="no current prior capability");selected[policy]=None;continue
                l,m=fresh_global(g.tape,seed+stage);selected[policy]=l;rows[policy]=dict(chosen="global-restart"if l else None,methods={"global-restart":m});continue
            if key not in cache:
                t=perf_counter();ls,metrics=candidates(g.tape,base,block,prior,seed+stage);cache[key]=(ls,metrics,(perf_counter()-t)*1000)
            ls,metrics,elapsed=cache[key];k=choose(ls,metrics,stage,policy);selected[policy]=ls.get(k)
            rows[policy]=dict(chosen=k,methods=metrics,tournament_ms=elapsed,shared_candidate_count=len(cache))
            if k:
                chosen=ls[k];assert chosen.current()
                if policy!="periodic_tolerant":assert metrics[k]["domain_outside_exact"]
                if type(chosen.spec)is Bank:assert chosen.spec.check_receipts(g.tape.roots[0])
        selection_ms=(perf_counter()-started)*1000
        # No held truth revision or scoring until all policy selections done.
        if mode!="acquire":
            for op in revise(w,w.held,declared,mode,held_rev,held=True):w.truth.write(op.packet,expected_prior=op.expected_prior)
        cells,p,q,a,rule_truth=law_facts(w,memory)
        observed={}
        for policy,l in selected.items():
            key=id(l)
            if key not in observed:observed[key]=actual_read(w,memory,l,rule,block,q,rule_truth)
            rows[policy]["actual"]=observed[key]
        aba=None
        if name=="global-original-ABA":
            assert g.tape.roots[0].sem==initial_sem and not initial.current()
            restored=rebind(initial);assert restored.current() and restored.spec is initial.spec and not initial.current()
            aba=dict(semantic_restored=True,old_stale=True,explicit_initial_rebind=True,external_witness_heap=heap(initial,{id(g.tape)}))
        stages.append(dict(stage=stage,name=name,block=block.constraints,source_ops=len(ops),source_ms=sum(x["total_ms"]for x in tx),selection_wall_ms=selection_ms,
                           rss_hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,fit_count=len(now["fit"][0]),cal_count=len(now["validate"][0]),
                           rolled_back=rolled_back,aba=aba,tape=exact_tape(g.tape,True),policies=rows,
                           rule_current=None if rule is None else rule.current(),rule_same_spec=None if rule is None else rule.spec is rule_initial.spec))
        old=selected
        import sys
        print(json.dumps(dict(progress=seed,stage=stage,name=name,chosen={p:r["chosen"]for p,r in rows.items()})),file=sys.stderr,flush=True)
    return dict(seed=seed,periodic=PERIODIC,reserved_fit=len(reserve),initial_witness_not_policy=True,stages=stages)
if __name__=="__main__":
    import sys
    for seed in (276211,276213):
        if len(sys.argv)>1 and seed!=int(sys.argv[1]):continue
        print(json.dumps(run(seed)),flush=True)
