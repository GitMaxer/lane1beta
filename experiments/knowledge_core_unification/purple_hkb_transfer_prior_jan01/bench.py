"""Matched two-family source prior, sparse independent target qualification,
wrong-family and random controls, actual source conflict/revoke/ABA.
"""
import json,sys,resource
from dataclasses import replace
from time import perf_counter
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import request,SCHEMA
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from .fixture import family,build
from .prior import learn,issue,Operator
from .target import compare,qualify,predict,source_seen
REPLICATES=(279200,279300)
def read_held(w,memory,caps,truth):
    from collections import Counter
    history=HistoryIndex.issue(w.prefix);out={}
    for name,cap in caps.items():
        t=perf_counter();count=Counter();errors=[]
        for i,s in enumerate(w.held):
            r=predict(memory,request(s),8,cap,history);count[r.status]+=1;assert not r.execution_permitted
            if r.status=="hypothesis":
                assert r.level is None and len(r.source_pins)==4 and all(v[0].startswith(f"w{w.seed}-held-")for v in r.source_pins)
                errors.append(float(np.max(np.abs(np.asarray(r.weights)-truth[i]))))
        out[name]=dict(statuses=dict(count),near_exact=sum(v<1e-6 for v in errors),max_error=max(errors)if errors else None,held_ms=(perf_counter()-t)*1000)
    return out
def source_summary(bundles,prior,report):
    ms=[];heap_tot=0;raw=0;chains=0;receipts=0;metas=[]
    for b in bundles:
        x=tape_memory(b.gate);heap_tot+=x["total_heap"];raw+=x["source_raw_bytes"];ms.append(b.build_ms)
        n=len(b.fit)+len(b.cal);chains+=n;receipts+=n*6
        metas.append(dict(seed=b.w.seed,fit=len(b.fit),cal=len(b.cal),source_memory=x,build_ms=b.build_ms,source_check=exact_tape(b.gate.tape,True)))
    return dict(**report,source_chains=chains,source_receipts=receipts,source_heap_total=heap_tot,source_raw_total=raw,build_ms=sum(ms),owners=metas)
def target_run(seed,shared,mode,pa,pb):
    b=build(seed,shared,mode,"target");g=b.gate;gg=b.guard;assert gg is not None
    t=perf_counter();caps,metrics,specs=compare(g.tape,gg.tape,pa,pb,seed);tournament=(perf_counter()-t)*1000
    # Deliberate source-only/no-target evidence and non-independent guard
    # are rejected before any hypothesis (including from good prior).
    naive=Operator(pa,pa.base.blobs[pa.axis]);negative_checks={}
    for name,target,guard in (("no_target_fit",gg.tape,g.tape),("missing_guard",g.tape,None),("overlap_prior",pa.tapes[0],gg.tape),("same_guard",g.tape,g.tape)):
        try:qualify(naive,target,guard);raise AssertionError("unqualified target accepted")
        except ValueError:negative_checks[name]=True
    # No held truth was accessed before all methods were independently
    # fitted/admitted and separate guard intervals computed.
    memory=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=seed)
    x,p,q,a,rt=law_facts(b.w,memory)
    allcaps={k:caps.get(k)for k in metrics}
    held=read_held(b.w,memory,allcaps,q)
    # Exact observed fact priority remains even with no admitted law.
    # Held owners contain disjoint prefix-only facts; 2 arbitrary-feature
    # requests per held prefix are refused by this feature8 adapter.
    s=b.w.held[0];h=HistoryIndex.issue(b.w.prefix)
    for f in (27,35):
        neg=predict(memory,request(s),f,caps.get("transfer_matched"),h);assert neg.weights is None and not neg.execution_permitted
    out=dict(seed=seed,mode=mode,target_fit=len(b.fit),target_cal=len(b.cal),target_guard=len(b.guard_samples),target_authority=tape_memory(g),
             guard_authority=tape_memory(gg),target_source_receipts=6*(len(b.fit)+len(b.cal)),guard_source_receipts=6*len(b.guard_samples),
             build_ms=b.build_ms,guard_build_ms=b.guard_build_ms,tournament_ms=tournament,models=metrics,held=held,
             no_target_checks=negative_checks,target_check=exact_tape(g.tape,True),guard_check=exact_tape(gg.tape,True),
             hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return b,caps,metrics,specs,memory,q,out
def revoke_receipt(bundle,s,prefix):
    sid=s.tag+"-event-2."+prefix+"-red";return Revoke(_receipt(bundle.gate.owner._active[sid][0]))
def packet(s,prefix,revision):
    return Write(paired(s.tag+"-event-2",prefix+"-red",s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                        place=("lab",s.context,s.time),revision=revision),revision-1)
def source_lifecycle(prior,laws,source_bundle,target_bundle,cap,memory,truth,pb):
    if cap is None:return dict(skipped="matched target not qualified")
    w=target_bundle.w;history=HistoryIndex.issue(w.prefix)
    s=next(s for s in w.held if cap.allowed(s.cell));req=request(s)
    r0=predict(memory,req,8,cap,history);assert r0.status=="hypothesis"
    sg=source_bundle.gate;source=source_bundle.fit[0];prefix=f"w{source_bundle.w.seed}-fit"
    oldroots=sg.tape.roots_for(8);oldcap=cap
    competitor=[Write(paired("transfer-prior-competitor",prefix+"-"+grp,"fit",source.ids[2],source.target_pred,source.ids[3],source.states[2],source.states[3],
                             place=("lab",source.context,source.time)),None)for grp in ("red","blue")]
    sg.transact(competitor);assert not prior.current()and not cap.current()and pb.current()
    neg=predict(memory,req,8,cap,history);assert neg.status=="stale_target_or_prior"and neg.weights is None
    conflict_check=exact_tape(sg.tape,True)
    sg.transact([Revoke(_receipt(sg.owner._active["transfer-prior-competitor."+prefix+"-"+grp][0]))for grp in ("red","blue")])
    assert sg.tape.roots_for(8)[:2]==oldroots[:2]and not prior.current()and not cap.current()
    ls=[rebind(l)for l in laws];p2=issue(prior.base,prior.axis,ls);assert p2.current()and not prior.current()
    cap2,m=qualify(Operator(p2,cap.model.blob),target_bundle.gate.tape,target_bundle.guard.tape)
    assert cap2 is not None and cap2.current()and not cap.current()
    r2=predict(memory,req,8,cap2,history);assert r2.weights==r0.weights and r2.source_pins==r0.source_pins
    assert np.array_equal(cap2.model.predict(ALL),oldcap.model.predict(ALL))
    # Actual source deletion and subsequent higher revision reacquisition.
    sg.transact([revoke_receipt(source_bundle,source,prefix)]);assert not p2.current()and not cap2.current()and pb.current()
    assert predict(memory,req,8,cap2,history).status=="stale_target_or_prior"
    revoke_check=exact_tape(sg.tape,True)
    sg.transact([packet(source,prefix,1)]);assert sg.tape.roots_for(8)[0]==oldroots[0]and sg.tape.roots_for(8)[1]!=oldroots[1]
    assert not p2.current()and not cap2.current()
    ls=[rebind(l)for l in ls];p3=issue(prior.base,prior.axis,ls);assert p3.current()
    cap3,m=qualify(Operator(p3,cap2.model.blob),target_bundle.gate.tape,target_bundle.guard.tape)
    assert cap3 is not None and cap3.current()and not cap2.current()
    r3=predict(memory,req,8,cap3,history);assert r3.weights==r0.weights and r3.source_pins==r0.source_pins
    # Target own source revoke: source prior stays current but is NOT a
    # replacement for missing target evidence.
    tg=target_bundle.gate;t=target_bundle.fit[0];tp=f"w{target_bundle.w.seed}-fit"
    tg.transact([revoke_receipt(target_bundle,t,tp)]);assert p3.current()and not cap3.current()
    assert predict(memory,req,8,cap3,history).status=="stale_target_or_prior"
    tg.transact([packet(t,tp,1)]);assert not cap3.current()
    cap4,m=qualify(cap3.model,tg.tape,target_bundle.guard.tape);assert cap4 and cap4.current()and not cap3.current()
    # Independent guard source loss is also mandatory invalidation.
    gg=target_bundle.guard;gs=target_bundle.guard_samples[0];gp=f"w{target_bundle.w.seed}-guard-cal"
    sid=gs.tag+"-event-2."+gp+"-red";gg.transact([Revoke(_receipt(gg.owner._active[sid][0]))])
    assert p3.current()and not cap4.current();assert predict(memory,req,8,cap4,history).status=="stale_target_or_prior"
    gg.transact([packet(gs,gp,1)]);cap5,m=qualify(cap4.model,tg.tape,gg.tape)
    assert cap5 and cap5.current()and not cap4.current()
    r5=predict(memory,req,8,cap5,history);assert r5.weights==r0.weights and r5.source_pins==r0.source_pins
    # Actual target fact acquisition beats even absent source proposal;
    # after target receipt revoke tombstone forbids inferred replacement.
    q=next(v for v in w.held if v.tag!=s.tag and cap5.allowed(v.cell));ep="target-exception-"+q.tag
    receipts=[w.prefix.write(paired(ep,"new-target-exception-"+grp,q.partition,q.ids[2],q.target_pred,q.ids[3],q.states[2],q.states[3],
                                   place=("lab",q.context,q.time))).receipt for grp in ("red","blue")]
    mem=memory.refresh();fact=predict(mem,request(q),8,None,HistoryIndex.issue(w.prefix))
    assert fact.status=="observed_fact"and not fact.execution_permitted and np.max(np.abs(np.asarray(fact.weights)-q.states[3][8]))<1e-8
    for r in receipts:w.prefix.revoke(r)
    gone=predict(mem.refresh(),request(q),8,cap5,HistoryIndex.issue(w.prefix))
    assert gone.status!="hypothesis"and gone.weights is None
    return dict(conflict_invalidated=True,conflict_exact_root_ABA=True,source_revoke_invalidated=True,source_revision_new_provenance=True,
                target_revoke_invalidated=True,guard_revoke_invalidated=True,explicit_requalified=True,old_caps_stale=True,
                same_model_predictions=True,mismatched_independent_prior_current=True,target_fact_priority_and_tombstone=True,
                source_conflict_check=conflict_check,source_revoke_check=revoke_check,source_final_check=exact_tape(sg.tape,True),
                target_final_check=exact_tape(tg.tape,True),guard_final_check=exact_tape(gg.tape,True))
def run(rep,target_cases=None):
    sa=rep+1;sb=rep+11;fa=family(sa);fb=family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    print(json.dumps(dict(progress=rep,phase="source",axis_a=pa.axis,axis_b=pb.axis)),file=sys.stderr,flush=True)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    cases=((rep+21,"related"),(rep+23,"related"),(rep+27,"unrelated"),(rep+29,"random")) if target_cases is None else target_cases
    results=[];keep=[];related=[]
    for seed,mode in cases:
        b,caps,metrics,specs,mem,q,r=target_run(seed,fa,mode,pa,pb);results.append(r)
        if mode=="related":
            related.append((b,caps,mem,q));keep.extend(c for k,c in caps.items()if k=="transfer_matched")
        print(json.dumps(dict(progress=rep,target=seed,active={k:m["active"]for k,m in metrics.items()})),file=sys.stderr,flush=True)
    # Structural sharing storage vs functionally identical duplicated
    # operator bytes (NOT claimed independently fitted target baseline).
    compression={}
    if len(keep)>1:
        seen={id(t)for t in pa.tapes}|{id(c.target)for c in keep}|{id(c.guard)for c in keep}
        dup=[]
        for c in keep:
            s=c.model.spec();clone=replace(s,blobs=tuple(bytes(bytearray(v))for v in s.blobs))
            l,m=qualify(clone,c.target,c.guard)
            if l:dup.append(l)
        compression=dict(shared_cap_heap=heap(tuple(keep),seen.copy()),individually_counted_heap=sum(heap(c,seen.copy())for c in keep),
                         duplicated_same_function_heap=heap(tuple(dup),seen.copy()),duplicated_caps=len(dup),
                         shared_caps=len(keep),no_claim_independent_fit=True)
    lifecycle=source_lifecycle(pa,la,ba[0],related[0][0],related[0][1].get("transfer_matched"),related[0][2],related[0][3],pb)
    return dict(replicate=rep,source_a=source_a,source_b=source_b,targets=results,compression=compression,lifecycle=lifecycle)
if __name__=="__main__":
    for rep in REPLICATES:
        if len(sys.argv)>1 and rep!=int(sys.argv[1]):continue
        print(json.dumps(run(rep)),flush=True)
