"""Mixed target selective transfer, matched source/control, local revocation."""
from time import perf_counter
import json,sys,resource
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from ..purple_hkb_transfer_prior_jan01.target import compare as global_compare,predict as global_predict
from ..purple_hkb_transfer_prior_jan01.bench import source_summary,revoke_receipt,packet
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from .fixture import build_mixed,MAPS
from .library import make,ObjectLibrary
from .gate import Gate,row_at
from .read import predict
from .control import local_controls
def held_read(w,mem,truth,gate,mapping,global_mode=False):
    from collections import Counter
    history=HistoryIndex.issue(w.prefix);counts={};errors={};choice={};t=perf_counter()
    for i,s in enumerate(w.held):
        req=request(s);kind=mapping[slot(s.cell)];counts.setdefault(kind,Counter());errors.setdefault(kind,[])
        r=(global_predict if global_mode else predict)(mem,req,8,gate,history);counts[kind][r.status]+=1;assert not r.execution_permitted
        if r.status=="hypothesis":
            assert r.level is None and all(v[0].startswith(f"w{w.seed}-held-")for v in r.source_pins)
            errors[kind].append(float(np.max(np.abs(np.asarray(r.weights)-truth[i]))))
            if not global_mode:
                f=row_at(gate.state.table,slot(s.cell))[1];choice[str(slot(s.cell))]=f
    return dict(by_type={k:dict(statuses=dict(v),near_exact=sum(x<1e-6 for x in errors[k]),max_error=max(errors[k])if errors[k]else None)for k,v in counts.items()},chosen_prior_by_domain=choice,wall_ms=(perf_counter()-t)*1000)
def target_run(seed,fa,fb,pa,pb,mapping,underpowered):
    b=build_mixed(seed,fa,fb,mapping,underpowered);g=b.gate;gg=b.guard;lib=make((pa,pb))
    multi=Gate(g,gg,lib);m=multi.admit();assert m["admitted"]
    # Strong same-domain single prior controls and object multi-prior cap.
    object2=Gate(g,gg,ObjectLibrary((pa,pb)));mo=object2.admit()
    single_a=Gate(g,gg,ObjectLibrary((pa,)));single_b=Gate(g,gg,ObjectLibrary((pb,)))
    aa,am=single_a.plan();bb,bm=single_b.plan()
    # Which one-family object model to retain if two-family object metadata
    # does not fit is decided BEFORE guard labels or held outcomes.
    best_name=min(("A","B"),key=lambda k:(-len(aa if k=="A"else bb),sum(v[2]["cal_max"]for v in (aa if k=="A"else bb).values()),k))
    sa=single_a.admit();sb=single_b.admit()
    packed_a=Gate(g,gg,make((pa,)));packed_b=Gate(g,gg,make((pb,)));pma=packed_a.admit();pmb=packed_b.admit()
    # Global transfer/no-refit/cold/warm/CP/rule/memo controls same target data.
    caps,metrics,specs=global_compare(g.tape,gg.tape,pa,pb,seed)
    local=local_controls(g.tape,gg.tape,seed)
    # Strictly qualified local baseline would need a real local read arm;
    # if encountered, preserve as explicit nonzero diagnostic, never
    # disguise it as refusal.
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=seed);x,p,q,a,rt=law_facts(b.w,mem)
    actual={}
    for name,gate,result in (("multi",multi,m),("object_multi",object2,mo),("object_A",single_a,sa),("object_B",single_b,sb),("packed_A",packed_a,pma),("packed_B",packed_b,pmb)):
        actual[name]=held_read(b.w,mem,q,gate if result["admitted"]else None,mapping)
    # Actual public read for every global method that has a capability;
    # absent capability is tested once and same no-law refusal applies.
    global_actual={};cache={}
    for name in metrics:
        c=caps.get(name);key=id(c)
        if key not in cache:cache[key]=held_read(b.w,mem,q,c,mapping,global_mode=True)
        global_actual[name]=cache[key]
    result=dict(seed=seed,mapping=mapping,underpowered=underpowered,target_fit=len(b.fit),target_cal=len(b.cal),target_guard=len(b.guard_samples),
                target_memory=tape_memory(g),guard_memory=tape_memory(gg),target_build_ms=b.build_ms,guard_build_ms=b.guard_build_ms,
                multi=m,object_multi=mo,object_A=sa,object_B=sb,packed_A=pma,packed_B=pmb,best_single_before_guard=best_name,
                actual=actual,global_controls=metrics,global_actual=global_actual,local_controls=local,
                target_check=exact_tape(g.tape,True),guard_check=exact_tape(gg.tape,True),hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return b,multi,mem,q,result
def lifecycle(gate,target,mem,q,pa,la,ba,pb,lb,bb):
    original=gate.predictions(ALL);history=HistoryIndex.issue(target.w.prefix);counts=[]
    def change_prior(i,prior,laws,bundle,conflict):
        source=bundle.gate;s=bundle.fit[0];prefix=f"w{bundle.w.seed}-fit";roots=source.tape.roots_for(8)
        before=gate.state.handles;prev=gate.predictions(ALL)
        dependent=[d for d,h in enumerate(before)if h is not None and row_at(gate.state.table,d)[1]==i]
        outside=[d for d,h in enumerate(before)if h is not None and row_at(gate.state.table,d)[1]!=i]
        assert dependent and outside
        if conflict:
            event="mixed-prior-A-conflict"
            source.transact([Write(paired(event,prefix+"-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time)),None)for grp in ("red","blue")])
        else:source.transact([revoke_receipt(bundle,s,prefix)])
        assert all(not before[d].current()for d in dependent)and all(before[d].current()for d in outside)
        assert np.all(np.isnan(gate.predictions(ALL[np.isin(OWN,dependent)])))
        np.testing.assert_array_equal(gate.predictions(ALL[np.isin(OWN,outside)]),prev[np.isin(OWN,outside)])
        # Actual held API in unaffected and affected source domains.
        affected_sample=next(v for v in target.w.held if slot(v.cell)in dependent);unaffected_sample=next(v for v in target.w.held if slot(v.cell)in outside)
        assert predict(mem,request(affected_sample),8,gate,history).status=="target_domain_unqualified"
        rr=predict(mem,request(unaffected_sample),8,gate,history);assert rr.status=="hypothesis"
        affected=gate.invalidate_sources()
        if conflict:
            source.transact([Revoke(_receipt(source.owner._active[event+"."+prefix+"-"+grp][0]))for grp in ("red","blue")])
            assert source.tape.roots_for(8)[:2]==roots[:2]
        else:
            source.transact([packet(s,prefix,1)]);assert source.tape.roots_for(8)[0]==roots[0]and source.tape.roots_for(8)[1]!=roots[1]
        assert not gate.state.library.current(i)and all(not before[d].current()for d in dependent)
        ls=[rebind(l)for l in laws];new=issue(prior.base,prior.axis,ls);indices=gate.replace_prior(i,new)
        m=gate.admit(indices,{d:i for d in indices});assert m["admitted"]
        assert all(before[d]is gate.state.handles[d]and before[d].current()for d in outside)
        assert all(not before[d].current()and gate.state.handles[d]is not before[d]for d in dependent)
        np.testing.assert_array_equal(gate.predictions(ALL),prev)
        r2=predict(mem,request(unaffected_sample),8,gate,history);assert r2.weights==rr.weights and r2.source_pins==rr.source_pins
        counts.append(dict(prior=i,conflict=conflict,dependent=dependent,unaffected=outside,affected=affected,old_stale=True,reissued=True,exact_all_outputs=True,
                           source_check=exact_tape(source.tape,True)))
    change_prior(0,pa,la,ba,True);change_prior(1,pb,lb,bb,False)
    # Actual target and independent guard source revokes invalidate only
    # corresponding domain, never fall back to source-only proposal.
    local=[]
    for which in ("target","guard"):
        before=gate.state.handles;prev=gate.predictions(ALL)
        s=next(s for s in (target.fit if which=="target"else target.guard_samples)if gate.state.handles[slot(s.cell)]is not None)
        i=slot(s.cell);f=row_at(gate.state.table,i)[1];prefix=f"w{target.w.seed}-fit"if which=="target"else f"w{target.w.seed}-guard-cal"
        actual=target.gate if which=="target"else target.guard;sid=s.tag+"-event-2."+prefix+"-red"
        affected,_=gate.transact(which,[Revoke(_receipt(actual.owner._active[sid][0]))]);assert affected==[i]and not before[i].current()
        for j,h in enumerate(before):
            if j!=i and h is not None:assert gate.state.handles[j]is h and h.current()
        affected,_=gate.transact(which,[packet(s,prefix,1)]);assert affected==[i]and not before[i].current()
        z=gate.admit([i],{i:f});assert z["admitted"]and gate.state.handles[i].current()and not before[i].current()
        np.testing.assert_array_equal(gate.predictions(ALL),prev)
        local.append(dict(which=which,domain=i,old_stale=True,other_handles_exact=True,all_outputs_exact=True))
    np.testing.assert_array_equal(gate.predictions(ALL),original)
    # Observed target exception in refused domain wins absent law;
    # revocation tombstone forbids inferred replacement.
    s=next(v for v in target.w.held if gate.state.handles[slot(v.cell)]is None);ep="mixed-target-exception-"+s.tag
    receipts=[target.w.prefix.write(paired(ep,"mixed-exception-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],
                  place=("lab",s.context,s.time))).receipt for grp in ("red","blue")]
    newmem=mem.refresh();r=predict(newmem,request(s),8,None,HistoryIndex.issue(target.w.prefix));assert r.status=="observed_fact"and not r.execution_permitted
    assert np.max(np.abs(np.asarray(r.weights)-s.states[3][8]))<1e-8
    for rc in receipts:target.w.prefix.revoke(rc)
    gone=predict(newmem.refresh(),request(s),8,gate,HistoryIndex.issue(target.w.prefix));assert gone.status!="hypothesis"and gone.weights is None
    return dict(source_lifecycles=counts,target_guard_lifecycles=local,actual_fact_priority_tombstone=True,final_outputs_exact=True,
                target_check=exact_tape(target.gate.tape,True),guard_check=exact_tape(target.guard.tape,True))
def run(rep,three=True,one=False):
    sa=rep+1;sb=rep+11;fa=family(sa);fb=family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    print(json.dumps(dict(progress=rep,phase="sources",axis_a=pa.axis,axis_b=pb.axis)),file=sys.stderr,flush=True)
    results=[];keep=None
    for i,mapping in enumerate(MAPS[:1 if one else 3 if three else 2]):
        b,gate,mem,q,r=target_run(rep+21+2*i,fa,fb,pa,pb,mapping,i==2);results.append(r)
        if keep is None and {row_at(gate.state.table,j)[1]for j in gate.active()}=={0,1}:keep=(b,gate,mem,q)
        print(json.dumps(dict(progress=rep,target=r["seed"],active=r["multi"]["active"],heap=r["multi"]["heap"],object_admitted=r["object_multi"]["admitted"])),file=sys.stderr,flush=True)
    life=lifecycle(keep[1],keep[0],keep[2],keep[3],pa,la,ba[0],pb,lb,bb[0])if keep is not None else dict(skipped="no independently qualified two-family target")
    return dict(replicate=rep,source_a=source_a,source_b=source_b,targets=results,lifecycle=life)
if __name__=="__main__":
    rep=int(sys.argv[1])if len(sys.argv)>1 else 280200
    print(json.dumps(run(rep,one=len(sys.argv)>2 and sys.argv[2]=="one")),flush=True)
