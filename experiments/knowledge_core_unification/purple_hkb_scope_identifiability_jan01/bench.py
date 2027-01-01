"""Actual scope-relative identifiability and naive false-precision controls."""
from time import perf_counter
import sys,json
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,variant
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_switch_transfer_jan01.bench import packets
from ..purple_hkb_boolean_route_jan01.routes import WHOLE,side,mask_for,all_cells
from ..purple_hkb_boolean_route_jan01.lookup import design
from .scope import certify_rows,select_support,structural_upper
from .fixture import build_split,build_biased,special_family,PHASE_ROUTE,diagonal
from .gate import Gate,unpack
from .hybrid_gate import Gate as HybridGate
from .read import predict
def measured(b,mem,q,gate):
    hist=HistoryIndex.issue(b.w.prefix);r={"scope":{"near_exact":0,"refused":0},"outside":{"near_exact":0,"refused":0}};t=perf_counter()
    for j,s in enumerate(b.w.held):
        z=predict(mem,request(s),8,gate,hist);key="scope"if slot(s.cell)==0 else"outside"
        assert not z.execution_permitted
        if z.status=="hypothesis":
            assert z.level is None and len(z.source_pins)==4 and all("-held-"in v[0]for v in z.source_pins)
            err=float(np.max(np.abs(np.asarray(z.weights)-q[j])))
            if err<1e-6:r[key]["near_exact"]+=1
            else:
                r[key]["false_precision"]=r[key].get("false_precision",0)+1
                r[key]["max_error"]=max(r[key].get("max_error",0.),err)
        else:
            assert z.weights is None;r[key]["refused"]+=1
    r["read_ms"]=(perf_counter()-t)*1000;return r

def lifecycle(b,g,fa,fb,pa,pb,la,lb,ba,bb,mem,q,hidden):
    # True realised split required; use model-chosen layout to construct
    # local update target (not hidden target labels).
    route=g.layout(0);assert route==hidden and g.state.handles[0] is not None and g.state.handles[1]is not None
    old=g.state.handles;orig=g.predictions(ALL);scope=mask_for(ALL,0,route,0);wo=b.w
    # Actual source A conflict: other child B and all B domains stay exact.
    source=ba.gate;s=ba.fit[0];prefix=f"w{ba.w.seed}-fit";event="split-source-A-conflict"
    source.transact([Write(paired(event,prefix+"-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time)),None)for grp in ("red","blue")])
    before=tuple(g.row(h.idx)for h in g.state.active_handles);dep=[r[0]*2+r[2]for r in before if r[3]==0];outside=[r[0]*2+r[2]for r in before if r[3]==1]
    assert 0 in dep and 1 in outside and all(not old[i].current()for i in dep)and all(old[i].current()for i in outside)
    g.invalidate_sources();source.transact([Revoke(_receipt(source.owner._active[event+"."+prefix+"-"+grp][0]))for grp in ("red","blue")]);assert not pa.current()
    pa2=issue(pa.base,pa.axis,[rebind(l)for l in la]);g.replace_prior(0,pa2)
    parents=sorted({i//2 for i in dep});rr=g.admit(parents,force_layout=True,only=dep)
    assert all(g.state.handles[i] is old[i]and old[i].current()for i in outside)
    assert all(not old[i].current()and g.state.handles[i]is not None for i in dep)
    np.testing.assert_array_equal(g.predictions(ALL),orig)
    summary=dict(source_conflict_affected=dep,unaffected=outside,source_reissue=rr,source_check=exact_tape(source.tape,True))
    # Local real target revisions of child A -> B. Sibling never invalid.
    old=g.state.handles;ma=variant(wo,fa,"related");mb=variant(wo,fb,"related")
    def child(samples):return [z for z in samples if slot(z.cell)==0 and side(z.cell,route)==0]
    ops=packets(wo,child(b.fit),0,mb,"related",f"w{wo.seed}-fit",1)+packets(wo,child(b.cal),0,mb,"related",f"w{wo.seed}-cal",1)
    affected=[]
    for j in range(0,len(ops),60):
        a,_=g.transact("target",ops[j:j+60]);affected.extend(a)
    assert affected==[0] and not old[0].current()and old[1].current()
    rr=g.admit([0],force_layout=True,only=[0]);assert g.state.handles[0]is None and old[1].current()
    np.testing.assert_array_equal(g.predictions(ALL[~scope]),orig[~scope])
    # Delayed guard mismatch actual target API refuses changed child.
    for s in child(wo.held):
        z=predict(mem,request(s),8,g,HistoryIndex.issue(wo.prefix));assert z.weights is None
    guard_ops=packets(wo,child(b.guard_samples),0,mb,"related",f"w{wo.seed}-guard-cal",1)
    for j in range(0,len(guard_ops),60):g.transact("guard",guard_ops[j:j+60])
    z=g.admit([0],force_layout=True,only=[0]);assert g.state.handles[0]is not None and g.row(0)[3]==1 and old[1]is g.state.handles[1] and old[1].current()
    np.testing.assert_array_equal(g.predictions(ALL[~scope]),orig[~scope])
    # Ground truth changes only after source qualification.
    for op in packets(wo,child(wo.held),0,mb,"related",f"w{wo.seed}-held-truth",1):wo.truth.write(op.packet,expected_prior=op.expected_prior)
    _,_,q2,_,_=law_facts(wo,mem);after=measured(b,mem,q2,g)
    # Independent actual guard receipt revoke in switched child must not
    # remove sibling or any unchanged parent; reissue requires guard proof.
    s=child(b.guard_samples)[0];sid=s.tag+"-event-2."+f"w{wo.seed}-guard-cal-red";old2=g.state.handles
    affected,_=g.transact("guard",[Revoke(_receipt(b.guard.owner._active[sid][0]))]);assert affected==[0]and not old2[0].current()and old2[1].current()
    # Restore the actual red receipt at revision2; blue remains revision1.
    p=packets(wo,[s],0,mb,"related",f"w{wo.seed}-guard-cal",2)[0]
    g.transact("guard",[p]);z2=g.admit([0],force_layout=True,only=[0]);assert not old2[0].current() and g.state.handles[0]is not None and g.state.handles[1]is old2[1]
    np.testing.assert_array_equal(g.predictions(ALL[~scope]),orig[~scope])
    # Both child leaves now depend on B. A real B-source conflict must
    # invalidate both, without touching unrelated A parent leaves.
    old3=g.state.handles;pre3=g.predictions(ALL);sg=bb.gate;ss=bb.fit[0];pp=f"w{bb.w.seed}-fit";event="split-source-B-conflict"
    prior_rows=tuple(g.row(h.idx)for h in g.state.active_handles);dep3=[r[0]*2+r[2]for r in prior_rows if r[3]==1];out3=[r[0]*2+r[2]for r in prior_rows if r[3]==0]
    assert 0 in dep3 and 1 in dep3
    sg.transact([Write(paired(event,pp+"-"+grp,"fit",ss.ids[2],ss.target_pred,ss.ids[3],ss.states[2],ss.states[3],place=("lab",ss.context,ss.time)),None)for grp in ("red","blue")])
    assert all(not old3[i].current()for i in dep3)and all(old3[i].current()for i in out3)
    g.invalidate_sources();sg.transact([Revoke(_receipt(sg.owner._active[event+"."+pp+"-"+grp][0]))for grp in ("red","blue")]);assert not pb.current()
    pb2=issue(pb.base,pb.axis,[rebind(l)for l in lb]);g.replace_prior(1,pb2)
    rz=g.admit(sorted({i//2 for i in dep3}),force_layout=True,only=dep3)
    assert all(g.state.handles[i] is old3[i] and old3[i].current()for i in out3)
    assert all(not old3[i].current()and g.state.handles[i]is not None for i in dep3)
    np.testing.assert_array_equal(g.predictions(ALL),pre3)
    summary.update(source_B_conflict_affected=dep3,source_B_unaffected=out3,source_B_reissue=rz,source_B_check=exact_tape(sg.tape,True),
                   target_switch_ops=len(ops),guard_switch_ops=len(guard_ops),delayed=rr,admitted=z,after=after,guard_revoke_restore=z2,
                   old_handles_stale=True,sibling_exact=True,target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True))
    return summary

def exact_off_domain(g):
    checked=0;scope_n=0
    for h in g.state.active_handles:
        r=g.row(h.idx);m=mask_for(ALL,*r[:3]);z=g.leaf_values(h,ALL)
        assert np.isnan(z[~m]).all()
        assert np.isfinite(z[m]).all()
        np.testing.assert_array_equal(z[m],g.predictions(ALL[m]))
        checked+=int((~m).sum());scope_n+=int(m.sum())
    return dict(refused_off_scope=checked,exact_inside=scope_n)

def audit_rank(b,lib,route,mode):
    data,_=b.gate.tape.arrays(8);fx,fy=data["fit"];cx,cy=data["validate"]
    rows={}
    for v in ((0,)if route==WHOLE else(0,1)):
        a=mask_for(fx,0,route,v);domain=all_cells(0,route,v)
        for f in range(2):
            D=design(lib,f,domain);A=design(lib,f,fx[a])
            _,m=certify_rows(D,A,structural_upper(lib,f,domain));rows[f"{v}:{f}"]=m
    return rows

def acquire_support(b,g,mem,q):
    # Source family A has actual current source qualification. Scope target
    # initially refuses biased diagonal observations despite complete
    # marginals. Candidate selection sees only coordinates and source prior.
    assert g.state.handles[0]is None
    old=g.state.handles;pre=g.predictions(ALL[OWN!=0]);records=[];selected_guard=[]
    for which,part,tag,pool in (("target","fit","fit",b.reserve_fit),("target","validate","cal",b.reserve_cal),("guard","validate","guard",b.reserve_guard)):
        tape=g.tape if which=="target"else g.guard
        chosen,plan=select_support(g.state.library,0,tape,0,WHOLE,0,part,[s.cell for s in pool],4)
        chosen=set(chosen);ss=[s for s in pool if s.cell in chosen];assert len(ss)==4
        prefix=f"w{b.w.seed}-span-acquisition-{tag}";ops=[]
        for s in ss:
            for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
                for group in ("red","blue"):
                    p=paired(s.tag+"-event-"+str(j),prefix+"-"+group,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=("lab",s.context,s.time-2+j))
                    ops.append(Write(p,None))
        affected,_=g.transact(which,ops);assert not affected
        r=g.admit([0],allow_split=False)
        for i,h in enumerate(old):
            if i>=2 and h is not None:assert g.state.handles[i] is h and h.current()
        np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
        state=measured(b,mem,q,g)
        records.append(dict(which=which,partition=part,tag=tag,plan=plan,receipts=len(ops),affected=affected,admission=r,actual=state,active=g.state.handles[0]is not None))
        if tag=="guard":selected_guard=(ss,prefix)
        # No early permission: target fit alone or fit/cal alone cannot
        # substitute for independently observable cal/guard row-spaces.
        if tag!="guard":assert g.state.handles[0]is None
    if g.state.handles[0] is None:return dict(recovered=False,records=records,reason="remaining independent scope span/support")
    # Actual guard revoke: remove all new red final-event witnesses, so
    # independent guard returns to biased original design. Old handle
    # stale even when subsequent higher revisions restore same coordinates.
    ss,prefix=selected_guard;before=g.state.handles;pred=g.predictions(ALL);ops=[]
    for s in ss:
        sid=s.tag+"-event-2."+prefix+"-red";ops.append(Revoke(_receipt(b.guard.owner._active[sid][0])))
    affected,_=g.transact("guard",ops);assert affected==[0] and not before[0].current()
    r=g.admit([0],allow_split=False);assert g.state.handles[0]is None
    for i,h in enumerate(before):
        if i>=2 and h is not None:assert g.state.handles[i] is h and h.current()
    # Restore actual supplied original source packets with revision1;
    # all states are from independently authored acquired samples.
    reops=[]
    for s in ss:
        p=paired(s.tag+"-event-2",prefix+"-red",s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time),revision=1)
        reops.append(Write(p,0))
    g.transact("guard",reops);rr=g.admit([0],allow_split=False)
    assert g.state.handles[0]is not None and not before[0].current() and g.state.handles[0]is not before[0]
    np.testing.assert_array_equal(g.predictions(ALL),pred)
    actual=measured(b,mem,q,g)
    return dict(recovered=True,records=records,guard_revoke=dict(receipts=len(ops),admission=r,affected=affected),
                guard_restore=dict(receipts=len(reops),admission=rr,actual=actual,old_handle_stale=True,exact_all=True),
                target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True),off_scope=exact_off_domain(g))

def test_no_downgrade(g):
    old=g.state;pre=g.predictions(ALL)
    try:g.admit([0],allow_split=False,fit_mode="strict")
    except ValueError:pass
    else:raise AssertionError("scope proof was downgraded")
    assert g.state is old and all(h.current()for h in old.active_handles)
    np.testing.assert_array_equal(g.predictions(ALL),pre)
    return True

def run(rep,mode="positive",enriched=True,hybrid=False):
    sa,sb=rep+1,rep+11;fa=special_family(sa)if mode=="biased"else family(sa);fb=family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    b=build_biased(rep+21,fa,fb,"phase_fit"if mode=="phase_fit"else"diagonal")if mode in ("biased","phase_fit")else build_split(rep+21,fa,fb,PHASE_ROUTE,"structured",enriched)
    lib=make((pa,pb));gates={};metrics={};off={}
    for name in ("strict","scope","naive"):
        g=Gate(b.gate,b.guard,lib,name);first=g.admit(allow_split=False)
        old=g.state.handles;pre=g.predictions(ALL[OWN!=0])
        if mode=="positive":r=g.admit([0],single_only=True)
        else:r=first
        np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
        assert all(g.state.handles[i] is h and h.current()for i,h in enumerate(old)if i>=2 and h is not None)
        gates[name]=g;metrics[name]=dict(initial=first,result=r,layout=g.layout(0));off[name]=exact_off_domain(g)
    if hybrid:
        h=HybridGate(b.gate,b.guard,lib);first=h.admit(allow_split=False,fit_mode="strict")
        old=h.state.handles;pre=h.predictions(ALL[OWN!=0])
        np.testing.assert_array_equal(pre,gates["strict"].predictions(ALL[OWN!=0]))
        r=h.admit([0],single_only=True,fit_mode="scope")if mode=="positive"else first
        np.testing.assert_array_equal(h.predictions(ALL[OWN!=0]),pre)
        assert all(h.state.handles[i] is z and z.current()for i,z in enumerate(old)if i>=2 and z is not None)
        assert all(h.proof_mode(z)=="strict"for z in h.state.active_handles if z.idx>=2)
        gates["hybrid"]=h;metrics["hybrid"]=dict(initial=first,result=r,layout=h.layout(0),proof_modes={str(z.idx):h.proof_mode(z)for z in h.state.active_handles});off["hybrid"]=exact_off_domain(h)
    print(json.dumps(dict(progress=rep,mode=mode,active={k:v["result"]["active"]for k,v in metrics.items()},heap={k:v["result"]["heap"]for k,v in metrics.items()})),file=sys.stderr,flush=True)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    actual={k:measured(b,mem,q,g)for k,g in gates.items()}
    audit=audit_rank(b,lib,WHOLE if mode!="positive"else PHASE_ROUTE,mode)
    out=dict(rep=rep,mode=mode,enriched=enriched,scope_counts=[sum(slot(s.cell)==0 for s in ss)for ss in (b.fit,b.cal,b.guard_samples)],
             source_a=source_a,source_b=source_b,target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),metrics=metrics,off_scope=off,actual=actual,
             rank_audit=audit,hybrid=hybrid,target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    active_gate=gates["hybrid"]if hybrid else gates["scope"]
    if mode=="positive"and active_gate.layout(0)==PHASE_ROUTE and all(active_gate.state.handles[i]is not None for i in (0,1)):
        out["lifecycle"]=lifecycle(b,active_gate,fa,fb,pa,pb,la,lb,ba[0],bb[0],mem,q,PHASE_ROUTE)
        out["off_scope_after"]=exact_off_domain(active_gate)
        if hybrid:
            assert all(active_gate.proof_mode(z)==("scope"if z.idx<2 else"strict")for z in active_gate.state.active_handles)
            out["after_proof_modes"]={str(z.idx):active_gate.proof_mode(z)for z in active_gate.state.active_handles}
            out["scope_downgrade_rejected"]=test_no_downgrade(active_gate)
    else:out["lifecycle"]=dict(skipped="scope not jointly qualified or biased diagnostic")
    if mode=="biased":
        # Explicitly record how many unseen held queries use an unobserved
        # off-diagonal combination. No held outcomes used by any fitting.
        samples=[s for s in b.w.held if slot(s.cell)==0]
        out["held_diagonal"]={"seen_subspace":sum(diagonal(s.cell)for s in samples),"off_subspace":sum(not diagonal(s.cell)for s in samples)}
        out["support_acquisition"]=acquire_support(b,active_gate,mem,q)
        if hybrid and out["support_acquisition"]["recovered"]:
            assert all(active_gate.proof_mode(z)==("scope"if z.idx<2 else"strict")for z in active_gate.state.active_handles)
            out["after_proof_modes"]={str(z.idx):active_gate.proof_mode(z)for z in active_gate.state.active_handles}
            out["scope_downgrade_rejected"]=test_no_downgrade(active_gate)
    return out
if __name__=="__main__":
    rep=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else"positive"
    print(json.dumps(run(rep,mode,"thin"not in sys.argv,"hybrid"in sys.argv)),flush=True)
