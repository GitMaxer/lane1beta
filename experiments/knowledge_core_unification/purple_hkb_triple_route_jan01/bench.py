"""Actual three-axis factorized vs bounded arbitrary lookup comparison."""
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
from ..purple_hkb_transfer_prior_jan01.target import compare as global_compare,predict as global_predict
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_mixed_transfer_jan01.gate import Gate as Fixed
from ..purple_hkb_mixed_transfer_jan01.read import predict as fixed_read
from ..purple_hkb_mixed_transfer_jan01.control import local_controls
from ..purple_hkb_switch_transfer_jan01.bench import packets
from ..purple_hkb_boolean_route_jan01.routes import HIDDEN as PAIR_HIDDEN
from .fixture import build_triple
from .routes import HIDDEN,SINGLE_CODES,PAIR_CODES,TRIPLE_CODES,formulas,WHOLE,side,descriptor,arity,mask_for,route_bytes
from .gate import Gate
from .read import predict
from .control import local_given_route,tree_lookup
from .lookup import discover
def measured(b,mem,q,gate,method="split"):
    hist=HistoryIndex.issue(b.w.prefix);r={"scope":{"near_exact":0,"refused":0},"outside":{"near_exact":0,"refused":0}};t=perf_counter()
    for j,s in enumerate(b.w.held):
        z={"split":predict,"fixed":fixed_read,"global":global_predict}[method](mem,request(s),8,gate,hist);key="scope"if slot(s.cell)==0 else"outside"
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
    route=g.layout(0);assert descriptor(route)==descriptor(hidden) and g.state.handles[0] is not None and g.state.handles[1]is not None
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
                   old_handles_stale=True,sibling_exact=True,proof_modes={str(h.idx):g.proof_mode(h)for h in g.state.active_handles},target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True))
    return summary

def exact_off_domain(g):
    checked=inside=0
    for h in g.state.active_handles:
        r=g.row(h.idx);m=mask_for(ALL,*r[:3]);z=g.leaf_values(h,ALL)
        assert np.isnan(z[~m]).all()and np.isfinite(z[m]).all()
        np.testing.assert_array_equal(z[m],g.predictions(ALL[m]))
        checked+=int((~m).sum());inside+=int(m.sum())
    return dict(refused_off_scope=checked,exact_inside=inside)

def init(b,lib,route_subset=None,max_arity=3,work_cap=30000000,proof_screen=True):
    g=Gate(b.gate,b.guard,lib);initial=g.admit(allow_split=False,fit_mode="strict");old=g.state.handles;pre=g.predictions(ALL[OWN!=0])
    r=g.admit([0],fit_mode="scope",route_subset=route_subset,max_arity=max_arity,work_cap=work_cap,proof_screen=proof_screen)
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    assert all(g.state.handles[i] is h and h.current()for i,h in enumerate(old)if i>=2 and h is not None)
    assert all(g.proof_mode(h)=="strict"for h in g.state.active_handles if h.idx>=2)
    return g,dict(initial=initial,split=r,route=g.layout(0),route_bytes=len(route_bytes(g.layout(0))),layout_bytes=len(g.state.layout),off_scope=exact_off_domain(g))

def acquire_missing_guard(b,g,mem,q,hidden):
    route=g.layout(0)
    if descriptor(route)!=descriptor(hidden)or not b.guard_reserve:return dict(skipped="target route not selected or reserve absent")
    s=b.guard_reserve[0];idx=side(s.cell,route);old=g.state.handles;pre=g.predictions(ALL)
    if old[idx] is not None or old[1-idx]is None:return dict(skipped="missing category did not isolate one child")
    ops=[];prefix=f"w{b.w.seed}-triple-guard-reserve"
    for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
        for group in ("red","blue"):
            p=paired(s.tag+"-event-"+str(j),prefix+"-"+group,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],place=("lab",s.context,s.time-2+j));ops.append(Write(p,None))
    affected,_=g.transact("guard",ops);assert not affected
    for i,h in enumerate(old):
        if h is not None:assert g.state.handles[i] is h and h.current()
    m=g.admit([0],force_layout=True,only=[idx]);assert g.state.handles[1-idx]is old[1-idx]
    outside=~mask_for(ALL,0,route,idx);np.testing.assert_array_equal(g.predictions(ALL[outside]),pre[outside])
    after=measured(b,mem,q,g);rec=g.state.handles[idx]is not None
    result=dict(acquired_receipts=len(ops),reserve_cell=s.cell,child=idx,affected=affected,admission=m,after=after,guard_check=exact_tape(g.guard,True),exact_unaffected=True,recovered=rec)
    if rec:
        # Actual revoke original missing triple evidence, then independently
        # reissue with higher revision. Child only; sibling exact.
        before=g.state.handles;pred=g.predictions(ALL);sid=s.tag+"-event-2."+prefix+"-red"
        affected,_=g.transact("guard",[Revoke(_receipt(b.guard.owner._active[sid][0]))]);assert affected==[idx]and not before[idx].current()
        r=g.admit([0],force_layout=True,only=[idx]);assert g.state.handles[idx]is None and g.state.handles[1-idx]is before[1-idx]
        p=paired(s.tag+"-event-2",prefix+"-red",s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time),revision=1)
        g.transact("guard",[Write(p,0)]);r2=g.admit([0],force_layout=True,only=[idx])
        assert g.state.handles[idx]is not None and not before[idx].current()and g.state.handles[1-idx]is before[1-idx]
        np.testing.assert_array_equal(g.predictions(ALL),pred)
        result.update(revoke=dict(affected=affected,admission=r),restore=dict(admission=r2,exact_all=True,old_stale=True,actual=measured(b,mem,q,g)),off_scope=exact_off_domain(g))
    return result

def run(rep,mode,hidden,enriched,screen_compare=False):
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    b=build_triple(rep+21,fa,fb,hidden,mode,enriched);lib=make((pa,pb));g,r=init(b,lib)
    ref=None;ref_result=None
    if screen_compare:
        ref,ref_result=init(b,lib,proof_screen=False)
        np.testing.assert_array_equal(g.predictions(ALL),ref.predictions(ALL))
        assert descriptor(g.layout(0))==descriptor(ref.layout(0))
    print(json.dumps(dict(progress=rep,mode=mode,route=g.layout(0),descriptor=descriptor(g.layout(0)),heap=r["split"]["heap"],active=r["split"]["active"],
                          support=b.support_plan)),file=sys.stderr,flush=True)
    pair,pr=init(b,lib,max_arity=2)
    route2,lup2=discover(b.gate.tape,lib,max_arity=2);lookup2,lr2=init(b,lib,route_subset=route2,max_arity=2,work_cap=30000000-lup2["work"])
    route3,lup3=discover(b.gate.tape,lib,max_arity=3);lookup3,lr3=init(b,lib,route_subset=route3,max_arity=3,work_cap=30000000-lup3["work"])
    # Interpretability-guided route is optional, no arbitrary route gets
    # called a Boolean formula merely because source/cal/guard qualified.
    simple={descriptor(k):k for k in SINGLE_CODES+PAIR_CODES+TRIPLE_CODES}
    guided_routes=tuple(sorted(set(SINGLE_CODES)|{simple[descriptor(k)]for k in route3 if descriptor(k)in simple}))
    guided,gd=init(b,lib,route_subset=guided_routes,work_cap=30000000-lup3["work"])
    fixed=Fixed(b.gate,b.guard,lib);fr=fixed.admit()
    # Strong target-only local model granted the discovered actual route.
    route=g.layout(0) if g.layout(0)!=WHOLE else lookup3.layout(0)
    lcs=local_given_route(b.gate.tape,b.guard.tape,route,rep);lc=local_controls(b.gate.tape,b.guard.tape,rep);tree=tree_lookup(b.gate.tape,b.guard.tape)
    caps,metrics,specs=global_compare(b.gate.tape,b.guard.tape,pa,pb,rep)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    actual={name:measured(b,mem,q,gate,method)for name,gate,method in (("factor",g,"split"),("pair",pair,"split"),("lookup2",lookup2,"split"),("lookup3",lookup3,"split"),("guided",guided,"split"),("fixed",fixed,"fixed"))}
    cache={};glob={}
    for name in metrics:
        cap=caps.get(name);key=id(cap)
        if key not in cache:cache[key]=measured(b,mem,q,cap,"global")
        glob[name]=cache[key]
    # Post-selection metadata-only feasibility diagnostic, never used to
    # choose a route. Disjoint fit/cal/guard/held source addresses impose a
    # real finite-capacity floor, especially a rare 1/8 conjunction leaf.
    axes,_=descriptor(hidden);support_bound=[]
    for v in (0,1):
        cells=ALL[mask_for(ALL,0,hidden,v)];joint=len({tuple(int(z[k])for k in axes)for z in cells});held_n=sum(slot(s.cell)==0 and side(s.cell,hidden)==v for s in b.w.held)
        required=6+2*max(12,joint)
        support_bound.append(dict(side=v,allowed_cells=len(cells),allowed_joint_categories=joint,minimum_disjoint_source_cells=required,held_occupancy=held_n,
                                  capacity_possible=len(cells)-held_n>=required,
                                  observed_counts=[sum(slot(s.cell)==0 and side(s.cell,hidden)==v for s in ss)for ss in (b.fit,b.cal,b.guard_samples)]))
    result=dict(rep=rep,mode=mode,screen_compare=screen_compare,screen_reference=ref_result,hidden=hidden,hidden_descriptor=descriptor(hidden),enriched=enriched,support_plan=b.support_plan,support_bound=support_bound,
                target_counts=[len(b.fit),len(b.cal),len(b.guard_samples)],scope_counts=[sum(slot(s.cell)==0 for s in ss)for ss in (b.fit,b.cal,b.guard_samples)],
                target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),source_a=source_a,source_b=source_b,
                factor=r,pair=pr,lookup2=lr2,lookup3=lr3,guided=gd,fixed=fr,discovery2=lup2,discovery3=lup3,actual=actual,
                local_given_route_controls=lcs,local_controls=lc,tree_lookup=tree,global_controls=metrics,global_actual=glob,
                target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    life_gate=None
    if mode=="structured":
        for name,candidate in (("factor",g),("lookup3",lookup3)):
            if descriptor(candidate.layout(0))==descriptor(hidden)and all(candidate.state.handles[i]is not None for i in (0,1)):
                life_gate=candidate;result["lifecycle_arm"]=name;break
    if life_gate is not None:
        result["lifecycle"]=lifecycle(b,life_gate,fa,fb,pa,pb,la,lb,ba[0],bb[0],mem,q,hidden)
        result["off_scope_after"]=exact_off_domain(life_gate)
    else:result["lifecycle"]=dict(skipped="scope not jointly qualified")
    if mode=="guard_hole":
        candidate=g if descriptor(g.layout(0))==descriptor(hidden)else lookup3
        result["guard_acquisition"]=acquire_missing_guard(b,candidate,mem,q,hidden)
    return result
if __name__=="__main__":
    rep=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else"structured";hidx=int(sys.argv[3])if len(sys.argv)>3 else 0;hidden=HIDDEN[hidx]if hidx>=0 else PAIR_HIDDEN[0]
    print(json.dumps(run(rep,mode,hidden,"rich"if"rich"in sys.argv else"thin"not in sys.argv,"screen_compare"in sys.argv)),flush=True)
