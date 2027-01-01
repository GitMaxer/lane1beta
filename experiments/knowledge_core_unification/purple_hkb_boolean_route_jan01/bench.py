"""Preregistered actual target evidence-led subdomain split and controls."""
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
from ..purple_hkb_mixed_transfer_jan01.library import make,ObjectLibrary
from ..purple_hkb_mixed_transfer_jan01.gate import Gate as Fixed
from ..purple_hkb_mixed_transfer_jan01.read import predict as fixed_read
from ..purple_hkb_mixed_transfer_jan01.control import local_controls
from ..purple_hkb_switch_transfer_jan01.bench import revised,packets
from .fixture import build_split
from .routes import HIDDEN,SINGLE_CODES,PAIR_CODES,WHOLE,side,decode,arity
from .gate import Gate,mask_for,unpack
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
    route=g.layout(0);assert route==hidden and g.state.handles[0] is not None and g.state.handles[1]is not None
    old=g.state.handles;orig=g.predictions(ALL);scope=mask_for(ALL,0,route,0);wo=b.w
    # Actual source A conflict: other child B and all B domains stay exact.
    source=ba.gate;s=ba.fit[0];prefix=f"w{ba.w.seed}-fit";event="split-source-A-conflict"
    source.transact([Write(paired(event,prefix+"-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time)),None)for grp in ("red","blue")])
    before=unpack(g.state.table);dep=[r[0]*2+r[2]for r in before if r[3]==0];outside=[r[0]*2+r[2]for r in before if r[3]==1]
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
    prior_rows=unpack(g.state.table);dep3=[r[0]*2+r[2]for r in prior_rows if r[3]==1];out3=[r[0]*2+r[2]for r in prior_rows if r[3]==0]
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

def acquire_missing_guard(b,g,mem,q,route):
    if g.layout(0)!=route or not b.guard_reserve:return dict(skipped="target route not selected or reserve absent")
    s=b.guard_reserve[0];idx=side(s.cell,route);old=g.state.handles;pre=g.predictions(ALL)
    if old[idx] is not None or old[1-idx]is None:return dict(skipped="missing category did not isolate one child")
    ops=[]
    for j,pred in enumerate((s.before_pred,s.middle_pred,s.target_pred)):
        for group in ("red","blue"):
            p=paired(s.tag+"-event-"+str(j),f"w{b.w.seed}-guard-reserve-"+group,s.partition,s.ids[j],pred,s.ids[j+1],s.states[j],s.states[j+1],
                     place=("lab",s.context,s.time-2+j))
            ops.append(Write(p,None))
    affected,_=g.transact("guard",ops);assert not affected
    for i,h in enumerate(old):
        if h is not None:assert g.state.handles[i] is h and h.current()
    m=g.admit([0],force_layout=True,only=[idx]);assert g.state.handles[1-idx]is old[1-idx]
    recovered=g.state.handles[idx]is not None
    outside=~mask_for(ALL,0,route,idx);np.testing.assert_array_equal(g.predictions(ALL[outside]),pre[outside])
    after=measured(b,mem,q,g)
    return dict(acquired_receipts=len(ops),reserve_cell=s.cell,child=idx,affected=affected,admission=m,after=after,guard_check=exact_tape(g.guard,True),exact_unaffected=True,recovered=recovered)

def run(rep,mode,hidden,enriched):
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    b=build_split(rep+21,fa,fb,hidden,mode,enriched);lib=make((pa,pb));g=Gate(b.gate,b.guard,lib);old=g.admit(allow_split=False);before=g.state.handles;pred=g.predictions(ALL[OWN!=0]);r=g.admit([0]);
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pred)
    assert all(g.state.handles[i] is h and h.current()for i,h in enumerate(before)if i>=2 and h is not None)
    print(json.dumps(dict(progress=rep,layout=g.layout(0),decoded=decode(g.layout(0)),mode=mode,fit=len(b.fit),cal=len(b.cal),guard=len(b.guard_samples),active=r["active"],heap=r["heap"])),file=sys.stderr,flush=True)
    fixed=Fixed(b.gate,b.guard,lib);f=fixed.admit()
    singleA=Fixed(b.gate,b.guard,make((pa,)));a=singleA.admit();singleB=Fixed(b.gate,b.guard,make((pb,)));cb=singleB.admit()
    no_split=Gate(b.gate,b.guard,lib);ns=no_split.admit(allow_split=False)
    single_axis=Gate(b.gate,b.guard,lib);single_axis.admit(allow_split=False);sa=single_axis.admit([0],single_only=True)
    lookup=Gate(b.gate,b.guard,lib);lookup.admit(allow_split=False);routes,lup=discover(b.gate.tape,lib);lu=lookup.admit([0],route_subset=routes,work_cap=30000000-lup["work"])
    guided=Gate(b.gate,b.guard,lib);guided.admit(allow_split=False)
    # Exact fit-only lookup discovers arbitrary categorical masks, then
    # retain only preregistered Boolean formulas; all simple single-axis
    # routes remain candidates. Independent actual guard still mandatory.
    pruned=tuple(r for r in routes if r in PAIR_CODES)
    gd=guided.admit([0],route_subset=SINGLE_CODES+pruned,work_cap=30000000-lup["work"])


    # Equal data and model cap, strongest local and global target-only
    # controls; no held-based choice. Fixed two-prior uses same source corpus.
    lc=local_controls(b.gate.tape,b.guard.tape,rep);lcs=local_given_route(b.gate.tape,b.guard.tape,g.layout(0),rep);tree=tree_lookup(b.gate.tape,b.guard.tape)
    caps,metrics,specs=global_compare(b.gate.tape,b.guard.tape,pa,pb,rep)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    actual={name:measured(b,mem,q,gate,method)for name,gate,method in (("adaptive",g,"split"),("packed_no_split",no_split,"split"),("fixed",fixed,"fixed"),("single_axis",single_axis,"split"),("unrestricted_lookup",lookup,"split"),("guided",guided,"split"),("single_A",singleA,"fixed"),("single_B",singleB,"fixed"))}
    cache={};glob={}
    for name in metrics:
        cap=caps.get(name);key=id(cap)
        if key not in cache:cache[key]=measured(b,mem,q,cap,"global")
        glob[name]=cache[key]
    result=dict(rep=rep,mode=mode,hidden=hidden,enriched=enriched,actual_layout=g.layout(0),source_a=source_a,source_b=source_b,
                target_counts=[len(b.fit),len(b.cal),len(b.guard_samples)],scope_counts=[sum(slot(s.cell)==0 for s in ss)for ss in (b.fit,b.cal,b.guard_samples)],
                target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),split=r,initial_fixed=old,fixed=f,single_axis=sa,lookup=lu,lookup_discovery=lup,lookup_layout=lookup.layout(0),guided=gd,guided_layout=guided.layout(0),guided_candidates=len(pruned),tree_lookup=tree,single_A=a,single_B=cb,no_split=ns,actual=actual,
                local_controls=lc,local_given_route_controls=lcs,global_controls=metrics,global_actual=glob,target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    if mode=="structured"and g.layout(0)==hidden and all(g.state.handles[i]is not None for i in (0,1)):
        result["lifecycle_arm"]="adaptive";result["lifecycle"]=lifecycle(b,g,fa,fb,pa,pb,la,lb,ba[0],bb[0],mem,q,hidden)
    elif mode=="structured"and lookup.layout(0)==hidden and all(lookup.state.handles[i]is not None for i in (0,1)):
        result["lifecycle_arm"]="unrestricted_lookup";result["lifecycle"]=lifecycle(b,lookup,fa,fb,pa,pb,la,lb,ba[0],bb[0],mem,q,hidden)
    else:result["lifecycle"]=dict(skipped="scope not jointly qualified")
    if mode=="guard_hole":result["guard_acquisition"]=acquire_missing_guard(b,g,mem,q,hidden)
    return result
if __name__=="__main__":
    rep=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else"structured";hidx=int(sys.argv[3])if len(sys.argv)>3 else 0;hidden=HIDDEN[hidx]if hidx>=0 else SINGLE_CODES[0]
    print(json.dumps(run(rep,mode,hidden,"balanced"if"balanced"in sys.argv else"rich"if"rich"in sys.argv else"thin"not in sys.argv)),flush=True)
