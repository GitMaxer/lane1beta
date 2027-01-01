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
from .fixture import build_split,side,CANDIDATES
from .gate import Gate,NONE,mask_for,unpack
from .read import predict
from .control import local_split

def measured(b,mem,q,gate,method="split"):
    hist=HistoryIndex.issue(b.w.prefix);r={"scope":{"near_exact":0,"refused":0},"outside":{"near_exact":0,"refused":0}};t=perf_counter()
    for j,s in enumerate(b.w.held):
        z={"split":predict,"fixed":fixed_read,"global":global_predict}[method](mem,request(s),8,gate,hist);key="scope"if slot(s.cell)==0 else"outside"
        assert not z.execution_permitted
        if z.status=="hypothesis":
            assert z.level is None and len(z.source_pins)==4 and all("-held-"in v[0]for v in z.source_pins)
            err=float(np.max(np.abs(np.asarray(z.weights)-q[j])))
            assert err<1e-6,(method,key,err);r[key]["near_exact"]+=1
        else:
            assert z.weights is None;r[key]["refused"]+=1
    r["read_ms"]=(perf_counter()-t)*1000;return r

def lifecycle(b,g,fa,fb,pa,pb,la,lb,ba,bb,mem,q,hidden):
    # True realised split required; use model-chosen layout to construct
    # local update target (not hidden target labels).
    k,m=g.layout(0);assert (k,m)==hidden and g.state.handles[0] is not None and g.state.handles[1]is not None
    old=g.state.handles;orig=g.predictions(ALL);scope=mask_for(ALL,0,k,m,0);wo=b.w
    # Actual source A conflict: other child B and all B domains stay exact.
    source=ba.gate;s=ba.fit[0];prefix=f"w{ba.w.seed}-fit";event="split-source-A-conflict"
    source.transact([Write(paired(event,prefix+"-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time)),None)for grp in ("red","blue")])
    before=unpack(g.state.table);dep=[r[0]*2+r[3]for r in before if r[4]==0];outside=[r[0]*2+r[3]for r in before if r[4]==1]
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
    def child(samples):return [z for z in samples if slot(z.cell)==0 and side(z.cell,k,m)==0]
    ops=packets(wo,child(b.fit),0,mb,"related",f"w{wo.seed}-fit",1)+packets(wo,child(b.cal),0,mb,"related",f"w{wo.seed}-cal",1)
    affected,_=g.transact("target",ops);assert affected==[0] and not old[0].current()and old[1].current()
    rr=g.admit([0],force_layout=True,only=[0]);assert g.state.handles[0]is None and old[1].current()
    np.testing.assert_array_equal(g.predictions(ALL[~scope]),orig[~scope])
    # Delayed guard mismatch actual target API refuses changed child.
    for s in child(wo.held):
        z=predict(mem,request(s),8,g,HistoryIndex.issue(wo.prefix));assert z.weights is None
    guard_ops=packets(wo,child(b.guard_samples),0,mb,"related",f"w{wo.seed}-guard-cal",1)
    g.transact("guard",guard_ops);z=g.admit([0],force_layout=True,only=[0]);assert g.state.handles[0]is not None and g.row(0)[4]==1 and old[1]is g.state.handles[1] and old[1].current()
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
    prior_rows=unpack(g.state.table);dep3=[r[0]*2+r[3]for r in prior_rows if r[4]==1];out3=[r[0]*2+r[3]for r in prior_rows if r[4]==0]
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

def run(rep,mode,hidden,enriched):
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    b=build_split(rep+21,fa,fb,hidden,mode,enriched);lib=make((pa,pb));g=Gate(b.gate,b.guard,lib);old=g.admit(allow_split=False);before=g.state.handles;pred=g.predictions(ALL[OWN!=0]);r=g.admit([0]);
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pred)
    assert all(g.state.handles[i] is h and h.current()for i,h in enumerate(before)if i>=2 and h is not None)
    print(json.dumps(dict(progress=rep,layout=g.layout(0),mode=mode,fit=len(b.fit),cal=len(b.cal),guard=len(b.guard_samples),active=r["active"],heap=r["heap"])),file=sys.stderr,flush=True)
    fixed=Fixed(b.gate,b.guard,lib);f=fixed.admit()
    singleA=Fixed(b.gate,b.guard,make((pa,)));a=singleA.admit();singleB=Fixed(b.gate,b.guard,make((pb,)));cb=singleB.admit()
    no_split=Gate(b.gate,b.guard,lib);ns=no_split.admit(allow_split=False)
    # Equal data and model cap, strongest local and global target-only
    # controls; no held-based choice. Fixed two-prior uses same source corpus.
    lc=local_controls(b.gate.tape,b.guard.tape,rep);lcs=local_split(b.gate.tape,b.guard.tape,rep)
    caps,metrics,specs=global_compare(b.gate.tape,b.guard.tape,pa,pb,rep)
    mem=HybridMemory.acquire(b.w.prefix,tuple(SCHEMA),width=512,seed=b.w.seed);_,_,q,_,_=law_facts(b.w,mem)
    actual={name:measured(b,mem,q,gate,method)for name,gate,method in (("adaptive",g,"split"),("packed_no_split",no_split,"split"),("fixed",fixed,"fixed"),("single_A",singleA,"fixed"),("single_B",singleB,"fixed"))}
    cache={};glob={}
    for name in metrics:
        cap=caps.get(name);key=id(cap)
        if key not in cache:cache[key]=measured(b,mem,q,cap,"global")
        glob[name]=cache[key]
    result=dict(rep=rep,mode=mode,hidden=hidden,enriched=enriched,actual_layout=g.layout(0),source_a=source_a,source_b=source_b,
                target_counts=[len(b.fit),len(b.cal),len(b.guard_samples)],scope_counts=[sum(slot(s.cell)==0 for s in ss)for ss in (b.fit,b.cal,b.guard_samples)],
                target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard),split=r,initial_fixed=old,fixed=f,single_A=a,single_B=cb,no_split=ns,actual=actual,
                local_controls=lc,local_split_controls=lcs,global_controls=metrics,global_actual=glob,target_check=exact_tape(b.gate.tape,True),guard_check=exact_tape(b.guard.tape,True))
    if mode=="structured"and g.layout(0)==hidden and all(g.state.handles[i]is not None for i in (0,1)):
        result["lifecycle"]=lifecycle(b,g,fa,fb,pa,pb,la,lb,ba[0],bb[0],mem,q,hidden)
    else:result["lifecycle"]=dict(skipped="scope not jointly qualified")
    return result
if __name__=="__main__":
    rep=int(sys.argv[1]);mode=sys.argv[2]if len(sys.argv)>2 else"structured";hidden=(int(sys.argv[3]),int(sys.argv[4]))if len(sys.argv)>4 else(5,1)
    print(json.dumps(run(rep,mode,hidden,"thin"not in sys.argv)),flush=True)
