"""Actual paired classic/full SHA read vs strict issued fast capability.

Same independently authored source priors, two identical target fixtures
for matched real source mutations. Full audit and cold independent rebuild.
No external/resealed State or source stamp adoption.
"""
from dataclasses import replace
from time import perf_counter
from hashlib import sha256
from collections import Counter
import json,sys,resource
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as base_tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,variant
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue,PriorAdmission
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_patch_bank_jan01.bank import ALL,heap
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_mixed_transfer_jan01.library import make as classic_make
from ..purple_hkb_boolean_route_jan01.fixture import build_split
from ..purple_hkb_boolean_route_jan01.routes import side,mask_for
from ..purple_hkb_switch_transfer_jan01.bench import packets
from ..purple_hkb_scope_identifiability_jan01.fixture import PHASE_ROUTE
from ..purple_hkb_scope_identifiability_jan01.read import predict
from ..purple_hkb_scope_identifiability_jan01.hybrid_gate import proof
from .authority import Issuer,Stamp
from .library import FastLibrary,make
from .classic_gate import Gate as Classic
from .fast_gate import Gate as Fast,Handle,single_pass,unpack
from .scale_fixture import build_scale

def tape_memory(g):
    m=base_tape_memory(g)
    if type(g)is Issuer:
        seen=set();owner=heap(g.owner,seen);guard=heap(g.guard,seen);incidence=heap(g.incidence,seen);tape=heap(g.tape,seen);backing=g.backing_heap(seen)
        m.update(owner_heap=owner,guard_heap=guard,incidence_heap=incidence,tape_additional_heap=tape+backing,
                 private_backing_heap=backing,total_heap=owner+guard+incidence+tape+backing)
    return m
def source_summary_metered(bundles,prior,report):
    r=source_summary(bundles,prior,report)
    for row,b in zip(r["owners"],bundles):row["source_memory"]=tape_memory(b.gate)
    r["source_heap_total"]=sum(row["source_memory"]["total_heap"]for row in r["owners"])
    return r
def wrap(bundle):
    t=perf_counter();old=tape_memory(bundle.gate);bundle.gate=Issuer(bundle.gate);new=tape_memory(bundle.gate)
    meta=dict(target_ms=(perf_counter()-t)*1000,old_heap=old["total_heap"],new_heap=new["total_heap"],extra_heap=new["total_heap"]-old["total_heap"])
    if bundle.guard is not None:
        t=perf_counter();old=tape_memory(bundle.guard);bundle.guard=Issuer(bundle.guard);new=tape_memory(bundle.guard)
        meta.update(guard_ms=(perf_counter()-t)*1000,guard_old_heap=old["total_heap"],guard_new_heap=new["total_heap"],guard_extra_heap=new["total_heap"]-old["total_heap"])
    return meta

def initialize(b,g):
    r0=g.admit(allow_split=False,fit_mode="strict");old=g.state.handles;pre=g.predictions(ALL[OWN!=0])
    r=g.admit([0],single_only=True,fit_mode="scope");assert g.layout(0)==PHASE_ROUTE and all(g.state.handles[i]is not None for i in (0,1))
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=0]),pre)
    assert all(g.state.handles[i] is h and h.current()for i,h in enumerate(old)if i>=2 and h is not None)
    return dict(initial=r0,split=r,heap=g.size())

def equality(c,f):
    assert c.state.layout==f.state.layout and c.state.proof_modes==f.state.proof_modes and c.state.table==f.state.table
    assert [h.idx for h in c.state.active_handles]==[h.idx for h in f.state.active_handles]
    np.testing.assert_array_equal(c.predictions(ALL),f.predictions(ALL))
    for h in f.state.active_handles:
        r=f.row(h.idx);m=mask_for(ALL,*r[:3]);z=f.leaf_values(h,ALL);assert np.isnan(z[~m]).all()
    return len(f.state.active_handles)

def actual_read(b,g,mem,truth):
    t=perf_counter();hist=HistoryIndex.issue(b.w.prefix);out=[];near=refused=wrong=0
    for j,s in enumerate(b.w.held):
        r=predict(mem,request(s),8,g,hist);assert not r.execution_permitted
        if r.status=="hypothesis":
            err=float(np.max(np.abs(np.asarray(r.weights)-truth[j])));near+=err<1e-6;wrong+=err>=1e-6
            assert r.level is None and len(r.source_pins)==4 and all("-held-"in p[0]for p in r.source_pins)
        else:assert r.weights is None;refused+=1
        out.append((r.status,r.feature,r.weights,r.source_pins,r.level,r.model_proof,r.cal_residual,r.alpha,r.execution_permitted))
    return out,dict(near_exact=int(near),refused=refused,wrong=int(wrong),wall_ms=(perf_counter()-t)*1000)

def perf_pair(bc,bf,c,f,mc,mf,qc,qf,reps=2,scalar_n=512):
    a=ALL[np.random.default_rng(bf.w.seed+193).permutation(len(ALL))[:scalar_n]];scalar=[];batch=[];reads=[]
    for z in range(reps):
        order=(c,f)if z%2==0 else(f,c);out={}
        for g in order:
            t=perf_counter();v=np.array([g.alpha(tuple(x))for x in a]);out[id(g)]=(v,(perf_counter()-t)*1000)
        np.testing.assert_array_equal(out[id(c)][0],out[id(f)][0]);scalar.append(dict(classic=out[id(c)][1],fast=out[id(f)][1]))
        out={}
        for g in order:
            t=perf_counter()
            for _ in range(10):v=g.predictions(ALL)
            out[id(g)]=(v,(perf_counter()-t)*1000)
        np.testing.assert_array_equal(out[id(c)][0],out[id(f)][0]);batch.append(dict(classic=out[id(c)][1],fast=out[id(f)][1]))
        out={}
        for g in order:
            b,m,q=(bc,mc,qc)if g is c else(bf,mf,qf);out[id(g)]=actual_read(b,g,m,q)
        assert out[id(c)][0]==out[id(f)][0] and out[id(f)][1]["wrong"]==0
        reads.append(dict(classic=out[id(c)][1],fast=out[id(f)][1]))
    return dict(scalar_queries=scalar_n,reps=reps,scalar=scalar,batch_grids=10,batch=batch,actual=reads)

def transact_pair(c,f,which,oc,of):
    results=[]
    for g,ops in ((c,oc),(f,of)):
        t=perf_counter();affected,r=g.transact(which,ops);total=(perf_counter()-t)*1000
        results.append(dict(affected=affected,total_ms=total,source_ms=r["source_ms"],tape_ms=r["tape_ms"],post_source_ms=total-r["source_ms"]-r["tape_ms"],extra=r))
    assert results[0]["affected"]==results[1]["affected"];equality(c,f)
    # Independent reference per-leaf full receipt proof matches single-pass.
    ss,n=single_pass(f.tape if which=="target"else f.guard,f.state)
    assert all(p==proof(f.tape if which=="target"else f.guard,*k)for k,p in ss.items())
    return dict(classic=results[0],fast=results[1],proof_scan_check=n)

def admit_pair(c,f,parents,only):
    out=[]
    for g in (c,f):
        t=perf_counter();r=g.admit(parents,force_layout=True,only=only);out.append(dict(admission=r,total_ms=(perf_counter()-t)*1000))
    equality(c,f);return dict(classic=out[0],fast=out[1])

def child_samples(b,samples,v=0):return [z for z in samples if slot(z.cell)==0 and side(z.cell,PHASE_ROUTE)==v]
def revision_ops(b,samples,mat,prefix,rev):return packets(b.w,samples,0,mat,"related",prefix,rev)
def target_switch(bc,bf,c,f,fb,mc,mf):
    oldc=c.state.handles;oldf=f.state.handles;pre=f.predictions(ALL);scope=mask_for(ALL,0,PHASE_ROUTE,0)
    ops=[]
    for b in (bc,bf):
        mat=variant(b.w,fb,"related");ops.append(revision_ops(b,child_samples(b,b.fit),mat,f"w{b.w.seed}-fit",1)+revision_ops(b,child_samples(b,b.cal),mat,f"w{b.w.seed}-cal",1))
    target=[]
    for j in range(0,len(ops[0]),60):target.append(transact_pair(c,f,"target",ops[0][j:j+60],ops[1][j:j+60]))
    assert not oldc[0].current()and not oldf[0].current() and oldc[1].current()and oldf[1].current()
    delay=admit_pair(c,f,[0],[0]);assert c.state.at(0)is None and f.state.at(0)is None
    guard=[]
    for b in (bc,bf):
        mat=variant(b.w,fb,"related");guard.append(revision_ops(b,child_samples(b,b.guard_samples),mat,f"w{b.w.seed}-guard-cal",1))
    gr=[]
    for j in range(0,len(guard[0]),60):gr.append(transact_pair(c,f,"guard",guard[0][j:j+60],guard[1][j:j+60]))
    opened=admit_pair(c,f,[0],[0]);assert f.state.at(0)is not None and f.row(0)[3]==1
    assert all(f.state.at(i)is h and h.current()for i,h in enumerate(oldf)if i!=0 and h is not None)
    np.testing.assert_array_equal(f.predictions(ALL[~scope]),pre[~scope])
    qs=[]
    for b,m in ((bc,mc),(bf,mf)):
        mat=variant(b.w,fb,"related")
        for op in revision_ops(b,child_samples(b,b.w.held),mat,f"w{b.w.seed}-held-truth",1):b.w.truth.write(op.packet,expected_prior=op.expected_prior)
        qs.append(law_facts(b.w,m)[2])
    return dict(target=target,delayed=delay,guard=gr,opened=opened,exact_unaffected=True),tuple(qs)

def rollback_pair(bc,bf,c,f):
    meta=[]
    for b,g in ((bc,c),(bf,f)):
        s=next(x for x in b.fit if slot(x.cell)==2);pre=g.state;stamp=b.gate.tape.token;root=b.gate.tape.roots;v=b.gate.tape.versions;epoch=b.gate.owner._atlas.epoch
        ops=packets(b.w,[s],2,variant(b.w,family(b.w.seed),"related"),"related",f"w{b.w.seed}-fit",1)
        # second stale receipt after first valid write. Exact rollback.
        ops[1]=replace(ops[1],expected_prior=99)
        t=perf_counter()
        try:g.transact("target",ops)
        except ValueError:pass
        else:raise AssertionError("partial stale source write committed")
        assert g.state is pre and b.gate.tape.token is stamp and b.gate.tape.roots is root and b.gate.tape.versions is v and b.gate.owner._atlas.epoch==epoch
        assert all(h.current()for h in pre.active_handles)
        meta.append(dict(wall_ms=(perf_counter()-t)*1000,exact_rollback=True))
    equality(c,f);return dict(classic=meta[0],fast=meta[1])

def source_conflict(c,f,bundle,prior,laws,fam):
    sg=bundle.gate;s=bundle.fit[0];prefix=f"w{bundle.w.seed}-fit";event=f"issued-fast-source-conflict-{fam}"
    pre=f.predictions(ALL);old=f.state.handles;dep=[h.idx for h in f.state.active_handles if f.row(h.idx)[3]==fam];outside=[h.idx for h in f.state.active_handles if f.row(h.idx)[3]!=fam]
    assert dep and outside
    sg.transact([Write(paired(event,prefix+"-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time)),None)for grp in ("red","blue")])
    assert all(not old[i].current()for i in dep)and all(old[i].current()for i in outside)
    equality(c,f)
    assert sorted(c.invalidate_sources())==sorted(f.invalidate_sources())==sorted(dep)
    sg.transact([Revoke(_receipt(sg.owner._active[event+"."+prefix+"-"+grp][0]))for grp in ("red","blue")])
    assert not prior.current()and all(not old[i].current()for i in dep)
    p2=issue(prior.base,prior.axis,[rebind(l)for l in laws]);t=perf_counter();c.replace_prior(fam,p2);classic_reissue_ms=(perf_counter()-t)*1000
    t=perf_counter();f.replace_prior(fam,p2);fast_reissue_ms=(perf_counter()-t)*1000
    result=admit_pair(c,f,sorted({i//2 for i in dep}),dep)
    assert all(f.state.at(i)is old[i]and old[i].current()for i in outside)and all(not old[i].current()for i in dep)
    np.testing.assert_array_equal(f.predictions(ALL),pre);return dict(dependent=dep,unaffected=outside,admission=result,exact=True,classic_prior_reissue_ms=classic_reissue_ms,fast_prior_reissue_ms=fast_reissue_ms,source_audit=sg.audit())

def same_value_wide(bc,bf,c,f):
    # Actual receipt revisions in multiple active outside parents, same
    # factual content and fresh provenance. Also edit an inactive parent
    # separately to test exact old capabilities with a changed authority.
    pre=f.predictions(ALL);old=f.state.handles;all_ops=[]
    for b in (bc,bf):
        ops=[]
        for i in (1,2,4,5,7):
            s=next(x for x in b.fit if slot(x.cell)==i)
            for grp in ("red","blue"):
                p=paired(s.tag+"-event-2",f"w{b.w.seed}-fit-"+grp,s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time),revision=1)
                ops.append(Write(p,0))
        all_ops.append(ops)
    r=transact_pair(c,f,"target",*all_ops);affected=r["fast"]["affected"];assert affected==[2,4,8,10,14]
    rr=admit_pair(c,f,[1,2,4,5,7],affected);np.testing.assert_array_equal(f.predictions(ALL),pre)
    assert all(not old[i].current()for i in affected)
    old=f.state.handles;ops=[]
    for b in (bc,bf):
        s=next(x for x in b.fit if slot(x.cell)==3)
        p=paired(s.tag+"-event-2",f"w{b.w.seed}-fit-red",s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time),revision=1)
        ops.append([Write(p,0)])
    z=transact_pair(c,f,"target",*ops);assert not z["fast"]["affected"]and all(f.state.at(i)is h and h.current()for i,h in enumerate(old)if h is not None)
    return dict(wide_revision=r,wide_reissue=rr,inactive_revision=z,exact=True)

def negatives(f):
    old=f.state;h=old.active_handles[0];assert h.current();out={}
    # External equal-bytes and forged state, even with exact existing handles.
    f.state=replace(old);assert not f.current()and not h.current()
    for fn in (f.audit_full,f.cold_rebuild):
        try:fn();raise AssertionError("resealed state accepted")
        except ValueError:pass
    f.state=old;assert f.current()and h.current();out["equal_state_clone_refused"]=True
    assert not Handle(f,h.idx).current()and not hasattr(f,"_publish")
    out["forged_handle_refused"]=True
    # External library copy/reseal factory is unavailable.
    try:replace(old.library);raise AssertionError("library external replace accepted")
    except (ValueError,TypeError):pass
    out["external_library_copy_refused"]=True
    # Equal contents roots/stamp not same issued objects.
    t=f.tape;roots=t.roots;stamp=t.token
    t.roots=tuple(list(roots));assert t.roots is not roots and not f.current()and not h.current();t.roots=roots
    t.token=replace(stamp);assert not f.current()and not h.current();t.token=stamp;assert f.current()and h.current()
    out["equal_root_and_stamp_clones_refused"]=True
    # Foreign authority substitution, even if it exposes identical source
    # token bytes through a compatible-looking interface, is not issued.
    actual=f.actual
    class Foreign:
        tape=actual.tape
        def current(self):return True
    f.actual=Foreign();assert not f.current()and not h.current();f.actual=actual;assert f.current()and h.current()
    out["foreign_authority_refused"]=True
    # Scope proof class cannot downgrade even with current source evidence.
    try:f.admit([0],allow_split=False,fit_mode="strict");raise AssertionError("downgrade")
    except ValueError:pass
    assert f.state is old and h.current();out["downgrade_refused"]=True
    # Actual source prior stamp clone affects only dependent family.
    source=old.library.source_tapes(0)[0];t=source.tape;stamp=t.token;dep=[z for z in old.active_handles if f.row(z.idx)[3]==0];other=[z for z in old.active_handles if f.row(z.idx)[3]==1]
    t.token=replace(stamp);assert all(not z.current()for z in dep)and all(z.current()for z in other);t.token=stamp;assert all(z.current()for z in old.active_handles)
    out["source_stamp_clone_local_refused"]=True
    return out

def bypass(f,b):
    # Actual legitimate base mutation, but bypasses issued authority. No
    # fast re-seal or external State adoption. End-of-experiment negative.
    s=next(x for x in b.fit if slot(x.cell)==6);old=f.state
    p=paired(s.tag+"-event-2",f"w{b.w.seed}-fit-red",s.partition,s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time),revision=1)
    # Direct base bypass must not mutate sealed Tape maps. The underlying
    # actual source transaction rolls back atomically, old stamp stays exact.
    try:b.gate._base.transact([Write(p,0)])
    except ValueError:pass
    else:raise AssertionError("unissued direct source mutation committed")
    assert b.gate.current()and f.current()and f.state is old and all(h.current()for h in old.active_handles)
    try:Issuer(b.gate._base);raise AssertionError("external re-seal accepted")
    except ValueError:pass
    # Normal direct write into protected source metadata also refuses.
    try:b.gate.tape._groups["fake"]=(1,0);raise AssertionError("unissued metadata mutation")
    except ValueError:pass
    return dict(actual_base_write_refused=True,old_exact_current=True,reseal_refused=True,metadata_mutation_refused=True)

def forged_prior_negatives(pa,pb):
    # Diagnostic external reseals of source model bytes/law digest can
    # satisfy the old Prior.current identity/hash shape. They are NOT
    # independent actual source qualifications, so fast make must reject.
    def reseal(base,pins):
        z=replace(pa,base=base,pins=pins,digest=b"",admission=None);h=sha256(z.packed()).digest()
        return replace(z,digest=h,admission=PriorAdmission(base,z.axis,z.tapes,pins,h))
    blobs=list(pa.base.blobs);x=np.frombuffer(blobs[1],dtype="<f8").copy();x[0]+=0.7;blobs[1]=x.tobytes()
    wrong=reseal(replace(pa.base,blobs=tuple(blobs)),pa.pins)
    pin=bytearray(pa.pins);pin[-1]^=1;wrong_pin=reseal(pa.base,bytes(pin))
    out={}
    for name,p in (("forged_operator",wrong),("forged_source_law_digest",wrong_pin)):
        assert p.current() # old digest/shape source-root check alone insufficient
        t=perf_counter()
        try:make((p,pb))
        except ValueError:out[name]=dict(refused=True,wall_ms=(perf_counter()-t)*1000)
        else:raise AssertionError("resealed unverified source prior admitted")
    return out

def run(rep,scale=False):
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    source_issue=[wrap(z)for z in ba+bb]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    sl=[source_summary_metered(ba,pa,ra),source_summary_metered(bb,pb,rb)]
    forged=forged_prior_negatives(pa,pb)
    bc=build_scale(rep+21,fa,fb)if scale else build_split(rep+21,fa,fb,PHASE_ROUTE,"structured",True)
    bf=build_scale(rep+21,fa,fb)if scale else build_split(rep+21,fa,fb,PHASE_ROUTE,"structured",True)
    tc=wrap(bc);tf=wrap(bf)
    t=perf_counter();cl=classic_make((pa,pb));classic_library_issue_ms=(perf_counter()-t)*1000
    t=perf_counter();fl=make((pa,pb));fast_library_issue_ms=(perf_counter()-t)*1000
    c=Classic(bc.gate,bc.guard,cl);f=Fast(bf.gate,bf.guard,fl)
    init=[initialize(bc,c),initialize(bf,f)];equality(c,f)
    print(json.dumps(dict(progress=rep,heap=[c.size(),f.size()],active=[h.idx for h in f.state.active_handles])),file=sys.stderr,flush=True)
    mc=HybridMemory.acquire(bc.w.prefix,tuple(SCHEMA),width=512,seed=bc.w.seed);mf=HybridMemory.acquire(bf.w.prefix,tuple(SCHEMA),width=512,seed=bf.w.seed)
    qc=law_facts(bc.w,mc)[2];qf=law_facts(bf.w,mf)[2];np.testing.assert_array_equal(qc,qf)
    performance=perf_pair(bc,bf,c,f,mc,mf,qc,qf)
    print(json.dumps(dict(progress=rep,performance=performance)),file=sys.stderr,flush=True)
    init_audit=f.audit_full();neg=negatives(f);partial=rollback_pair(bc,bf,c,f)
    switch,(qc,qf)=target_switch(bc,bf,c,f,fb,mc,mf);np.testing.assert_array_equal(qc,qf)
    a=source_conflict(c,f,ba[0],pa,la,0);b=source_conflict(c,f,bb[0],pb,lb,1)
    wide=same_value_wide(bc,bf,c,f);final_perf=perf_pair(bc,bf,c,f,mc,mf,qc,qf,reps=1,scalar_n=512)
    final_audit=f.audit_full();new,cold=f.cold_rebuild();assert new.state is not f.state
    assert new.state.table==f.state.table
    cold_joint=heap((f,new),{id(f.actual),id(f.independent),id(f.tape.token),id(f.guard.token)}|{id(t)for t in f.state.library.tapes});assert cold_joint<=8192
    mem=dict(classic_model=c.size(),fast_model=f.size(),cold_model=new.size(),cold_joint_model=cold_joint,target_classic=tape_memory(bc.gate),target_fast=tape_memory(bf.gate),guard_classic=tape_memory(bc.guard),guard_fast=tape_memory(bf.guard))
    neg.update(bypass(f,bf));return dict(rep=rep,scale=scale,target_counts=[len(bf.fit),len(bf.cal),len(bf.guard_samples)],source_issue=source_issue,source_summaries=sl,forged_prior_negatives=forged,library_issue_ms=dict(classic=classic_library_issue_ms,fast=fast_library_issue_ms),target_issue=[tc,tf],initial=init,performance=performance,initial_audit=init_audit,negatives=neg,
                   partial=partial,switch=switch,source_conflicts=[a,b],wide=wide,final_performance=final_perf,final_audit=final_audit,cold=cold,memory=mem,hwm_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
if __name__=="__main__":print(json.dumps(run(int(sys.argv[1]),"scale"in sys.argv)),flush=True)
