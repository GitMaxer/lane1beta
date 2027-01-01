"""Dynamic family transition; actual source evidence, delayed independent guard."""
from dataclasses import replace
from time import perf_counter
import json,sys
import numpy as np
from ..hkb.bound_world import paired
from ..hkb.body import _receipt
from ..hkb.hybrid_pages import HybridMemory
from ..purple_hkb_deep_law_jan01.histories import SCHEMA,request
from ..purple_hkb_fast_tape_jan01.gate import Write,Revoke
from ..purple_hkb_fast_tape_jan01.law import rebind,HistoryIndex
from ..purple_hkb_fast_tape_jan01.bench import compare as exact_tape,memory as tape_memory
from ..purple_hkb_local_tt_jan01.bench import law_facts
from ..purple_hkb_transfer_prior_jan01.fixture import family,build,variant,alpha
from ..purple_hkb_transfer_prior_jan01.prior import learn,issue
from ..purple_hkb_transfer_prior_jan01.bench import source_summary
from ..purple_hkb_patch_bank_jan01.bank import ALL
from ..purple_hkb_packed_domains_jan01.domains import OWN,slot
from ..purple_hkb_mixed_transfer_jan01.fixture import build_mixed,MAPS
from ..purple_hkb_mixed_transfer_jan01.library import make
from ..purple_hkb_mixed_transfer_jan01.gate import Gate,row_at
from ..purple_hkb_mixed_transfer_jan01.read import predict
from ..purple_hkb_mixed_transfer_jan01.control import local_controls

def revised(w,s,matrices,mode):
    a=alpha(w,s.cell,matrices,mode);p=np.asarray(s.states[2][8]);q=dict(s.states[3])
    q[8]=tuple(map(float,(1-a)*p+a*np.roll(p,1)))
    return replace(s,states=s.states[:3]+(q,))

def packets(w,samples,i,matrices,mode,prefix,revision):
    out=[]
    for s in samples:
        if slot(s.cell)!=i:continue
        z=revised(w,s,matrices,mode)
        for group in ("red","blue"):
            p=paired(z.tag+"-event-2",prefix+"-"+group,z.partition,z.ids[2],z.target_pred,z.ids[3],z.states[2],z.states[3],
                     place=("lab",z.context,z.time),revision=revision)
            out.append(Write(p,revision-1))
    return out

def transact(g,which,ops,i):
    before=g.state.handles;pred=g.predictions(ALL);t=perf_counter();count=0
    for j in range(0,len(ops),60):
        affected,_=g.transact(which,ops[j:j+60]);assert affected==[i],affected;count+=1
    assert g.state.handles[i] is None
    if before[i] is not None:assert not before[i].current()
    for j,h in enumerate(before):
        if j!=i and h is not None:assert g.state.handles[j] is h and h.current()
    np.testing.assert_array_equal(g.predictions(ALL[OWN!=i]),pred[OWN!=i]);assert np.isnan(g.predictions(ALL[OWN==i])).all()
    return dict(ops=len(ops),transactions=count,wall_ms=(perf_counter()-t)*1000,other_handles=sum(h is not None for j,h in enumerate(before)if j!=i))

def read_held(b,g,m,i,family_name,stage):
    _,_,q,_,_=law_facts(b.w,m);history=HistoryIndex.issue(b.w.prefix);r={"scope":{"near_exact":0,"refused":0},"outside":{"near_exact":0,"refused":0}}
    for j,s in enumerate(b.w.held):
        z=predict(m,request(s),8,g,history);key="scope"if slot(s.cell)==i else"outside"
        assert not z.execution_permitted
        if z.status=="hypothesis":
            assert z.level is None and len(z.source_pins)==4 and all(v[0].startswith(f"w{b.w.seed}-held-prefix") or "-held-"in v[0]for v in z.source_pins)
            err=float(np.max(np.abs(np.asarray(z.weights)-q[j])))
            assert err<1e-6,(stage,key,err);r[key]["near_exact"]+=1
        else:
            assert z.weights is None;r[key]["refused"]+=1
    return r

def source_conflict(g,source_bundle,prior,laws,family_index,label):
    source=source_bundle.gate;s=source_bundle.fit[0];prefix=f"w{source_bundle.w.seed}-fit";roots=source.tape.roots_for(8)
    before=g.state.handles;pred=g.predictions(ALL);other_entry=g.state.library.entry(1-family_index)
    dep=[i for i,h in enumerate(before)if h is not None and row_at(g.state.table,i)[1]==family_index]
    outside=[i for i,h in enumerate(before)if h is not None and i not in dep]
    event="switch-source-conflict-"+label
    source.transact([Write(paired(event,prefix+"-"+grp,"fit",s.ids[2],s.target_pred,s.ids[3],s.states[2],s.states[3],place=("lab",s.context,s.time)),None)for grp in ("red","blue")])
    assert not g.state.library.current(family_index) and g.state.library.current(1-family_index)
    assert all(not before[i].current()for i in dep) and all(before[i].current()for i in outside)
    assert np.isnan(g.predictions(ALL[np.isin(OWN,dep)])).all()
    np.testing.assert_array_equal(g.predictions(ALL[np.isin(OWN,outside)]),pred[np.isin(OWN,outside)])
    affected=g.invalidate_sources()
    source.transact([Revoke(_receipt(source.owner._active[event+"."+prefix+"-"+grp][0]))for grp in ("red","blue")])
    assert source.tape.roots_for(8)[:2]==roots[:2] and not prior.current()
    assert not g.state.library.current(family_index)and all(not before[i].current()for i in dep)
    new=issue(prior.base,prior.axis,[rebind(l)for l in laws]);indices=g.replace_prior(family_index,new)
    rr=g.admit(indices,{i:family_index for i in indices});assert rr["admitted"]
    assert g.state.library.entry(1-family_index)==other_entry
    assert all(g.state.handles[i] is before[i] and before[i].current()for i in outside)
    assert all(not before[i].current() and g.state.handles[i] is not before[i]for i in dep)
    np.testing.assert_array_equal(g.predictions(ALL),pred)
    return dict(family=family_index,dependent=dep,unaffected=outside,affected=affected,source_aba_stale=True,reissued=True,
                exact_outputs=True,source_check=exact_tape(source.tape,True))

def switch(b,g,fa,fb,sources,underpowered=False):
    w=b.w;i=next(i for i,v in enumerate(MAPS[0])if v=="A");ma=variant(w,fa,"related");mb=variant(w,fb,"related")
    memory=HybridMemory.acquire(w.prefix,tuple(SCHEMA),width=512,seed=w.seed)
    m=g.admit();assert m["admitted"] and (i in g.active())!=underpowered
    initial=g.predictions(ALL);orig=g.state.handles;baseline=orig;records=[];source_events=[];revision=0
    def qualify(stage,expected_family,expected_active):
        r=g.admit([i]);assert r["admitted"];assert (i in g.active())==expected_active,(stage,r)
        if expected_family is not None:assert r["preselected"].get(str(i))==expected_family,(stage,r)
        c=local_controls(g.tape,g.guard,w.seed+revision)
        for j,h in enumerate(baseline):
            if j!=i and h is not None:assert g.state.handles[j] is h and h.current()
        np.testing.assert_array_equal(g.predictions(ALL[OWN!=i]),initial[OWN!=i])
        assert g.size()<=4096
        return dict(stage=stage,admission=r,local_control=c,target_check=exact_tape(g.tape,True),guard_check=exact_tape(g.guard,True),
                    target_pin=row_at(g.state.table,i)[8].hex(),guard_pin=row_at(g.state.table,i)[9].hex(),
                    source_current=[g.state.library.current(j)for j in range(2)])
    records.append(dict(stage="initial",admission=m,held=read_held(b,g,memory,i,"A","initial")))
    old_a=orig[i];old_b=None
    # Deliberately fail the second receipt after a valid first write; source
    # transaction must restore exact old gate/tape tokens and capabilities.
    bad=packets(w,b.fit,i,mb,"related",f"w{w.seed}-fit",1)[:2]
    bad[1]=replace(bad[1],expected_prior=99)
    state=g.state;source_state=g.tape.state;token=g.tape.token;roots=g.tape.roots_for(8);owner_epoch=g.actual.owner._atlas.epoch
    try:
        g.transact("target",bad)
    except ValueError:
        pass
    else:raise AssertionError("partial stale source transaction committed")
    assert g.state is state and g.tape.state is source_state and g.tape.token is token and g.actual.owner._atlas.epoch==owner_epoch
    assert g.tape.roots_for(8)==roots and all(h.current()for h in orig if h is not None)
    np.testing.assert_array_equal(g.predictions(ALL),initial)
    for name,mats,mode,expected in (("B",mb,"related",1),("A",ma,"related",0),("random",ma,"random",None),("A_restore",ma,"related",0)):
        revision+=1
        # Both fit and cal are actual target evidence revised; guard unchanged.
        ops=packets(w,b.fit,i,mats,mode,f"w{w.seed}-fit",revision)+packets(w,b.cal,i,mats,mode,f"w{w.seed}-cal",revision)
        t=transact(g,"target",ops,i);q=qualify(name+"_delayed_guard",expected,False);q["update"]=t
        if expected is not None:
            assert q["admission"]["guard"][str(i)]["active"] is False
        # Held truth is revised only after target-only selection and guard refusal.
        truth=packets(w,w.held,i,mats,mode,f"w{w.seed}-held-truth",revision)
        for op in truth:w.truth.write(op.packet,expected_prior=op.expected_prior)
        # No model or guard is refit from held reads.
        q["held"]=read_held(b,g,memory,i,name,name+"_delayed");records.append(q)
        assert not q["held"]["scope"]["near_exact"]
        ops=packets(w,b.guard_samples,i,mats,mode,f"w{w.seed}-guard-cal",revision)
        tr=transact(g,"guard",ops,i);r=qualify(name+"_guard_updated",expected,expected is not None and not underpowered)
        r["update"]=tr;r["held"]=read_held(b,g,memory,i,name,name+"_guard_updated");records.append(r)
        if name=="B":
            old_b=g.state.handles[i]
            for f,(bundle,prior,laws)in enumerate(sources):
                hh=g.state.handles[i];ev=source_conflict(g,bundle,prior,laws,f,f"family-{f}")
                if hh is not None:
                    assert (hh is g.state.handles[i] and hh.current())==(f==0)
                ev["switched_domain_affected"]=i in ev["dependent"];source_events.append(ev)
            baseline=g.state.handles
        if old_a is not None:assert not old_a.current()
        if name!="B"and old_b is not None:assert not old_b.current()
    np.testing.assert_array_equal(g.predictions(ALL),initial)
    return dict(domain=i,underpowered=underpowered,initial_heap=m["heap"],records=records,source_events=source_events,partial_transaction_rollback=True,final_exact=True,old_a_stale=old_a is None or not old_a.current(),
                old_b_stale=old_b is None or not old_b.current(),target_memory=tape_memory(b.gate),guard_memory=tape_memory(b.guard))

def run(rep,underpowered=False):
    sa,sb=rep+1,rep+11;fa,fb=family(sa),family(sb)
    ba=[build(sa,fa,"related","anchor"),build(sa+2,fa,"related","validation"),build(sa+6,fa,"related","validation")]
    bb=[build(sb,fb,"related","anchor"),build(sb+2,fb,"related","validation"),build(sb+6,fb,"related","validation")]
    pa,la,ra=learn(ba,sa);pb,lb,rb=learn(bb,sb)
    source_a=source_summary(ba,pa,ra);source_b=source_summary(bb,pb,rb)
    b=build_mixed(rep+21,fa,fb,MAPS[0],underpowered);g=Gate(b.gate,b.guard,make((pa,pb)))
    result=switch(b,g,fa,fb,((ba[0],pa,la),(bb[0],pb,lb)),underpowered)
    return dict(replicate=rep,source_a=source_a,source_b=source_b,result=result)
if __name__=="__main__":print(json.dumps(run(int(sys.argv[1]),len(sys.argv)>2 and sys.argv[2]=="underpowered")),flush=True)
