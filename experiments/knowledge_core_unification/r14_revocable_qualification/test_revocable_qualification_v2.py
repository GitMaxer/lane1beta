"""Exact R14 synthetic full replay and revocable wrapper test.
No native owner, no held tuning, no existing donor change. SourceVersion
is here supplied by a trusted synthetic audit fixture, not real identity proof.
"""
from pathlib import Path
import collections,json,hashlib,time,resource,itertools
from dataclasses import replace
import numpy as np
import conditional_transition_authority as R
from revocable_qualification import SourceVersion,QueryWitness,Binding,bind,query,raw_pin,model_pin,qualification_pin
from source_protocol_common import canonical
from temporal_bridge_benchmark import observed_transition
from transition_bridge import digest

def pin(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def source_set(rows,b):return pin(sorted(r["id"]for r in rows if R.branch_from_observation(r)==b))
def current(model,lineage,revision,sources,gate,eps,prior,permissions):
    factor=None if gate is None else gate["factor"];polarity=None if gate is None else gate["polarity"]
    return SourceVersion(lineage,revision,tuple(sources),qualification_pin(lineage,revision,tuple(sources),model_pin(model),factor,polarity,eps,tuple(prior),tuple(permissions)))
def witness(stamp,raw):return QueryWitness(stamp.lineage,stamp.revision,raw_pin(raw))
def q(model,binding,stamp,raw):return query(model,binding,stamp,witness(stamp,raw),raw)
def dense(h,eps):
    p=np.full(256,eps/256.)
    for k,v in h.items():p[int(k)]+=(1-eps)*v
    return p

def exercise(root):
    official=json.loads((root/"R14_AUDIT.json").read_text())
    old={(r["seed"],r["world"]):r for r in official["results"]}
    summary=collections.Counter();cases=[];tests=0;start=time.monotonic()
    for seed,world in itertools.product(R.SEEDS,R.WORLDS):
        rows=R.generate(seed,world)
        assert (canonical(rows)+"\n").encode()==(root/"r14_authority_initial"/f"{seed}_{world}_sources.json").read_bytes()
        fit=[r for r in rows if r["split"]=="fit"];cal=[r for r in rows if r["split"]=="cal"];held=[r for r in rows if r["split"]=="held"]
        capture={}
        def emit(r):
            if r["kind"] in ("frozen_gate","held_after_gate"):capture[r["kind"]]=r
        try:R.run(seed,world,rows,emit)
        except RuntimeError as err:assert str(err)=="exact retained unaffected source hypothesis"
        g=capture["frozen_gate"];h=capture["held_after_gate"];ref=old[seed,world]
        assert R.summarize(h["normal"])==ref["normal"]and R.summarize(h["missing_context"])==ref["missing_context"]
        gate=g["gate"];eps=g["epsilon"]["learned"];prior=g["prior"]
        m=R.Model("learned",seed+100,fit);z=g["models"]["learned"];m.support=np.asarray(z["support"]);m.v=np.asarray(z["weights"])
        assert np.array_equal(m.matrix(),z["matrix"])
        lineage=pin(dict(schema="synthetic R14 observed source lineage",seed=seed,world=world))
        sets=(source_set(fit,0),source_set(fit,1));perm=(gate is not None,gate is not None)
        v=current(m,lineage,0,sets,gate,eps,prior,perm);b=bind(m,v,gate,eps,prior,perm)
        result=collections.Counter()
        for variant in ("normal","missing_context"):
            for r,oldrow in zip(held,h[variant]["learned"]):
                raw=oldrow["raw_first"];a=q(m,b,v,raw)
                # No authority inflation. The restored donor probability distribution
                # is compared at all finite permitted outputs; refusing is recorded.
                assert not a["authority"] or oldrow["authorized"]
                if a["distribution"] is not None:
                    assert np.array_equal(dense(a["distribution"],eps),dense(oldrow["hypotheses"],eps))
                    assert a["confidence"]==oldrow["confidence"]
                    result[variant+"_same_distribution"]+=1
                else:result[variant+"_refused_weak"]+=1
                result[variant+"_authority"]+=int(a["authority"])
                result[variant+"_old_authority"]+=int(oldrow["authorized"])
                if a["authority"]:
                    top=max(a["distribution"],key=lambda k:(a["distribution"][k],-k))
                    result[variant+"_correct"]+=int(top==R.tuple_index(r["y"]))
        # Wrong witness, missing source/version, wrong bytes and altered bind.
        raw=held[0]["first"];w=witness(v,raw)
        assert query(m,b,None,w,raw)["status"]=="missing_current_authority"
        assert query(m,b,v,None,raw)["status"]=="missing_current_authority"
        assert query(m,b,v,replace(w,raw_sha="0"*64),raw)["status"]=="unbound_query_source"
        assert query(m,b,v,replace(w,lineage="0"*64),raw)["status"]=="unbound_query_source"
        assert query(m,b,v,w,raw+" ")["status"]=="unbound_query_source"
        assert query(m,replace(b,epsilon=.5),v,w,raw)["status"]=="qualification_receipt_mismatch"
        if gate is not None:
            assert query(m,replace(b,polarity=-b.polarity),v,w,raw)["status"]=="qualification_receipt_mismatch"
            tests+=1
        assert query(m,b,replace(v,branch_sources=(None,sets[1])),w,raw)["status"]=="stale_source_revision"
        # Support order changes despite identical dense represented matrix.
        before=m.matrix().copy();m.support=m.support[:,:,::-1].copy();m.v=m.v[:,:,::-1].copy()
        assert np.array_equal(before,m.matrix()) and q(m,b,v,raw)["status"]=="stale_model_bank"
        m.support=m.support[:,:,::-1].copy();m.v=m.v[:,:,::-1].copy()
        assert model_pin(m)==b.bank_sha
        tests+=9
        # Exact branch0 administrative revocation; old bank/source binding invalid.
        m.v[0].fill(0.);assert np.count_nonzero(m.matrix()[0])==0
        groups=collections.defaultdict(list)
        for r in cal:
            if R.branch_from_observation(r)!=1:continue
            x,f=R.source_view(r["first"]);branch=R.from_factor(f,gate)
            groups[r["group"]].append(branch==1 and bool(np.all(m.hypotheses(x)[1]*np.array(r["y"])>1e-8)))
        survive=bool(gate is not None and len(groups)>=2 and all(np.mean(z)>=.9 for z in groups.values()))
        nv=current(m,lineage,1,(None,sets[1]),gate,eps,prior,(False,survive));nb=bind(m,nv,gate,eps,prior,(False,survive))
        for r,oldrow in zip(held,h["normal"]["learned"]):
            raw=r["first"]
            assert q(m,b,nv,raw)["status"]=="stale_source_revision"
            assert q(m,b,v,raw)["status"]=="stale_model_bank"
            assert query(m,nb,nv,witness(v,raw),raw)["status"]=="unbound_query_source"
            result["stale_refused"]+=1
            a=q(m,nb,nv,raw)
            if a["authority"]:
                assert oldrow["authorized"] and np.array_equal(dense(a["distribution"],eps),dense(oldrow["hypotheses"],eps))
                result["retained"]+=1
            else:
                assert a["distribution"] is None
                result["withdrawn_or_unresolved"]+=1
        assert result["retained"]==ref["retraction"]["retained"] and result["withdrawn_or_unresolved"]==ref["retraction"]["withdrawn_or_unresolved"]
        # Explicit malformed trust and invalid represented model controls.
        try:bind(m,nv,gate,eps,prior,(True,survive))
        except ValueError:pass
        else:raise AssertionError("revoked permission")
        m.v[1,0,0]=np.nan
        assert q(m,nb,nv,raw)["status"]=="invalid_current_model_or_source"
        tests+=2
        # Deliberately falsely qualified synthetic zero bank: numeric guard
        # independently refuses, even when caller invents a valid-looking receipt.
        if gate is not None:
            m.v.fill(0.);fv=current(m,lineage,2,sets,gate,eps,prior,(True,True));fb=bind(m,fv,gate,eps,prior,(True,True))
            for r in held:
                assert q(m,fb,fv,r["first"])["status"]=="weak_selected_margin"
                result["zero_margin_refused"]+=1
            tests+=len(held)
        summary.update(result);cases.append(dict(seed=seed,world=world,**result))
        print(json.dumps(dict(seed=seed,world=world,**result),sort_keys=True),flush=True)
    print(json.dumps(dict(scope="detached current-source binding and empirical margin check; synthetic external trust fixture; no native or autonomous authority",
        source_sha=hashlib.sha256((root/"conditional_transition_authority.py").read_bytes()).hexdigest(),tests=tests,
        cases=cases,summary=dict(summary),peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.monotonic()-start),sort_keys=True),flush=True)
if __name__=="__main__":
 exercise(Path(__file__).resolve().parents[1]/"blue_hmce_research")
