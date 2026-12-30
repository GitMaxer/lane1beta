"""Exact R14 batch qualification on original 8 synthetic worlds and negative controls."""
from pathlib import Path
from dataclasses import replace
import collections,json,hashlib,time,resource,itertools
import numpy as np
import conditional_transition_authority as R
import revocable_batch as B
from revocable_qualification import SourceVersion,QueryWitness,bind,query,raw_pin,model_pin,qualification_pin
from source_protocol_common import canonical
def pin(x):return hashlib.sha256(canonical(x).encode()).hexdigest()
def stamp(m,lineage,revision,sources,g,e,p,permit):
    factor=None if g is None else g["factor"];polarity=None if g is None else g["polarity"]
    return SourceVersion(lineage,revision,sources,qualification_pin(lineage,revision,sources,model_pin(m),factor,polarity,e,p,permit))
def witness(s,raw):return QueryWitness(s.lineage,s.revision,raw_pin(raw))
def req(s,raws):return [(witness(s,raw),raw)for raw in raws]
def baseline(m,b,s,r):return [query(m,b,s,w,raw)for w,raw in r]
def batched(m,b,s,r,n):
    return [v for i in range(0,len(r),n)for v in B.query_batch(m,b,s,r[i:i+n],verified_read_transaction=True)]

def run(root):
    official=json.loads((root/"R14_AUDIT.json").read_text());old={(r["seed"],r["world"]):r for r in official["results"]}
    summary=collections.Counter();cases=[];bench=None;start=time.monotonic()
    for seed,world in itertools.product(R.SEEDS,R.WORLDS):
        rows=R.generate(seed,world)
        assert (canonical(rows)+"\n").encode()==(root/"r14_authority_initial"/f"{seed}_{world}_sources.json").read_bytes()
        fit=[r for r in rows if r["split"]=="fit"];cal=[r for r in rows if r["split"]=="cal"];held=[r for r in rows if r["split"]=="held"]
        capture={}
        def emit(r):
            if r["kind"]in ("frozen_gate","held_after_gate"):capture[r["kind"]]=r
        try:R.run(seed,world,rows,emit)
        except RuntimeError as err:assert str(err)=="exact retained unaffected source hypothesis"
        g=capture["frozen_gate"];h=capture["held_after_gate"]
        assert R.summarize(h["normal"])==old[seed,world]["normal"]
        m=R.Model("learned",seed+100,fit);z=g["models"]["learned"];m.support=np.asarray(z["support"]);m.v=np.asarray(z["weights"])
        assert np.array_equal(m.matrix(),z["matrix"])
        gate=g["gate"];eps=g["epsilon"]["learned"];prior=tuple(g["prior"]);lineage=pin(dict(seed=seed,world=world))
        sets=tuple(pin(sorted(r["id"]for r in fit if R.branch_from_observation(r)==b))for b in (0,1));perm=(gate is not None,gate is not None)
        v=stamp(m,lineage,0,sets,gate,eps,prior,perm);b=bind(m,v,gate,eps,prior,perm)
        result=collections.Counter()
        for variant in ("normal","missing_context"):
            requests=req(v,[r["raw_first"]for r in h[variant]["learned"]]);reference=baseline(m,b,v,requests)
            for n in (1,8,64,128):
                assert batched(m,b,v,requests,n)==reference
                result[variant+"_exact_"+str(n)]+=len(requests)
            # Default/no transaction deliberately preserves original per-query path.
            assert B.query_batch(m,b,v,requests)==reference
            result[variant+"_fallback_exact"]+=len(requests)
        requests=req(v,[r["first"]for r in held])
        if seed==6599 and world=="context":
            # Benchmark same frozen source/model and prebuilt actual source witnesses;
            # exact results, paired alternating seven repeats, no native or ledger.
            reference=baseline(m,b,v,requests);N=7;reps=10
            timings=[]
            for rep in range(N):
                methods={"per_query":lambda:baseline(m,b,v,requests)}
                methods.update({f"batch_{n}":lambda n=n:batched(m,b,v,requests,n)for n in (1,8,64,128)})
                rr={}
                for name in (list(methods)if rep%2==0 else list(reversed(methods))):
                    st=time.perf_counter_ns()
                    for _ in range(reps):out=methods[name]()
                    assert out==reference
                    rr[name]=(time.perf_counter_ns()-st)/len(requests)/reps/1000
                timings.append(rr)
            bench=dict(queries_per_repeat=len(requests)*reps,repeats=N,median_us={k:float(np.median([r[k]for r in timings]))for k in timings[0]},pairs=timings)
        # Explicit malformed per-query witness/receipt statuses in one mixed batch.
        w,raw=requests[0]
        bad=[(None,raw),(replace(w,revision=1),raw),(replace(w,raw_sha="0"*64),raw),(w,raw+" "),(w,raw+"\ud800"),(w,raw)]
        for bb,ss in ((b,v),(b,None),(None,v),(replace(b,epsilon=.5),v),(b,replace(v,revision=1))):
            assert B.query_batch(m,bb,ss,bad,verified_read_transaction=True)==baseline(m,bb,ss,bad)
            result["invalid_status_exact"]+=len(bad)
        # Exact noncontiguous source falls back, not silently copied into
        # different reduction layout. No batch optimisation in that case.
        m.support=m.support[:,:,::-1].copy()[:,:,::-1];m.v=m.v[:,:,::-1].copy()[:,:,::-1]
        assert not m.support.flags.c_contiguous and not m.v.flags.c_contiguous and model_pin(m)==b.bank_sha
        assert B.query_batch(m,b,v,requests,verified_read_transaction=True)==baseline(m,b,v,requests)
        result["noncontiguous_fallback_exact"]+=len(requests)
        m.support=m.support.copy(order="C");m.v=m.v.copy(order="C")
        # Independent output ownership; no alias cached per repeated input.
        duplicate=B.query_batch(m,b,v,[requests[0],requests[0]],verified_read_transaction=True)
        assert duplicate[0]==duplicate[1] and duplicate[0]is not duplicate[1]
        if duplicate[0]["distribution"]is not None:
            duplicate[0]["distribution"].clear();assert duplicate[1]["distribution"]
        # Count exact model hashes on one eligible batch. Observe private owned,
        # read-only copy and inject mutation of LIVE model to test final refusal.
        old_pin=B.model_pin;old_predict=B._predict;count=[0]
        def counted(x):count[0]+=1;return old_pin(x)
        def checked(snap,bb,ss,raw):
            assert not snap.v.flags.writeable and not snap.support.flags.writeable
            assert not np.shares_memory(snap.v,m.v)and not np.shares_memory(snap.support,m.support)
            return old_predict(snap,bb,ss,raw)
        try:
            B.model_pin=counted;B._predict=checked
            assert B.query_batch(m,b,v,requests,verified_read_transaction=True)==baseline(m,b,v,requests)
            assert count[0]==3
        finally:B.model_pin=old_pin;B._predict=old_predict
        initial=m.v.copy()
        changes=[False]
        def mutate(snap,bb,ss,raw):
            if not changes[0]:m.v[0,0,0]+=1.;changes[0]=True
            return old_predict(snap,bb,ss,raw)
        try:
            B._predict=mutate
            refusal=B.query_batch(m,b,v,requests,verified_read_transaction=True)
            assert all(x["status"]=="model_changed_during_batch" and not x["authority"]for x in refusal)
            result["injected_mutation_refused"]+=len(requests)
        finally:B._predict=old_predict;m.v[:]=initial
        assert model_pin(m)==b.bank_sha
        # Actual branch retraction, one-sided CAL requalification as before.
        m.v[0].fill(0.);groups=collections.defaultdict(list)
        for r in cal:
            if R.branch_from_observation(r)!=1:continue
            x,f=R.source_view(r["first"]);groups[r["group"]].append(R.from_factor(f,gate)==1 and bool(np.all(m.hypotheses(x)[1]*np.array(r["y"])>1e-8)))
        survive=bool(gate is not None and len(groups)>=2 and all(np.mean(z)>=.9 for z in groups.values()))
        nv=stamp(m,lineage,1,(None,sets[1]),gate,eps,prior,(False,survive));nb=bind(m,nv,gate,eps,prior,(False,survive))
        newreq=req(nv,[r["first"]for r in held])
        for bb,ss,rr in ((b,nv,newreq),(b,v,requests),(nb,nv,requests),(nb,nv,newreq)):
            reference=baseline(m,bb,ss,rr)
            assert B.query_batch(m,bb,ss,rr,verified_read_transaction=True)==reference
            result["retraction_exact"]+=len(rr)
        new=B.query_batch(m,nb,nv,newreq,verified_read_transaction=True)
        result["retained"]=sum(x["authority"]for x in new)
        result["withdrawn_or_unresolved"]=sum(x["distribution"]is None for x in new)
        assert result["retained"]==old[seed,world]["retraction"]["retained"] and result["withdrawn_or_unresolved"]==old[seed,world]["retraction"]["withdrawn_or_unresolved"]
        m.v[1,0,0]=np.nan
        assert B.query_batch(m,nb,nv,newreq,verified_read_transaction=True)==baseline(m,nb,nv,newreq)
        result["nonfinite_model_exact"]+=len(newreq)
        summary.update(result);cases.append(dict(seed=seed,world=world,**result))
        print(json.dumps(dict(seed=seed,world=world,**result),sort_keys=True),flush=True)
    for x in ([None],[(None,None)]*1025):
        try:B.query_batch(None,None,None,x,verified_read_transaction=True)
        except ValueError:pass
        else:raise AssertionError("bounded batch")
    print(json.dumps(dict(scope="detached exact synchronous read-transaction; no external ledger lookup, no concurrent writer proof, no native",
       source_sha=hashlib.sha256((root/"conditional_transition_authority.py").read_bytes()).hexdigest(),summary=dict(summary),benchmark=bench,
       model_hashes_per_eligible_batch=3,cases=cases,peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,elapsed_s=time.monotonic()-start),sort_keys=True),flush=True)
if __name__=="__main__":
 run(Path(__file__).resolve().parents[1]/"blue_hmce_research")
