"""RFC13 independent compositional prediction/role and exact-index stress.
Ground-truth roles and sparse future law are held in the generator/evaluator.
No lexical role names, held-out event identities, or true relevant pairs in fit.
"""
import argparse
from collections import Counter
import itertools
import json
from pathlib import Path
import time
import numpy as np
from emergent_roles import ActivityWindow,Pulse,PredictiveGeometry,RoleBank
from atlas_adaptation import refit_operator,AtlasPortfolio,restore_portfolio
from semantic_atlas import (AnchorStore,PairSchema,infer_binding,observation,fit_atlas,
                            fit_fixed,restore_atlas,ReversibleAtlasIndex,RoleBinding)

SEEDS=(1103,1129,1151)
PILOT=(1097,)
NROLES=8
DIM=128
EVENTS=24
# Generator only: chosen disjoint and overlapping interactions and 3 observed
# future continuous channels. At fit the learner sees only inferred role IDs,
# past anchor interactions, and corresponding actual future observations.
PAIRS=((0,1),(2,3),(0,4),(1,5),(3,6),(4,7))
WEIGHTS=np.array([[1.1,.0,.35],[.75,-.9,0.],[-.65,.2,0.],[0.,.85,-.6],
                  [.0,.0,1.],[-.3,.4,.5]])


def _windows(rng,by_role,noise=.06,*,signal=True):
    n=len(by_role);nuisance=12
    state=rng.normal(size=(n,nuisance))
    def make(previous=None):
        order=rng.permutation(n)
        pulses=[]
        for i in range(n):
            # Directed phase activity is the only role cue. Truth labels
            # never reach RoleBank. All actor rows are independently shuffled.
            for j in (1,3):
                if rng.random()<noise:continue
                k=int(rng.poisson(25*float(rng.uniform(.85,1.15))))
                if k:pulses.append(Pulse(i,by_role[i],by_role[(i+j)%n],float(k)))
        for _ in range(3):
            a,b=rng.choice(n,2,replace=False)
            pulses.append(Pulse(int(rng.integers(n)),by_role[a],by_role[b],float(rng.integers(1,4))))
        ctx=state if previous is None else .07*state+rng.normal(size=state.shape)
        # ActivityWindow validates IDs; future row order must align to past
        # only for RFC02 paired training.
        if previous is not None:order=previous
        return ActivityWindow(tuple(by_role[i] for i in order),n,tuple(pulses),ctx[order]),order
    x,o=make();y,_=make(o)
    return x,y,o


def role_train(seed):
    rng=np.random.default_rng(seed+11)
    def part(prefix,events):
        x=[];y=[];ids=[]
        for i in range(events):
            a,b,_=_windows(rng,[f"{prefix}:{i}:{j}" for j in range(NROLES)],noise=.015)
            x.append(a.features());y.append(b.features());ids.extend([f"{prefix}:{i}"]*NROLES)
        return np.vstack(x),np.vstack(y),ids
    x,y,e=part("role-fit",180);c,d,f=part("role-cal",100)
    g=PredictiveGeometry.learn(x,y,energy=.98,max_rank=16)
    bank=RoleBank.fit(g,x,e,c,f,calibration_future=d,min_predictive_gain=.02,
                      max_roles=16,birth_radius=.50,min_events=15,margin=.09,seed=seed)
    return bank


def generate(seed,partition,count,bank,schema,*,heldout=False,shift=False,rotate=False):
    rng=np.random.default_rng(seed);records=[];worlds=[];stats=Counter()
    for j in range(count):
        world=f"{seed}:{partition}:{j}";pool=72
        raw=rng.normal(size=(pool,DIM));raw/=np.linalg.norm(raw,axis=1,keepdims=True)
        if rotate:
            # a signed permutation is exactly orthogonal and costs O(d), not
            # a dense random transform; independently rotated worlds.
            raw=raw[:,rng.permutation(DIM)]*rng.choice((-1,1),DIM)
        names=[f"{world}:entity:{i}" for i in range(pool)]
        store=AnchorStore(world,dict(zip(names,raw)))
        bound=[]
        for ev in range(EVENTS):
            for _ in range(300):
                actor=rng.choice(pool,NROLES,replace=False);v=raw[actor]
                g=np.array([v[a]@v[b] for a,b in PAIRS])*np.sqrt(DIM)
                positive=bool(g[0]>0 and g[1]>0)
                if (positive if heldout else not positive) or partition=="iid":break
            else:raise RuntimeError("composition sampling exhausted")
            assert (partition=="iid" or positive==heldout)
            x,_,order=_windows(rng,[names[i] for i in actor],noise=.015)
            eid=f"{world}:event:{ev}";b=infer_binding(bank,world,eid,x)
            stats["events"]+=1;stats["positive_composition"]+=int(positive)
            predictions=bank.predict(x.features())
            for i,k in enumerate(order):
                stats[f"role_{k}"]+=1
                p=predictions[i]
                if p.role_id is not None:stats[f"mapping:{k}:{p.role_id}"]+=1
            if b.binding is None:stats[b.reason]+=1;continue
            y=g@WEIGHTS+rng.normal(0,.035,3)
            if shift:
                # The exact same past geometry is now subject to a different
                # causal law. No candidate can infer this from future leakage.
                y=-g@WEIGHTS+rng.normal(0,.035,3)
            row=observation(schema,store,b.binding,y);records.append(row);bound.append(b.binding);stats["bound"]+=1
        worlds.append((store,bound))
    return records,worlds,dict(stats)


def score(model,rows):
    by={}
    for r in rows:
        q=tuple(r.code[i] for i in model.facets)
        p=model.predict_code(q);y=np.asarray(r.future)
        v=float(np.mean((p-y)**2))
        n=float(np.mean((model.target_center-y)**2))
        by.setdefault(r.binding.world,[]).append((v,n))
    a=np.mean([np.mean(x,axis=0) for x in by.values()],axis=0)
    return dict(mse=float(a[0]),null=float(a[1]),skill=float(1-a[0]/a[1]),rows=len(rows),worlds=len(by))


def timed_predictions(model,dense,worlds,repeats=3):
    bindings=[(s,b) for s,bs in worlds for b in bs]
    results={}
    for name,m in (("atlas",model),("dense",dense)):
        times=[]
        for _ in range(repeats):
            start=time.perf_counter_ns()
            checksum=sum(float(m.predict(s,b)[0]) for s,b in bindings)
            times.append(time.perf_counter_ns()-start)
            assert np.isfinite(checksum)
        results[name]=dict(median_ns=int(np.median(times)),samples=len(bindings),
                           pair_products=len(bindings)*len(m.facets),coordinates=len(bindings)*len(m.facets)*DIM)
    return results


def index_stress(model,worlds,limit=32):
    count=exact=ambiguous=queries=dense=compact=dots=oracle_dots=over_budget=0
    start=time.perf_counter_ns()
    # Real repeated role-binding variants per world. Preserve all anchor
    # references and use exact full-quantized equality as the oracle.
    for store,bindings in worlds:
        if not bindings:continue
        idx=ReversibleAtlasIndex(model,store)
        variants=[]
        for b in bindings:
            # Add two role assignments over the SAME canonical anchors.
            for perm in ((0,1),(2,3)):
                a=list(b.anchors);a[perm[0]],a[perm[1]]=a[perm[1]],a[perm[0]]
                variants.append(RoleBinding(b.event+f":swap:{perm}",b.world,b.schema,tuple(a)))
        for b in bindings+variants:idx.add(b)
        full={b.event:model.schema.encode(store,b) for b in bindings+variants}
        for b in bindings:
            expect=tuple(sorted(k for k,v in full.items() if v==full[b.event]))
            q=idx.exact(b,max_candidates=limit);queries+=1;dots+=q.dot_products
            oracle_dots+=model.schema.count # full-code hash index lookup, not exhaustive scan
            if not q.complete:over_budget+=1;continue
            assert q.matches==expect
            exact+=1;ambiguous+=int(q.candidates>len(q.matches))
        count+=len(full);compact+=idx.coordinate_payload_bytes;dense+=idx.dense_coordinate_payload_bytes
        if variants:
            idx.remove(variants[0].event)
            q=idx.exact(variants[0])
            assert variants[0].event not in q.matches
    return dict(records=count,queries=queries,exact=exact,compact_collisions=ambiguous,over_budget=over_budget,
                compact_coordinate_bytes=compact,dense_coordinate_bytes=dense,query_dot_products=dots,
                dense_lookup_dot_products=oracle_dots,build_and_test_ns=time.perf_counter_ns()-start)


def adaptation_audit(seed,bank,schema,model):
    # Refit on fresh actual reversed observations, never the static test.
    train=generate(seed*100+30,"refit-train",8,bank,schema,heldout=True,shift=True)[0]
    cal=generate(seed*100+31,"refit-cal",5,bank,schema,heldout=True,shift=True)[0]
    r=refit_operator(model,train,cal)
    portfolio=AtlasPortfolio(model)
    if r.accepted:portfolio.add(r)
    blob,digest=portfolio.checkpoint();replica=restore_portfolio(blob,expected_digest=digest,role_snapshot=bank.digest())
    stream=[];restores=0
    for i,phase in enumerate(("original","reversed","return","reversed_return")):
        rows,worlds,_=generate(seed*100+40+i,"stream-"+phase,8,bank,schema,heldout=True,shift=phase in ("reversed","reversed_return"))
        by={x.binding.event:x.future for x in rows}
        for store,bindings in worlds:
            if not bindings:continue
            t=portfolio.issue(store,bindings)
            t2=replica.issue(store,bindings)
            assert t.active==t2.active and t.pair_products==t2.pair_products
            assert all(np.array_equal(a,b) for a,b in zip(t.predictions,t2.predictions))
            actual={e:by[e] for e in t.events};rec=portfolio.observe(t,actual)
            assert rec==replica.observe(t2,actual)
            rec["phase"]=phase;stream.append(rec)
        blob,digest=portfolio.checkpoint();assert replica.checkpoint()==(blob,digest)
        replica=restore_portfolio(blob,expected_digest=digest,role_snapshot=bank.digest());restores+=1
        assert replica.checkpoint()==(blob,digest)
    covered=[r for r in stream if r["issued"] is not None]
    return dict(refit_accepted=r.accepted,refit_train_worlds=r.train_worlds,refit_calibration_worlds=r.calibration_worlds,
                refit_parent_mse=r.parent_loss,refit_candidate_mse=r.candidate_loss,refit_null_mse=r.null_loss,
                fixed_original_mse=float(np.mean([x["losses"][0] for x in covered])),
                prequential_mse=float(np.mean([x["losses"][x["issued"]] for x in covered])),
                retrospective_oracle_mse=float(np.mean([min(x["losses"]) for x in covered])),
                worlds=len(stream),covered=len(covered),switches=sum(a["issued"]!=a["next"] and a["issued"] is not None for a in stream),
                pair_products=sum(a["pair_products"] for a in stream),records=stream,
                exact_restores=restores,checkpoint_bytes=len(blob),checkpoint_sha256=digest,checkpoint=json.loads(blob))


def run_seed(seed,worlds=24):
    bank=role_train(seed);schema=PairSchema(tuple(sorted(bank.role_ids)),.01)
    if len(schema.roles)!=NROLES:raise RuntimeError(f"unresolved role atlas: {len(schema.roles)} roles")
    parts={}
    for i,part in enumerate(("train","select","cal","iid","composed","reversed")):
        n=worlds if part!="train" else 2*worlds
        parts[part]=generate(seed*100+11+i,part,n,bank,schema,heldout=part in ("composed","reversed"),shift=part=="reversed",rotate=part in ("iid","composed","reversed"))
    tr,va,ca=(parts[k][0] for k in ("train","select","cal"))
    for name in parts:assert len(parts[name][0])>worlds*EVENTS*.50
    result=fit_atlas(schema,bank.digest(),tr,va,ca,max_facets=12,retained_gain=.96)
    model=result.model;k=len(model.facets)
    fixed=fit_fixed(schema,bank.digest(),tr,tuple(range(k)))
    random=fit_fixed(schema,bank.digest(),tr,tuple(int(i) for i in np.random.default_rng(seed+70).choice(schema.count,k,replace=False)))
    # Variance/PCA-like static axes of individual interactions, not a dense
    # projected PCA (which still evaluates every pair).
    variance=np.var(np.asarray([r.code for r in tr]),axis=0)
    var=fit_fixed(schema,bank.digest(),tr,tuple(map(int,np.argsort(-variance,kind="stable")[:k])))
    models=dict(atlas=model,dense=result.full,fixed=fixed,random=random,variance=var)
    scores={name:{m:score(v,parts[name][0]) for m,v in models.items()} for name in ("iid","composed","reversed")}
    blob,digest=model.checkpoint();restored=restore_atlas(blob,expected_digest=digest,role_snapshot=bank.digest())
    assert restored.checkpoint()==(blob,digest)
    assert score(restored,parts["composed"][0])==scores["composed"]["atlas"]
    # Independent mapping comes from ROLE-FIT or atlas training evaluator only.
    counts=parts["train"][2]
    mapping={i:max(schema.roles,key=lambda r:counts.get(f"mapping:{i}:{r}",0)) for i in range(NROLES)}
    role_acc={}
    for part,(_,_,counts) in parts.items():
        total=sum(counts.get(f"role_{i}",0) for i in range(NROLES))
        good=sum(counts.get(f"mapping:{i}:{mapping[i]}",0) for i in range(NROLES))
        role_acc[part]=dict(correct=good,total=total,rate=good/total,coverage=counts.get("bound",0)/counts["events"],events=counts["events"],bound=counts.get("bound",0),positive_composition=counts["positive_composition"])
    selected=[(schema.roles[a],schema.roles[b]) for a,b in (schema.pairs[i] for i in model.facets)]
    truth_pairs={tuple(sorted((mapping[a],mapping[b]))) for a,b in PAIRS}
    recovered=sum(tuple(sorted(x)) in truth_pairs for x in selected)
    idx=index_stress(model,parts["composed"][1])
    return dict(seed=seed,dim=DIM,roles=len(schema.roles),pairs=schema.count,selected=k,promoted=model.promoted,
                recovered_true_pairs=recovered,truth_pairs=len(truth_pairs),calibration_loss=model.calibration_loss,
                full_calibration_loss=result.full.calibration_loss,calibration_null=model.null_loss,
                selection_path=result.selection_path,selection_null=result.selection_null,selection_full=result.selection_full,
                role_predictive_gain=bank.calibration_gain,role_accuracy=role_acc,scores=scores,
                checkpoint_bytes=len(blob),checkpoint_sha256=digest,checkpoint_exact=True,index=idx,
                model_payload=model.payload(),selected_role_pairs=selected,
                prediction_benchmark=timed_predictions(model,result.full,parts["composed"][1]),
                adaptation=adaptation_audit(seed,bank,schema,model))


def main():
    p=argparse.ArgumentParser();p.add_argument("--out",required=True);p.add_argument("--pilot",action="store_true")
    p.add_argument("--worlds",type=int,default=24);p.add_argument("--checkpoint-dir");a=p.parse_args()
    if not 8<=a.worlds<=48:raise ValueError("invalid bounded world count")
    seeds=PILOT if a.pilot else SEEDS
    trials=[run_seed(s,a.worlds) for s in seeds]
    if a.checkpoint_dir:
        from semantic_atlas import _json
        directory=Path(a.checkpoint_dir);directory.mkdir(parents=True,exist_ok=True)
        for t in trials:
            (directory/f"atlas-{t['seed']}.json").write_bytes(_json(dict(payload=t["model_payload"],sha256=t["checkpoint_sha256"])))
            (directory/f"portfolio-{t['seed']}.json").write_bytes(_json(t["adaptation"]["checkpoint"]))
    assert all(t["checkpoint_exact"] and t["index"]["exact"]==t["index"]["queries"]-t["index"]["over_budget"] for t in trials)
    doc=dict(schema="rfc13-atlas-v1",seeds=seeds,worlds=a.worlds,numpy=np.__version__,trials=trials)
    Path(a.out).write_text(json.dumps(doc,indent=2,allow_nan=False))
    print(json.dumps([{k:t[k] for k in ("seed","roles","pairs","selected","promoted","recovered_true_pairs","role_accuracy","scores","index")} for t in trials],indent=2))


if __name__=="__main__":main()
