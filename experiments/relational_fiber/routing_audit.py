"""RFC19 prospective multi-ambiguity audit. No future labels reach issue."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import numpy as np

from semantic_atlas import PairSchema,AnchorStore,RoleBinding
from semantic_operators import OperatorFrame, OperatorMemory, restore as restore_bank
from compositional_routing import CompositionalRouter, restore, MAX_ROUTES, BEAM_WIDTH
from operator_audit import GramWorld

SEEDS=(2203,2207,2213)
ACTIONS=("a","b","c","d")
POLICIES=("hard","beam","guarded","fast_guard","dense_guarded","dense_fast","rfc18")


class SeparateGramWorld(GramWorld):
    """Measure each endpoint in a separate store; even its digest contains
    no future anchor bytes at issue. Same numeric fixture as RFC18."""
    def observe(self,x,y,*,prefix="gram"):
        world=f"{prefix}:{self.seed}:{self.count:04d}";self.count+=1
        def endpoint(values,kind):
            anchors={};bindings=[];r=len(self.frame.schema.roles)
            for i,v in enumerate(values):
                g=np.eye(r)
                for f,value in zip(self.features,v@self.plane.T):
                    j,k=self.frame.schema.pairs[f[0]];g[j,k]=g[k,j]=value
                mat=np.linalg.cholesky(g)
                ids=tuple(f"{world}:{i}:{kind}:{j}" for j in range(r))
                anchors.update(zip(ids,mat))
                bindings.append(RoleBinding(f"{world}:e{i}",world,self.frame.schema.roles,ids))
            return self.frame.measure(AnchorStore(world,anchors),bindings)
        return endpoint(x,"x"),endpoint(y,"y")


def laws(seed,d):
    rng=np.random.default_rng(seed+181)
    b=np.linalg.qr(rng.normal(size=(d,2)))[0]
    mats={}
    for i,a in enumerate(ACTIONS):
        v=b[:,i%2]
        u=rng.normal(size=d);u-=v*(v@u);u/=np.linalg.norm(u)
        # Shared input axes, distinct noncommuting updates. Antipodal
        # variants make persistence a strong null under misleading hints.
        mats[a]=(np.eye(d)+(.58+.035*i)*np.outer(v,u),
                 np.eye(d)-(.58+.035*i)*np.outer(v,u))
    return mats


def make_fit(seed, n=40):
    frame=OperatorFrame.coordinates(PairSchema(tuple(f"s{i}" for i in range(6)),.0005),
                                    f"routing:{seed}",tuple((i,) for i in range(8)))
    w=SeparateGramWorld(frame,seed)
    matrices=laws(seed,frame.dim)
    f=OperatorMemory(frame,policy="mixture")
    d=OperatorMemory(frame,policy="mixture",factorization=False)
    fit=[]
    for a in ACTIONS:
        for i,M in enumerate(matrices[a]):
            parts=w.pairs(M,n=n)
            rr=[f.fit(a,*parts),d.fit(a,*parts)]
            assert all(q["accepted"] for q in rr), (seed,a,i,rr)
            fit.append(dict(action=a,version=i,factor=rr[0],dense=rr[1]))
    noise=w.pairs(None,n=n)
    noise_receipts=(f.fit("noise",*noise),d.fit("noise",*noise))
    assert not any(q["accepted"] for q in noise_receipts)
    return frame,w,matrices,f,d,fit,noise_receipts


def one_path(rng,w,matrices,i,shock=False):
    # Independent shock suite places the deceptive regime directly after
    # reliable cues, rather than after the missing-cue block.
    j=(i if i<36 else i+60 if i<60 else i-24) if shock else i
    if j<36:phase="reliable";quality=.94
    elif j<72:phase="mixed";quality=.77
    elif j<96:phase="missing";quality=.5
    else:phase="deceptive";quality=.18 if j<108 else .50
    # Four action groups, repeated occurrences and shuffled order. Distinct
    # hidden regime for each group, not just one common switch.
    order=tuple(map(str,rng.permutation(list(ACTIONS)+list(rng.choice(ACTIONS,size=i%3)))))
    regimes={a:int(rng.integers(2)) for a in ACTIONS}
    hints=[]
    for a in dict.fromkeys(order):
        axes=[]
        for axis in range(2):
            r=regimes[a]
            if phase=="missing" or (phase!="deceptive" and rng.random()<(.08 if axis==0 else .19)):
                val=None
            else:
                q=quality if axis==0 else .5+.72*(quality-.5)
                obs=r if rng.random()<q else 1-r
                val=float(np.clip((2*obs-1)*.8+rng.normal(0,.1),-1.,1.))
            axes.append(val)
        hints.append((a,*axes))
    xx,yy=w.path(order,{a:matrices[a][regimes[a]] for a in ACTIONS},n=24)
    return phase,order,tuple(hints),regimes,xx,yy


def summarize(rows, policy):
    rs=[r[policy] for r in rows]
    if policy=="rfc18":
        return dict(worlds=len(rs),mse=float(np.mean([r["loss"] for r in rs])),
                    persistence=float(np.mean([r["null"] for r in rs])),
                    regret=sum(r["regret"] for r in rs),correct_groups=sum(r["correct_groups"] for r in rs),
                    muls=sum(r["base_macs"]+r["shadow_macs"]+r["mix_macs"] for r in rs),
                    calls=sum(r["base_calls"]+r["shadow_calls"] for r in rs),
                    coverage=sum(r["issued"] for r in rs),mixtures=sum(r["mixture"] is not None for r in rs))
    total=lambda k:sum(r[k] for r in rs)
    return dict(worlds=len(rs),mse=float(np.mean([r["loss"] for r in rs])),
                raw_mse=float(np.mean([r["raw_loss"] for r in rs])),persistence=float(np.mean([r["null"] for r in rs])),
                regret=sum(r["regret"] for r in rs),correct_groups=total("correct_groups"),
                coverage=sum(r["alpha"]>0 for r in rs),abstentions=sum(r["alpha"]==0 for r in rs),
                mean_alpha=float(np.mean([r["alpha"] for r in rs])),
                routes=total("route_count"),max_routes=max(r["route_count"] for r in rs),
                theoretical=total("theoretical_assignments"),expansions=total("expansions"),
                prefix_calls=total("prefix_calls"),naive_calls=total("naive_calls"),
                prefix_macs=total("prefix_macs"),naive_macs=total("naive_macs"),
                mix_macs=total("mix_macs"),guard_macs=total("guard_macs"),
                muls=total("prefix_macs")+total("mix_macs")+total("guard_macs"),
                comparisons=sum(len(r["comparisons"]) for r in rs),
                credit_updates=total("credit_updates"))


def run(seed,worlds=120,shock=False):
    begin=time.perf_counter()
    frame,w,matrices,f,d,fit,noise=make_fit(seed)
    blob,h=f.checkpoint();db,dh=d.checkpoint()
    models={p:CompositionalRouter(blob,bank_digest=h,frame_id=frame.id,policy=p) for p in ("hard","beam","guarded","fast_guard")}
    models["dense_guarded"]=CompositionalRouter(db,bank_digest=dh,frame_id=frame.id)
    models["dense_fast"]=CompositionalRouter(db,bank_digest=dh,frame_id=frame.id,policy="fast_guard")
    snap={"trained":models["fast_guard"].checkpoint()[0]}
    replica=restore(blob=snap["trained"],expected_digest=models["fast_guard"].checkpoint()[1],bank_digest=h,frame_id=frame.id)
    rng=np.random.default_rng(seed+973);rows=[];restores=0
    elapsed={p:0. for p in POLICIES}
    for i in range(worlds):
        phase,path,hints,regimes,xx,yy=one_path(rng,w,matrices,i,shock)
        out={}
        for p,q in models.items():
            t0=time.perf_counter()
            t=q.issue(xx,path,hints)
            if p=="fast_guard":
                z=replica.issue(xx,path,hints)
                assert np.array_equal(t.prediction,z.prediction) and t.primary==z.primary and t.weights==z.weights
            rec=q.observe(t,yy)
            if p=="fast_guard":
                assert rec==replica.observe(z,yy)
            elapsed[p]+=time.perf_counter()-t0
            assert len(rec["comparisons"])==4
            assert rec["route_count"]<=MAX_ROUTES and rec["theoretical_assignments"]==16
            assert rec["prefix_calls"]<=rec["naive_calls"]
            assert rec["credit_updates"]==32
            assert all(len({rec["primary"][j] for j,b in enumerate(path) if b==a})==1 for a in ACTIONS)
            bank=q._bank
            out[p]=dict(rec,correct_groups=sum(rec["primary"][path.index(a)]==bank.actions[a][regimes[a]] for a in ACTIONS))
        # Actual RFC18 control, with only its supported shared scalar cue
        # (first axis of the first observed group). Stronger hard control
        # above gets identical per-group cues to RFC19.
        t0=time.perf_counter()
        o=f.observe(f.issue(xx,path,hints[0][1]),yy)
        elapsed["rfc18"]+=time.perf_counter()-t0
        out["rfc18"]=dict(o,correct_groups=sum(o["versions"][path.index(a)]==f.actions[a][regimes[a]] for a in ACTIONS))
        rows.append(dict(index=i,phase=phase,regimes=regimes,**out))
        if i%24==23:
            p,ph=models["fast_guard"].checkpoint()
            assert replica.checkpoint()==(p,ph)
            replica=restore(p,expected_digest=ph,bank_digest=h,frame_id=frame.id)
            restores+=1
            if len(snap)==1:snap["mid"]=p
    snap["final"]=models["fast_guard"].checkpoint()[0]
    assert models["guarded"]._bank.checkpoint()==(blob,h) and models["dense_guarded"]._bank.checkpoint()==(db,dh)
    aggregate={p:summarize(rows,p) for p in POLICIES}
    phases={s:{p:summarize([r for r in rows if r["phase"]==s],p) for p in POLICIES}
            for s in dict.fromkeys(r["phase"] for r in rows)}
    return dict(seed=seed,shock=shock,worlds=worlds,events=worlds*24,fit_observations=9*7*40,
                fit=fit,noise=noise,operators=len(models["guarded"]._bank.operators),
                directions=len(models["guarded"]._bank.directions),
                factor_coefficients=sum(op.fit_coefficients for op in models["guarded"]._bank.operators.values()),
                dense_coefficients=sum(op.fit_coefficients for op in models["dense_guarded"]._bank.operators.values()),
                bank_sha=hashlib.sha256(blob).hexdigest(),bank_unchanged=True,restores=restores,
                aggregate=aggregate,phases=phases,records=rows,
                cpu_seconds={"total":time.perf_counter()-begin,**elapsed}),snap


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--checkpoint-dir",type=Path)
    p.add_argument("--seeds",type=int,nargs="+",default=SEEDS)
    p.add_argument("--shock",action="store_true")
    args=p.parse_args()
    outputs=[]
    for seed in args.seeds:
        r,snap=run(seed,shock=args.shock);outputs.append(r)
        if args.checkpoint_dir:
            args.checkpoint_dir.mkdir(parents=True,exist_ok=True)
            for k,b in snap.items():(args.checkpoint_dir/f"routing-{seed}-{k}.json").write_bytes(b)
        print(json.dumps({k:v for k,v in r.items() if k not in ("records","fit","noise")},indent=2),flush=True)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(outputs,indent=2,allow_nan=False)+"\n")
    for p in POLICIES:
        print(p, "overall",np.mean([r["aggregate"][p]["mse"] for r in outputs]),
              "deceptive",np.mean([r["phases"]["deceptive"][p]["mse"] for r in outputs]),
              "null",np.mean([r["phases"]["deceptive"][p]["persistence"] for r in outputs]))

if __name__=="__main__":
    main()
