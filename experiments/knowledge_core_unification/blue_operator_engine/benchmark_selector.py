"""Source-disjoint combination experiment for the adaptive C+B+ZAP selector.

Three compact object/relation/context fields (24+24+16), immutable h, one
selected 64D HKB page read via a typed plan. Reward is observed only after
the action on CAL, never supplied on held-out evaluation. All policies
share identical FIT readout statistics; after B those stats are updated
without replay. This is a detached numerical experiment using native SDR
inputs, not an organism learning or physical-tick claim.
"""
from __future__ import annotations
import argparse, json, lzma, time
from collections import Counter
from pathlib import Path
import numpy as np
from .selector import Plan, OperatorSelector, LocalOperatorSelector
from .tensor_sketch import TensorSketch
from .phasors import PhasePermutation, unpack_real
from ..blue_zone_activation.geometry import Geometry, Frame, unit
from ..blue_zone_activation.benchmark import make_core, corpus

# Equal total stored input/readout width; all main arms charge the same
# conservative 64x64 worst-case primitive multiply ceiling. Measured
# operator-specific counts/time are recorded independently, NOT equal.
NAMES=("object","relation","tensor","phase","tensor_phase")
PLANS=tuple(Plan(n,4096.) for n in NAMES)
ACTUAL_PLANS=tuple(Plan(n,c) for n,c in zip(NAMES,(192.,192.,1840.,240.,1888.)))

class Bank:
    def __init__(self,seed):
        self.sketch=TensorSketch.create(24,24,64,seed+7)
        self.sketch_small=TensorSketch.create(24,24,40,seed+11)
        rng=np.random.default_rng(seed+17)
        self.p=rng.permutation(12); self.q=rng.permutation(12)
        self.gram=np.repeat((.1*np.eye(64))[None],len(NAMES),axis=0)
        self.b=np.zeros((len(NAMES),64,3))
        self.w=np.zeros_like(self.b)
        self.fit_n=0

    def feature(self,frame,name):
        a,b,c=np.split(frame.h,[24,48]); assert frame.mode=="factorized"
        if name=="object":
            z=np.r_[a,np.zeros(24),c]; op_terms=0
        elif name=="relation":
            z=np.r_[np.zeros(24),b,c];op_terms=0
        elif name=="tensor":
            # 40D sketch + 16 context + 8 from the original object.
            # Role-local identities remain in h.
            r=self.sketch_small.receipt(a,b,'auto')
            z=np.r_[r.value,c,a[:8]]
            op_terms=int(r.products)+r.hash_terms
        elif name in ("phase","tensor_phase"):
            # Object transformed compositionally by observed relation and
            # context phases; P->Q is order-sensitive. No fitted target
            # class can participate in constructing these operators.
            phase_b=np.angle(unpack_real(b))
            phase_c=np.resize(np.angle(unpack_real(c)),12)
            P=PhasePermutation(self.p,phase_b); Q=PhasePermutation(self.q,phase_c)
            z0=P.then(Q).apply_real(a)
            if name=="phase":
                z=np.r_[z0,b,c]; op_terms=12*4 # complex multiply model; excludes trig
            else:
                r=self.sketch_small.receipt(z0,b,'auto')
                z=np.r_[r.value,c,a[:8]]
                op_terms=12*4+int(r.products)+r.hash_terms
        else: raise ValueError(name)
        return unit(z),int(op_terms+64*3)

    def update(self,frames,labels):
        # Observed FIT examples contribute sufficient statistics to each
        # shared numerical HKB page; no target enters a HELD read.
        for j,n in enumerate(NAMES):
            X=np.stack([self.feature(f,n)[0] for f in frames]);Y=np.eye(3)[labels]
            self.gram[j]+=X.T@X;self.b[j]+=X.T@Y
            self.w[j]=np.linalg.solve(self.gram[j],self.b[j])
        self.fit_n+=len(frames)

    def score(self,frame,name):
        f,ops=self.feature(frame,name)
        return f@self.w[NAMES.index(name)],ops

    @property
    def nbytes(self):
        return sum(a.nbytes for a in (self.gram,self.b,self.w,self.p,self.q))+self.sketch.nbytes+self.sketch_small.nbytes

def run(core,seed,regime,budgeted=False):
    plans=ACTUAL_PLANS if budgeted else PLANS
    plan_cost={p.name:p.cost for p in plans}
    rows,prov=corpus(core,seed,regime)
    geo=Geometry(seed+40491)
    frames=[geo.frame(r["roles"],"factorized") for r in rows]
    labels=np.array([r["y"] for r in rows]); pin=[f.digest for f in frames]
    rng=np.random.default_rng(seed+913)
    chemistry=np.c_[rng.uniform(.4,1.3,len(rows)),rng.uniform(0,.35,len(rows))]
    idx=lambda st,sp:[i for i,r in enumerate(rows) if r["stage"]==st and r["split"]==sp]
    phases={st:{sp:idx(st,sp) for sp in ("fit","cal","held")} for st in ("A","B")}
    bank=Bank(seed)
    selectors={m:OperatorSelector(plans,input_dim=64,context_dim=16,seed=seed,
                                  sketch_dim=12 if m in ("compact","diagonal_compact") else None,
                                  covariance="diagonal" if m.startswith("diagonal") else "full",
                                  exploration=.65,cost_weight=.02 if budgeted else 0.)
               for m in ("adaptive","sham","compact","diagonal","diagonal_compact")}
    selectors.update({m:LocalOperatorSelector(plans,input_dim=64,context_dim=16,seed=seed,
                                               exploration=.8,cost_weight=.02 if budgeted else 0.)
                      for m in ("local","local_sham")})
    histories={m:0. for m in selectors}
    adaptive_log={}
    calib_correct={}
    ctx_correct={}
    prior={}
    fixed={}
    out={}
    def budget_for(i):
        return 240. if budgeted and chemistry[i,0]/(1.+chemistry[i,1])<.70 else 1888. if budgeted else 4096.
    def kw(i,history):
        a,d=chemistry[i]
        return dict(context=frames[i].h[48:],atp=float(a),ado=float(d),history=history,budget=budget_for(i))
    def selection_train(i,m):
        s=selectors[m];q=s.choose(frames[i].h,**kw(i,histories[m]),mode="sham" if m in ("sham","local_sham") else "adaptive")
        z,actual_ops=bank.score(frames[i],q.name)
        assert actual_ops<=q.cost<=budget_for(i)
        hit=int(z.argmax()==labels[i])
        s.observe(q,success=hit,realized_cost=actual_ops)
        histories[m]=.9*histories[m]+.1*hit
        return dict(row=i,plan=q.name,hit=hit,uncertainty=q.uncertainty,ops=actual_ops)
    def evaluate(indices,m,noise=0.):
        # The same immutable frame and observed context are presented to every
        # arm. Additive noise is seeded independently of policy and label.
        rng2=np.random.default_rng(seed+18717)
        preds=[];actions=[];score_rows=[];times=[];ops=[];sigma=[];history=histories.get(m,0.)
        for i in indices:
            f=frames[i]
            if noise:
                f=Frame(unit(f.h+rng2.normal(size=64)*noise/8),f.mode)
            t=time.perf_counter_ns()
            if m in selectors:
                u=kw(i,history);u["context"]=f.h[48:]
                q=selectors[m].choose(f.h,**u,explore=False,mode="sham" if m in ("sham","local_sham") else "adaptive")
                plan=q.name;unc=q.uncertainty
            elif m=="static_context":
                # Observed context index only; not held-out labels.
                group=rows[i]["key"][2];budget=budget_for(i);plan=fixed.get((group,budget),fixed[("global",budget)]);unc=None
            elif m=="static":
                plan=fixed[("global",budget_for(i))];unc=None
            else:plan=m;unc=None
            if plan_cost[plan]>budget_for(i):
                plan=min((p for p in plans if p.cost<=budget_for(i)),key=lambda p:p.cost).name
            z,num=bank.score(f,plan)
            assert num<=plan_cost[plan]<=budget_for(i)
            dt=time.perf_counter_ns()-t
            preds.append(int(z.argmax()));actions.append(plan);ops.append(num);times.append(dt);sigma.append(unc)
            score_rows.append(z.tolist())
        y=labels[indices]
        return dict(n=len(y),correct=int(np.sum(y==preds)),pred=preds,actions=actions,counts=dict(Counter(actions)),
                    primitive_term_count=sum(ops),median_us=float(np.median(times)/1000),uncertainty=sigma,scores=score_rows,
                    charged_units=sum(plan_cost[n] for n in actions),budget=sum(budget_for(i) for i in indices))
    for st in ("A","B"):
        f=phases[st]["fit"];c=phases[st]["cal"]
        bank.update([frames[i] for i in f],labels[f])
        # Static calibration is a strong *full-information* comparator:
        # it observes every arm on CAL (more calibration compute, identical
        # CAL rows). It never sees held outcomes.
        for i in c:
            z=np.array([bank.score(frames[i],n)[0] for n in NAMES]);hits=(z.argmax(-1)==labels[i])
            budget=budget_for(i)
            calib_correct.setdefault(budget,np.zeros(len(NAMES),int))
            calib_correct[budget]+=hits
            group=(rows[i]["key"][2],budget)
            ctx_correct.setdefault(group,np.zeros(len(NAMES),int))
            ctx_correct[group]+=hits
        for budget,v in calib_correct.items():
            allowed=np.array([p.cost<=budget for p in plans])
            fixed[("global",budget)]=NAMES[int(np.argmax(np.where(allowed,v,-1)))]
        for g,v in ctx_correct.items():
            allowed=np.array([p.cost<=g[1] for p in plans])
            fixed[g]=NAMES[int(np.argmax(np.where(allowed,v,-1)))]
        # Same single-reward feedback rows/order, not same chosen operator.
        order=np.random.default_rng(seed+17+(st=="B")).permutation(c)
        adaptive_log[st]={m:[selection_train(int(i),m) for i in order] for m in selectors}
        groups={"old":phases["A"]["held"]}
        if st=="B": groups["new"]=phases["B"]["held"]
        out[st]={}
        for m in (*NAMES,"static","static_context",*selectors):
            group_results={g:evaluate(indices,m) for g,indices in groups.items()}
            if st=="B":
                y=labels[groups["old"]]
                group_results["retained"]=int(np.sum((np.array(prior[m])==y)&(np.array(group_results["old"]["pred"])==y)))
                group_results["old_prior_correct"]=int(np.sum(np.array(prior[m])==y))
                group_results["noise"]=evaluate(groups["old"]+groups["new"],m,noise=.20)
            else:prior[m]=group_results["old"]["pred"]
            out[st][m]=group_results
        out[st]["selected_static"]={str(k):v for k,v in fixed.items()}
        out[st]["state"]={m:s.summary() for m,s in selectors.items()}
    assert pin==[f.digest for f in frames]
    return dict(seed=seed,regime=regime,provenance=prov,rows=[{k:v for k,v in r.items() if k!="roles"} for r in rows],
                chemistry=chemistry.tolist(),feedback=adaptive_log,results=out,frame_hashes=pin,bank_bytes=bank.nbytes,
                invariance=len(pin),fit_count=bank.fit_n,
                budgeted=budgeted,scope="detached native SDR, no physical ticks; same HKB training and per-row resource ceiling, actual costs differ")

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--assets",type=Path,required=True);p.add_argument("--out",type=Path,required=True)
    p.add_argument("--seeds",type=int,nargs="+",default=[12203,12211,12227,12239])
    p.add_argument("--budgeted",action="store_true")
    args=p.parse_args();res=[]
    for seed in args.seeds:
        core=make_core(seed,args.assets)
        try:
            for regime in ("conditional","additive"):
                res.append(run(core,seed,regime,args.budgeted));print(seed,regime,flush=True)
                payload=json.dumps(res,allow_nan=False).encode()
                if args.out.suffix==".xz":
                    args.out.write_bytes(lzma.compress(payload,preset=3))
                else:args.out.write_bytes(payload)
        finally:core.close()
if __name__=="__main__":main()
