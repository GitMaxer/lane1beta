"""Wave 34: serial lesion synergy, safe screening, true native batched replay."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time
import numpy as np
from .causal_genome import Genome,PairedResponse
from .structural_repair import Edit,plan_groups,apply_shadow,rollback_shadow,group_proposal

ROOT=Path(__file__).resolve().parents[3]
N=8
STEPS=5
TRAIN=tuple(range(24))
VALID=tuple(range(24,48))


def genome(intact=False):
    return Genome(((1 if intact else 2,),(4 if intact else 3,))+
                  tuple((j,) for j in range(2,N)),((1.,),)*N,
                  ((0,),)*N,((False,),)*N)


def candidates():
    a=tuple(Edit(0,0,j) for j in (1,3,4,5,6,7))
    b=tuple(Edit(1,0,j) for j in (4,0,2,5,6,7))
    # Predeclared ordering, no oracle supplied to scorer: singleton
    # sequence first, then Cartesian pair hypotheses.
    return tuple((e,) for e in a+b)+tuple((x,y) for x in a for y in b)


def episodes(seed,masked=False):
    rng=np.random.default_rng(seed)
    result={}
    for i in TRAIN+VALID:
        z=np.zeros((STEPS,N))
        z[:,6]=rng.uniform(.1,.8)
        if masked: z[:,4]=.9
        result[i]=(float(rng.uniform(.3,1.)),z)
    return result


def pure_batch(g,data,ids):
    pulse=np.array([data[i][0] for i in ids])
    z=np.stack([data[i][1] for i in ids],axis=1)
    n=len(ids); x=np.zeros((2*n,N)); x[:n,0]=pulse
    outputs=[]; cost=np.zeros(2*n)
    for row in z:
        field=np.zeros_like(x)
        for i,(targets,weights) in enumerate(zip(g.targets,g.weights)):
            for j,w in zip(targets,weights):
                field[:,j]+=w*x[:,i]; cost+=w*x[:,i]
        x=np.clip(np.maximum(np.concatenate((row,row),axis=0),.7*(.85*x+.15*field)),0,2)
        outputs.append(x[:,4].copy())
    out=np.stack(outputs,axis=1)
    return PairedResponse(ids,tuple(map(tuple,out[:n])),tuple(map(tuple,out[n:])),tuple(cost[:n]+cost[n:]))


def native_batch_runner():
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    torch.set_num_threads(1)
    def run(g,data,ids,single=False):
        if single and len(ids)>1:
            rs=[run(g,data,(i,),single=True) for i in ids]
            return PairedResponse(ids,tuple(r.on[0] for r in rs),
                                  tuple(r.off[0] for r in rs),tuple(r.traffic[0] for r in rs))
        n=len(ids)
        # single=True uses independent B=1 owners for each arm.
        modes=(True,False) if single else (None,)
        ons=[]; offs=[]; costs=[]
        for mode in modes:
            b=1 if single else 2*n
            owner=CorticalSynapticMesh(1,N,seed=34,connections_per_source=1)
            owner.zone_targets.copy_(torch.arange(N).view(1,N,1))
            owner.recurrent_targets.copy_(torch.tensor(g.targets,dtype=torch.long))
            owner.recurrent_connection_weights.copy_(torch.tensor(g.weights,dtype=torch.float32))
            targets=owner.recurrent_targets.clone(); weights=owner.recurrent_connection_weights.clone()
            owner.population_state=torch.zeros(b,N)
            pulse=torch.tensor([data[i][0] for i in ids],dtype=torch.float32)
            if mode is True: owner.population_state[0,0]=pulse[0]
            elif mode is None: owner.population_state[:n,0]=pulse
            z=torch.tensor(np.stack([data[i][1] for i in ids],axis=1),dtype=torch.float32)
            cost=torch.zeros(b,dtype=torch.float64); out=[]
            for tick,row in enumerate(z):
                cost+=(owner.population_state.unsqueeze(-1)*weights.unsqueeze(0)).double().sum((1,2))
                inputs=row if single else torch.cat((row,row),dim=0)
                o=owner.integrate(inputs.unsqueeze(0),torch.ones(1),None,tick)
                out.append(o.activity[:,4].detach().clone())
            response=torch.stack(out,dim=1).tolist()
            assert owner.total_updates==0 and owner.total_steps==STEPS
            assert torch.equal(owner.recurrent_targets,targets) and torch.equal(owner.recurrent_connection_weights,weights)
            run.owners+=1; run.ticks+=STEPS; run.arms+=b
            if mode is None:
                ons=response[:n]; offs=response[n:]; costs=(cost[:n]+cost[n:]).tolist()
            elif mode is True:
                ons=response; costs=cost.tolist()
            else:
                offs=response; costs=[a+b for a,b in zip(costs,cost.tolist())]
        return PairedResponse(ids,tuple(map(tuple,ons)),tuple(map(tuple,offs)),tuple(costs))
    run.owners=run.ticks=run.arms=0
    return run


def compact(r):
    return {"accepted":r.accepted,"reason":r.reason,"group":[asdict(e) for e in r.group],
            "pairs_used":r.pairs_used,"pair_budget":r.pair_budget,
            "train_baseline":r.train_baseline,"train_candidate":r.train_candidate,
            "validation_baseline":r.validation_baseline,"validation_candidate":r.validation_candidate,
            "pruned":sum(t.status.startswith("pruned") for t in r.trials),
            "complete":sum(t.status.startswith("complete") for t in r.trials)}


def case(run,seed,masked=False):
    data=episodes(seed,masked); base,ref=genome(),genome(True)
    def ev(g,ids): return run(g,data,ids)
    rt,rv=ev(ref,TRAIN),ev(ref,VALID)
    gs=candidates()
    budget=len(TRAIN)*(len(gs)+1)+2*len(VALID)
    full=plan_groups(base,gs,TRAIN,VALID,rt,rv,ev,pair_budget=budget,screen=False,enabled=True)
    fast=plan_groups(base,gs,TRAIN,VALID,rt,rv,ev,pair_budget=budget,screen=True,enabled=True)
    singles=plan_groups(base,gs[:12],TRAIN,VALID,rt,rv,ev,pair_budget=budget,screen=True,enabled=True)
    tight=plan_groups(base,gs,TRAIN,VALID,rt,rv,ev,pair_budget=len(TRAIN)+2*len(VALID)+4,enabled=True)
    assert fast.accepted==full.accepted
    if masked:
        assert not fast.accepted and fast.reason=="no_measurable_defect"
    else:
        expected=(Edit(0,0,1),Edit(1,0,4))
        assert fast.accepted and fast.group==full.group==expected
        assert fast.validation_candidate==full.validation_candidate==0
        assert not singles.accepted and tight.reason=="budget_exhausted"
        assert apply_shadow(base,fast).weights==base.weights
        assert rollback_shadow(apply_shadow(base,fast),fast)==base
    return {"seed":seed,"masked":masked,"candidates":len(gs),"exhaustive":compact(full),
            "screened":compact(fast),"singles":compact(singles),"tight":compact(tight)}


def batch_parity(run):
    data=episodes(34); g=genome(True)
    times={"single":[],"batch":[]}; errors=[]
    # Interleave arms; same geometry and independent episode inputs.
    for rep in range(3):
        order=("single","batch") if rep%2==0 else ("batch","single")
        outputs={}
        for arm in order:
            t=time.perf_counter(); outputs[arm]=run(g,data,TRAIN,single=arm=="single")
            times[arm].append(time.perf_counter()-t)
        errors.append(max(float(np.max(np.abs(np.asarray(getattr(outputs["single"],f))-
                                  np.asarray(getattr(outputs["batch"],f))))) for f in ("on","off","traffic")))
    # Check every predeclared candidate and the damaged baseline at the
    # actual screening chunk width, not just the timed intact reference.
    candidate_errors=[]
    base=genome()
    for graph in [base]+[group_proposal(base,g) for g in candidates()]:
        a=run(graph,data,TRAIN[:4],single=True)
        b=run(graph,data,TRAIN[:4],single=False)
        candidate_errors.append(max(float(np.max(np.abs(np.asarray(getattr(a,f))-
                                np.asarray(getattr(b,f))))) for f in ("on","off","traffic")))
    assert max(errors+candidate_errors)<2e-6
    return {"candidate_graphs_checked":len(candidate_errors),
            "candidate_max_response_or_traffic_error":max(candidate_errors),"episodes":len(TRAIN),"repeats":3,"max_response_or_traffic_error":max(errors),
            "single_seconds":times["single"],"batch_seconds":times["batch"],
            "median_speed_ratio":float(np.median(times["single"])/np.median(times["batch"]))}


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--reference-only",action="store_true")
    args=p.parse_args()
    result={"reference":[case(pure_batch,s,m) for s in range(3400,3432) for m in (False,True)]}
    if not args.reference_only:
        run=native_batch_runner()
        result["native_mesh"]=[case(run,s,m) for s in (34,59,101,131) for m in (False,True)]
        result["batch_parity"]=batch_parity(run)
        result["native_counts"]={"owners":run.owners,"integrate_calls":run.ticks,"replay_arms":run.arms}
    print(json.dumps(result,indent=2,allow_nan=False))
