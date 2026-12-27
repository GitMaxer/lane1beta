"""Synthetic lesion repair; paired interventions on actual native Mesh in CI."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
from .causal_genome import Genome,PairedResponse,plan_repair

ROOT=Path(__file__).resolve().parents[3]
N=6
STEPS=4
TRAIN=tuple(range(24))
VALID=tuple(range(24,48))


def fixture_genome(target):
    return Genome(((target,),)+tuple((j,) for j in range(1,N)),
                  ((1.,),)*N,((0,),)*N,((False,),)*N)


def fixtures(seed,masked=False):
    rng=np.random.default_rng(seed)
    episodes={}
    for i in TRAIN+VALID:
        common=float(rng.uniform(.15,1.))
        pulse=float(np.clip(common+.035*rng.normal(),.05,1.))
        z=np.zeros((STEPS,N))
        # Unobserved common driver sets source pulse AND distractor input.
        # The desired destination has an independent intermittent competitor.
        z[:,3]=.25+.55*common
        if masked or rng.random()<.55: z[:,2]=rng.uniform(.20,.60)
        if masked: z[:,1]=.8
        episodes[i]=(pulse,z)
    return episodes


def pure_run(g,pulse,z):
    x=np.zeros(N); x[0]=pulse
    outputs=[]; traffic=0.
    for row in z:
        field=np.zeros(N)
        for i,(targets,weights) in enumerate(zip(g.targets,g.weights)):
            for j,w in zip(targets,weights):
                field[j]+=x[i]*w
                traffic+=x[i]*w
        x=np.clip(np.maximum(row,.7*(.85*x+.15*field)),0,2)
        outputs.extend(x)
    return tuple(outputs),float(traffic)


def native_runner():
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    torch.set_num_threads(1)
    def run(g,pulse,z):
        owner=CorticalSynapticMesh(1,N,seed=33,connections_per_source=1)
        owner.zone_targets.copy_(torch.arange(N).view(1,N,1))
        owner.recurrent_targets.copy_(torch.tensor(g.targets,dtype=torch.long))
        owner.recurrent_connection_weights.copy_(torch.tensor(g.weights,dtype=torch.float32))
        # Each replay owns a fresh eligibility reservoir and physical clock.
        owner.population_state[0,0]=pulse
        targets=owner.recurrent_targets.clone()
        weights=owner.recurrent_connection_weights.clone()
        output=[]; traffic=0.
        for tick,row in enumerate(z):
            traffic+=float((owner.population_state.unsqueeze(-1)*weights.unsqueeze(0)).double().sum())
            out=owner.integrate(torch.tensor(row,dtype=torch.float32).view(1,1,N),
                               torch.ones(1),None,tick)
            output.extend(out.activity[0].tolist())
        assert torch.equal(owner.recurrent_targets,targets)
        assert torch.equal(owner.recurrent_connection_weights,weights)
        assert owner.total_updates==0 and owner.total_steps==len(z) and owner.last_tick_id==len(z)-1
        run.replays+=1
        run.ticks+=len(z)
        return tuple(output),traffic
    run.replays=0; run.ticks=0
    return run


def evaluator(run,episodes):
    def evaluate(g,ids):
        on,off,cost=[],[],[]
        for i in ids:
            pulse,z=episodes[i]
            a,ca=run(g,pulse,z); b,cb=run(g,0.,z)
            on.append(a); off.append(b); cost.append(ca+cb)
        return PairedResponse(ids,tuple(on),tuple(off),tuple(cost))
    return evaluate


def correlate_control(episodes,reference,ids,destinations=(2,3,4,5)):
    pulse=np.array([episodes[i][0] for i in ids])
    activity=np.array(reference.on)[:,:N] # first physical tick only
    def corr(j):
        y=activity[:,j]
        x=pulse-pulse.mean(); y=y-y.mean()
        norm=np.linalg.norm(x)*np.linalg.norm(y)
        return abs(float(x@y)/norm) if norm else 0.
    return max(destinations,key=lambda j:(corr(j),-j)),{str(j):corr(j) for j in destinations}


def audit_case(run,seed,masked=False):
    before_replays,before_ticks=getattr(run,"replays",0),getattr(run,"ticks",0)
    episodes=fixtures(seed,masked)
    evaluate=evaluator(run,episodes)
    base,reference=fixture_genome(1),fixture_genome(2)
    rt,rv=evaluate(reference,TRAIN),evaluate(reference,VALID)
    corr,corr_scores=correlate_control(episodes,rt,TRAIN)
    r=plan_repair(base,0,0,(2,3,4,5),TRAIN,VALID,rt,rv,evaluate,enabled=True)
    control=evaluate(base.swap(0,0,corr),VALID)
    corr_loss=float(np.mean(((np.array(control.on)-np.array(control.off))-
                             (np.array(rv.on)-np.array(rv.off)))**2))
    assert base.targets[0][0]==1 and base.generations[0][0]==0
    if masked:
        assert not r.accepted
    else:
        assert r.accepted and r.candidate==2
        assert r.proposal.weights==base.weights
        assert r.retired_identity==(0,0,0) and r.new_identity==(0,0,1)
    d=asdict(r); d.pop("proposal")
    d.update(seed=seed,masked=masked,correlation_destination=corr,
             correlation_scores=corr_scores,correlation_validation_effect_loss=corr_loss)
    if hasattr(run,"replays"):
        d.update(native_replays=run.replays-before_replays,
                 native_ticks=run.ticks-before_ticks,
                 fixed_weight_topology_during_each_replay=True)
    return d


def audit(run,seeds):
    return [audit_case(run,s,m) for s in seeds for m in (False,True)]

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--reference-only",action="store_true")
    args=p.parse_args()
    result={"reference":audit(pure_run,range(3300,3332))}
    if not args.reference_only: result["native_mesh"]=audit(native_runner(),(33,59,101,131))
    print(json.dumps(result,indent=2,allow_nan=False))
