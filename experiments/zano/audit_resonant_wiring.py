"""Wave 32 independent-seed tests, real existing Transport and native router.

No checkpoint, native integration or training. The native router receives
synthetic rate trajectories; its captured rings are read only by the shadow.
"""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import numpy as np
from resonant_wiring import estimate_lag,propose_delay,resonant_gain
from temporal_connectome import Link,Transport

DS=tuple(range(12,46))
ROOT=Path(__file__).resolve().parents[2]


def shift(x,d):
    return np.r_[np.zeros(d),x[:-d]]


def summary(r):
    d=asdict(r); del d["scores"]
    d["resonant_gain"]=resonant_gain(r,enabled=True)
    return d


def reference_audit():
    counts={mode:{"accepted":0,"correct_delay":0,"total":0,"validation_gain":[]} for mode in
            ("planted","independent","observed_common","hidden_common","periodic_alias","change")}
    for seed in range(3200,3232):
        rng=np.random.default_rng(seed); n=1400
        delay=int(rng.integers(12,46))
        x,c,e1,e2=(rng.normal(size=n) for _ in range(4))
        periodic=np.sin(2*np.pi*np.arange(n)/8.)
        change=shift(x,delay); alt=12+(delay-12+8)%34
        change[840:]=shift(x,alt)[840:]
        cases={
            "planted":(x+.5*c,.8*shift(x,delay)+.5*e2+.3*c,c),
            "independent":(x,e2,None),
            "observed_common":(c+.25*e1,shift(c,delay)+.25*e2,np.column_stack((c,shift(c,delay)))),
            "hidden_common":(c+.25*e1,shift(c,delay)+.25*e2,None),
            "periodic_alias":(periodic,shift(periodic,delay),None),
            "change":(x,change+.1*e2,None)}
        # For periodic controls use a fully established oscillation rather
        # than a zero-padded onset which would supply genuine transient timing.
        cases["periodic_alias"]=(periodic,np.sin(2*np.pi*(np.arange(n)-delay)/8.),None)
        for mode,(a,b,conf) in cases.items():
            r=estimate_lag(a,b,nuisance=conf,delays=DS)
            cell=counts[mode]; cell["total"]+=1
            cell["accepted"]+=int(r.accepted)
            cell["correct_delay"]+=int(r.accepted and r.proposed_delay==delay)
            cell["validation_gain"].append(r.validation_gain)
    for cell in counts.values():
        cell["median_validation_gain"]=float(np.median(cell.pop("validation_gain")))
    # Model-level transfer across fresh streams: one physical tick/window
    # adjustment, freeze after the last training window, evaluate pulse timing.
    current=14; history=[current]
    for seed in range(3300,3305):
        rng=np.random.default_rng(seed); x=rng.normal(size=1400)
        r=estimate_lag(x,shift(x,19)+.2*rng.normal(size=len(x)),delays=DS)
        current=propose_delay(current,r,enabled=True,minimum=12,maximum=45)
        history.append(current)
    def pulse_test(delay):
        transport=Transport(); events=[]
        rng=np.random.default_rng(3400)
        times=np.cumsum(rng.integers(50,90,size=64)).tolist()
        for event_id,tick in enumerate(times):
            events.extend(transport.advance(tick))
            transport.emit(Link(0,delay,1.),float(event_id))
        events.extend(transport.advance(times[-1]+64))
        errors=[abs(t-(times[int(a)]+19)) for t,_,a in events]
        assert len(errors)==64
        return {"matched":sum(v==0 for v in errors),"total":len(errors),
                "mean_absolute_tick_error":float(np.mean(errors))}
    inflight=Transport(); inflight.emit(Link(0,14,1.),1.)
    inflight.advance(1); inflight.emit(Link(0,current,1.),2.)
    deliveries=inflight.advance(65)
    assert deliveries==[(14,0,1.),(1+current,0,2.)]
    return {"independent_seeds":counts,"transport_trial":{"delay_history":history,
            "fixed":pulse_test(14),"adapted":pulse_test(current),
            "inflight_deliveries":deliveries}}


def native_audit():
    sys.path.insert(0,str(ROOT))
    import torch
    from ziwago.cortex.moe_cortex import ReferenceInvariantLagPLVRouter
    torch.set_num_threads(1)
    groups=[]
    for seed in (32,59,101,131):
        for mode in ("planted","observed_common","periodic_alias"):
            rng=np.random.default_rng(seed); n=1200; d=19
            x,c,noise=(rng.uniform(-1,1,size=n) for _ in range(3))
            if mode=="planted":
                a=x; b=.8*shift(x,d)+.12*noise; conf=None
            elif mode=="observed_common":
                a=c+.15*x; b=shift(c,d)+.15*noise
                conf=np.column_stack((c,shift(c,d)))
            else:
                a=np.sin(2*np.pi*np.arange(n)/8.)
                b=np.sin(2*np.pi*(np.arange(n)-d)/8.)
                conf=None
            # A deliberately balanced synthetic population: other columns
            # compensate pair sum, so native mean-centering preserves the pair.
            # Not a real native episode or evidence of source causality.
            values=np.column_stack((.5+.2*a,.5+.2*b,
                    np.repeat((.5-.2*(a+b)/6)[:,None],6,axis=1)))
            router=ReferenceInvariantLagPLVRouter(n_columns=8,ring_len=n+64,seed=seed)
            real_delay=int(router.axonal_delays_ms[0,1])
            causal=[]
            for row in values:
                mat=router.step_phases_and_compute_causal_matrix(torch.tensor(row,dtype=torch.float32))
                causal.append(float(mat[0,1]))
            before={k:v.clone() for k,v in vars(router).items() if torch.is_tensor(v)}
            ptr=router.ptr
            rates=router.rate_ring[:n].detach().cpu().numpy().copy()
            phases=router.phase_ring[:n].detach().cpu().numpy().copy()
            r=estimate_lag(rates[:,0],rates[:,1],nuisance=conf,delays=DS,
                           source_phase=phases[:,0],target_phase=phases[:,1])
            proposed=propose_delay(real_delay,r,enabled=True,minimum=12,maximum=45)
            assert router.ptr==ptr and all(torch.equal(v,getattr(router,k)) for k,v in before.items())
            if mode=="planted":
                assert r.accepted and r.proposed_delay==d
            else:
                assert not r.accepted
            groups.append({"seed":seed,"mode":mode,"native_ticks":n,
                           "native_initial_delay":real_delay,
                           "native_mean_last_256_causal_matrix_entry":float(np.mean(causal[-256:])),
                           "shadow":summary(r),"one_step_proposal":proposed,
                           "native_owner_unchanged":True})
    return groups

if __name__=="__main__":
    p=argparse.ArgumentParser(); p.add_argument("--reference-only",action="store_true")
    args=p.parse_args()
    result={"reference":reference_audit()}
    if not args.reference_only: result["native_router"]=native_audit()
    print(json.dumps(result,indent=2,allow_nan=False))
