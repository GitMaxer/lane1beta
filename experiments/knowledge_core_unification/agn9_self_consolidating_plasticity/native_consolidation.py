"""AGN-9 independent physical fast/stable acquisition across three skills.

Reuses the AGN8 exact stochastic same-state native panel. All learning
is off the hot path, opt-in and based on completed FIT observations.
Separate CAL and prior replay determine promotion. HELD never writes.
"""
from __future__ import annotations
import argparse,json,tempfile
from pathlib import Path
import numpy as np
import torch
from source_panel import ExpandedSource
from scaled_owner import scaled_owner
from phase_scan import _checkpoint,_native_sha
from mesh_trajectory import mesh_weights
from native_campaign import aggregate
from native_acquisition import panel,totals
from receptor import Receiver
from eligibility import acquire as acquire_hard
from consolidation import Memory,matrix,propose
from fast_eligibility import acquire_fast
from homeostatic_gate import promotion

FIT=(((0,1,2,3),(0,1,6,7)),((4,5,2,3),(4,5,10,11)),((12,13,2,3),(12,13,14,15)))
CAL=((0,1,8,9),(4,5,8,9),(12,13,8,9))
HELD=((0,1,16,17),(4,5,18,19),(12,13,20,21))
TRANSFER=((22,23,14,15),)
FP=(1,2,7,22,55,89);CP=(3,13,34,61);RP=(11,29);HP=(5,17,47,97)
NAMES=("A","B","C")

def run(seed,root,columns,neurons,device,quick=False):
    q=scaled_owner(seed,root,columns=columns,neurons=neurons,stochastic=True)
    q.to(device);src=ExpandedSource(q,seed);initial=_checkpoint(q);w=_native_sha(q);mw=mesh_weights(q)
    memories=[Memory.empty(neurons) for _ in range(columns)]
    initial_mem=[m.stable for m in memories];sealed=[];before=[];after=[];attempts=[];training=[];allp=[]
    fp=(1,2,7) if quick else FP;cp=(3,13) if quick else CP
    rp=(11,) if quick else RP;hp=(5,) if quick else HP
    try:
        for i,name in enumerate(NAMES):
            base=[m.stable for m in memories];before.append(base)
            fit,pairs,features=panel(q,src,seed,w,mw,"agn9-fit"+name,FIT[i],fp,{"base":base},"base",collect=True);allp.append(fit)
            delta,evidence=acquire_fast(pairs,memories)
            hard,_,hard_evidence=acquire_hard(pairs,columns,neurons,[m.witness.basis.T for m in memories])
            fast=[];compact=[];naive=[];strict=[];stats=[]
            for z,m in enumerate(memories):
                f,c,n,r=propose(m,delta[z],evidence[z]["readiness"])
                _,h,_,hr=propose(m,hard[z],hard_evidence[z]["chemical_gate"])
                fast.append(f);compact.append(c);naive.append(n);strict.append(h)
                stats.append(dict(zone=z,soft=r,hard=hr))
            specs=dict(base=base,fast=fast,compact=compact,naive=naive,hard=strict)
            cal,_,cf=panel(q,src,seed,w,mw,"agn9-cal"+name,[CAL[i]],cp,specs,"base",collect=True);allp.append(cal)
            old=None
            if i:
                # Replay every prior identity for a fixed denominator; only
                # actually admitted identities require non-vacuous retention.
                old,_,_=panel(q,src,seed,w,mw,"agn9-prior"+name,CAL[:i],rp,specs,"base");allp.append(old)
            witnesses=[];admissible=True;winfo=[]
            for z,m in enumerate(memories):
                new,ok,err=m.witness.extend(features[z]+cf[z])
                witnesses.append(new);admissible=admissible and ok
                winfo.append(dict(zone=z,before=m.witness.rank,proposed=new.rank,capacity_ok=ok,feature_error=err))
            changed=any(r["soft"]["changed"] for r in stats)
            gate=promotion(cal,old,sealed,changed,admissible)
            # Atomic across zones. All sealed images are checked again by promote.
            prev=memories
            if gate["admitted"]:
                memories=[m.promote(c,v,True) for m,c,v in zip(memories,compact,witnesses,strict=True)]
                sealed.append(i)
            else:
                assert all(a.digest()==b.digest() for a,b in zip(prev,memories,strict=True))
            stable=[m.stable for m in memories];after.append(stable)
            attempts.append(dict(fast=fast,compact=compact,naive=naive))
            training.append(dict(stage=name,gate=gate,witness=winfo,zone_evidence=evidence,hard_evidence=hard_evidence,
                proposals=stats,fit=aggregate(fit),cal=aggregate(cal),witness_ranks=[m.witness.rank for m in memories],
                stable_ranks=[m.stable.rank for m in memories],memory_bytes=sum(m.nbytes for m in memories),
                actual_update_norm=float(np.sqrt(sum(np.linalg.norm(matrix(x)-matrix(y))**2 for x,y in zip(base,stable,strict=True))))))
        # Round-trip all state incl. protected witnesses; the physical adapter
        # consumes the restored stable receiver. No learned state is re-fit.
        state=[m.state() for m in memories]
        restored=[Memory.from_state(d) for d in json.loads(json.dumps(state,allow_nan=False))]
        if any(m.digest()!=r.digest() for m,r in zip(memories,restored,strict=True)):
            raise RuntimeError("metabolic memory persistence")
        final=[m.stable for m in restored]
        held={}
        for i,name in enumerate(NAMES):
            specs=dict(fixed=initial_mem,before=before[i],after=after[i],afterB=final,
                       last_fast=attempts[-1]["fast"],last_naive=attempts[-1]["naive"])
            p,_,_=panel(q,src,seed,w,mw,"agn9-held"+name,[HELD[i]],hp,specs,"after",restore=i==0);allp.append(p)
            a=aggregate(p);prior=totals(p,"afterB")
            own_gain=a["after"]["score"]-a["before"]["score"]
            retained=prior["spike_exact"]==prior["mesh_exact"]==prior["total"] and prior["old_distinct_pairs"]>0
            held[name]=dict(metrics=a,final_retention=prior,own_gain=own_gain,
                acquired_held=bool(i in sealed and own_gain>1e-12 and a["after"]["distinct"]>0),
                retained_after_all=bool(i in sealed and own_gain>1e-12 and a["after"]["distinct"]>0 and retained))
        transfer,_,_=panel(q,src,seed,w,mw,"agn9-transfer",TRANSFER,hp,
                             dict(fixed=initial_mem,afterB=final,last_fast=attempts[-1]["fast"],last_naive=attempts[-1]["naive"]),"fixed");allp.append(transfer)
        if _checkpoint(q)!=initial or _native_sha(q)!=w or mesh_weights(q)!=mw:
            raise RuntimeError("entire native campaign rollback")
        checks=[c for p in allp for r in p["rows"] for c in r["checks"]]
        total=sum(p["ticks"] for p in allp)
        # 3*(89+6*2*4) + 3*(61+4*4*5) + (29+2*1*4*5)
        # + (29+2*2*4*5) + 3*(97+4*4*6) + 1 + (97+4*4*4)
        if not quick and total!=1753:raise RuntimeError(f"physical denominator {total}")
        return dict(seed=seed,columns=columns,neurons=neurons,device=device,quick=quick,stochastic=True,actual_ticks=total,
                    sealed=[NAMES[i] for i in sealed],training=training,held=held,transfer=aggregate(transfer),
                    three_skill_retention=bool(len(sealed)==3 and all(x["retained_after_all"] for x in held.values())),
                    compressed_updates=sum(t["gate"]["admitted"] and any(r["soft"].get("compression_loss",0.)>1e-10 for r in t["proposals"]) for t in training),
                    actual_memory_bytes=sum(x.nbytes for x in restored),stable_bytes=sum(x.stable.nbytes for x in restored),
                    witness_bytes=sum(x.witness.nbytes for x in restored),memory_sha=[x.digest() for x in restored],
                    stable_ranks=[x.stable.rank for x in restored],witness_ranks=[x.witness.rank for x in restored],
                    checks={k:sum(c[k] for c in checks) for k in checks[0]},
                    realized_margin_slots=sum(p["predictor_slots"] for p in allp),max_realized_margin_error=max(p["max_realized_margin_error"] for p in allp),
                    phase_panels=allp,rollback=True,restored=True)
    finally:q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);p.add_argument("--columns",type=int,default=4);p.add_argument("--neurons",type=int,default=64);p.add_argument("--device",choices=("cpu","cuda"),default="cpu");p.add_argument("--quick",action="store_true");p.add_argument("--output",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1)
    if a.device=="cuda" and not torch.cuda.is_available():raise RuntimeError("actual CUDA required")
    with tempfile.TemporaryDirectory() as t:r=run(a.seed,Path(t),a.columns,a.neurons,a.device,a.quick)
    a.output.write_text(json.dumps(r,allow_nan=False,indent=2)+"\n")
    print(json.dumps({k:v for k,v in r.items() if k not in ("phase_panels","training","held","transfer")},allow_nan=False),flush=True)
