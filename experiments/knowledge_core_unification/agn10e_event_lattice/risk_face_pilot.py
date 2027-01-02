"""Post-hoc one-seed FIT pilot, never used to set AGN10E CAL or admission."""
import argparse,json,tempfile,time
from pathlib import Path
import numpy as np
import torch
import agn10c_native as native
from agn10c_temporal import Spec
from campaign import Campaign,specs,atomic_json
import lattice
from risk_face import nested_face_chord

def run(root,output):
    seed=19603
    q=native.scaled_owner(seed,root,columns=4,neurons=64,stochastic=True)
    opened=time.perf_counter();campaign=Campaign();calls=[]
    result=dict(version="AGN10E-risk-face-pilot-v1",seed=seed,scope="post-hoc selected FIT only",
                panels=[],complete=False,native_weight_writes=0,admitted_updates=0)
    previous=lattice.exact_chord
    def candidate(tube,direction,target,max_chord,remaining,accept):
        if campaign.arm!="temporal":return previous(tube,direction,target,max_chord,remaining,accept)
        result,meta=nested_face_chord(tube,direction,target,max_chord,remaining,accept);calls.append(meta)
        return result
    try:
        q.to("cpu");src=native.WideSource(q,seed,root);initial=native._checkpoint(q);w=native._native_sha(q);mw=native.mesh_weights(q)
        states=[native.Stable(64) for _ in range(4)]
        with campaign.scope():
            p,pairs,_=native.panel(q,src,seed,w,mw,"agn10-fitA",native.FIT[0],native.FP,dict(base=[Spec(s) for s in states]),collect=True)
            result["panels"].append(p);atomic_json(str(output)+".checkpoint",result)
            atoms,_,_,_=native.acquire(pairs,states);del pairs
            lattice.exact_chord=candidate
            # Identical typed chart, frozen stage/noise, dose and default
            # pullback direction to AGN10E first train. Only fallback differs.
            p,_,_=native.panel(q,src,seed,w,mw,"agn10e-fit-lattice-train",[native.FIT[0][0]],(1,2),
                                specs(states,atoms,("base","temporal","pullback")),atoms)
            result["panels"].append(p)
        if native._checkpoint(q)!=initial or native._native_sha(q)!=w or native.mesh_weights(q)!=mw:raise RuntimeError("pilot rollback")
        result.update(complete=True,rollback=True,actual_ticks=sum(p["ticks"] for p in result["panels"]),
                      elapsed_seconds=time.perf_counter()-opened,fallback_calls=calls)
        atomic_json(output,result);atomic_json(str(output)+".checkpoint",result)
        print("PILOT",result["actual_ticks"],"calls",len(calls),"rescues",sum(x["rescued"] for x in calls),flush=True)
    finally:lattice.exact_chord=previous;q.close()

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:run(Path(t),a.output)
