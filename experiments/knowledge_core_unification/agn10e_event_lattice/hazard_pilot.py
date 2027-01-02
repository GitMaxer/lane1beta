"""Exploratory source-resolved harm audit, no change to physical actions.

Unlike the useful-transport graph, harm is measured independently of the
destination's current role compatibility and response. Private evidence can
be independently reaggregated. Never enables these measurements in CAL.
"""
import argparse,tempfile,time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import agn10c_native as native
from agn10c_temporal import Spec
from agn10d_eligibility import RiskLedger
from campaign import Campaign,specs,atomic_json
from lattice import Samples,TRAIN,CHECK,EPS

class HarmSamples(Samples):
    def __init__(self):
        super().__init__();self.observations=[];self.opportunities=0
    def observe(self,phase,source,base,other,receipt,atoms):
        super().observe(phase,source,base,other,receipt,atoms)
        events=[x for x in receipt["actions"] if x["dose"]>EPS]
        if not events:return
        r=events[0];t=r["step"];dose=r["dose"]
        for lag in range(1,min(3,5-t)+1):
            for z,y in other[t+lag]["events"].items():
                if z==source:continue
                self.opportunities+=1
                x=base[t+lag]["events"].get(z)
                if x is None:continue
                mask=atoms[z].risk|atoms[z].role
                q=atoms[z].receiver.respond(y["feature"])
                self.observations.append(dict(phase=phase,source=source,destination=z,pulse_step=t,lag=lag,dose=dose,
                    receiver_live=bool(np.linalg.norm(q)>1e-10),protected=mask.astype(int).tolist(),
                    base_margin=x["margin"].tolist(),other_margin=y["margin"].tolist(),
                    base_sd=x["sd"].tolist(),base_spike=(x["spikes"]!=0).astype(int).tolist(),
                    other_spike=(y["spikes"]!=0).astype(int).tolist()))

def run(root,output):
    seed=19603;q=native.scaled_owner(seed,root,columns=4,neurons=64,stochastic=True)
    opened=time.perf_counter();campaign=Campaign();campaign.samples=HarmSamples();debits=Counter()
    r=dict(version="AGN10E-source-harm-pilot-v1",seed=seed,scope="post-hoc same-seed observation only",
           complete=False,panels=[],native_weight_writes=0,admitted_updates=0)
    old=RiskLedger.debit
    def audit(self,tube,y,peak):
        v=old(self,tube,y,peak)
        debits["attempts"]+=1
        if v is None:
            debits["vetoes"]+=1
            base=(self.sign*tube.mean<0)&tube.risk&(self.sign!=0)
            mean=np.asarray(tube.p.expected(y),float)
            changed=(self.sign*mean<0)&tube.risk&(self.sign!=0)
            harm=np.where(tube.risk,np.maximum(0.,np.sign(tube.mean)*(tube.mean-mean))*peak,0.)
            over=(self.spent+harm>self.limit+2e-6)&tube.risk
            baseline_over=(self.spent>self.limit+2e-6)&tube.risk
            debits["antecedent_sign_conflict"]+=int(base.any())
            debits["new_candidate_sign_conflict"]+=int((changed&~base).any())
            debits["cumulative_over_limit"]+=int(over.any())
            debits["antecedent_over_limit"]+=int(baseline_over.any())
            debits["positive_conditional_erosion"]+=int(np.any(harm>2e-6))
        return v
    def save():
        r["actual_ticks"]=sum(p["ticks"] for p in r["panels"])
        r["observations"]=campaign.samples.observations;r["remote_opportunities"]=campaign.samples.opportunities
        atomic_json(str(output)+".checkpoint",r)
    try:
        q.to("cpu");src=native.WideSource(q,seed,root);initial=native._checkpoint(q);w=native._native_sha(q);mw=native.mesh_weights(q)
        states=[native.Stable(64) for _ in range(4)]
        with campaign.scope():
            p,pairs,_=native.panel(q,src,seed,w,mw,"agn10-fitA",native.FIT[0],native.FP,dict(base=[Spec(s) for s in states]),collect=True)
            r["panels"].append(p);save()
            atoms,_,_,_=native.acquire(pairs,states);del pairs
            campaign.probe=True;campaign.atoms=atoms
            for ph in TRAIN+CHECK:
                campaign.phase=ph
                p,_,_=native.panel(q,src,seed,w,mw,"agn10e-fit-isolated",[native.FIT[0][0]],[ph],
                    specs(states,atoms,("base",)+tuple(f"probe{z}" for z in range(4))),atoms)
                r["panels"].append(p);save()
            campaign.probe=False;campaign.last_base=None
            # Same original graph (empty on this dev seed) and original
            # local operator; observational instrumentation only.
            campaign.graph,r["old_useful_graph"]=campaign.samples.fit()
            RiskLedger.debit=audit
            p,_,_=native.panel(q,src,seed,w,mw,"agn10e-fit-lattice-train",[native.FIT[0][0]],TRAIN,
                               specs(states,atoms,("base","pullback")),atoms)
            r["panels"].append(p)
        if native._checkpoint(q)!=initial or native._native_sha(q)!=w or native.mesh_weights(q)!=mw:raise RuntimeError("harm pilot rollback")
        r.update(complete=True,rollback=True,local_debit_audit=dict(debits),elapsed_seconds=time.perf_counter()-opened)
        save();atomic_json(output,r);print("HARM PILOT",r["actual_ticks"],"observations",len(r["observations"]),"debit audit",dict(debits),flush=True)
    finally:RiskLedger.debit=old;q.close()
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();torch.set_num_threads(1)
    with tempfile.TemporaryDirectory() as t:run(Path(t),a.output)
