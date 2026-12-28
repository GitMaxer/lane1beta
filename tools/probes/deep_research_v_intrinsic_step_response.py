#!/usr/bin/env python3
"""V83 actual native F-I surface and threshold-offset compensation."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
PHASES=("warm","onset","late","recovery")
@torch.no_grad()
def run(seed,n,tau,drive,shift):
    target=.05 if n==8 else .03
    cfg=USNeuronCfg(stochastic=False,target_spike_rate=target,theta_homeostasis_tau_ms=tau)
    p=USNeuronPool(n,cfg);p.reset_state(1)
    g=torch.Generator().manual_seed(seed);gain=.5+torch.rand(1,n,generator=g);z=torch.zeros(1,n);cur=drive*gain
    agg={k:dict(ticks=0,spikes=0,supra=0,blocked=0,theta=0.,theta_base=0.,veff=0.,gap=0.,atp=0.,r_ip=0.) for k in PHASES}
    for t in range(900):
        ph="warm" if t<400 else "onset" if t<450 else "late" if t<750 else "recovery"
        out=p.step(z,z,z,i_ext=cur,vth_shift=shift if ph in ("onset","late") else 0.,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary;spikes=int(out.s.sum())
        if not s["valid"] or s["emitted_supra_count"]!=spikes or s["supra_count"]!=spikes+s["refractory_blocked_supra_count"]:raise RuntimeError("actual comparator mismatch")
        if ph=="late" and t<600:continue # allow partial response settling; clock still counted below
        a=agg[ph];a["ticks"]+=1;a["spikes"]+=spikes;a["supra"]+=s["supra_count"];a["blocked"]+=s["refractory_blocked_supra_count"]
        a["theta"]+=float(out.theta_eff.mean());a["theta_base"]+=float(p.theta_base.mean());a["veff"]+=float(out.v_s_pre_reset.mean());a["gap"]+=float((out.theta_eff-out.v_s_pre_reset).mean());a["atp"]+=s["atp_after_mean"];a["r_ip"]+=float(p.r_ip.mean())
    return dict(seed=seed,n=n,tau=tau,drive=drive,shift=shift,target=target,physical_pool_steps=900,cell_ticks=900*n,
      phases={k:dict(ticks=a["ticks"],spikes=a["spikes"],supra=a["supra"],blocked=a["blocked"],rate=a["spikes"]/(a["ticks"]*n),**{j:a[j]/a["ticks"] for j in ("theta","theta_base","veff","gap","atp","r_ip")}) for k,a in agg.items()})
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args();torch.set_num_threads(1)
    rows=[run(s,n,t,d,h) for s in (1733,1741) for n in (8,24,128) for t in (1.,40.,200.) for d in (1.1,2.5,5.) for h in (0.,4.,8.)]
    by={(r["seed"],r["n"],r["tau"],r["drive"],r["shift"]):r for r in rows};paired=[]
    for r in rows:
        h=r["shift"]
        if not h:continue
        c=by[(r["seed"],r["n"],r["tau"],r["drive"],0.)]
        paired.append(dict(seed=r["seed"],n=r["n"],tau=r["tau"],drive=r["drive"],shift=h,**{phase:{k:(r["phases"][phase][k]-c["phases"][phase][k]) for k in ("rate","theta","theta_base","gap","atp")} for phase in ("onset","late","recovery")}))
    metrics={}
    for t in (1.,40.,200.):
        for d in (1.1,2.5,5.):
            for h in (4.,8.):
                x=[r for r in paired if (r["tau"],r["drive"],r["shift"])==(t,d,h)]
                metrics[f"{t}:{d}:{h}"]={ph:{j:sum(r[ph][j] for r in x)/len(x) for j in ("rate","theta","theta_base","gap","atp")} for ph in ("onset","late","recovery")}
    summary=dict(actual_pool_steps=sum(r["physical_pool_steps"] for r in rows),cell_ticks=sum(r["cell_ticks"] for r in rows),measured_window_steps=sum(p["ticks"] for r in rows for p in r["phases"].values()),metrics=metrics,paired=len(paired))
    out=a.output_dir;out.mkdir(parents=True,exist_ok=True)
    (out/"raw.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n");(out/"paired.json").write_text(json.dumps(paired,indent=2,allow_nan=False)+"\n");(out/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print({k:v for k,v in summary.items() if k!="metrics"})
if __name__=="__main__":main()
