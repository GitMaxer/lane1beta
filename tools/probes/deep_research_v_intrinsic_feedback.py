#!/usr/bin/env python3
"""V76 actual native causal bounded comparator feedback; no native policy change."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.research.intrinsic_feedback import IntrinsicFeedback
ARMS=("stock","fast_alif","bounded_shift","gated_shift","gated_gain")
PHASES=("warm","tail","withdrawal","return")
@torch.no_grad()
def run(seed,n,mode,arm):
    target=.05 if n==8 else .03
    cfg=USNeuronCfg(stochastic=False,target_spike_rate=target,tau_adapt=60. if arm=="fast_alif" else 300.)
    pool=USNeuronPool(n,cfg);pool.reset_state(1)
    g=torch.Generator().manual_seed(seed);gain=.5+torch.rand(1,n,generator=g);stim=torch.rand(1000,n,generator=g);z=torch.zeros(1,n)
    feedback=IntrinsicFeedback(target,4. if arm=="gated_gain" else 8.,gain=.5,gated=arm!="bounded_shift")
    agg={p:dict(n=0,spikes=0,supra=0,blocked=0,atp=0.,gap=0.,command=0.,peak_rate=0.,active=torch.zeros(n)) for p in PHASES}
    for t in range(1000):
        ph="warm" if t<400 else "tail" if t<600 else "withdrawal" if t<800 else "return"
        if ph=="withdrawal":ampa=z;cur=z
        elif mode=="bursty":ampa=(stim[t]<(.35 if t%100<40 else .08)).float()[None];cur=z
        else:ampa=z;cur=(1.1 if ph!="return" else 1.7)*gain
        drive=bool(ampa.count_nonzero() or cur.count_nonzero());cmd=feedback.command if arm not in ("stock","fast_alif") else 0.
        shift=cmd if arm in ("gated_shift","bounded_shift") else 0.
        scale=1.+cmd if arm=="gated_gain" else 1.
        out=pool.step(ampa*scale,z,z,i_ext=cur*scale,vth_shift=shift,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary;spikes=int(out.s.sum())
        if not s["valid"] or s["emitted_supra_count"]!=spikes or s["supra_count"]!=spikes+s["refractory_blocked_supra_count"]:raise RuntimeError("actual comparator mismatch")
        if arm not in ("stock","fast_alif"):feedback.observe(spikes/n,drive)
        a=agg[ph];a["n"]+=1;a["spikes"]+=spikes;a["supra"]+=s["supra_count"];a["blocked"]+=s["refractory_blocked_supra_count"];a["atp"]+=s["atp_after_mean"];a["gap"]+=float((out.theta_eff-out.v_s_pre_reset).mean());a["command"]+=cmd;a["peak_rate"]=max(a["peak_rate"],spikes/n);a["active"]+=out.s[0]
    rows=[]
    for ph,a in agg.items():
        t=a["n"];rows.append(dict(seed=seed,n=n,mode=mode,arm=arm,phase=ph,physical_pool_steps=t,cell_ticks=t*n,spikes=a["spikes"],supra=a["supra"],blocked=a["blocked"],rate=a["spikes"]/(t*n),target=target,mean_atp=a["atp"]/t,mean_gap=a["gap"]/t,mean_command=a["command"]/t,peak_population_rate=a["peak_rate"],active_cells=int((a["active"]>0).sum())))
    return rows
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[r for s in (1663,1667) for n in (8,24,128) for mode in ("bursty","current") for arm in ARMS for r in run(s,n,mode,arm)]
    summary=dict(actual_pool_steps=sum(r["physical_pool_steps"] for r in rows),cell_ticks=sum(r["cell_ticks"] for r in rows),actual_spikes=sum(r["spikes"] for r in rows),actual_blocked=sum(r["blocked"] for r in rows),metrics={})
    for n in (8,24,128):
        for mode in ("bursty","current"):
            for arm in ARMS:
                for ph in PHASES:
                    v=[r for r in rows if (r["n"],r["mode"],r["arm"],r["phase"])==(n,mode,arm,ph)]
                    summary["metrics"][f"{n}:{mode}:{arm}:{ph}"]={k:sum(r[k] for r in v)/len(v) for k in ("rate","target","mean_atp","mean_gap","mean_command","peak_population_rate","active_cells")}
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"raw.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n")
    (d/"summary.json").write_text(json.dumps(summary,indent=2,allow_nan=False)+"\n");print({k:v for k,v in summary.items() if k!="metrics"})
if __name__=="__main__":main()
