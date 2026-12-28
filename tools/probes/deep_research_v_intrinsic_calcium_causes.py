#!/usr/bin/env python3
"""V91 actual native Ca-clearance intervention, AHP and reset attribution."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
PHASES=("warm","onset","late","recovery")
@torch.no_grad()
def run(seed,n,drive,shift,clear):
    target=.05 if n==8 else .03;cfg=USNeuronCfg(stochastic=False,target_spike_rate=target)
    p=USNeuronPool(n,cfg);p.reset_state(1);g=torch.Generator().manual_seed(seed);gain=.5+torch.rand(1,n,generator=g);z=torch.zeros(1,n)
    agg={k:dict(ticks=0,spikes=0,supra=0,blocked=0,ca=0.,ahp=0.,atp=0.,gap=0.,v=0.,theta=0.,reset=0.,theta_base=0.,gain=0.) for k in PHASES}
    for t in range(900):
        ph="warm" if t<400 else "onset" if t<450 else "late" if t<750 else "recovery"
        out=p.step(z,z,z,i_ext=drive*gain,vth_shift=shift if ph in ("onset","late") else 0.,calcium_clearance_scale=clear if ph in ("onset","late") else 1.,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary;spikes=int(out.s.sum())
        if not s["valid"] or s["emitted_supra_count"]!=spikes or s["supra_count"]!=spikes+s["refractory_blocked_supra_count"]:raise RuntimeError("actual comparator mismatch")
        if ph=="late" and t<600:continue
        a=agg[ph];a["ticks"]+=1;a["spikes"]+=spikes;a["supra"]+=s["supra_count"];a["blocked"]+=s["refractory_blocked_supra_count"]
        a["ca"]+=s["ca_after_mean"];a["ahp"]+=s["ahp_conductance_used_mean"];a["atp"]+=s["atp_after_mean"];a["gap"]+=float((out.theta_eff-out.v_s_pre_reset).mean());a["theta"]+=float(out.theta_eff.mean());a["v"]+=float(out.v_s_pre_reset.mean());a["reset"]+=float((out.v_s_pre_reset-out.v_s).sum());a["theta_base"]+=float(p.theta_base.mean());a["gain"]+=float(p.ip_gain.mean())
    return dict(seed=seed,n=n,drive=drive,shift=shift,clearance=clear,target=target,physical_pool_steps=900,cell_ticks=900*n,
        phases={k:dict(ticks=a["ticks"],spikes=a["spikes"],supra=a["supra"],blocked=a["blocked"],rate=a["spikes"]/(a["ticks"]*n),reset_drop_per_spike=a["reset"]/max(1,a["spikes"]),**{j:a[j]/a["ticks"] for j in ("ca","ahp","atp","gap","v","theta","theta_base","gain")}) for k,a in agg.items()})
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    rows=[run(s,n,d,h,c) for s in (1847,1861) for n in (8,24,128) for d in (1.1,2.5,5.) for h in (0.,8.) for c in (1.,2.,4.)]
    metrics={}
    for d in (1.1,2.5,5.):
        for h in (0.,8.):
            for c in (1.,2.,4.):
                x=[r for r in rows if (r["drive"],r["shift"],r["clearance"])==(d,h,c)]
                metrics[f"{d}:{h}:{c}"]={ph:{j:sum(r["phases"][ph][j] for r in x)/len(x) for j in ("rate","ca","ahp","atp","gap","theta","v","reset_drop_per_spike","theta_base","gain")} for ph in PHASES}
    s=dict(actual_pool_steps=sum(r["physical_pool_steps"] for r in rows),cell_ticks=sum(r["cell_ticks"] for r in rows),metrics=metrics)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print({k:v for k,v in s.items() if k!="metrics"})
if __name__=="__main__":main()
