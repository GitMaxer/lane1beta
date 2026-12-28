#!/usr/bin/env python3
"""V72 actual native membrane comparator and intrinsic-rate transfer audit."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
ARMS=("stock","fast_alif","no_refractory")
DRIVES=("intermittent_ampa","sustained_heterogeneous_ampa","sustained_current")
PHASES=("warm","tail","withdrawal")
def phase(t):return "warm" if t<400 else "tail" if t<600 else "withdrawal"
@torch.no_grad()
def run(seed,n,mode,arm):
    target=.05 if n==8 else .03
    cfg=USNeuronCfg(stochastic=False,target_spike_rate=target,tau_adapt=60. if arm=="fast_alif" else 300.,refractory=0 if arm=="no_refractory" else 2)
    pool=USNeuronPool(n,cfg);pool.reset_state(1)
    g=torch.Generator().manual_seed(seed);gain=.5+torch.rand(1,n,generator=g);stim=torch.rand(700,n,generator=g)
    zero=torch.zeros(1,n);agg={ph:dict(ticks=0,spikes=0,supra=0,blocked=0,theta_gap=0.,theta_base_gap=0.,energy=0.,ahp=0.,refractory_expiring=0,spike_counts=torch.zeros(n)) for ph in PHASES}
    for t in range(700):
        if t>=600:ampa=zero;current=zero
        elif mode=="intermittent_ampa":ampa=(stim[t]<.2).float()[None];current=zero
        elif mode=="sustained_heterogeneous_ampa":ampa=.2*gain;current=zero
        else:ampa=zero;current=1.5*gain
        out=pool.step(ampa,zero,zero,i_ext=current,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary
        if not s["valid"] or s["emitted_supra_count"]!=int(out.s.sum()) or s["emitted_supra_count"]+s["refractory_blocked_supra_count"]!=s["supra_count"]:
            raise RuntimeError("actual native comparator accounting mismatch")
        a=agg[phase(t)];a["ticks"]+=1;a["spikes"]+=int(out.s.sum());a["supra"]+=s["supra_count"];a["blocked"]+=s["refractory_blocked_supra_count"];a["refractory_expiring"]+=s["refractory_expiring_supra_count"]
        a["theta_gap"]+=float((out.theta_eff-out.v_s_pre_reset).mean());a["theta_base_gap"]+=float((pool.theta-pool.theta_base).mean());a["energy"]+=s["atp_after_mean"];a["ahp"]+=s["ahp_conductance_used_mean"];a["spike_counts"]+=out.s[0]
    rows=[]
    for ph,a in agg.items():
        t=a["ticks"];den=t*n;sc=a.pop("spike_counts")
        rows.append(dict(seed=seed,n=n,target=target,mode=mode,arm=arm,phase=ph,physical_pool_steps=t,cell_ticks=den,emitted=a["spikes"],supra=a["supra"],blocked=a["blocked"],expiring=a["refractory_expiring"],
            emitted_rate=a["spikes"]/den,supra_rate=a["supra"]/den,blocked_rate=a["blocked"]/den,mean_theta_minus_v=a["theta_gap"]/t,mean_theta_minus_base=a["theta_base_gap"]/t,mean_atp=a["energy"]/t,mean_ahp=a["ahp"]/t,
            active_cells=int((sc>0).sum()),max_cell_rate=float(sc.max()/t)))
    return rows
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[r for seed in (1597,1601) for n in (8,24,128) for mode in DRIVES for arm in ARMS for r in run(seed,n,mode,arm)]
    metrics={}
    for n in (8,24,128):
        for mode in DRIVES:
            for arm in ARMS:
                for ph in PHASES:
                    v=[r for r in rows if (r["n"],r["mode"],r["arm"],r["phase"])==(n,mode,arm,ph)]
                    metrics[f"{n}:{mode}:{arm}:{ph}"]={k:sum(r[k] for r in v)/len(v) for k in ("emitted_rate","supra_rate","blocked_rate","mean_theta_minus_v","mean_theta_minus_base","mean_atp","mean_ahp","active_cells","max_cell_rate","target")}
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts=dict(actual_pool_steps=sum(r["physical_pool_steps"] for r in rows),cell_ticks=sum(r["cell_ticks"] for r in rows),actual_spikes=sum(r["emitted"] for r in rows),actual_supra=sum(r["supra"] for r in rows),actual_refractory_blocked=sum(r["blocked"] for r in rows))),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print({k:v for k,v in metrics.items() if k.endswith(":tail")})
if __name__=="__main__":main()
