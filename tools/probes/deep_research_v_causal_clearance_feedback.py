#!/usr/bin/env python3
"""V96 planned actual native bounded calcium clearance versus fixed intervention."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.research.ca_clearance_feedback import CalciumClearanceFeedback
ARMS=("stock","fixed4","gated_ca","shift8","shift8_fixed4","shift8_gated_ca")
PHASES=("warm","tail","withdrawal","return")
@torch.no_grad()
def run(seed,n,mode,arm):
    target=.05 if n==8 else .03;cfg=USNeuronCfg(stochastic=False,target_spike_rate=target)
    p=USNeuronPool(n,cfg);p.reset_state(1);g=torch.Generator().manual_seed(seed);gain=.5+torch.rand(1,n,generator=g);stim=torch.rand(1000,n,generator=g);z=torch.zeros(1,n)
    feedback=CalciumClearanceFeedback();agg={k:dict(ticks=0,spikes=0,supra=0,blocked=0,ca=0.,ahp=0.,atp=0.,min_atp=1.,gap=0.,scale=0.,peak_rate=0.) for k in PHASES}
    for t in range(1000):
        ph="warm" if t<400 else "tail" if t<600 else "withdrawal" if t<800 else "return"
        if ph=="withdrawal":cur=z;ampa=z
        elif mode=="bursty":cur=z;ampa=(stim[t]<(.35 if t%100<40 else .08)).float()[None]
        else:ampa=z;cur=(3. if ph!="return" else 5.)*gain
        drive=bool(cur.count_nonzero() or ampa.count_nonzero());shift=8. if arm.startswith("shift8") and drive else 0.
        scale=4. if arm.endswith("fixed4") and drive else feedback.command if arm.endswith("gated_ca") and drive else 1.
        out=p.step(ampa,z,z,i_ext=cur,vth_shift=shift,calcium_clearance_scale=scale,capture_refractory_dwell=True)
        s=out.refractory_dwell_summary;spikes=int(out.s.sum())
        if not s["valid"] or s["emitted_supra_count"]!=spikes or s["supra_count"]!=spikes+s["refractory_blocked_supra_count"]:raise RuntimeError("actual comparator mismatch")
        if arm.endswith("gated_ca"):feedback.observe(s["ca_after_mean"],s["atp_after_mean"],drive)
        a=agg[ph];a["ticks"]+=1;a["spikes"]+=spikes;a["supra"]+=s["supra_count"];a["blocked"]+=s["refractory_blocked_supra_count"]
        a["ca"]+=s["ca_after_mean"];a["ahp"]+=s["ahp_conductance_used_mean"];a["atp"]+=s["atp_after_mean"];a["min_atp"]=min(a["min_atp"],s["atp_after_min"]);a["gap"]+=float((out.theta_eff-out.v_s_pre_reset).mean());a["scale"]+=scale;a["peak_rate"]=max(a["peak_rate"],spikes/n)
    return dict(seed=seed,n=n,mode=mode,arm=arm,target=target,physical_pool_steps=1000,cell_ticks=1000*n,phases={k:dict(ticks=a["ticks"],spikes=a["spikes"],supra=a["supra"],blocked=a["blocked"],rate=a["spikes"]/(a["ticks"]*n),min_atp=a["min_atp"],peak_rate=a["peak_rate"],**{j:a[j]/a["ticks"] for j in ("ca","ahp","atp","gap","scale")}) for k,a in agg.items()})
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args();torch.set_num_threads(1)
    rows=[run(s,n,m,arm) for s in (1933,1949) for n in (8,24,128) for m in ("bursty","current") for arm in ARMS]
    metrics={}
    for n in (8,24,128):
        for m in ("bursty","current"):
            for arm in ARMS:
                x=[r for r in rows if (r["n"],r["mode"],r["arm"])==(n,m,arm)]
                metrics[f"{n}:{m}:{arm}"]={ph:{j:sum(r["phases"][ph][j] for r in x)/len(x) for j in ("rate","ca","ahp","atp","min_atp","gap","scale","peak_rate")} for ph in PHASES}
    s=dict(actual_pool_steps=sum(r["physical_pool_steps"] for r in rows),cell_ticks=sum(r["cell_ticks"] for r in rows),metrics=metrics)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print({k:v for k,v in s.items() if k!="metrics"})
if __name__=="__main__":main()
