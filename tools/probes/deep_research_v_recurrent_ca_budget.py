#!/usr/bin/env python3
"""V98 actual native recurrent E/I calcium clearance budget comparison."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.ca_clearance_feedback import CalciumClearanceFeedback
ARMS=("stock","fixed4","mean_guard","min_guard")
PHASES=("warm","tail","withdrawal","return")
@torch.no_grad()
def run(seed,arm,mismatch):
    g=torch.Generator().manual_seed(seed);e=USNeuronPool(24,USNeuronCfg(stochastic=False,target_spike_rate=.03));i=USNeuronPool(8,USNeuronCfg(stochastic=False,target_spike_rate=.05));e.reset_state(1);i.reset_state(1)
    syn={}
    for j,(name,npre,npost,sign,scale) in enumerate((("ee",24,24,"exc",.16),("ei",8,24,"inh",.32),("ie",24,8,"exc",.20),("ii",8,8,"inh",.24))):
        s=GenesisSynapse(npre,npost,USSynapseCfg(density=.75,sign=sign),seed=seed+j,init_scale=scale*2.5)
        if mismatch:s.w_slow.mul_(.5+torch.rand(s.w_slow.shape,generator=g))
        syn[name]=s
    prior={k:s.w_slow.clone() for k,s in syn.items()}
    stim=torch.rand(1000,32,generator=g);se=torch.zeros(1,24);si=torch.zeros(1,8)
    feedback=[CalciumClearanceFeedback(),CalciumClearanceFeedback()]
    meters={p:{k:dict(ticks=0,spikes=0,supra=0,blocked=0,atp=0.,min_atp=1.,ca=0.,ahp=0.,scale=0.,peak=0.,below_cell_floor=0) for k in ("e","i")} for p in PHASES}
    for t,u in enumerate(stim):
        p="warm" if t<400 else "tail" if t<600 else "withdrawal" if t<800 else "return"
        level=0. if p=="withdrawal" else 1.5 if p=="return" else 1.
        exte=(u[:24]<.20).float()[None]*level;exti=(u[24:]<.20).float()[None]*level
        ge=syn["ee"].drive(se).clamp_min(0)+exte;gi=(-syn["ei"].drive(si)).clamp_min(0)
        he=syn["ie"].drive(se).clamp_min(0)+exti;hi=(-syn["ii"].drive(si)).clamp_min(0)
        outputs=[]
        for j,(key,pool,exc,inh,n) in enumerate((("e",e,ge,gi,24),("i",i,he,hi,8))):
            present=bool(exc.count_nonzero());c=1. if arm=="stock" or not present else 4. if arm=="fixed4" else feedback[j].command
            out=pool.step(exc,torch.zeros_like(exc),inh,calcium_clearance_scale=c,capture_refractory_dwell=True);outputs.append(out)
            s=out.refractory_dwell_summary;spikes=int(out.s.sum())
            if not s["valid"] or s["emitted_supra_count"]!=spikes or s["supra_count"]!=spikes+s["refractory_blocked_supra_count"]:raise RuntimeError("actual comparator mismatch")
            if arm.endswith("guard"):feedback[j].observe(s["ca_after_mean"],s["atp_after_min"] if arm=="min_guard" else s["atp_after_mean"],present)
            a=meters[p][key];a["ticks"]+=1;a["spikes"]+=spikes;a["supra"]+=s["supra_count"];a["blocked"]+=s["refractory_blocked_supra_count"];a["atp"]+=s["atp_after_mean"];a["min_atp"]=min(a["min_atp"],s["atp_after_min"]);a["ca"]+=s["ca_after_mean"];a["ahp"]+=s["ahp_conductance_used_mean"];a["scale"]+=c;a["peak"]=max(a["peak"],spikes/n);a["below_cell_floor"]+=int(s["atp_after_min"]<.97)
        eo,io=outputs
        for name,pre,post in (("ee",se,eo.s),("ei",si,eo.s),("ie",se,io.s),("ii",si,io.s)):
            syn[name].advance_time(s_pre=pre,s_post=post,decay_weights=False,plasticity_enabled=False,spend_resource=False)
        se=eo.s.clone();si=io.s.clone()
    if any(not torch.equal(s.w_slow,prior[k]) for k,s in syn.items()):raise RuntimeError("fixed native recurrent weights changed")
    return dict(seed=seed,arm=arm,mismatch=mismatch,actual_pool_steps=2000,actual_synaptic_ticks=4000,cell_ticks=32000,
        phases={ph:{k:dict(rate=a["spikes"]/(a["ticks"]*(24 if k=="e" else 8)),**{j:a[j]/a["ticks"] for j in ("atp","ca","ahp","scale")},**{j:a[j] for j in ("ticks","spikes","supra","blocked","min_atp","peak","below_cell_floor")}) for k,a in v.items()} for ph,v in meters.items()})
def main():
    q=argparse.ArgumentParser(description=__doc__);q.add_argument("--output-dir",type=Path,required=True);a=q.parse_args();torch.set_num_threads(1)
    rows=[run(s,arm,m) for s in (1987,1993) for m in (False,True) for arm in ARMS]
    metrics={}
    for m in (False,True):
        for arm in ARMS:
            rr=[r for r in rows if r["mismatch"]==m and r["arm"]==arm]
            metrics[f"{m}:{arm}"]={ph:{k:{j:sum(r["phases"][ph][k][j] for r in rr)/len(rr) for j in ("rate","atp","min_atp","ca","ahp","scale","peak","below_cell_floor")} for k in ("e","i")} for ph in PHASES}
    s=dict(counts={k:sum(r[k] for r in rows) for k in ("actual_pool_steps","actual_synaptic_ticks","cell_ticks")},metrics=metrics)
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True);(d/"raw.json").write_text(json.dumps(rows,indent=2,allow_nan=False)+"\n");(d/"summary.json").write_text(json.dumps(s,indent=2,allow_nan=False)+"\n");print(s["counts"])
if __name__=="__main__":main()
