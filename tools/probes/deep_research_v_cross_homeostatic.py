#!/usr/bin/env python3
"""V63 paired actual native E/I pools and four signed native synapses."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USNeuronCfg,USSynapseCfg
from ziwago.core.neuron import USNeuronPool
from ziwago.core.synapse import GenesisSynapse
from ziwago.research.cross_homeostatic import rate_changes,apply_native_magnitude
ARMS=("fixed","native_istdp","self","cross")
E_TARGET=.03;I_TARGET=.05;WINDOW=30;TRAIN_WINDOWS=30;TEST_WINDOWS=12

@torch.no_grad()
def run(seed,arm,mismatch,*,drive=.22,test_drive=.35,rec_scale=1.,train_windows=TRAIN_WINDOWS,test_windows=TEST_WINDOWS):
    g=torch.Generator().manual_seed(seed)
    e=USNeuronPool(24,USNeuronCfg(stochastic=False,target_spike_rate=E_TARGET))
    i=USNeuronPool(8,USNeuronCfg(stochastic=False,target_spike_rate=I_TARGET))
    e.reset_state(1);i.reset_state(1)
    syn={}
    for j,(name,npre,npost,sign,scale) in enumerate((("ee",24,24,"exc",.16),("ei",8,24,"inh",.32),("ie",24,8,"exc",.20),("ii",8,8,"inh",.24))):
        s=GenesisSynapse(npre,npost,USSynapseCfg(density=.75,sign=sign,istdp_eta=.025),seed=seed+j,init_scale=scale*rec_scale)
        if mismatch:
            factor=.5+torch.rand(s.w_slow.shape,generator=g)
            s.w_slow.mul_(factor)
        syn[name]=s
    # Match the exact delivered source random sequence across arms.
    stimulus=torch.rand((train_windows+test_windows)*WINDOW,32,generator=g)
    se=torch.zeros(1,24);si=torch.zeros(1,8);rows=[];updates=0;native_steps=0;syn_ticks=0
    for win in range(train_windows+test_windows):
        es=[];is_=[]
        for t in range(WINDOW):
            k=win*WINDOW+t;u=stimulus[k]
            # Test first half increases sensory drive; second half removes
            # external drive (native intrinsic dynamics still active).
            level=drive if win<train_windows else (test_drive if win<train_windows+test_windows//2 else 0.)
            exte=(u[:24]<.20).float()[None]*level;exti=(u[24:]<.20).float()[None]*level
            ge=syn["ee"].drive(se).clamp_min(0)+exte;gi=(-syn["ei"].drive(si)).clamp_min(0)
            he=syn["ie"].drive(se).clamp_min(0)+exti;hi=(-syn["ii"].drive(si)).clamp_min(0)
            eo=e.step(ge,torch.zeros_like(ge),gi);io=i.step(he,torch.zeros_like(he),hi);native_steps+=2
            for name,pre,post in (("ee",se,eo.s),("ei",si,eo.s),("ie",se,io.s),("ii",si,io.s)):
                syn[name].advance_time(s_pre=pre,s_post=post,decay_weights=False,plasticity_enabled=False,spend_resource=False);syn_ticks+=1
            se=eo.s.clone();si=io.s.clone();es.append(se[0]);is_.append(si[0])
        ev=torch.stack(es);iv=torch.stack(is_);er=float(ev.mean());ir=float(iv.mean());changed=0
        if win<train_windows:
            if arm=="native_istdp":
                for name,pre,post in (("ei",iv,ev),("ii",iv,iv)):
                    b=syn[name].w_slow.clone();syn[name].istdp_vogels(pre,post);changed+=int((b!=syn[name].w_slow).sum())
            elif arm in ("self","cross"):
                for name,delta in rate_changes(er,ir,E_TARGET,I_TARGET,4.,arm).items():changed+=apply_native_magnitude(syn[name],delta)
        updates+=changed
        rows.append(dict(seed=seed,arm=arm,mismatch=mismatch,window=win,phase="train" if win<train_windows else "drive_shift" if win<train_windows+test_windows//2 else "silence",e_rate=er,i_rate=ir,
                         rate_error=abs(er-E_TARGET)+abs(ir-I_TARGET),weight_updates=changed,weights={name:float(s.w_slow.abs().mean()) for name,s in syn.items()},e_spikes=int(ev.sum()),i_spikes=int(iv.sum())))
    return dict(seed=seed,arm=arm,mismatch=mismatch,native_pool_steps=native_steps,native_synaptic_ticks=syn_ticks,updates=updates,rows=rows)
def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("--output-dir",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);runs=[run(s,a,m) for s in (1459,1471,1481) for m in (False,True) for a in ARMS];rows=[r for s in runs for r in s.pop("rows")]
    metrics={}
    for m in (False,True):
        for arm in ARMS:
            for phase in ("train_tail","drive_shift","silence"):
                v=[r for r in rows if r["mismatch"]==m and r["arm"]==arm and (r["phase"]==phase or phase=="train_tail" and r["phase"]=="train" and r["window"]>=TRAIN_WINDOWS-6)]
                metrics[f"{m}:{arm}:{phase}"]=dict(n=len(v),mean_e=sum(r["e_rate"] for r in v)/len(v),mean_i=sum(r["i_rate"] for r in v)/len(v),mean_error=sum(r["rate_error"] for r in v)/len(v),e_spikes=sum(r["e_spikes"] for r in v),i_spikes=sum(r["i_spikes"] for r in v),silent_windows=sum(r["e_spikes"]+r["i_spikes"]==0 for r in v))
    d=a.output_dir;d.mkdir(parents=True,exist_ok=True)
    (d/"summary.json").write_text(json.dumps(dict(metrics=metrics,counts={k:sum(r[k] for r in runs) for k in ("native_pool_steps","native_synaptic_ticks","updates")},runs=runs),indent=2,allow_nan=False)+"\n")
    with (d/"rows.jsonl").open("w") as f:
        for r in rows:f.write(json.dumps(r,separators=(",",":"),allow_nan=False)+"\n")
    print(metrics)
if __name__=="__main__":main()
