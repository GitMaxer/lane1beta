#!/usr/bin/env python3
"""V.18 native delayed reward single-use + smooth block-local trace benchmark."""
from __future__ import annotations
import argparse,csv,json,sys
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[2];sys.path.insert(0,str(ROOT))
from ziwago.config import USSynapseCfg,USNeuronCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.core.neuron import USNeuronPool
from ziwago.research.delayed_credit import NativeDelayedWindow,smooth_bptt,smooth_sensitivity,_sha


def native_panel(seeds):
    rows=[]
    for seed in seeds:
        for theta in (-65.,-80.):
            for delay in (0,1,5,20):
                results={}
                for da in (-1.,0.,1.):
                    syn=GenesisSynapse(8,8,USSynapseCfg(density=.75,eta=.02),seed=seed);syn.externally_clocked=True
                    n=USNeuronPool(8,USNeuronCfg(stochastic=False,theta=theta));n.reset_state(1)
                    window=NativeDelayedWindow(syn,n);pre=torch.tensor([[1.,0.,1.,0.,0.,1.,0.,1.]])
                    ob=window.observe(pre);receipt=window.wait(delay);v=window.reward(receipt,da)
                    after=_sha(syn)
                    try:window.reward(receipt,da)
                    except ValueError:pass
                    else:raise RuntimeError('duplicate reward did not abstain')
                    if _sha(syn)!=after:raise RuntimeError('duplicate reward mutated owner')
                    results[da]=(syn.mask.clone(),ob,receipt,v)
                reference=results[0.]
                for da,(mask,ob,rec,v) in results.items():
                    if (rec.observation_sha256!=reference[2].observation_sha256 or rec.owner_sha256!=reference[2].owner_sha256
                            or rec.eligibility_sha256!=reference[2].eligibility_sha256):raise RuntimeError('unmatched native pair')
                    delta=v['delta']-reference[3]['delta'];elig=v['eligibility'];eligible=elig.abs()>1e-8
                    direction=elig*da;cos=float(torch.nn.functional.cosine_similarity(delta.flatten()[None],direction.flatten()[None])) if da else None
                    aligned=int(((delta*direction)>0)[eligible].sum()) if da else None
                    rows.append(dict(seed=seed,theta=theta,delay=delay,reward=da,local_clock_ticks=v['local_clock_ticks'],
                        observed_spikes=int(ob['post'].sum()),eligible_contacts=int(eligible.sum()),eligible_aligned=aligned,
                        signed_alignment=cos,delta_norm=float(delta.norm()),spill_norm=float(delta[mask&~eligible].norm()),
                        masked_delta_norm=float(delta[~mask].norm()),observation_sha256=rec.observation_sha256,
                        before_reward_sha256=rec.owner_sha256,after_reward_sha256=v['owner_after_sha256'],
                        native_teaching_calls=v['native_teaching_calls'],duplicate_refused=True,release_permitted=False))
    return rows


def math_panel(seeds):
    rows=[];n=8;leak=.4
    for seed in seeds:
        g=torch.Generator().manual_seed(seed);syn=GenesisSynapse(n,n,USSynapseCfg(density=1.),seed=seed)
        base=syn.w.double();base*=.35/torch.linalg.matrix_norm(base,ord=2)
        for graph in ('block2','dense'):
            mask=(torch.arange(n)[:,None]//2)==(torch.arange(n)[None,:]//2) if graph=='block2' else torch.ones(n,n,dtype=torch.bool)
            w=base*mask;stim=torch.randn((3,n),generator=g,dtype=torch.float64)*.5;b=torch.randn(n,generator=g,dtype=torch.float64);b/=b.norm();target=.4
            for delay in (0,1,5,20):
                x=torch.cat((stim,torch.zeros(delay,n,dtype=torch.float64)));exact,loss=smooth_bptt(w,x,b,target,leak=leak);exact=exact*mask
                for block in (1,2,4,8):
                    local,lo,trace_bytes=smooth_sensitivity(w,x,b,target,leak=leak,block_size=block);local=local*mask
                    err=float((local-exact).norm()/exact.norm().clamp_min(1e-30));cos=float(torch.nn.functional.cosine_similarity(local.flatten()[None],exact.flatten()[None],eps=1e-30))
                    if block==n and (not torch.allclose(local,exact,rtol=1e-10,atol=1e-12) or abs(lo-loss)>1e-12):raise RuntimeError('full smooth sensitivity differs from BPTT')
                    if graph=='block2' and block>=2 and not torch.allclose(local,exact,rtol=1e-10,atol=1e-12):raise RuntimeError('disconnected block exactness failure')
                    step=.01*local/local.norm().clamp_min(1e-30);_,new_loss=smooth_bptt(w-step,x,b,target,leak=leak)
                    rows.append(dict(seed=seed,graph=graph,delay=delay,block_size=block,trace_bytes=trace_bytes,cosine=cos,relative_error=err,
                        loss=loss,after_loss=new_loss,loss_improved=new_loss<loss,gradient_max_error=float((local-exact).abs().max()),
                        exact_gradient_norm=float(exact.norm()),release_permitted=False))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--seeds',type=int,nargs='+',default=[269,271,277,281,283]);p.add_argument('--output-dir',type=Path,required=True);a=p.parse_args()
    if len(set(a.seeds))!=len(a.seeds):p.error('unique seeds required')
    torch.set_num_threads(1);directory=a.output_dir;directory.mkdir(parents=True,exist_ok=True)
    native=native_panel(a.seeds);math=math_panel(a.seeds)
    for name,rows in [('native',native),('smooth',math)]:
        with (directory/f'{name}.csv').open('w',newline='',encoding='utf-8') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
    s={}
    for graph in ('block2','dense'):
        for block in (1,2,4,8):
            xx=[r for r in math if r['graph']==graph and r['block_size']==block]
            s[f'{graph}:{block}']=dict(trajectories=len(xx),mean_cosine=sum(r['cosine'] for r in xx)/len(xx),mean_relative_error=sum(r['relative_error'] for r in xx)/len(xx),
              improved=sum(r['loss_improved'] for r in xx),trace_bytes=xx[0]['trace_bytes'],max_error=max(r['gradient_max_error'] for r in xx))
    signed=[r for r in native if r['reward']!=0]
    result=dict(schema='ziwago.research.delayed_credit.v1',seeds=a.seeds,native_windows=len(native),synaptic_clock_ticks=sum(r['local_clock_ticks'] for r in native),
                native_neuron_steps=len(native),native_delayed_teaching_calls=sum(r['native_teaching_calls'] for r in native),duplicate_refused=sum(r['duplicate_refused'] for r in native),
                signed_windows=len(signed),positive_alignment=sum(r['signed_alignment']>0 for r in signed),eligible_contacts=sum(r['eligible_contacts'] for r in signed),
                eligible_aligned=sum(r['eligible_aligned'] for r in signed),max_masked_delta=max(r['masked_delta_norm'] for r in native),
                max_noneligible_spill=max(r['spill_norm'] for r in signed),smooth=s,release_permitted=False)
    (directory/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n');print(result,flush=True);return 0
if __name__=='__main__':raise SystemExit(main())
