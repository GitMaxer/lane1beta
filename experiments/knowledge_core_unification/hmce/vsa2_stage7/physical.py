"""Actual common Flat physical and generative causal ablations, CPU."""
import argparse,json,random
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
from ..vsa2_stage3.native_input import ROOT,ASSETS
from ..vsa2_stage6.physical import reference_memory,learn,score
from ...global_merge.native_memory_response import code,interact
from ...blue_distributed_tangent.gram_sham import compile_sham
from tools.probes.prepare_wave42_source_qualification import runtime_package_sha256
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from .soma import physical_hook,compile_transfer
CUES=("Describe the charge in this observation.","What kind of charge is involved here?",
      "How should the charge be interpreted?","Give the current meaning of charge.")
GAIN=.65
TICKS=3
def arr(x):return x.detach().float().cpu().contiguous().numpy().copy()
def serial(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    raise TypeError(type(x))
def clock(c):return int(c.chemistry.tick),int(c.moe_cortex.global_clock_tick)
def readonly(c):
    c.learning_enabled=False;c.life.learning_enabled=False;c.spiking_language_loop.learning_enabled=False
    c.online_learning_enabled=False;c.dialogue_writes_enabled=False;c.external_online_learning_allowed=False

def run(seed,fp,*,generate=True):
    torch.set_num_threads(1);random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    assert all(sha256((ROOT/'data'/'gpt2'/p).read_bytes()).hexdigest()==v for p,v in ASSETS.items())
    records,history,revoked=reference_memory(seed)
    c=Flat(ROOT,workers=1,cpu_threads=1,seed=seed,cortical_shape=(2,128),speech_representation='coincidence',collect_telemetry=False)
    try:
        readonly(c)
        zs=np.stack([code(a) for a,b in records]);fs=np.stack([code(b) for a,b in records])
        qs=np.stack([arr(c.compute_stimulus_vec64(c.encode_text(t))).reshape(64).astype(float) for t in CUES])
        rot,rank,dim=compile_sham(qs,seed+73411)
        panel=np.stack([interact(x,v,GAIN) for x in qs for v in zs])
        sham=np.stack([interact(x,rot@v,GAIN) for x in qs for v in zs])
        direct=np.stack([interact(x,v,GAIN) for x in qs for v in fs])
        gram=float(np.max(abs(panel.astype('<f4').astype(float)@panel.astype('<f4').astype(float).T-sham.astype('<f4').astype(float)@sham.astype('<f4').astype(float).T)))
        assert gram<1e-6 and np.array_equal(panel.astype('<f4'),direct.astype('<f4'))
        base=c.export_runtime_state()
        def digest():return data_sha256(c.export_runtime_state(reuse_tensors=True,versions={}))
        pin=digest();rt=torch.random.get_rng_state();rn=np.random.get_state();rr=random.getstate();start=clock(c)
        def restore():
            c.load_runtime_state(base,remove_missing_attributes=True,_transactional=False)
            torch.random.set_rng_state(rt);np.random.set_state(rn);random.setstate(rr)
            if digest()!=pin:raise RuntimeError('exact rollback failed')
        ticks=0;policies=None
        def trial(x,arm,mode,i,ablate=None):
            nonlocal ticks
            restore()
            res={k:[] for k in ('mesh','spikes','l5','router','gate','chemistry')}
            a=torch.as_tensor(x,dtype=c.moe_cortex.w_router.dtype)
            with physical_hook(c,mode,policies,ablate) as rec:
                for _ in range(TICKS):
                    out=c._single_tick_cortical_step(a,hippocampal_learning_override=False);f=out.zone_event_frames[-1]
                    for k,v in (('mesh',out.mesh_activity),('spikes',out.zone_spikes),('l5',out.combined_l5_drive),('router',f.router_input),('gate',out.gating_weights)):
                        res[k].append(arr(v).reshape(-1))
                    s=c.chemistry.s
                    chem={k:float(getattr(s,k)) for k in ('ach','ne','da','ht5','serotonin','atp','ado') if hasattr(s,k) and np.isscalar(getattr(s,k))}
                    res['chemistry'].append(chem)
            assert clock(c)==(start[0]+TICKS,start[1]+TICKS)
            assert len(rec)>=TICKS*2
            # Retain exact physical per-neuron branch activations and returned
            # conductances; record order may contain additional native calls.
            bycol=[sorted([j for j in range(len(rec)) if rec[j]['column']==k]) for k in range(2)]
            assert len(bycol[0])==len(bycol[1])==TICKS
            for key in ('branch','voltage','stock','sent','plateau','alpha'):
                res[key]=np.stack([np.stack([rec[j][key].squeeze(0) if key!='alpha' else rec[j][key] for j in ix]) for ix in bycol],axis=1)
            for k in ('mesh','spikes','l5','router','gate'):res[k]=np.stack(res[k])
            ticks+=TICKS
            fp.write(json.dumps(dict(seed=seed,track='physical',arm=arm,mode=mode,cue=i//3,sense=i%3,ablate=ablate,
                input_sha=sha256(np.asarray(x,dtype='<f4').tobytes()).hexdigest(),raw=res),default=serial,allow_nan=False)+'\n');fp.flush()
            return res
        # Fit policy solely on first two cue families, unlabeled physical samples.
        rows={'native_bound':[trial(panel[i],'native_bound','native',i) for i in range(12)]}
        calibrate=rows['native_bound'][:6]
        policies=tuple(compile_transfer(np.concatenate([q['branch'][:,k] for q in calibrate]),np.concatenate([q['stock'][:,k] for q in calibrate]),calibrate[0]['alpha'][0,k]) for k in range(2))
        print(seed,'calibrated',[(p.scales.tolist(),p.contrast_scale,p.affine_scale) for p in policies],flush=True)
        for arm,mode,xs in (('contrast_bound','contrast',panel),('postgain_bound','postgain',panel),('contrast_sham','contrast',sham),('centered_bound','centered',panel)):
            rows[arm]=[trial(x,arm,mode,i) for i,x in enumerate(xs)]
            print(seed,arm,'done',flush=True)
        # Stock cue control (3 senses at identical 64D input plus source revocation).
        s0=trial(qs[2],'stock_unknown','native',6);s1=trial(qs[2],'revoked_stock','native',7)
        assert all(np.array_equal(s0[k],s1[k]) for k in ('branch','stock','sent','mesh','spikes','l5'))
        dq=trial(direct[6],'flat_control','contrast',6)
        assert all(np.array_equal(dq[k],rows['contrast_bound'][6][k]) for k in ('branch','stock','sent','mesh','spikes','l5'))
        ablations=[]
        for j in range(7):
            q=trial(panel[6],'contrast_ablation','contrast',6,j);b=rows['contrast_bound'][6]
            ablations.append(dict(channel=j+1,**{k:float(np.linalg.norm(q[k]-b[k])) for k in ('sent','mesh','spikes','l5')}))
        y=np.tile(np.arange(3),4);metrics={}
        for arm,rs in rows.items():
            mm={}
            for key in ('branch','stock','sent','mesh','spikes','l5','router','gate'):
                a=np.stack([q[key].ravel() for q in rs]);mm[key]=score(learn(a[:6],y[:6]),a[6:],y[6:])
            aa=np.stack([q['sent'] for q in rs]);bas=np.stack([q['stock'] for q in rs]);aa2=aa.reshape(4,3,*aa.shape[1:])
            mm['conductance']=dict(mean=float(aa.mean()),rms=float(np.sqrt(np.mean(aa**2))),fit_mean=float(aa[:6].mean()),fit_rms=float(np.sqrt(np.mean(aa[:6]**2))),
                contrast_rms=float(np.sqrt(np.mean((aa2-aa2.mean(1,keepdims=True))**2))),native_delta_rms=float(np.sqrt(np.mean((aa-bas)**2))),
                near_saturation=float(np.mean(aa>7.5)),held_spikes=float(sum(q['spikes'].sum() for q in rs[6:])),held_mesh_norm=float(sum(np.linalg.norm(q['mesh']) for q in rs[6:])))
            metrics[arm]=mm
        restore()
        result=dict(seed=seed,runtime=runtime_package_sha256(ROOT),physical_ticks=ticks,fit=6,held=6,gram_error=gram,sham_rank=rank,flat_exact=True,revoked_exact=True,rollback_exact=True,initial_runtime_pin=pin,
                    policies=[dict(pin=p.pin,scales=p.scales.tolist(),contrast_scale=p.contrast_scale,affine_scale=p.affine_scale,amplitude=p.amplitude) for p in policies],
                    metrics=metrics,ablations=ablations,history=history,clock_before=start,clock_after=clock(c))
        if generate:
            from .generation import run_generation
            result['generation']=run_generation(c,restore,policies,qs[2],panel[6:9],sham[6:9],seed,fp)
            restore();result['generation_rollback']=clock(c)==start and digest()==pin
        print(seed,'result', {a:{k:m[k]['correct'] for k in ('branch','stock','sent','mesh','spikes')} for a,m in metrics.items()},flush=True)
        return result
    finally:c.close()
def main():
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--raw',type=Path,required=True);p.add_argument('--seeds',type=int,nargs='+',default=(8311,8317));p.add_argument('--no-generation',action='store_true');a=p.parse_args()
    res=[]
    with a.raw.open('x') as f:
        for seed in a.seeds:
            res.append(run(seed,f,generate=not a.no_generation));f.flush();a.out.write_text(json.dumps(res,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':main()
