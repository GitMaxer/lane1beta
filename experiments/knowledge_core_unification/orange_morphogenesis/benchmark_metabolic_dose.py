"""Isolated ATP-state-dependent dose for qualified distributed HKB M.
No hardware energy metrology, no native activation or semantic claim.
Precondition by actual cue-only physical ticks. Equal drive norms; fixed
versus adaptive binding and matched pole-sham use identical roots.
"""
from pathlib import Path
import argparse,json
import numpy as np
from ..hkb.superposition import basis
from .benchmark_native_m_read import source_world
from .benchmark_native_matched_sham import sham
from .native_m_read import _pin

BASE_GAIN=.75
E_MIN=.85
E_MAX=.98
AMP=12.
READ_TICKS=64


def native(view,z,seed,*,centered,pre_ticks,adaptive,energy_min=E_MIN,energy_max=E_MAX):
    import torch
    from ziwago.config import USNeuronCfg
    from ziwago.core.dendrite import DendriticTree
    from ziwago.core.neuron import USNeuronPool
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh
    n=64;width=len(z);h=basis(width)
    cue=np.asarray(view,float).copy();cue/=np.linalg.norm(cue)
    lifted=h[:,192:256]@cue
    signal=z/np.linalg.norm(z) if np.linalg.norm(z)>1e-12 else np.zeros(width)
    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        trees=[DendriticTree(n,d,seed=seed+i) for i,d in enumerate((64,width))]
        for t in trees:t.center_basal_drive=centered
        pools=[USNeuronPool(n,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False)) for _ in trees]
        for p in pools:p.reset_state(1)
        mesh=CorticalSynapticMesh(2,n,seed=seed+3)
        def weights():return tuple(_pin(getattr(t,k)) for t in trees for k in ("w_syn","alpha","w_branch_cascade","w_apical_gate"))+tuple(
            _pin(getattr(mesh,k)) for k in ("zone_targets","zone_connection_weights","recurrent_targets","recurrent_connection_weights"))
        before=weights();zero=torch.zeros((1,n));spikes=[zero,zero]
        x0=torch.from_numpy((AMP*cue).astype(np.float32))[None,:]
        def step(gain,tick):
            v=lifted+gain*signal;v=v/np.linalg.norm(v)
            x1=torch.from_numpy((AMP*v).astype(np.float32))[None,:]
            nonlocal spikes
            g=[tree.step(x,s) for tree,x,s in zip(trees,(x0,x1),spikes,strict=True)]
            spikes=[pool.step(.8*y,zero,zero).s for pool,y in zip(pools,g,strict=True)]
            stage=mesh.integrate(torch.stack(spikes),torch.tensor([.5,.5]),None,tick)
            return stage.activity.numpy().copy()
        for tick in range(pre_ticks):step(0.,tick)
        # Exact preconditioned root pin and physiological ATP achieved by real
        # ticks, never setting the native energy array to a target by hand.
        root=tuple(_pin(x) for t,p in zip(trees,pools,strict=True)
                   for x in (t.branch_v,t.plateau,p.v_s,p.v_d,p.energy,p.theta,p.refr,p.ca))+(_pin(mesh.population_state),)
        e_start=float(pools[1].energy.mean())
        gains=[];events=[];mesh_tr=[];energy=[]
        for i in range(READ_TICKS):
            e=float(pools[1].energy.mean())
            gain=BASE_GAIN*min(1.,max(0.,(e-energy_min)/(energy_max-energy_min))) if adaptive else BASE_GAIN
            if not np.any(signal):gain=0.
            mesh_tr.append(step(gain,pre_ticks+i));gains.append(gain)
            events.append(spikes[1].numpy().copy());energy.append(float(pools[1].energy.mean()))
        assert weights()==before and mesh.total_updates==0 and mesh.total_steps==pre_ticks+READ_TICKS
        return dict(root=root,pins=before,start=e_start,end=energy[-1],gain_mean=float(np.mean(gains)),
                    suppressed_ticks=sum(g<BASE_GAIN-1e-9 for g in gains) if np.any(signal) else READ_TICKS,
                    spikes=np.stack(events),mesh=np.stack(mesh_tr))


def mini(r):
    return {k:r[k] for k in ("start","end","gain_mean","suppressed_ticks")}|dict(read_spikes=int(r["spikes"].sum()))


def panel(view,latent,seed,width,source_seed,pre,centered,energy_min=E_MIN,energy_max=E_MAX):
    a,b=latent["A"],latent["B"]
    arms={}
    for name,z,adaptive in (("fixed_A",a,False),("fixed_B",b,False),("adaptive_A",a,True),
        ("adaptive_B",b,True),("sham_A",sham(a,seed),True),("sham_B",sham(b,seed),True),
        ("blocked",np.zeros_like(a),True)):
        arms[name]=native(view,z,seed,centered=centered,pre_ticks=pre,adaptive=adaptive,energy_min=energy_min,energy_max=energy_max)
    root=arms["fixed_A"]["root"];pins=arms["fixed_A"]["pins"]
    assert all(r["root"]==root and r["pins"]==pins for r in arms.values())
    result={}
    for label in ("fixed","adaptive","sham"):
        x,y=arms[label+"_A"],arms[label+"_B"]
        result[label]=dict(spike_changed=int(np.count_nonzero(x["spikes"]!=y["spikes"])),
                           mesh_changed=int(np.count_nonzero(x["mesh"]!=y["mesh"])))
    return dict(seed=seed,width=width,source_seed=source_seed,pre_ticks=pre,centered=centered,
                arms={k:mini(v) for k,v in arms.items()},comparisons=result,root_exact=True,
                physical_ticks=(pre+READ_TICKS)*len(arms))

if __name__=="__main__":
    cli=argparse.ArgumentParser();cli.add_argument("--out",required=True,type=Path)
    cli.add_argument("--energy-min",type=float,default=E_MIN);cli.add_argument("--energy-max",type=float,default=E_MAX);a=cli.parse_args()
    assert 0<=a.energy_min<a.energy_max<=1
    import torch
    torch.set_num_threads(1)
    panels=[]
    for source_seed,width in ((2046,256),(2048,512)):
        view,latent,_=source_world(source_seed,width)
        for receiver in (18151,18169):
            for centered in (False,True):
                for pre in (0,128):
                    r=panel(view,latent,receiver,width,source_seed,pre,centered,a.energy_min,a.energy_max)
                    panels.append(r);print(source_seed,width,receiver,centered,pre,r["arms"]["adaptive_A"],r["comparisons"],flush=True)
    a.out.write_text(json.dumps(dict(scope="isolated_native_ATP_proxy_dynamic_gain_no_semantic_qualification",
                     policy=dict(base=BASE_GAIN,low=a.energy_min,high=a.energy_max,read_ticks=READ_TICKS,amplitude=AMP),
                     panels=panels),indent=2,sort_keys=True)+"\n")
