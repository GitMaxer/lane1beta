"""Isolated native event pathway for a qualified latent HKB read.

No native runtime hook or direct decoder/MESH write: candidate-gated HKB
trajectory latent z is combined with the unchanged 64D cue in orthogonal
subspaces, then actual DendriticTree -> USNeuronPool spikes -> MESH.
Mesh receives spikes exclusively, not raw SDR, M or target IDs.
"""
from __future__ import annotations
from hashlib import sha256
import numpy as np
from ..hkb.contract import Query,decode,require
from ..hkb.superposition import basis
from ..hkb.trajectory import travel,condition,signal,components
from ..hkb.joint import factual


def _evolve(field,q,program,path,width):
    started=condition(field,q)
    require(started is not None,"incompatible current cue")
    z=signal(started,width);h=basis(width)
    laws={law.name:law for law in program.laws}
    for op in path:
        require(op in laws,"unknown frozen law")
        z=laws[op].transform(z,h)
        require(z is not None,"unsupported law")
    return z


def latent(memory,program,packet,path,frame):
    """Actual latent reconstructed from qualified recovered M, no target IDs."""
    if frame is None or frame.status!="inferred":
        return np.zeros(memory.width),None
    require(memory.current() and program.current() and memory.content_current()
            and frame.memory==memory.generation and frame.theta==program.digest,
            "stale latent frame")
    q=Query.parse(packet)
    t=travel(memory,program,packet,path)
    require(t.status=="inferred" and t.wire()==frame.trajectory,
            "frame does not match actual current trajectory")
    z=_evolve(t.recovered,q,program,path,memory.width)
    # Independent stronger flat factual control, for comparison ONLY.
    # It is never used to repair an unqualified distributed read.
    f=factual(memory.owner,q)
    flat=_evolve(f.paired,q,program,path,memory.width)
    require(np.max(np.abs(z-flat))<1e-10,"distributed state does not match observed facts")
    got=dict(components(z));expected=dict(t.inferred)
    require(got.keys()==expected.keys() and all(np.allclose(got[k],expected[k],atol=1e-10,rtol=0) for k in got),
            "latent trajectory mismatch")
    return z,flat


def drive(view64,z):
    width=len(z);h=basis(width)
    cue=np.asarray(view64,dtype=float)
    require(cue.shape==(64,) and np.all(np.isfinite(cue)) and np.linalg.norm(cue)>1e-12,
            "measured cue required")
    cue=cue/np.linalg.norm(cue)
    # 192..255 are orthogonal to the HKB pole subspace 0..191.
    x=h[:,192:256]@cue
    if np.linalg.norm(z)>1e-12:x=x+z/np.linalg.norm(z)
    return cue,x/np.linalg.norm(x)


def _pin(t):
    return sha256(t.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def physiology(cue,interaction,seed,amplitude,*,ticks=32,n=64,centered=False):
    """Fresh identical physical receiver per arm, no plasticity calls."""
    import torch
    from ziwago.config import USNeuronCfg
    from ziwago.core.dendrite import DendriticTree
    from ziwago.core.neuron import USNeuronPool
    from ziwago.cortex.moe_cortex import CorticalSynapticMesh

    with torch.no_grad(),torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        trees=[DendriticTree(n,d,seed=seed+i) for i,d in enumerate((len(cue),len(interaction)))]
        for t in trees:t.center_basal_drive=centered
        pools=[USNeuronPool(n,USNeuronCfg(sigma=0.,background_poisson_hz=0.,stochastic=False)) for _ in trees]
        for p in pools:p.reset_state(1)
        mesh=CorticalSynapticMesh(2,n,seed=seed+3)
        def weights():
            return tuple(_pin(getattr(t,k)) for t in trees for k in
                ("mask","w_syn","alpha","w_branch_cascade","w_apical_gate")) + tuple(
                _pin(getattr(mesh,k)) for k in ("zone_targets","zone_connection_weights",
                                              "recurrent_targets","recurrent_connection_weights"))
        before=weights()
        initial=tuple(_pin(x) for t,p in zip(trees,pools,strict=True) for x in
                      (t.branch_v,t.plateau,p.v_s,p.v_d,p.energy)) + (_pin(mesh.population_state),)
        inputs=[torch.from_numpy((amplitude*x).astype(np.float32))[None,:] for x in (cue,interaction)]
        zero=torch.zeros((1,n));spikes=[zero,zero]
        ds=[];ss=[];ms=[];atp=[]
        for tick in range(ticks):
            g=[tree.step(x,s) for tree,x,s in zip(trees,inputs,spikes,strict=True)]
            spikes=[pool.step(0.8*y,zero,zero).s for pool,y in zip(pools,g,strict=True)]
            # Actual physical spikes are the ONLY inputs to mesh.
            state=mesh.integrate(torch.stack(spikes),torch.tensor([.5,.5]),None,tick)
            ds.append(torch.stack(g).numpy().copy())
            ss.append(torch.stack(spikes).numpy().copy())
            ms.append(state.activity.numpy().copy())
            atp.append(torch.stack([p.energy for p in pools]).numpy().copy())
        require(before==weights() and mesh.total_updates==0 and mesh.total_steps==ticks,
                "physical receiver weight mutation or clock mismatch")
        return dict(dendrite=np.stack(ds),spikes=np.stack(ss),mesh=np.stack(ms),
                    atp=np.stack(atp),weight_pins=before,initial_pins=initial,ticks=ticks)
