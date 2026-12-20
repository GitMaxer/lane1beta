"""State-separated batched sparse recurrence for captured physical dwells.

Keep the chemical snapshot of each lane. Only topology and learned weights
are shared. A bucket has one physical length; no padded tick is advanced.
"""
from __future__ import annotations

from contextlib import contextmanager
import json
from unittest.mock import patch
import torch


class MeshRecorder:
    def __init__(self, mesh):
        self.mesh = mesh
        self.topology = {k:getattr(mesh,k).clone() for k in (
            "zone_targets","zone_connection_weights","recurrent_targets","recurrent_connection_weights")}
        self.topology["base_retention"]=mesh.base_retention
        self.pending = {}
        self.samples = []

    @contextmanager
    def attached(self):
        real = self.mesh.integrate
        def observed(**kw):
            mesh = self.mesh
            chem=kw["chemistry"]
            if chem is None or kw["tick_id"]!=chem.tick_id:
                raise ValueError("Missing or stale zonal chemistry")
            gs=chem.global_state
            ne0=chem.reference_state.get("ne",.3)
            pe=kw.get("prediction_error_by_zone")
            if pe is None or not kw.get("enable_ne_surprise_gain",True):
                pe=torch.zeros(mesh.n_zones)
            state=(mesh.population_state[0].clone(),mesh.eligibility.clone(),mesh.recurrent_eligibility.clone())
            controls=(kw["zone_weights"].clone(),chem.zone_state.clone(),pe.clone(),
                      torch.tensor([gs.get("p_release",1.),gs.get("ach",.5),gs.get("ne",ne0),ne0],
                                   dtype=torch.float64))
            result=real(**kw)
            self.pending[chem.tick_id]=(state,controls,(mesh.eligibility.clone(),mesh.recurrent_eligibility.clone()))
            return result
        with patch.object(self.mesh,"integrate",observed):
            yield

    def append(self, clocks):
        rows=[self.pending[t] for t in clocks]
        self.pending.clear()
        if any(b!=a+1 for a,b in zip(clocks,clocks[1:])):
            raise ValueError("Missing physical tick inside dwell")
        self.samples.append((*rows[0][0],*[torch.stack(items) for items in zip(*(r[1] for r in rows))],
                             *rows[-1][2]))

    def export(self, buckets):
        ordered=[]
        for ix,*_ in buckets:
            ordered.append([torch.stack(xs) for xs in zip(*(self.samples[j] for j in ix.tolist()))])
        return dict(topology=self.topology, inputs=ordered)


@torch.no_grad()
def recurrent(topology, spikes, state, e_z, e_r, weights, zone, error, global_mod):
    """Sparse Z/R projection and causal traces, [lane, time, zone, cell]."""
    b,t,z,p=spikes.shape
    Z=topology["zone_connection_weights"]
    R=topology["recurrent_connection_weights"]
    iz=topology["zone_targets"].unsqueeze(0).expand(b,-1,-1,-1)
    ir=topology["recurrent_targets"].unsqueeze(0).expand(b,-1,-1)
    if (state.shape!=(b,p) or e_r.shape!=(b,*R.shape) or e_z.shape!=(b,*Z.shape)
            or weights.shape!=(b,t,z) or zone.shape!=(b,t,z,3) or error.shape!=(b,t,z)
            or global_mod.shape!=(b,t,4) or not (global_mod[...,3]>0).all()):
        raise ValueError("Invalid lane state or sender snapshot")
    P,ach,ne,ne_ref=global_mod.unbind(-1)
    local=zone[...,0].clamp(0,1)/(1+(zone[...,1].clamp_min(0)/.35).square())
    gain=(1+(ne/(ne+ne_ref)-.5).float().unsqueeze(-1)*error.clamp(0,1)).clamp(.5,1.5)
    retention=(topology["base_retention"]*(.75+.5*ach.clamp(0,2))).clamp(.35,.92).float()
    a,source=[],[]
    lanes=torch.arange(z,device=state.device)[None,:,None,None]
    for j in range(t):
        sp=spikes[:,j].float()
        send=sp.clamp_min(0).unsqueeze(-1)*Z
        projected=sp.new_zeros(b,z,p).scatter_add_(2,iz.flatten(2),send.flatten(2))
        qualified=(projected*weights[:,j,:,None].clamp_min(0)*local[:,j,:,None]
                   *gain[:,j,:,None]*P[:,j,None,None].float().clamp(0,2))
        best,who=qualified.max(1)
        flow=state.new_zeros(b,p).scatter_add_(1,ir.flatten(1),(state[:,:,None]*R).flatten(1))
        recur=retention[:,j,None]*(.85*state+.15*flow)
        post=torch.maximum(best,recur).clamp(0,2)
        winner=torch.where(post>0,torch.where(recur>best,-2,who),-1)
        won=winner.gather(1,iz.flatten(1)).reshape_as(iz)==lanes
        e_z=(.85*e_z+sp.clamp(0,1).unsqueeze(-1)*won*Z).clamp(0,8)
        selected=winner.gather(1,ir.flatten(1)).reshape_as(ir)==-2
        out=post.gather(1,ir.flatten(1)).reshape_as(ir)
        e_r=(.85*e_r+state.clamp(0,1).unsqueeze(-1)*out*selected*R).clamp(0,8)
        a.append(post)
        source.append(winner)
        state=post
    return torch.stack(a,1),torch.stack(source,1),e_z,e_r


def replay(shard,device):
    m=shard["mesh"]
    top={k:v.to(device) if isinstance(v,torch.Tensor) else v for k,v in m["topology"].items()}
    deviations=[]
    outputs=[]
    for block,controls in zip(shard["events"],m["inputs"],strict=True):
        ix,a,s,ff,sp,prev,onset=block
        *inputs,ez,er=[v.to(device) for v in controls]
        act,src,z,r=recurrent(top,sp.to(device),*inputs)
        if not torch.equal(src,s.to(device).long()):
            raise ValueError("Different recurrent or zonal winner")
        for value, expected in ((act,a.to(device)),(z,ez),(r,er)):
            torch.testing.assert_close(value,expected,rtol=2e-5,atol=2e-6)
            deviations.append((value-expected).abs().max())
        outputs.append((ix,act,src,ff,sp,prev,onset))
    print(json.dumps(dict(stage="mesh_parity",positions=len(shard["x"]),ticks=int(shard["ticks"][:,2].sum()),
               max_activity_or_eligibility_delta=float(torch.stack(deviations).max()),
               largest_batch=max(len(block[0]) for block in outputs),device=str(device))),flush=True)
    return outputs
