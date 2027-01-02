"""One exact physical tree call, then a conserved tangent readout.
The native noise field is deliberately inaccessible here. Only current
delivered contacts, branch projections and native FF/alpha are used.
"""
from __future__ import annotations
from time import perf_counter_ns
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt
from geometry import proposal_pack

class TangentAdapter(MeshReceipt,BranchAdapter):
    def __init__(self,*args,seed,arm,specs,**kw):
        super().__init__(*args,seed=seed,**kw)
        self.seed=seed;self.arm=arm;self.specs=specs
        if arm not in specs:raise ValueError("declared matched arm required")
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs)
        row=self.pending[cid][0]
        g=array(out)
        t=perf_counter_ns()
        branch=np.asarray(row["presented_raw_projection"],float)-np.asarray(row["base_raw_projection"],float)
        contacts=np.asarray(row["delivered"],float)
        alpha=array(tree.alpha).astype(float)
        ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float)
        specs={k:(mode,w[cid]) for k,(mode,w) in self.specs.items()}
        rnd=np.random.default_rng(self.seed+9000+cid).normal(size=g.size)
        if g.shape!=(1,alpha.shape[0]):raise RuntimeError("batch-one native tree ABI")
        ys,angle,deltas=proposal_pack(g[0],alpha,branch,ff,contacts,specs,rnd)
        y=ys[self.arm].reshape(g.shape)
        row.update(tree_before_tangent=g.tolist(),tree_conductance=y.tolist(),
                   tangent_angle=angle,tangent_delta_norm=float(deltas.get(self.arm,0.)),
                   tangent_gain_sha=digest(specs[self.arm][1]),
                   tangent_math_ns=perf_counter_ns()-t)
        return torch.as_tensor(y.copy(),dtype=out.dtype,device=out.device)
