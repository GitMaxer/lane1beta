"""Opt-in exact pre-tree ABI for stochastic distribution-aware readout.
No randomness provider or future draw is accessible to this operator.
"""
import inspect
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.cortex.column import CorticalColumn
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt
from expected_physiology import capture_expected,distribution,validate_realized
from receptivity import weighted_pack

class ReceptiveAdapter(MeshReceipt,BranchAdapter):
    def __init__(self,*args,seed,arm,specs,**kw):
        super().__init__(*args,seed=seed,**kw)
        self.seed=seed;self.arm=arm;self.specs=specs;self.pre={}
        if arm!="typed" and arm not in specs:raise ValueError("unknown arm")
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        # The real native column is on the call stack immediately before
        # DendriticTree.step. Capture only existing antecedent state.
        f=inspect.currentframe().f_back
        code=inspect.unwrap(CorticalColumn.step).__code__
        col=self.owner.moe_cortex.columns[cid]
        for _ in range(8):
            if f is None:break
            if f.f_code is code and f.f_locals.get("self") is col:break
            f=f.f_back
        if f is None or f.f_code is not code or f.f_locals.get("self") is not col:
            raise RuntimeError("exact native pre-tree callsite unavailable")
        self.pre[cid]=capture_expected(col,f.f_locals)
        del f
        out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs)
        row=self.pending[cid][0];g=array(out)
        t=perf_counter_ns()
        weight,mean,sd,reach=distribution(self.pre[cid],out)
        if self.arm=="typed":y=g.copy();angle=delta=0.
        else:
            br=np.asarray(row["presented_raw_projection"],float)-np.asarray(row["base_raw_projection"],float)
            contacts=np.asarray(row["delivered"],float)
            alpha=array(tree.alpha).astype(float);ff=array(col.w_ff.w_slow).astype(float)
            specs={k:(mode,w[cid]) for k,(mode,w) in self.specs.items()}
            rnd=np.random.default_rng(self.seed+9000+cid).normal(size=g.size)
            ys,angle,deltas=weighted_pack(g[0],alpha,br,ff,contacts,specs,rnd,weight)
            y=ys[self.arm].reshape(g.shape);delta=deltas.get(self.arm,0.)
        row.update(tree_before_tangent=g.tolist(),tree_conductance=y.tolist(),tangent_angle=angle,
                   tangent_delta_norm=float(delta),tangent_math_ns=perf_counter_ns()-t,
                   mean_expected_sd=float(sd.mean().item()),max_expected_sd=float(sd.max().item()),
                   high_receptivity=int(np.count_nonzero(weight>.5)),receptivity_mean=float(weight.mean()),
                   receptivity_max=float(weight.max()),mean_local_reach=float(reach.mean().item()))
        return torch.as_tensor(y.copy(),dtype=out.dtype,device=out.device)

    def verify_actual(self,row,diag):
        errors=[]
        for br in row["branches"]:
            z=br["zone"];actual=diag[(row["tick"],z)];col=self.owner.moe_cortex.columns[z]
            if not np.array_equal(np.asarray(br["tree_conductance"]),actual["g_tree"]):
                raise RuntimeError("actual consumed tree mismatch")
            if not np.array_equal(np.asarray(br["soma_spikes"])!=0,actual["emitted"]!=0):
                raise RuntimeError("actual emitted mismatch")
            g=torch.as_tensor(actual["g_tree"],device=col.pyr.noise.device)
            m=torch.as_tensor(actual["margin"],device=g.device)
            err=validate_realized(self.pre[z],g,col.pyr.noise,m)
            errors.append(err)
        return errors
