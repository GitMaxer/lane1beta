"""Experimental single-pass physical receptor seam, independent of SLL/HKB."""
import inspect
from time import perf_counter_ns
import numpy as np
import torch
from ziwago.cortex.column import CorticalColumn
from blue_contact_native.upstream.native_adapter import BranchAdapter,array
from receptive_adapter import ReceptiveAdapter
from expected_physiology import capture_expected,distribution
from physical_prediction import predict
from receptor import receiver_pack

class ReceiverAdapter(ReceptiveAdapter):
    def __init__(self,*args,seed,arm,specs,**kw):
        super().__init__(*args,seed=seed,arm=arm,specs=specs,**kw)
        self.charts={}
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        f=inspect.currentframe().f_back
        code=inspect.unwrap(CorticalColumn.step).__code__
        col=self.owner.moe_cortex.columns[cid]
        for _ in range(8):
            if f is None:break
            if f.f_code is code and f.f_locals.get("self") is col:break
            f=f.f_back
        if f is None or f.f_code is not code or f.f_locals.get("self") is not col:
            raise RuntimeError("native antecedent capture unavailable")
        self.pre[cid]=capture_expected(col,f.f_locals);del f
        out=BranchAdapter._invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs)
        row=self.pending[cid][0];g=array(out);t=perf_counter_ns()
        weight,mean,sd,reach=distribution(self.pre[cid],out)
        br=np.asarray(row["presented_raw_projection"],float)-np.asarray(row["base_raw_projection"],float)
        contacts=np.asarray(row["delivered"],float)
        alpha=array(tree.alpha).astype(float);ff=array(col.w_ff.w_slow).astype(float)
        ys,angle,deltas,chart=receiver_pack(g[0],alpha,br,ff,contacts,weight,{k:m[cid] for k,m in self.specs.items()})
        y=ys[self.arm].reshape(g.shape);delta=deltas.get(self.arm,0.)
        self.charts[cid]=dict(feature=chart["feature"],basis=chart["basis"],radius=chart["radius"],angle=angle,sd=array(sd).reshape(-1))
        row.update(tree_before_tangent=g.tolist(),tree_conductance=y.tolist(),tangent_angle=angle,
                   tangent_delta_norm=float(delta),tangent_math_ns=perf_counter_ns()-t,
                   receptor_rank=self.specs[self.arm][cid].rank,
                   receiver_residual=float(chart.get("residual_norm",{}).get(self.arm,0.)))
        return torch.as_tensor(y.copy(),dtype=out.dtype,device=out.device)
    def events(self,row,diag):
        # Post-event observations only. Never feed an innovative OU draw
        # into the same-tick receptor action.
        records={}
        for br in row["branches"]:
            z=br["zone"];actual=diag[(row["tick"],z)]
            col=self.owner.moe_cortex.columns[z]
            g=torch.as_tensor(actual["g_tree"],device=col.pyr.noise.device)
            _,slope=predict(self.pre[z].base,g)
            c=br["chemistry"];chem=float(c["atp"]*(1.-c["ado"])*(.25+.75*c["da"])) if c["awake"] else 0.
            records[z]=dict(**self.charts[z],margin=np.asarray(actual["margin"]).reshape(-1).copy(),
                slope=array(slope).reshape(-1),open=array(self.pre[z].base.open_mask).reshape(-1).astype(bool),
                spikes=np.asarray(actual["emitted"]).reshape(-1).copy(),chemistry=chem)
        return records
