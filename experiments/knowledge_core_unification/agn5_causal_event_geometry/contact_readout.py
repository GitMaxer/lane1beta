"""AGN-5: preserve actual 64 delivered contact coordinates through a local
native FF affinity rather than summing to seven scalars only. Read-only and
bounded, no learned decoder, new synapses, new memory or additional tick.
All candidate and matched-angle shams use same real physical contact dose.
"""
from __future__ import annotations
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from conserved_readout import redistribute
from physical_prediction import susceptibility
from adaptive_readout import mixed_direction
from mesh_replay import MeshReceipt

def centered_unit(x):
    x=np.asarray(x,float);x=x-x.mean();n=np.linalg.norm(x)
    return x/n if n>1e-12 else np.zeros_like(x)

def direction(alpha,branch,ff,contacts,mix):
    if alpha.ndim!=2 or alpha.shape[1]!=7 or branch.shape!=(7,) or ff.shape!=(alpha.shape[0],64) or contacts.shape!=(7,64) or not np.isfinite(mix) or not 0<=mix<=1:raise ValueError('local native geometry ABI')
    base=centered_unit(alpha@branch);detail=centered_unit(ff@contacts.sum(0));return (1.-mix)*base+mix*detail

class ContactReadout(MeshReceipt,BranchAdapter):
    def __init__(self,*args,seed,mix=0.,sham=False,angle=.60,analytic=True,**kw):
        super().__init__(*args,seed=seed,**kw);self.seed=seed;self.mix=float(mix);self.sham=bool(sham);self.angle=float(angle);self.analytic=bool(analytic);self.prior=None
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);contacts=np.asarray(row['delivered'],float);ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float)
        d=direction(alpha,delta,ff,contacts,self.mix)
        a=centered_unit(alpha@delta);b=centered_unit(ff@contacts.sum(0));corr=float(a@b)
        if self.analytic:
            if self.prior is None:raise RuntimeError('missing current causal pre-state')
            pre=self.prior[(int(self.owner.chemistry.tick),cid)];ww,_,_=susceptibility(pre,out,angle=self.angle);d=mixed_direction(d,ww,1.)
        rnd=np.random.default_rng(self.seed+9000+cid).normal(size=len(d));y,t=redistribute(g[0],d,rnd,angle=self.angle,sham=self.sham)
        yy=y.astype(float);xx=g[0].astype(float)
        if not np.isclose(yy.sum(),xx.sum(),rtol=2e-7,atol=2e-6) or not np.isclose((yy**2).sum(),(xx**2).sum(),rtol=2e-7,atol=2e-6):raise RuntimeError('conductance conservation')
        row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=t,redistribution_delta_norm=float(np.linalg.norm(yy-xx)),contact_mix=self.mix,contact_branch_cos=corr,contact_direction_digest=digest(d),ff_affinity_digest=digest(ff))
        return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
