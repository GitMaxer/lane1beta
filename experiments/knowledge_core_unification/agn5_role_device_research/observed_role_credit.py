"""Local causal credit from actual native event differences, never teacher
labels or model-only predicted probabilities. Low-rank bounded shadow map
from delivered contact coordinates and seven visible branch currents.
A->B update uses A feature nullspace; native state and W are not modified.
"""
from __future__ import annotations
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt
from contact_readout import centered_unit,direction
from role_view import view_direction
from causal_swap_search import local_choices

def features(row):
 mask=np.zeros(7,bool);mask[[0,1,3]]=True;c=(np.asarray(row['delivered'],float)*mask[:,None]).sum(0);b=(np.asarray(row['presented_raw_projection'],float)-np.asarray(row['base_raw_projection'],float))*mask
 def unit(x):
    n=np.linalg.norm(x);return x/max(n,1e-12)
 return np.concatenate([unit(b),unit(c)])/np.sqrt(2.)

def null_basis(X,width=71,tol=1e-10):
 X=np.asarray(X,float).reshape(-1,width)
 if not len(X):return np.eye(width),0
 _,s,v=np.linalg.svd(X,full_matrices=False);rank=int((s>tol*max(s[0],1.)).sum());V=v[:rank];return np.eye(width)-V.T@V,rank

def learn(records,n,*,old=None,protect=(),cap=.40,ridge=.2):
 """Records = observed causal count-neutral event residual vs typed baseline.
 Qualify only nonzero effects that agree with the presented source direction.
 No fitting to heldout sources. Prior feature response preservation exact up
 to FP64 arithmetic; no promise of future physical recall.
 """
 base=np.zeros((n,71),float) if old is None else np.asarray(old,float).copy();X=[];Y=[];accepted=0
 for rec in records:
    f,e,d=map(lambda x:np.asarray(x,float),rec)
    if f.shape!=(71,) or e.shape!=(n,) or d.shape!=(n,) or not np.isfinite(np.concatenate([f,e,d])).all():raise ValueError('credit ABI')
    if abs(e.sum())>1e-10 or np.linalg.norm(e)<1e-12 or centered_unit(d)@e<=1e-10:continue
    X.append(f);Y.append(centered_unit(e));accepted+=1
 if not accepted:return base,dict(accepted=0,assigned=len(records),rank=0,update_norm=0.,protected_error=0.,basis_rank=len(protect))
 X=np.stack(X);Y=np.stack(Y);P,r=null_basis(protect);U=X@P;D=Y-X@base.T
 # Explicit dual ridge: local training cost scales with observed cases.
 M=np.linalg.solve(U@U.T+ridge*np.eye(len(U)),D).T@U;M=M@P;norm=float(np.linalg.norm(M));M*=min(1.,cap/max(norm,1e-30));out=base+M
 err=float(np.max(np.abs(np.asarray(protect)@M.T))) if len(protect) else 0.
 if err>1e-8:raise RuntimeError('protected local source map drift')
 return out,dict(accepted=accepted,assigned=len(records),rank=int(np.linalg.matrix_rank(U)),update_norm=float(np.linalg.norm(M)),protected_error=err,basis_rank=r)

def permute_update(base,delta,seed):
 r=np.random.default_rng(seed);v=delta[r.permutation(delta.shape[0])][:,r.permutation(delta.shape[1])];return base+v

class CreditAdapter(MeshReceipt,BranchAdapter):
 def __init__(self,*args,seed,maps,sham=False,**kw):
    super().__init__(*args,seed=seed,**kw);self.seed=seed;self.maps=tuple(np.asarray(m,float) for m in maps);self.sham=sham;self.prior=None;self.predictions={};self.credit={}
 def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
    out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);ct=np.asarray(row['delivered'],float);ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float);d=view_direction(alpha,delta,ff,ct,.5,'role');feat=features(row);M=self.maps[cid];r=M@feat
    if M.shape!=(len(d),71) or np.linalg.norm(M)>.81:raise ValueError('credit trust radius')
    # Absolute cap on learned direction contribution; no gain on total dose.
    v=centered_unit(d);cor=r*(min(1.,.35/max(np.linalg.norm(r),1e-30)));d=v+cor;self.credit[cid]=(feat.copy(),d.copy())
    key=(int(self.owner.chemistry.tick),cid);pre=self.prior[key];a,b,ea,eb,ma,mb,rr,ns=local_choices(pre,out,d,self.seed+9000+cid,'random');k=int(self.sham);y=b if k else a;self.predictions[key]=((eb if k else ea).copy(),(mb if k else ma).copy())
    row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=rr[k]['angle'],redistribution_delta_norm=float(np.linalg.norm(y.astype(float)-g[0].astype(float))),search=rr[k],credit_norm=float(np.linalg.norm(cor)),credit_map_sha=digest(M),math_ns=ns)
    return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
