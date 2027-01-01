"""Opt-in feasibility-ranked source event search. Coordinate extrema of the
conserved physical sphere supply a mathematical per-cell reachability guide.
No external labels, extra physical ticks, or forced excitation. The exact
native deterministic comparator still qualifies every actual proposal.
"""
from __future__ import annotations
import math,time
import numpy as np
import torch
from causal_swap_search import events,tangent,proposals,ANGLES,K,deck
from contact_readout import centered_unit,direction
from factorized_prediction import Kernel
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt

def reachable(kernel,g):
 x=array(g).reshape(-1).astype(float);u=centered_unit(x);rho=np.linalg.norm(x-x.mean());b=x.mean();n=len(x);p=np.sqrt(np.maximum(0.,1.-1./n-u*u));high=[];low=[]
 for angle in ANGLES:
    high.append(np.clip(b+rho*(u*math.cos(angle)+p*math.sin(angle)),0,8));low.append(np.clip(b+rho*(u*math.cos(angle)-p*math.sin(angle)),0,8))
 z=torch.as_tensor(np.asarray([x]+high+low),dtype=g.dtype,device=g.device);ev,m=events(kernel,z);ev=array(ev).astype(bool);m=array(m);s0=ev[0];hi=ev[1:1+len(ANGLES)];lo=ev[1+len(ANGLES):];up=(~s0)&(hi.any(0)|lo.any(0));down=s0&(~hi.all(0)|~lo.all(0));return up,down,s0,m[0],float(rho)

def feasible_deck(x,d,m,j,opens,s0,r_up,r_down,seed,kind):
 if kind=='headroom':return deck(x,d,m,j,opens,s0,seed,'direct')
 u=centered_unit(x);d=centered_unit(d);base=tangent(d,u);n=len(x);head=abs(m)/np.maximum(abs(j),1e-6)
 if np.linalg.norm(u)<.99 or np.linalg.norm(base)<.99:return np.zeros((K,n))
 up=sorted(np.flatnonzero(r_up),key=lambda i:(head[i],i) if kind=='physio' else (-d[i],head[i],i))[:4]
 down=sorted(np.flatnonzero(r_down),key=lambda i:(head[i],i) if kind=='physio' else (d[i],head[i],i))[:4]
 cand=[base]
 for i in up:
    for l in down:
        v=np.zeros(n);v[i]=1;v[l]=-1;cand.append(tangent(.25*base+tangent(v,u),u))
 cand.extend([base]*(K-len(cand)));return np.stack(cand[:K])

def select(pre,g,d,seed,control):
 if control not in ('physio','headroom'):raise ValueError('control')
 kernel=Kernel(pre);x=array(g).reshape(-1).astype(float);src=centered_unit(d);start=time.perf_counter_ns();up,down,s0,m,rho=reachable(kernel,g);_,j=kernel.evaluate(g,derivative=True);j=array(j).reshape(-1);opened=array(pre.open_mask).reshape(-1).astype(bool)
 decks=[feasible_deck(x,src,m,j,opened,s0,up,down,seed,kind) for kind in ('feasible',control)];p=[];valid=[]
 for deck_ in decks:
    a,b,loc=proposals(x,deck_);p.append(a);valid.append(b)
 batch=torch.as_tensor(np.concatenate(p,0),dtype=g.dtype,device=g.device);ev,margin=events(kernel,batch);ev=array(ev).astype(bool);margin=array(margin);n=len(p[0]);e=[ev[:n],ev[n:]];marg=[margin[:n],margin[n:]];c0=int(s0.sum());scores=[]
 for i in range(2):valid[i] &= e[i].sum(1)==c0;scores.append((e[i].astype(float)-s0)@src)
 best=(0,0,0.)
 for ai,theta in enumerate(ANGLES):
    ii=[[i for i,(j,k) in enumerate(loc) if j==ai and valid[z][i]] for z in range(2)]
    if not all(ii):continue
    a,b=[max(ii[z],key=lambda i:(scores[z][i],-i)) for z in range(2)]
    if scores[0][a]>best[2]+1e-12:best=(a,b,float(scores[0][a]))
 idx=best[:2];theta=0. if idx[0]==0 else ANGLES[loc[idx[0]][0]];receipts=[]
 for z,i in enumerate(idx):
    y=p[z][i].astype(float);se=abs(y.sum()-x.sum());le=abs(np.linalg.norm(y)-np.linalg.norm(x));
    if se>max(8e-6,2e-7*abs(x.sum())) or le>max(2e-6,2e-7*np.linalg.norm(x)):raise RuntimeError('conservation')
    receipts.append(dict(index=int(i),angle=float(theta),score=float(scores[z][i]),base_count=c0,predicted_count=int(e[z][i].sum()),predicted_event_sha=digest(e[z][i]),base_event_sha=digest(s0),predicted_bits=int(np.count_nonzero(e[z][i]!=s0)),valid_proposals=int(valid[z].sum()),unique_proposals=len({digest(y) for y in p[z]}),reachable_up=int(up.sum()),reachable_down=int(down.sum()),sum_error=float(se),l2_error=float(le)))
 return [(p[z][i],e[z][i],marg[z][i],receipts[z]) for z,i in enumerate(idx)],time.perf_counter_ns()-start

class FeasibleAdapter(MeshReceipt,BranchAdapter):
 def __init__(self,*args,seed,control,sham=False,mix=.5,**kwargs):
    super().__init__(*args,seed=seed,**kwargs);self.seed=seed;self.control=control;self.mix=mix;self.sham=sham;self.prior=None;self.predictions={}
 def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
    out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);ct=np.asarray(row['delivered'],float);ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float);d=direction(alpha,delta,ff,ct,self.mix)
    if self.prior is None:raise RuntimeError('missing current causal pre-state')
    key=(int(self.owner.chemistry.tick),cid);pre=self.prior[key];res,ns=select(pre,out,d,self.seed+9000+cid,self.control);k=int(self.sham);y,e,m,r=res[k];self.predictions[key]=(e.copy(),m.copy())
    row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=r['angle'],redistribution_delta_norm=float(np.linalg.norm(y.astype(float)-g[0].astype(float))),search=r,other_control=res[1-k][3],proposal_count_each=1+len(ANGLES)*K,coordinate_bound_evaluations=1+2*len(ANGLES),math_ns=ns)
    return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
