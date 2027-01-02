"""One-window source-directed count-neutral physical event search.
Actual pre-soma conductance and deterministic native comparator only. Candidate
proposals are detached mathematical evaluations, never extra physical ticks.
No external answer/source label or future emitted event. Each paired control
has equal proposal count and exact same chosen conserved angular dose.
"""
from __future__ import annotations
from dataclasses import dataclass
import math,time
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt
from factorized_prediction import Kernel
from contact_readout import centered_unit,direction
ANGLES=(.60,.35,.20)
K=17

def events(kernel,props):
 m,V,basal=kernel.evaluate(props);p=kernel.pre;opened=p.state['refr']<=0
 if p.metabolic_enabled:
    wake=(basal.abs()+kernel.nmda.abs())>=p.wake_cue_threshold;en=p.state['energy'];enter=(en<p.theta_down_atp)|((p.g_gaba>basal+.15)&(~wake)&(V<kernel.el-1.5));exit_=(en>=p.theta_up_atp)&wake;down=(p.prior_down|enter)&(~exit_);opened=opened&~down
 return (m>0)&opened,m

def tangent(x,u):
 x=np.asarray(x,float);x=x-x.mean();x=x-u*(u@x);n=np.linalg.norm(x);return x/n if n>1e-10 else np.zeros_like(x)

def deck(g,d,m,j,open_,s0,seed,kind):
 """Fixed proposal budget. Pair-targeted deck uses current source and
 exact physical threshold headroom. Random search uses same source reward
 and number of proposals; permuted source is handled outside this function.
 """
 g=np.asarray(g,float);d=centered_unit(d);u=centered_unit(g);base=tangent(d,u);rng=np.random.default_rng(seed);n=len(g)
 if np.linalg.norm(base)<.99 or np.linalg.norm(u)<.99:return np.zeros((K,n))
 if kind=='random':return np.stack([base]+[tangent(base+.75*tangent(rng.normal(size=n),u),u) for _ in range(K-1)])
 # Rise and fall rank by local source order and continuous distance to threshold.
 head=abs(m)/np.maximum(abs(j),1e-6);risk=np.exp(-np.minimum(head/max(np.linalg.norm(g-g.mean()),1e-6),60.))
 up=sorted(np.flatnonzero(open_&~s0),key=lambda i:(-max(0.,d[i])*risk[i],head[i],i))[:4]
 down=sorted(np.flatnonzero(open_&s0),key=lambda i:(-max(0.,-d[i])*risk[i],head[i],i))[:4]
 cand=[base]
 for i in up:
    for l in down:
        v=np.zeros(n);v[i]=1;v[l]=-1;t=tangent(v,u);v=tangent(.25*base+t,u);cand.append(v)
 # Pad the predeclared budget without claiming new unique candidates.
 cand.extend([base]*(K-len(cand)));return np.stack(cand[:K])

def proposals(g,decks):
 g=np.asarray(g,float);mean=g.mean();rho=np.linalg.norm(g-mean);u=centered_unit(g);out=[g.copy()];valid=[True];loc=[(-1,-1)]
 for ai,a in enumerate(ANGLES):
    z=mean+rho*(math.cos(a)*u+math.sin(a)*decks)
    admit=(np.linalg.norm(decks,axis=1)>.99)&np.all((z>=0)&(z<=8),axis=1)
    for k in range(K):out.append(z[k] if admit[k] else g.copy());valid.append(bool(admit[k]));loc.append((ai,k))
 return np.asarray(out,np.float32),np.asarray(valid,bool),loc

def local_choices(pre,g,source,seed,mode):
 """Return targeted and same-angle control. Both use same comparator
 objective; random deck control is a strong optimization comparator.
 """
 if mode not in ('random','permuted'):raise ValueError('control mode')
 kernel=Kernel(pre);x=array(g).reshape(-1).astype(float);src=centered_unit(source);z=torch.as_tensor(x[None,:],dtype=g.dtype,device=g.device)
 start=time.perf_counter_ns();s0,m=events(kernel,z);_,jj=kernel.evaluate(z,derivative=True);s0=array(s0).reshape(-1).astype(bool);m=array(m).reshape(-1);jj=array(jj).reshape(-1);opened=array(pre.open_mask).reshape(-1).astype(bool)
 control=src[np.random.default_rng(seed+713).permutation(len(src))] if mode=='permuted' else src
 d1=deck(x,src,m,jj,opened,s0,seed,'direct');d2=deck(x,control,m,jj,opened,s0,seed+1,'direct' if mode=='permuted' else 'random')
 p1,v1,loc=proposals(x,d1);p2,v2,_=proposals(x,d2);allp=torch.as_tensor(np.concatenate((p1,p2),0),dtype=g.dtype,device=g.device);ev,margin=events(kernel,allp);ev=array(ev).astype(bool);margin=array(margin);n=len(p1);e1,e2=ev[:n],ev[n:];c0=int(s0.sum());v1 &= e1.sum(1)==c0;v2 &= e2.sum(1)==c0
 diff1=e1.astype(float)-s0;diff2=e2.astype(float)-s0;score1=diff1@src;score2=diff2@control;best=(0,0,0.)
 # Choose by objective on targeted deck only. Control has same angular
 # dose and optimizes its own corresponding objective at that angle.
 for ai,a in enumerate(ANGLES):
    li=[i for i,(j,k) in enumerate(loc) if j==ai and v1[i]];ri=[i for i,(j,k) in enumerate(loc) if j==ai and v2[i]]
    if not li or not ri:continue
    l=max(li,key=lambda i:(score1[i],-i));r=max(ri,key=lambda i:(score2[i],-i))
    if score1[l]>best[2]+1e-12:best=(l,r,float(score1[l]))
 l,r,_=best;angle=0. if l==0 else ANGLES[loc[l][0]];receipts=[]
 for ix,p,e,d,scr,valid in [(l,p1,e1,src,score1,v1),(r,p2,e2,control,score2,v2)]:
    v=p[ix].astype(float);sumerr=abs(v.sum()-x.sum());l2err=abs(np.linalg.norm(v)-np.linalg.norm(x))
    if sumerr>max(8e-6,2e-7*abs(x.sum())) or l2err>max(2e-6,2e-7*np.linalg.norm(x)):raise RuntimeError('conservation')
    receipts.append(dict(index=int(ix),angle=float(angle),score=float(scr[ix]),base_count=c0,predicted_count=int(e[ix].sum()),predicted_event_sha=digest(e[ix]),base_event_sha=digest(s0),predicted_bits=int(np.count_nonzero(e[ix]!=s0)),valid_proposals=int(valid.sum()),unique_proposals=len({digest(y) for y in p}),sum_error=float(sumerr),l2_error=float(l2err)))
 return p1[l],p2[r],e1[l],e2[r],margin[l],margin[n+r],receipts,time.perf_counter_ns()-start

class SearchAdapter(MeshReceipt,BranchAdapter):
 def __init__(self,*args,seed,control='random',sham=False,mix=.5,selector=None,source_fn=None,**kw):
    super().__init__(*args,seed=seed,**kw);self.seed=seed;self.control=control;self.sham=bool(sham);self.mix=float(mix);self.prior=None;self.predictions={};self.direction_override=None;self.direction_receipts={};self.selector=selector or local_choices;self.source_fn=source_fn or direction
 def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
    out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);ct=np.asarray(row['delivered'],float);ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float);d=self.source_fn(alpha,delta,ff,ct,self.mix)
    self.direction_receipts[cid]=d.copy()
    if self.direction_override is not None:
        if cid not in self.direction_override:raise RuntimeError('missing swapped source direction')
        d=np.asarray(self.direction_override[cid],float)
    if self.prior is None:raise RuntimeError('missing current causal pre-state')
    key=(int(self.owner.chemistry.tick),cid);pre=self.prior[key];a,b,ea,eb,ma,mb,rr,ns=self.selector(pre,out,d,self.seed+9000+cid,self.control);k=int(self.sham);y=(b if k else a);self.predictions[key]=((eb if k else ea).copy(),(mb if k else ma).copy())
    row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=rr[k]['angle'],redistribution_delta_norm=float(np.linalg.norm(y.astype(float)-g[0].astype(float))),search=rr[k],other_control=rr[1-k],proposal_count_each=1+len(ANGLES)*K,math_ns=ns)
    return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
