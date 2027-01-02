"""Offline two-stage count-neutral coordinated event search. At current
sequential physical ABI an actual same-state typed diagnostic fork is
required to gather slots. Not deployable as a one-pass controller until
pre-soma staging is separately qualified. No target answer/role label.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from mesh_replay import MeshReceipt
from factorized_prediction import Kernel
from causal_swap_search import events,tangent,proposals,ANGLES,K,deck
from contact_readout import centered_unit,direction

def global_deck(x,d,m,j,opens,s0,seed):
 u=centered_unit(x);d=centered_unit(d);base=tangent(d,u);n=len(x);head=abs(m)/np.maximum(abs(j),1e-6);risk=np.exp(-np.minimum(head/max(np.linalg.norm(x-x.mean()),1e-6),60.));
 if np.linalg.norm(u)<.99 or np.linalg.norm(base)<.99:return np.zeros((K,n))
 up=sorted(np.flatnonzero(opens&~s0),key=lambda i:(-max(0.,d[i])*risk[i],head[i],i))[:4];down=sorted(np.flatnonzero(opens&s0),key=lambda i:(-max(0.,-d[i])*risk[i],head[i],i))[:4];cand=[base]
 for i in up:
    v=np.zeros(n);v[i]=1;cand.append(tangent(.25*base+tangent(v,u),u))
 for i in down:
    v=np.zeros(n);v[i]=-1;cand.append(tangent(.25*base+tangent(v,u),u))
 for i in up:
    for k in down:
        v=np.zeros(n);v[i]=1;v[k]=-1;cand.append(tangent(.25*base+tangent(v,u),u))
 cand.extend([base]*max(0,K-len(cand)));return np.stack(cand[:K])

@dataclass
class Slot:
 zone:int;base:np.ndarray;source:np.ndarray;direction:np.ndarray;base_events:np.ndarray;base_margin:np.ndarray;props:tuple;evs:tuple;margins:tuple;options:tuple

def make_slot(pre,g,d,source,zone,seed):
 k=Kernel(pre);x=array(g).reshape(-1).astype(float);d=centered_unit(d);s0,m=events(k,g);_,j=k.evaluate(g,derivative=True);s0=array(s0).reshape(-1).astype(bool);m=array(m).reshape(-1);j=array(j).reshape(-1);opens=array(pre.open_mask).reshape(-1).astype(bool)
 decks=(global_deck(x,d,m,j,opens,s0,seed),deck(x,d,m,j,opens,s0,seed+1,'random'));ps=[];valid=[]
 for h in decks:
    a,b,loc=proposals(x,h);ps.append(a);valid.append(b)
 batch=torch.as_tensor(np.concatenate(ps,0),dtype=g.dtype,device=g.device);ev,ma=events(k,batch);ev=array(ev).astype(bool);ma=array(ma);n=len(ps[0]);evs=(ev[:n],ev[n:]);margins=(ma[:n],ma[n:]);counts=[v.sum(1)-s0.sum() for v in evs];scores=[(v.astype(float)-s0)@d for v in evs]
 options=[(0.,0,0,0.,0,0)]
 for ai,a in enumerate(ANGLES):
    groups=[]
    for z in range(2):
        opts={}
        for i,(l,k_) in enumerate(loc):
            if l!=ai or not valid[z][i]:continue
            c=int(counts[z][i]);old=opts.get(c)
            if old is None or scores[z][i]>scores[z][old]+1e-12:opts[c]=i
        groups.append(opts)
    for ca,ia in groups[0].items():
        for cb,ib in groups[1].items():options.append((float(a),ca,cb,float(scores[0][ia]),ia,ib))
 return Slot(zone,x.copy(),np.asarray(source,float).copy(),d.copy(),s0.copy(),m.copy(),tuple(ps),evs,margins,tuple(options))

def choose(slots):
 # Joint exact global count; maximize source alignment, ties favor fewer
 # changed zones and smaller angles. Compare random proposal deck same dose.
 states={(0,0):(0.,0.,())}
 for slot in slots:
    nxt={}
    for (a0,b0),(value,ang,path) in states.items():
        for i,(theta,da,db,score,ia,ib) in enumerate(slot.options):
            key=(a0+da,b0+db);candidate=(value+score,ang+theta,path+(i,));old=nxt.get(key)
            if old is None or (candidate[0],-candidate[1],tuple(-v for v in candidate[2]))>(old[0],-old[1],tuple(-v for v in old[2])):nxt[key]=candidate
    states=nxt
 value,angle,path=states[(0,0)];return dict(path=path,score=value,angle=angle,states=len(states))

class GlobalAdapter(MeshReceipt,BranchAdapter):
 def __init__(self,*args,seed,slots,choices,sham=False,**kw):
    super().__init__(*args,seed=seed,**kw);self.seed=seed;self.slots=slots;self.choices=choices;self.sham=sham;self.prior=None;self.predictions={}
 def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
    out=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];g=array(out);delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);alpha=array(tree.alpha).astype(float);ct=np.asarray(row['delivered'],float);ff=array(self.owner.moe_cortex.columns[cid].w_ff.w_slow).astype(float);d=direction(alpha,delta,ff,ct,.5);feature=ct.reshape(-1);p=self.slots[cid];i=self.choices[cid];key=(int(self.owner.chemistry.tick),cid);pre=self.prior[key];fresh=make_slot(pre,out,d,feature,cid,self.seed+9000+cid)
    if not np.array_equal(fresh.base,p.base) or not np.array_equal(fresh.source,p.source) or not np.array_equal(fresh.base_events,p.base_events) or not np.array_equal(fresh.base_margin,p.base_margin) or fresh.options!=p.options:raise RuntimeError('same-tick stale plan')
    theta,da,db,score,ia,ib=p.options[i];z=int(self.sham);ix=ib if z else ia;y=p.props[z][ix];e=p.evs[z][ix];m=p.margins[z][ix]
    if not np.array_equal(fresh.props[z][ix],y) or not np.array_equal(fresh.evs[z][ix],e):raise RuntimeError('plan proposal drift')
    self.predictions[key]=(e.copy(),m.copy());yy=y.astype(float);xx=g[0].astype(float)
    if not np.isclose(yy.sum(),xx.sum(),rtol=2e-7,atol=2e-6) or not np.isclose((yy**2).sum(),(xx**2).sum(),rtol=2e-7,atol=2e-6):raise RuntimeError('conservation')
    row.update(native_tree_before_redistribution=g.tolist(),tree_conductance=y.reshape(g.shape).tolist(),redistribution_angle=theta,redistribution_delta_norm=float(np.linalg.norm(yy-xx)),chosen_index=i,base_count=int(p.base_events.sum()),predicted_count=int(e.sum()),predicted_bits=int(np.count_nonzero(e!=p.base_events)),global_choice_score=score)
    return torch.as_tensor(y.reshape(g.shape).copy(),dtype=out.dtype,device=out.device)
