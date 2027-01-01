"""Offline two-stage viability of coordinated conserved count across zones.
The planner has only antecedent physics, candidate counts and local angles.
Current native sequential columns expose these inputs one at a time; the
research collects a same-state typed diagnostic fork first. It is NOT a
production one-pass algorithm until native pre-soma staging exists.
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from blue_contact_native.upstream.native_adapter import BranchAdapter,array,digest
from conserved_readout import redistribute
from factorized_prediction import Kernel
from angle_ladder import ANGLES

def choose_joint(options,joint=True):
    """Dynamic program: maximize total angle with global count deltas zero.
    Each zone has (angle, candidate delta count, sham delta count, index).
    Matches candidate and sham angles when joint=True; no spike identities.
    """
    states={(0,0):(0.,())}
    for zz,opts in enumerate(options):
        if not opts or not any(a==0 and c==0 and s==0 for a,c,s,i in opts):raise ValueError('zero option required')
        new={}
        for (c0,s0),(val,path) in states.items():
            for a,c,s,i in opts:
                if a<0 or a>max(ANGLES) or int(c)!=c or int(s)!=s:raise ValueError('invalid option')
                k=(c0+int(c),s0+int(s) if joint else 0);v=(val+float(a),path+(int(i),));prev=new.get(k)
                if prev is None or v[0]>prev[0]+1e-12 or (abs(v[0]-prev[0])<=1e-12 and v[1]<prev[1]):new[k]=v
        states=new
    val,path=states[(0,0)];return path,val,len(states)

@dataclass
class SlotPlan:
    zone:int
    base_g:np.ndarray
    base_delta:np.ndarray
    base_margin:np.ndarray
    base_count:int
    angles:tuple
    candidate_counts:tuple
    sham_counts:tuple
    options:tuple
    candidate:tuple
    sham:tuple

def make_slot(pre,g,delta,alpha,zone,seed):
    raw=array(g);d=np.asarray(alpha,float)@np.asarray(delta,float);rnd=np.random.default_rng(seed+9000+zone).normal(size=len(d));a=[raw[0].copy()];b=[raw[0].copy()];ang=[0.]
    for t in ANGLES:
        x,tx=redistribute(raw[0],d,rnd,angle=t);y,ty=redistribute(raw[0],d,rnd,angle=t,sham=True)
        if tx!=ty:raise RuntimeError('same angle proposal')
        if tx==0:continue
        a.append(x);b.append(y);ang.append(tx)
    k=Kernel(pre);props=torch.as_tensor(np.concatenate([np.stack(a),np.stack(b)],axis=0),dtype=g.dtype,device=g.device);co,ma=k.counts(props);n=len(a);co=co.cpu().numpy();base=int(co[0]);
    if int(co[n])!=base:raise RuntimeError('base count mismatch')
    opt=tuple((float(t),int(co[i])-base,int(co[n+i])-base,i) for i,t in enumerate(ang));
    return SlotPlan(zone,raw.copy(),np.asarray(delta,float).copy(),ma[0:1].detach().cpu().numpy().copy(),base,tuple(ang),tuple(map(int,co[:n])),tuple(map(int,co[n:])),opt,tuple(a),tuple(b))

class PlannedAdapter(BranchAdapter):
    def __init__(self,*args,seed,slots,choices,sham=False,**kwargs):
        super().__init__(*args,seed=seed,**kwargs);self.seed=seed;self.slots=slots;self.choices=choices;self.sham=bool(sham);self.prior=None;self.predictions={}
    def _invoke(self,cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs):
        g=super()._invoke(cid,tree,original,x_in,soma_spikes,apical_potential,dt,kwargs);row=self.pending[cid][0];raw=array(g);key=(int(self.owner.chemistry.tick),cid)
        if self.prior is None or key not in self.prior or cid not in self.slots:raise RuntimeError('missing current causal slot')
        p=self.slots[cid];i=self.choices[cid];delta=np.asarray(row['presented_raw_projection'])-np.asarray(row['base_raw_projection']);
        if not np.array_equal(raw,p.base_g) or not np.array_equal(delta,p.base_delta):raise RuntimeError('same-tick cross-zone source/tree drift; pre-soma staging not authorized')
        pre=self.prior[key];fresh=make_slot(pre,g,delta,array(tree.alpha),cid,self.seed)
        if not np.array_equal(fresh.base_margin,p.base_margin) or fresh.options!=p.options or not np.array_equal(fresh.candidate[i],p.candidate[i]) or not np.array_equal(fresh.sham[i],p.sham[i]):raise RuntimeError('same-tick causal plan stale')
        y=p.sham[i] if self.sham else p.candidate[i];out=torch.as_tensor(y.reshape(raw.shape).copy(),dtype=g.dtype,device=g.device);counts,m=Kernel(pre).counts(out);count=int(counts[0]);pc=p.sham_counts[i] if self.sham else p.candidate_counts[i]
        if count!=pc:raise RuntimeError('selected count changed')
        self.predictions[key]=m.detach().cpu().numpy().copy();yy=y.astype(float);xx=raw[0].astype(float)
        if abs(yy.sum()-xx.sum())>8e-6 or abs(np.linalg.norm(yy)-np.linalg.norm(xx))>2e-6:raise RuntimeError('local conservation violated')
        row.update(native_tree_before_redistribution=raw.tolist(),tree_conductance=out.detach().cpu().numpy().tolist(),redistribution_angle=p.angles[i],redistribution_delta_norm=float(np.linalg.norm(yy-xx)),chosen_index=i,base_count=p.base_count,predicted_count=pc)
        return out
