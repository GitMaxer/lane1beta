"""Retrospective local credit on actual ordered native presentations.
Distinct from one-window/multipass MESH: each record is a separate input
presentation. Eligibility is accumulated only after its physical receipt;
a later observed role contrast gates earlier local eligibility, never used
in the forward trajectory. The trace is an approximate local learning
signal, not exact recurrent gradient or a fabricated spike target.
"""
from __future__ import annotations
import numpy as np
from receptor import Receiver,DIM
from consolidation import metabolic_budget
from eligibility import truncated_delta
from pair_local import local_endpoint

def terminal_contrast(a,b):
 sa=np.asarray(a['spikes'])!=0;sb=np.asarray(b['spikes'])!=0;ma=np.asarray(a['margin'],float);mb=np.asarray(b['margin'],float);oa=np.asarray(a['open'],bool);ob=np.asarray(b['open'],bool)
 if not(sa.shape==sb.shape==ma.shape==mb.shape==oa.shape==ob.shape) or not np.isfinite(np.r_[ma,mb]).all():raise ValueError('terminal event ABI')
 # The two complete trajectories have common initial state and exogenous
 # random field; later states may differ causally. Only observe terminal
 # contrast, don't claim a same-state direct single-neuron effect.
 t=sa.astype(float)-sb.astype(float);good=oa&ob&((ma>=0)==sa)&((mb>=0)==sb)&((ma-mb)*t>0)
 return t*good

def trajectory_gradient(records,teacher,decay=.65,mode='ordered'):
    if not 0<=decay<=1 or mode not in ('ordered','last','reverse','uniform'):raise ValueError('trace policy')
    n=len(teacher);G=np.zeros((n,DIM));stats=dict(steps=0,eligible=0,nonzero=0,ages=[]);chem=[]
    if not len(records):return G,stats,chem
    # Every list position corresponds to a real ordered tick; missing zone
    # evidence is None and consumes chronological age, never imputed.
    seq=list(records)[::-1] if mode=='reverse' else list(records)
    if mode=='last':seq=[seq[-1]]
    for i,r in enumerate(seq):
        age=len(seq)-1-i
        if r is None:continue
        weight=1. if mode=='uniform' else decay**age
        if not weight:continue
        g,s=local_endpoint(r,teacher,np.zeros(n));G+=weight*g;stats['steps']+=1;stats['eligible']+=s['reachable'];stats['nonzero']+=s['nonzero'];stats['ages'].append(age)
        if s['nonzero']:chem.append(r['chemistry'])
    return G,stats,chem

def acquire_trajectory(paired_trajectories,memories,decay=.65,mode='ordered'):
    """paired_trajectories groups two contexts from the same initial phase.
    Each pair contains two sequences of post-event zone dictionaries.
    Sibling terminal witnesses only; contradicting terminal signs abstain.
    """
    if len(paired_trajectories)%2 or any(paired_trajectories[i]['phase']!=paired_trajectories[i+1]['phase'] for i in range(0,len(paired_trajectories),2)):raise ValueError('paired trajectory provenance')
    out=[];reports=[]
    for z,mem in enumerate(memories):
        n=mem.stable.n;G=np.zeros((n,DIM));stats=dict(terminal_events=0,conflict=0,credited_steps=0,eligible=0,nonzero=0);chem=[]
        for i in range(0,len(paired_trajectories),2):
            v=[]
            for p in paired_trajectories[i:i+2]:
                a,b=p['paths']
                if len(a)!=len(b) or not len(a):raise ValueError('matched path length')
                aa=[r.get(z) for r in a];bb=[r.get(z) for r in b]
                if aa[-1] is None or bb[-1] is None:v.append(None);continue
                t=terminal_contrast(aa[-1],bb[-1]);stats['terminal_events']+=int(np.count_nonzero(t));v.append((t,aa,bb))
            for j,e in enumerate(v):
                if e is None or v[1-j] is None:continue
                t,a,b=e;peer=v[1-j][0];conf=t*peer<0;stats['conflict']+=int(conf.sum());teacher=np.where(conf,0.,.5*peer)
                for path,sign in ((a,1.),(b,-1.)):
                    g,s,c=trajectory_gradient(path,sign*teacher,decay,mode);G+=g;chem.extend(c);stats['credited_steps']+=s['steps'];stats['eligible']+=s['eligible'];stats['nonzero']+=s['nonzero']
        ready=float(np.mean(chem)) if chem else 0.;budget=metabolic_budget(ready)
        if budget['rank']:d,s=truncated_delta(G,mem.witness.basis.T,ready,rank=min(2,budget['rank']),cap=.4)
        else:d,s=Receiver.zero(n),dict(protected_rank=mem.witness.rank,update_norm=0.,delta_rank=0,protected_error=0.)
        out.append(d);reports.append(dict(zone=z,readiness=ready,gradient_norm=float(np.linalg.norm(G)),mode=mode,decay=decay,**stats,**s))
    return out,reports
