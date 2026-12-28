"""Experimental native SWR scheduling over attested resident chronology.

No missing transition is reconstructed. The unchanged native sequence update
and sleep gate execute; policy changes only the seed distribution and its
window. Utility is observed resident transition prediction error, not proved
future learning gain. No physical Life tick or ATP cost is fabricated.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import math
import torch

_ACTIVE=ContextVar('cam_chronological_replay',default=None)


@dataclass(frozen=True)
class ReplayPolicy:
    mode:str='chronological'
    coverage_strength:float=1.
    utility_floor:float=.25
    def __post_init__(self):
        if (self.mode not in ('chronological','balanced','utility') or type(self.coverage_strength) not in (int,float)
            or not math.isfinite(self.coverage_strength) or not 0<=self.coverage_strength<=4
            or type(self.utility_floor) not in (int,float) or not math.isfinite(self.utility_floor) or not 0<self.utility_floor<=1):
            raise ValueError('Bounded native SWR policy')


def resident_chains(records):
    from ziwago.memory.hippocampus import _chronology_key,_chronology_conflicts,_provenance_adjacent
    counts=Counter(_chronology_key(c) for c in records if c is not None)
    conflicts=_chronology_conflicts(records)
    unique={_chronology_key(c):i for i,c in enumerate(records) if c is not None and counts[_chronology_key(c)]==1}
    nxt={};prev={}
    for key,i in unique.items():
        j=unique.get((*key[:2],key[2]+1))
        if j is not None and _provenance_adjacent(records[i],records[j],1,counts,conflicts):
            nxt[i]=j;prev[j]=i
    components={}
    for i in range(len(records)):
        if i in prev:continue
        chain=[i]
        while chain[-1] in nxt:chain.append(nxt[chain[-1]])
        chain=tuple(chain)
        components.update({idx:(chain,pos) for pos,idx in enumerate(chain)})
    if len(components)!=len(records):raise RuntimeError('Invalid native chronology components')
    return components


def chronological_windows(records,errs,k,direction):
    from ziwago.memory.hippocampus import _swr_window,_chronology_key,_chronology_conflicts,_provenance_adjacent
    if type(k) is not int or not 0<=k<=min(len(records),64) or direction not in ('auto','forward','reverse'):
        raise ValueError('Bounded validated native replay window')
    count=Counter(_chronology_key(c) for c in records if c is not None);conflicts=_chronology_conflicts(records)
    components=resident_chains(records);out=[]
    for i in range(len(records)):
        chain,pos=components[i];kk=min(k,len(chain))
        chosen=direction
        if direction=='auto':chosen='reverse' if pos>=kk-1 and float(errs[i])>1.25*float(errs.mean()) else 'forward'
        step,positions=_swr_window(pos,kk,len(chain),chosen,errs);idx=[chain[j] for j in positions]
        if len(set(idx))!=len(idx) or any(not _provenance_adjacent(records[a],records[b],step,count,conflicts) for a,b in zip(idx,idx[1:])):
            raise RuntimeError('Replay selected unattested transition')
        out.append((step,idx))
    return out


@contextmanager
def chronological_replay_trial(owner,policy,*,disposable=False):
    from ziwago.memory.hippocampus import Hippocampus
    from ziwago.organism.trainer_handoff import data_sha256
    if (type(policy) is not ReplayPolicy or type(owner) is not Hippocampus or disposable is not True
        or _ACTIVE.get() is not None or not 1<=len(owner.episodes)<=256 or owner.w_ca3_seq.device.type!='cpu'):
        raise ValueError('Exact bounded disposable native replay scope required')
    rows=[];state=dict(owner=owner,policy=policy,bank=data_sha256(owner.episodes),visits=[0]*len(owner.episodes),rows=rows)
    token=_ACTIVE.set(state)
    try:yield rows
    finally:
        _ACTIVE.reset(token)
        if data_sha256(owner.episodes)!=state['bank']:raise RuntimeError('Replay episode bank changed during scoped trial')


def replay_selection_if_scoped(owner,probs,errs,k,direction,learn,transition_policy):
    """Return policy-specific probabilities/window list; native makes RNG draw."""
    s=_ACTIVE.get()
    if s is None or s['owner'] is not owner:return None
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.memory.hippocampus import _episode_chronology
    if learn is not True or transition_policy!='provenance_only' or data_sha256(owner.episodes)!=s['bank']:
        raise RuntimeError('Replay treatment requires exact unchanged bank and native provenance-only writing')
    records=[_episode_chronology(e) for e in owner.episodes];windows=chronological_windows(records,errs,k,direction)
    p=s['policy'];coverage=[];need=[];cache={}
    for step,ids in windows:
        coverage.append(sum(s['visits'][i] for i in ids)/max(1,len(ids)))
        if p.mode!='utility':need.append(None);continue
        ds=[]
        for a,b in zip(ids,ids[1:]):
            earlier,later=(a,b) if step==1 else (b,a)
            key=(earlier,later)
            if key not in cache:
                x=owner._episode_population(owner.episodes[earlier][2],'CA3',owner.cfg.n_ca3).mean(0)
                y=owner._episode_population(owner.episodes[later][2],'CA3',owner.cfg.n_ca3).mean(0)
                pred=owner.ca3_predict_next(x)
                cache[key]=float(((pred>0)!=(y>0)).float().mean())
            ds.append(cache[key])
        need.append(sum(ds)/len(ds) if ds else 0.)
    weights=probs.clone()
    if p.mode in ('balanced','utility'):
        weights=weights/(1+p.coverage_strength*torch.tensor(coverage,dtype=weights.dtype))
        if p.mode=='utility':weights=weights*(p.utility_floor+(1-p.utility_floor)*torch.tensor(need,dtype=weights.dtype))
        if not bool(torch.isfinite(weights).all()) or float(weights.sum())<=0:raise ValueError('Invalid bounded replay priority')
        weights=weights/weights.sum()
    return weights,windows,coverage,need


def replay_window_if_scoped(owner,selection,seed,probs):
    s=_ACTIVE.get()
    if selection is None:return None
    if s is None or s['owner'] is not owner:raise RuntimeError('Lost exact replay scope')
    weights,windows,coverage,need=selection;step,ids=windows[seed];prior=[s['visits'][i] for i in ids]
    for i in ids:s['visits'][i]+=1
    s['rows'].append(dict(mode=s['policy'].mode,seed=seed,step_dir=step,indices=list(ids),visits_before=prior,
        native_probability=probs.tolist(),selected_probability=weights.tolist(),coverage=coverage,observed_need=need,
        event_count=len(ids),attested_edges=max(0,len(ids)-1),native_rng_draws=1))
    return step,ids
