"""Contradiction-driven latent subcharts from repeated actual episode signatures.
Exact signature grouping is a small synthetic hypothesis, not a general mixture
learner. Distinct outcomes for shared probes, two independent episodes per group,
and exact observed scope are required. No hidden true context ID enters learner.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict,Counter
from episode_lease import *
from context_relations import ScopedModels,ScopedStep
from run_wave4 import SHIFT,SWAP,BACK,TRAIN,world
from run_experiment import make
import numpy as np,itertools,random

@dataclass(frozen=True)
class ObservedTrainingEpisode:
    journal:EpisodeJournal
    probes:tuple[Receipt,...]
    lessons:tuple[Receipt,...]
    sensory:tuple[Receipt,...]

def signature(rows,keys):
    if len(rows)!=len(keys):return None
    if tuple((r.fact.payload[0],r.fact.payload[1])for r in rows)!=keys:return None
    return tuple(r.fact.payload[2]for r in rows)

class SplitKnowledge:
    def __init__(self,episodes,keys):
        self.keys=keys;groups=defaultdict(list);used=set()
        for ep in episodes:
            j=ep.journal;r=ep.probes+ep.lessons
            if type(ep)is not ObservedTrainingEpisode or j.current_boundary is None or j.closed or j.switch is not None or not r or len(r)!=len(j.segment)or any(a is not b for a,b in zip(r,j.segment)):
                raise ValueError('episode scope/key mismatch')
            if j.current_boundary.fact.kind!='begin'or id(j.source)in used or len(ep.sensory)!=len(j.sensor_rows)or any(a is not b for a,b in zip(ep.sensory,j.sensor_rows)):raise ValueError('independent source episode required')
            used.add(id(j.source));sig=signature(ep.probes,keys)
            if sig is None:raise ValueError('actual sentinel keys')
            groups[sig].append(ep)
        # Shared exact probe keys with contradictory actual outputs and at
        # least two independent source episodes in each subgroup.
        self.admitted=len(groups)>=2 and all(len(g)>=2 for g in groups.values())
        self.signatures={};self.models={};self.pooled={}
        raw={};steps=[];pool=defaultdict(list);pooled_steps=[]
        for i,(sig,g)in enumerate(sorted(groups.items())):
            c=f'subchart-{i}';self.signatures[sig]=c;vals=defaultdict(list)
            for ep in g:
                for receipt in ep.sensory:
                    u,v=receipt.fact.payload;vals[u].append(v);pool[u].append(v)
                for r in ep.lessons:
                    u,cue,y=r.fact.payload;steps.append(ScopedStep(c,cue,u,y));pooled_steps.append(ScopedStep('pooled',cue,u,y))
            raw[c]={u:tuple(v)for u,v in vals.items()}
        for a in ('local_chart','dense','graph'):
            self.pooled[a]=ScopedModels({'pooled':{u:tuple(v)for u,v in pool.items()}},pooled_steps,(),a)
            if self.admitted:self.models[a]=ScopedModels(raw,steps,(),a)
    def answer(self,j,q,handles,uid,cue,arm,pooled=False):
        try:
            req=j.authorize(q,handles)
        except ValueError:return None,'invalid_episode_scope'
        if q.fact.payload[0]!=(uid,*cue):return None,'query_identity_mismatch'
        if any(w.before==uid for w in req.observed_witnesses):return None,'target_start_in_witness'
        if pooled:m=self.pooled[arm];c='pooled'
        else:
            sig=signature(handles,self.keys)
            if sig is None or sig not in self.signatures or not self.admitted:return None,'unknown_probe_signature'
            m=self.models[arm];c=self.signatures[sig]
        if uid not in m.contexts[c]or cue not in m.cues[c]:return None,'unavailable'
        return m.models[c].step(uid,cue)

def evaluate_split(seed):
    old,*_=make(seed);uids=tuple(sorted(old.by_id));rng=np.random.default_rng(seed+615);r=random.Random(seed+895)
    maps=[];invs=[];sensor_bases=[]
    for c in range(3):
        roster=list(uids);r.shuffle(roster);m=dict(zip(roster,itertools.product(range(4),repeat=2)));maps.append(m);invs.append({v:u for u,v in m.items()});basis,_=np.linalg.qr(rng.normal(size=(16,8)));sensor_bases.append(basis)
    keys=((uids[0],SHIFT),(uids[1],SWAP))
    def y(c,u,cue):return invs[c][world(maps[c][u],cue)]
    # Adversarial unseen world with identical actual probe surface and endpoints
    # but a different mapping elsewhere: reserve probe starts and endpoints,
    # then swap first two remaining stable identities, no outcome tuning.
    preserved={u for u,_ in keys}|{y(0,u,cue)for u,cue in keys}
    x,z=[u for u in uids if u not in preserved][:2];m=dict(maps[0]);m[x],m[z]=m[z],m[x];maps.append(m);invs.append({v:u for u,v in m.items()});sensor_bases.append(sensor_bases[0])
    def produce_train(c):
        s=PhysicalSource();j=EpisodeJournal(s);j.append(s.observe('begin',1,((0.,0.),)));tick=2
        def emit(u,cue):
            nonlocal tick
            r=s.observe('relation',tick,(u,cue,y(c,u,cue)));j.append(r);tick+=1;return r
        probes=tuple(emit(u,cue)for u,cue in keys)
        lessons=tuple(emit(invs[c][x],cue)for cue in (SHIFT,SWAP,BACK)for x in TRAIN)
        sensory=tuple((u,tuple(float(v)for v in sensor_bases[c][:,a]+sensor_bases[c][:,4+b]+rng.normal(0,.12,16)))for u,(a,b)in maps[c].items()for _ in range(4))
        observed_sensory=[]
        for payload in sensory:
            rec=s.observe('sensor',tick,payload);j.append(rec);tick+=1;observed_sensory.append(rec)
        return ObservedTrainingEpisode(j,probes,lessons,tuple(observed_sensory))
    ep=tuple(produce_train(c)for c in (0,1,0,1))
    model=SplitKnowledge(ep,keys);out=defaultdict(Counter)
    for c in range(4):
        for x in sorted(set(invs[c])-set(TRAIN)):
            u=invs[c][x]
            if u in {k[0]for k in keys}:continue
            for cue in (SHIFT,SWAP,BACK):
                for have in (True,False):
                    s=PhysicalSource();j=EpisodeJournal(s);j.append(s.observe('begin',1,((0.,0.),)));handles=[]
                    if have:
                        for tick,(xk,ck)in enumerate(keys,2):
                            q=s.observe('relation',tick,(xk,ck,y(c,xk,ck)));j.append(q);handles.append(q)
                    q=s.observe('query',100,((u,*cue),(0.,0.),()));j.append(q)
                    name=('unknown_collision_context'if c==3 else 'unknown_context')if c>=2 else 'supported_context'
                    for arm in ('local_chart','dense','graph'):
                        for pooled in (False,True):
                            v,st=model.answer(j,q,tuple(handles),u,cue,arm,pooled)
                            label='refused'if v is None else ('unsupported_answer'if c>=2 or not have else ('correct'if v==y(c,u,cue)else 'wrong'))
                            out[f'{name}_{have}_{arm}_pooled{pooled}'][label]+=1
    return {'seed':seed,'admitted':model.admitted,'distinct_signatures':len(model.signatures),'training_episodes':len(ep),'results':{k:dict(v)for k,v in out.items()}}
