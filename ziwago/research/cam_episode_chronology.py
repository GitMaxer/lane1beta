"""Experimental native query-address chronology for an explicitly declared trajectory.

No chronology is inferred from arbitrary curriculum order or old storage.
Only actual current query address observations and subsequent native terminal
stores in an exact owned disposable TRAIN manifest receive a stamp.
"""
from __future__ import annotations
from contextlib import contextmanager
from contextvars import ContextVar
import torch

_SCOPE=ContextVar('cam_episode_chronology',default=None)


@contextmanager
def episode_chronology_trial(core,*,train_pairs,declarations,training_sha256,anchor_sha256,source_sha256,disposable=False):
    from .cam_train_transport import _SCOPE as transport_scope
    from .cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    t=transport_scope.get()
    if (disposable is not True or _SCOPE.get() is not None or t is None or t['core'] is not core
        or t['manifest']!=training_sha256 or t['pair_digest']!=data_sha256([p.__dict__ for p in train_pairs])
        or getattr(core,'_evaluation_depth',0) or core.life.training_active or _identity(core)!=anchor_sha256
        or runtime_source_sha256()!=source_sha256 or not 1<=len(train_pairs)<=128
        or any(p.split!='train' or p.is_continuation or not p.is_final for p in train_pairs)
        or type(declarations) is not tuple or len(declarations)!=len(train_pairs)):
        raise ValueError('Explicit exact disposable native trajectory manifest required')
    last={}
    for d in declarations:
        if type(d) is not tuple or len(d)!=2 or not isinstance(d[0],str) or not d[0] or type(d[1]) is not int or d[1]!=last.get(d[0],-1)+1:
            raise ValueError('Declare one consecutive step per actual trajectory; no inferred chronology')
        last[d[0]]=d[1]
    # The source records a caller-attested exact sequence in this experiment;
    # anchor prevents repeated waves being conflated into a single lineage.
    digest=data_sha256(dict(pairs=[p.__dict__ for p in train_pairs],declarations=declarations,anchor=anchor_sha256))
    s=dict(core=core,t=t,declarations=declarations,digest=digest,last={},rows=[],pending=None,seen=0)
    token=_SCOPE.set(s)
    try:
        yield s['rows']
        if s['seen']!=len(declarations) or s['pending'] is not None or runtime_source_sha256()!=source_sha256:
            raise RuntimeError('Incomplete owned native episode chronology ledger')
    finally:_SCOPE.reset(token)


def observe_query_address_if_scoped(core,pair_index,query,address_state):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return
    from ziwago.organism.trainer_handoff import data_sha256
    t=s['t'];tick=int(core.chemistry.tick)
    if (not core.life.training_active or getattr(core,'_evaluation_depth',0) or s['pending'] is not None
        or not t['admitted'] or pair_index!=s['seen'] or len(t['rows'])!=pair_index+1
        or t['rows'][-1]['tick_after']!=tick or t['rows'][-1]['actual_query_sha256']!=data_sha256(query)
        or getattr(core.moe_cortex,'global_clock_tick',None)!=tick or address_state is None):
        raise RuntimeError('Missing actual current native query-address observation')
    hippo=getattr(core.life._last_hippo,'hippo',None)
    for k in ('ec','dg','ca3'):
        x=address_state.get(k);actual=getattr(hippo,k,None)
        if not isinstance(x,torch.Tensor) or not isinstance(actual,torch.Tensor) or not torch.equal(x,actual.detach().float()):
            raise RuntimeError('Query address is not actual observed native state')
    lineage,step=s['declarations'][pair_index];prior=s['last'].get(lineage)
    if (step==0 and prior is not None) or (step>0 and (prior is None or prior>=tick)):
        raise RuntimeError('Native declared trajectory lacks chronological predecessor observation')
    chron=dict(source_sha256=s['digest'],trajectory_id=lineage,step=step,tick=tick,previous_tick=prior)
    s['last'][lineage]=tick;s['seen']+=1
    s['pending']=dict(pair_index=pair_index,chronology=chron,query_sha256=data_sha256(query),
        address_sha256=data_sha256([address_state[k] for k in ('ec','dg','ca3')]))


def chronology_for_store_if_scoped(core,payload,ec,dg,ca3,frames):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return None
    from ziwago.organism.trainer_handoff import data_sha256
    r=s['pending'];ticks=[f.tick_id for f in frames]
    if (r is None or not core.life.training_active or getattr(core,'_evaluation_depth',0) or payload is None
        or r['query_sha256']!=data_sha256(payload['query'])
        or r['address_sha256']!=data_sha256([ec,dg,ca3]) or not ticks
        or ticks[-1]!=int(core.chemistry.tick) or ticks[0]<=r['chronology']['tick']):
        raise RuntimeError('Terminal native store does not own observed query address')
    r.update(terminal_tick=ticks[-1],terminal_frames=ticks,episode_key=payload['key'])
    return dict(r['chronology'])


def finish_chronology_store_if_scoped(core,stored):
    s=_SCOPE.get()
    if s is None or s['core'] is not core:return
    from ziwago.memory.hippocampus import _episode_chronology
    r=s['pending']
    if r is None or 'terminal_tick' not in r or type(stored) is not bool:raise RuntimeError('Missing native terminal store receipt')
    if stored:
        ep=core.life.hippo.episodic.episodes
        if sum(_episode_chronology(x)==r['chronology'] for x in ep)!=1:raise RuntimeError('Chronology missing from actual resident store')
    r['stored']=stored;s['rows'].append(r);s['pending']=None
