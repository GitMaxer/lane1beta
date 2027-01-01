"""Matched physical neutral tick source admission; native gate unchanged."""
import math,torch
from contextlib import contextmanager
from unittest.mock import patch
from native_flat_scope import require,pin
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.memory.dual_hippocampus import DualHippocampus
from relation_acquisition import Experiment
from live_dht_shadow import LiveDHTShadow
from receipt_serialization import equal
import panel as rp

@contextmanager
def observe(core,bridge):
    rows=[];old=DualHippocampus.verify
    def verify(owner,*args,**kw):
        if owner is not core.life.hippo:return old(owner,*args,**kw)
        t=owner.theta;before=dict(tick=core.chemistry.tick,hippo_tick=owner.tick_n,token_index=t._token_index,theta=float(t.current_theta()),retrieved=bool(t._retrieved_in_cycle),allowed=bool(t.retrieval_allowed()),resident=len(owner.episodic.vsa_dht.episodes_vsa),source=None if bridge.active is None else bridge.active.source_id)
        z=old(owner,*args,**kw)
        rows.append(dict(**before,theta_gate=z['theta_gate'],recalled=list(z['recalled_episode_ids']),ppr_status=z['ppr_status']))
        return z
    with patch.object(DualHippocampus,'verify',verify):yield rows

def dose_for_next_descent(theta):
    if theta.mode!='token' or int(theta.cycle_steps)!=theta.cycle_steps:return None
    n=int(theta.cycle_steps);start=theta._token_index
    for k in range(n):
        a=math.sin(2*math.pi*((start+k)%n)/n);b=math.sin(2*math.pi*((start+k+1)%n)/n)
        if a>0 and b<=0:
            # At least one positive tick after a prior retrieval resets native gate;
            # if already positive, original theta may retain false/true state, observed.
            return k
    return None

def run(core,bridge,lessons,original_eval=None):
    root=pin(core);state=core.export_runtime_state();require(data_sha256(state)==root,'exact phase probe root')
    panel={q.source_id:q for q in rp.source_panel()};truth=rp.teacher_inventory(rp.source_panel(),rp.observed_facts())
    train=tuple(l['sid']for l in lessons);held=tuple(s for s,q in panel.items()if q.split=='held_wrapper')
    sids=train[:4]+held[:2];theta=core.life.hippo.theta;dose=dose_for_next_descent(theta)
    require(dose is not None and 0<=dose<=16,'bounded actual token theta phase budget')
    ex=Experiment(core,bridge,panel,truth,{},lambda:None);results={}
    try:
        for name,n,event in (('stock',0,False),('neutral_control',dose,False),('neutral_token_clock',dose,True)):
            ex.restore(state,root);ex.readonly()
            before=core.chemistry.tick;zero=torch.zeros(core.life.n_input,dtype=torch.float32)
            shadow=LiveDHTShadow(core,bridge,cap=128)
            with observe(core,bridge)as observations,shadow.scope():
                for _ in range(n):core.life.tick(core,zero,token_event=event)
                warmup_ticks=core.chemistry.tick-before
                require(warmup_ticks==n,'matched physical neutral tick dose')
                evaluated=ex.evaluate(sids,max_tokens=3)
            stock_equal=all(equal(evaluated[s],original_eval[s])for s in sids)if name=='stock'and original_eval is not None else None
            results[name]=dict(neutral_ticks=warmup_ticks,token_event=event,stock_equal=stock_equal,correct=sum(z['correct']for z in evaluated.values()),evaluations=evaluated,actual_verify=observations,live_query_shadow=dict(rows=shadow.rows,empty=shadow.empty,extra=shadow.extra))
            ex.restore(state,root)
        if original_eval is not None:require(results['stock']['stock_equal'],'stock source behavior changed by instrumentation')
    finally:ex.restore(state,root)
    return dict(status='complete',source_panel=sids,dose=dose,arms=results,root_restored=pin(core)==root,no_gate_override=True)
