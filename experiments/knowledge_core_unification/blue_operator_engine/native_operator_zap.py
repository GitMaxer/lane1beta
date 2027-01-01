"""Experimental native recurrent ZAP residual selection, fixed algebra plan.

All arms share source-CAL page weights, immutable h, source ZAP and fixed
global CAL-chosen operator plan. Exactly K=3 active pages; optional one-page
replacement preserves the same g weight vector. Physical feedback is observed
after actual native token window, never a lexical target at selection.
Training feedback delayed until observed teacher EOS: 0.5 actual token
success + 0.5 strict observed teacher-forced sequence success; no invented
reward if sequence incomplete. This is correlated sequence eligibility
heuristic, not independent causal credit for each selected page.
"""
from __future__ import annotations
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import argparse,math
import numpy as np
from .selector import Plan,OperatorSelector
from .native_operator_bank import build,NativeBankProvider,K
from .native_operator import run
from ..blue_wave17_hypergraph.native_candidate import req

ARMS=('zap_source_static','zap_phase_only','zap_recurrent','zap_recurrent_sham')
SEEDS=(12209,12217)
ACTIONS=('keep',)+tuple(f'page{i}'for i in range(8))

def options(idx):
    a=tuple(int(i)for i in idx)
    req(len(a)==K and len(set(a))==K and all(0<=i<8 for i in a),'invalid source ZAP selection')
    return ('keep',)+tuple(f'page{i}'for i in range(8)if i not in a)

def replace_one(idx,g,action):
    idx=np.asarray(idx).copy();g=np.asarray(g,dtype=float).copy()
    req(action in options(idx),'ZAP action outside actual affordable page menu')
    if action!='keep':idx[-1]=int(action[4:])
    req(len(set(idx.tolist()))==K,'ZAP replacement changed K')
    return idx,g

class NativeZAPProvider(NativeBankProvider):
    def __init__(self,*args,eos_id,algebra_selector,**kw):
        super().__init__(*args,**kw);self.eos_id=int(eos_id);self.algebra_selector=algebra_selector
        self.nbytes+=algebra_selector.nbytes
        self.tickets=[];self.current_ticket=None;self.previous_physical=None;self.sequence_feedback=[]
    @property
    def mode(self):
        return 'fixed' if self.arm=='zap_source_static' else 'sham' if self.arm=='zap_recurrent_sham' else 'adaptive'
    @property
    def recurrence_enabled(self):return self.arm in ('zap_recurrent','zap_recurrent_sham')
    def _drop_pending(self):
        # Called at a genuine new query/before held, never in the middle of
        # complete observed teacher sequence. Abandon incomplete observations.
        for t in self.tickets:
            self.selector.abandon(t['choice']);self.abandoned+=1
        self.tickets=[];self.current_ticket=None;self.pending=None;self.last_outcome=None
    def start_query(self):
        self._drop_pending();self.previous_physical=None
    def begin_eval(self):
        self.start_query();super().begin_eval()
    def physical_context(self,pos):
        if pos==0:req(self.previous_physical is None,'prior physical state leaked across query')
        if self.previous_physical is not None:req(self.previous_physical['position']==pos-1,'future/stale physical feedback')
        if not self.recurrence_enabled or self.previous_physical is None:
            return (float(pos==0),0.,0.,0.,0.,0.)
        x=self.previous_physical
        return (float(pos==0),1.,float(x['eventful']),x['feature_norm']/(1.+x['feature_norm']),
                min(1.,math.log1p(x['mesh_winners'])/math.log(257.)),
                min(1.,math.log1p(x['zonal_spikes'])/math.log(1025.)))
    def read(self,frame,atp,ado,pos):
        reader=self.readers[self.fixed]
        idx,g=reader.gate.route(frame,K,energy=atp,ado=ado)
        allowed=options(idx);context=self.physical_context(pos)
        choice=self.selector.choose(frame.h,context=context,atp=max(0.,atp),ado=max(0.,ado),history=self.history,
            budget=1.,allowed_plans=allowed,explore=self.training,mode=self.mode,
            fixed='keep'if self.mode=='fixed'else None)
        newidx,newg=replace_one(idx,g,choice.name)
        req(np.array_equal(newg,g),'ZAP changed weight budget')
        res,_,_,cost=reader.read_selected(frame,newidx,newg)
        if self.training:
            req(self.current_ticket is None,'unobserved previous physical token')
            ticket=dict(choice=choice,cost=cost.counted,position=int(pos),observed=None)
            self.tickets.append(ticket);self.current_ticket=ticket
        return res,dict(pages=newidx.tolist(),g=newg.tolist(),plan=self.fixed,operator_bytes=self.nbytes,
            zap_action=choice.name,source_pages=idx.tolist(),source_g=g.tolist(),eligible_actions=list(allowed),
            selector_expected=choice.expected_success,selector_uncertainty=choice.uncertainty,
            observed_history=self.history,physical_context=list(context),previous_physical=self.previous_physical,
            operator_cost=asdict(cost),recurrence_enabled=self.recurrence_enabled)
    def finish_physical(self,*,eventful,feature_norm,mesh_winners,zonal_spikes,position):
        if not np.isfinite(feature_norm) or feature_norm<0 or min(mesh_winners,zonal_spikes,position)<0:
            raise ValueError('invalid observed native physical state')
        # Transient recurrence is reset at query boundary, not a held learner update.
        self.previous_physical=dict(eventful=bool(eventful),feature_norm=float(feature_norm),
            mesh_winners=int(mesh_winners),zonal_spikes=int(zonal_spikes),position=int(position))
    def finish(self,scores,eventful):
        if self.training and self.current_ticket is not None:
            self.current_ticket['observed']=(int(scores.argmax()),bool(eventful))
    def observe(self,target,native_result=None):
        if not self.training or self.current_ticket is None:return
        t=self.current_ticket;self.current_ticket=None
        if t['observed']is None:
            self._drop_pending();return
        won,event=t['observed'];actual=(native_result or {}).get('predicted_before_update')
        if actual is not None:req(int(actual)==won,'native ZAP feedback not actual forward')
        t.update(token_success=bool(event and won==target),physical_event=event,
                 native_winner_agrees=(int(actual)==won)if actual is not None else None)
        if target==self.eos_id:
            if not self.tickets or any('token_success'not in x for x in self.tickets):
                self._drop_pending();return
            strict=float(all(x['token_success']for x in self.tickets))
            for x in self.tickets:
                reward=.5*float(x['token_success'])+.5*strict
                self.selector.observe(x['choice'],success=reward,realized_cost=x['cost'])
                self.feedback.append(dict(plan=self.fixed,zap_action=x['choice'].name,success=reward,
                    token_success=x['token_success'],sequence_success=strict,position=x['position'],
                    physical_event=x['physical_event'],native_winner_agrees=x['native_winner_agrees'],realized_work=x['cost']))
            self.sequence_feedback.append(dict(success=strict,n_tokens=len(self.tickets)))
            self.history=.95*self.history+.05*strict
            self.tickets=[]
    def report(self):
        req(not self.tickets and self.current_ticket is None,'unresolved ZAP sequence receipt')
        if self.held_start is not None:req(self.held_start==self.selector.summary(),'held ZAP learner mutation')
        if hasattr(self,'held_pin'):req(self.held_pin==self._selector_pin(),'held ZAP numeric mutation')
        return dict(cal_metrics=self.cal_metrics,chosen_fixed=self.fixed,selector=self.selector.summary(),
            selector_frozen_during_held=True,selector_pin=getattr(self,'held_pin',None),source_banks_bytes=sum(r.nbytes for r in self.readers.values()),
            shared_operator_bytes=self.kernel.static_bytes,installed_total_bytes=self.nbytes,installed_algebra_selector_bytes=self.algebra_selector.nbytes,
            feedback=self.feedback,sequence_feedback=self.sequence_feedback,feedback_scope='delayed_blended_token_and_strict_sequence',
            abandoned=self.abandoned,final_history=self.history,recurrence_enabled=self.recurrence_enabled,
            zap_contract='one page max replacement, K and g weights unchanged, source h/page weights frozen')

def make_zap_provider(stage,arm,seed,geo,rows,fr,previous,eos_id):
    from types import SimpleNamespace
    prior=None if previous is None else SimpleNamespace(selector=previous.algebra_selector,fixed=previous.fixed,history=previous.history)
    base=build(stage,'strong_fixed',seed,geo,rows,fr,prior,eos_id=eos_id)
    if previous is None:
        selector=OperatorSelector([Plan(p,1.) for p in ACTIONS],input_dim=64,context_dim=6,
            seed=seed+490,sketch_dim=16,exploration=.65,cost_weight=0.,max_pending=32)
    else:selector=previous.selector
    return NativeZAPProvider(base.readers,base.cal_metrics,selector,arm,base.fixed,base.kernel,previous,
            eos_id=eos_id,algebra_selector=base.selector)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    req(a.seed in SEEDS,'predeclared fresh recurrent ZAP owner seed')
    run(a.seed,a.assets,a.out,arms=ARMS,a_waves=3,provider_factory=make_zap_provider,
        experiment_metadata=dict(kind='native_ZAP_one_page_residual',seeds=SEEDS,scope='fixed algebra, source CAL baseline, same K/g, actual previous feature state ablation'))
