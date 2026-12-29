#!/usr/bin/env python3
"""V669: actual same-lesson no-projector-write and signed EOS local cone."""
from __future__ import annotations
import argparse,contextlib,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
from ziwago.cortex import spiking_language as sl
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.native_source_reorder_canary_v665 import run
from tools.probes.native_full_vocab_retention import digest
from tools.probes.deep_research.native_eos_cone import cone_project
from tools.probes.deep_research.native_source_state_admission import source_state_admission
from tools.probes.deep_research.native_teacher_feature_archive import load_teacher_features

@contextlib.contextmanager
def scoped_credit(loop,eos_id,features,targets,mode):
    if mode not in ('stock','no_projector_write','cone','scaled_stock','cone_paired'):raise ValueError('unknown arm')
    if loop.projector_optimizer!='sgd' or loop.projector_weight_decay!=0.:raise ValueError('requires native SGD/no decay')
    ids=tuple(loop.token_ids);eos=loop.token_to_col[eos_id]
    fixed=[(x if int(y)==eos_id else -x).detach().clone() for x,y in zip(features,targets,strict=True)]
    seen=[];rows=[];active=None
    guard=None;radius=None
    if mode=='cone_paired':
        from tools.probes.deep_research.native_coupled_margin_guard import CoupledMarginGuard
        guard=CoupledMarginGuard(loop.w_projector,features,torch.tensor([loop.token_to_col[int(t)] for t in targets]),eos)
        radius=loop.w_projector.detach().double().norm(dim=0)*1.25
    old_learn=sl.SpikingLanguageLoop.learn;old_update=sl._update_projector
    def learn(owner,out,target_token,token_ids=None,task_modulation=1.,modulators=None):
        nonlocal active
        if owner is not loop or active is not None:raise RuntimeError('foreign or nested teacher credit')
        pending=sl._PREDICTIONS.get(owner)
        if pending is None or pending[0] is not out or tuple(owner.token_ids)!=ids:raise RuntimeError('missing native pending prediction')
        active=dict(target=int(target_token),ticks=[f.tick_id for f in out.zone_event_frames],scores=pending[2].detach().clone(),calls=0)
        try:
            result=old_learn(owner,out,target_token,token_ids,task_modulation,modulators)
            expected=int(bool(result.get('updated')) and mode!='no_projector_write')
            if active['calls']!=expected:raise RuntimeError('credit/projector call count mismatch')
            if mode=='no_projector_write' and float(result.get('readout_applied_delta_norm',0.))!=0.:raise RuntimeError('unexpected sham write')
            rows.append(dict(target=active['target'],ticks=active['ticks'],native_updated=bool(result.get('updated')),native_status=result.get('loss_status'),calls=active['calls'],local=active.get('local'),native_receipt=result))
            return result
        finally:active=None
    @torch.no_grad()
    def update(weights,features,error,gain,**kwargs):
        if active is None or active['calls'] or weights is not loop.w_projector or tuple(loop.token_ids)!=ids:raise RuntimeError('unbound projector operation')
        if kwargs.get('optimizer','sgd')!='sgd' or kwargs.get('weight_decay',0.)!=0.:raise RuntimeError('unsupported local optimizer')
        x=features.to(weights).detach();expected=x@weights
        if not torch.allclose(expected,active['scores'].to(expected),rtol=2e-6,atol=2e-6):raise RuntimeError('local native scores changed')
        active['calls']+=1
        old=weights[:,eos].clone()
        if mode=='cone_paired':
            tentative=old.clone();tentative.add_(x*error[eos].to(x),alpha=gain)
            proposed=tentative-old;requested=applied=0.
        else:
            requested,applied=old_update(weights,features,error,gain,**kwargs)
            proposed=weights[:,eos]-old
        # All previous actual training roles plus this operation; no reserve rows.
        signed=x if active['target']==eos_id else -x
        normals=torch.stack(fixed+seen+[signed.detach().clone()]).to(x)
        cone,cert=cone_project(proposed,normals)
        actual=proposed
        pair_detail=None
        if mode in ('cone','cone_paired'):actual=cone
        elif mode=='scaled_stock':actual=proposed*(float(cone.norm())/max(float(proposed.norm()),1e-30))
        if mode=='cone_paired':
            from tools.probes.deep_research.native_content_pair_budget import pair_proposal
            target=loop.token_to_col[active['target']]
            proposals,details=pair_proposal(x,expected,error,gain,target,eos)
            if bool(cone.norm()>0):proposals[eos]=cone.double()
            if proposals:
                rec=guard.apply(weights,proposals,{c:float(radius[c]) for c in proposals})
                requested=rec['requested_delta_norm'];applied=rec['actual_delta_norm']
            else:rec=dict(columns=[],requested_columns=[],scale=0.,content_shortfall=0.,role_shortfall=0.,actual_delta_norm=0.,requested_delta_norm=0.)
            actual=weights[:,eos]-old
            normalized=normals.double()/normals.double().norm(dim=1,keepdim=True)
            if float((normalized@actual.double()).min())< -2e-7 or float(actual.double().norm())>float(proposed.double().norm())+2e-7:
                raise RuntimeError('paired guard violated rounded EOS cone')
            after=x@weights;other=after.clone();other[target]=-torch.inf
            if target!=eos:other[eos]=-torch.inf
            pair_detail=dict(details,guard=rec,post_target_margin=float(after[target]-other.max()),post_role_margin=(float(after[target]-after[eos]) if target!=eos else float(after[target]-other.max())))
        if mode in ('cone','scaled_stock'):
            weights[:,eos].copy_(old+actual);actual=weights[:,eos]-old
            normalized=normals.double()/normals.double().norm(dim=1,keepdim=True)
            # Float32 rounding must not turn a certified direction into an adverse write.
            if mode=='cone' and (float((normalized@actual.double()).min()) < -2e-7 or float(actual.double().norm())>float(proposed.double().norm())+2e-7):
                weights[:,eos].copy_(old);actual=weights[:,eos]-old;cert['rounded_held']=True
            applied=(max(0.,applied**2-float(proposed.double().square().sum())+float(actual.double().square().sum())))**.5
        # Keep actual per-operation vectors small and independently verifiable.
        active['local']=dict(feature=x.cpu().tolist(),feature_sha256=data_sha256(x),gain=float(gain),target=active['target'],
              proposed_eos_delta=proposed.cpu().tolist(),applied_eos_delta=actual.cpu().tolist(),cone=cert,normals=len(normals),
              signed_min=float((normals.double()@actual.double()).min()),
              actual_eos_norm=float(actual.double().norm()),stock_eos_norm=float(proposed.double().norm()),
              matched_norm_target=float(cone.double().norm()),constraint_min_normalized=float(((normals.double()/normals.double().norm(dim=1,keepdim=True))@actual.double()).min()),
              non_eos_uses_stock=mode!='cone_paired')
        if pair_detail is not None:active['local']['paired_content']=pair_detail
        seen.append(signed.detach().clone())
        return requested,applied
    sl.SpikingLanguageLoop.learn=learn;sl._update_projector=update
    try:
        yield rows
        if guard is not None:guard.check(loop.w_projector)
    finally:sl.SpikingLanguageLoop.learn=old_learn;sl._update_projector=old_update


def compare(*,core,initial,candidate,train,pairs,capture,behavior,learn,pins,state,save,out):
    pre=state['capture']['pre'];archive=pre['archive'];X,Y=load_teacher_features(out.parent/archive['file'],archive,pre['receipts'],expected_anchor_sha256=pre['pins']['weights']['projector'],expected_archive_sha256=archive['sha256'])
    if not len(Y) or len(Y)!=state['pre_positive_positions']:raise RuntimeError('unexpected source gate inventory')
    pre_pin=state['behavior']['pre']['pins'];post_pin=state['behavior']['candidate']['pins'];snapshot_hashes=[data_sha256(s) for s in (initial,candidate)]
    loop=core.spiking_language_loop;old_eos=initial['spiking_language_loop']['w_projector'][:,loop.token_to_col[core.eos_token_id]].clone()
    state['lesson_comparison']=dict(training_only=True,arms={},source_feature_archive=archive,baseline_snapshot_sha256=snapshot_hashes[0],stock_snapshot_sha256=snapshot_hashes[1],policy='signed_cone_K_train_and_cumulative_actual_U_roles',release_permitted=False);save()
    try:
        for mode in ('stock','no_projector_write','cone','scaled_stock'):
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if pins()!=pre_pin or data_sha256(initial)!=snapshot_hashes[0]:raise RuntimeError('root drift')
            loop=core.spiking_language_loop;loop.projector_updates_enabled=mode!='no_projector_write'
            learn(True);start=core.chemistry.tick
            with scoped_credit(loop,core.eos_token_id,X,Y,mode) as receipts:
                wave=core.train_wave_with_neuromodulator_reward(pairs,training_modules=['spiking'],query_preparation_mode='phase',mesh_recovery_extra_windows=1)
            ticks=core.chemistry.tick-start;learn(False);loop.projector_updates_enabled=True
            p=pins();W=loop.w_projector;no_write=p['weights']['projector']==pre_pin['weights']['projector']
            if p['source']!=pre_pin['source'] or (mode=='no_projector_write' and not no_write):raise RuntimeError('source/sham projector changed')
            if sum(r['native_updated'] for r in receipts)!=wave['spiking_token_updates']:raise RuntimeError('native update receipt mismatch')
            if mode=='stock' and (p!=post_pin or ticks!=state['candidate_replay_ticks'] or wave['pair_training_statuses']!=state['pair_receipts']):raise RuntimeError('instrumented stock wave failed same-run parity')
            arm=dict(pins=p,nonW=digest(core,omit_W=True),ticks=ticks,actual_updates=wave['spiking_token_updates'],pair_receipts=wave['pair_training_statuses'],local_receipts=receipts,projector_unchanged=no_write,eos_delta_norm=float((W[:,loop.token_to_col[core.eos_token_id]]-old_eos).double().norm()),same_stock_owner=(p==post_pin),source_unchanged=True)
            state['lesson_comparison']['arms'][mode]=arm;save()
            if mode=='stock':arm['source_gate']=state['comparisons']['original']['full_gate'];arm['behavior_key']='candidate'
            else:
                _,_,_,m=capture('lesson_'+mode,tuple(k for k,_ in train));t=lambda x:torch.tensor(x,dtype=torch.float64)
                arm['source_gate']=source_state_admission(pre['keys'],t(pre['content']),t(pre['role']),m['keys'],t(m['content']),t(m['role']),eos_token=core.eos_token_id)
                behavior('lesson_'+mode);arm['behavior_key']='lesson_'+mode
            if pins()!=p:raise RuntimeError('post-lesson evaluation mutation')
            core.load_runtime_state(initial,remove_missing_attributes=True)
            if pins()!=pre_pin or data_sha256(initial)!=snapshot_hashes[0]:raise RuntimeError('arm rollback failed')
            arm['exact_root_rollback']=True;save();print(mode,'updates',arm['actual_updates'],'ticks',ticks,'gate',arm['source_gate']['admitted'],{g:(r['completed_correct'],r['immediate_eos']) for g,r in state['behavior'][arm['behavior_key']]['reports'].items()},flush=True)
    finally:
        core.load_runtime_state(candidate,remove_missing_attributes=True)
        if pins()!=post_pin or data_sha256(candidate)!=snapshot_hashes[1]:raise RuntimeError('candidate restore failed')
    state['lesson_comparison']['exact_candidate_rollback']=True;save()


def main():
    from functools import partial
    p=argparse.ArgumentParser();p.add_argument('--assets',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,default=6661);a=p.parse_args();torch.set_num_threads(1)
    run(a.seed,a.assets,a.out,fresh_source=True,behavior_canary=True,lesson_callback=partial(compare,out=a.out))
if __name__=='__main__':main()
