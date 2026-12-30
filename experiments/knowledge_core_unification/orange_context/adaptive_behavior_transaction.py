"""Actual local dose backoff; fail-closed full-owner behavioral admission."""
from __future__ import annotations
import torch
from native_flat_scope import require
from bridge_checkpoint import BridgeCheckpoint,_source
from behavior_transaction import state,checkpoint_receipt,equal,strict_gate
from local_margin_credit import CreditPolicy

DOSES=(1.,.5,.25)

def run_backoff(ex,r,reference,prior,waves=1):
    A=tuple(r['A']);AH=tuple(r['AH']);B=tuple(r['B']);BH=tuple(r['BH']);core=ex.core;br=ex.bridge
    cp=BridgeCheckpoint(core,br);initial=checkpoint_receipt(cp);r['B_fork_root']=initial
    require(reference['status']=='complete' and reference['root_restored']and reference['B_gate']=='matched_fork_complete','control incomplete')
    require(prior['status']=='complete'and prior['root_restored']and prior['B_gate']=='transaction_complete','prior transaction incomplete')
    keys=('seed','shape','root_sha','source_pins','A','AH','B','BH','lessons','evaluations','A_gate')
    require(all(equal(r[k],reference[k])and equal(r[k],prior[k])for k in keys),'actual A receipts differ')
    require(initial==reference['B_fork_root']==prior['B_fork_root']and waves==reference['B_waves']==prior['B_waves'],'actual B root or schedule mismatch')
    r['reference_exact']=True;r['prior_transaction_exact']=True;r['B_waves']=waves;r['B_witness_sources']=A[:2];r['gate_sources']=A;r['doses']=DOSES
    require(len(set(A))==len(A)==4 and not set(A)&set(AH+B+BH),'gate sources not train-only')
    prior_arm=prior['B_arms']['transaction_waterfill'];require(prior_arm['root']==initial,'prior root')
    arm=dict(root=cp.restore(),lessons=[],evaluations={});r['B_arms']['backoff_waterfill']=arm;ex.save()
    old_final=r['evaluations'][str(r['a_waves'])]
    limited=ex.evaluate(A[:2],features_for=A[:2],max_tokens=2)
    fields=('output','finish','correct','ticks','rows','preparation','reads','mesh','transport')
    parity=all(all(old_final[s][k]==limited[s][k]for k in fields)for s in A[:2])
    old_max=2 if parity else 4
    r['B_witness_budget']=dict(max_tokens=old_max,exact_initial_parity=parity,gate_max_tokens=4,initial_parity_ticks=sum(v['ticks']for v in limited.values()))
    require(old_max==reference['B_witness_budget']['max_tokens']==prior['B_witness_budget']['max_tokens'],'reference witness budget changed')
    ex.save()
    for slot,sid in enumerate(B*waves):
        w=slot//len(B)+1
        before=state(core,br);attempt=BridgeCheckpoint(core,br)
        if slot==0:require(equal(before,prior_arm['lessons'][0]['transaction']['before']),'first actual transaction state not prior')
        require(checkpoint_receipt(attempt)=={k:before[k]for k in initial}and _source(br)==attempt.source,'checkpoint source state mismatch')
        old=ex.evaluate(A[:2],features_for=A[:2],max_tokens=old_max)
        require(ex.last_eval_verified and ex.last_eval_owner==before['owner_sha']and state(core,br)==before,'pre witnesses changed state')
        require(all(z['correct']for z in old.values()),'prior accepted A current witnesses lost')
        receipts=[];history=[];first_onset=None
        for old_sid,row in old.items():
            if row['correct'] and all(m['cue_available']for m in row['mesh']):
                for event in row['rows']:
                    require(event['eventful']and event.get('target')==event['winner']and 'feature'in event,'old actual learned witness incomplete')
                    t=torch.tensor(event['feature'],dtype=core.spiking_language_loop.w_projector.dtype);col=core.spiking_language_loop.token_to_col[event['target']]
                    history.append((t,col));receipts.append(dict(source=old_sid,owner_sha=before['owner_sha'],feature_sha=event['feature_sha'],feature=event['feature'],scores_sha=event['scores_sha'],target=event['target'],target_margin=event['target_margin'],prefix=event['prefix'],frame_ticks=event['frame_ticks'],position=event['position']))
        for retry,dose in enumerate(DOSES):
            require(state(core,br)==before and _source(br)==attempt.source,'retry not exact source owner')
            policy=CreditPolicy('waterfill',cap=64,freeze_history=True,guard_impl='sparse',audit_dense_limit=0,dose=dose);policy.history=list(history)
            try:
                l=ex.teach(sid,slot+len(r['lessons'])+1,policy)
                l.update(wave=w,current_owner_before=before['owner_sha'],current_side_before=before['sidecar_sha'],captured_old_witnesses=receipts,current_old_correct={s:v['correct']for s,v in old.items()},current_old_observations={s:dict(output=v['output'],finish=v['finish'],onset_eventful=v['mesh'][0]['eventful'],onset_cue=v['mesh'][0]['cue_available'],onset_trace=v['mesh'][0]['trace_status'],onset_margin=v['rows'][0].get('target_margin'),onset_winner=v['rows'][0]['winner'])for s,v in old.items()},witness_read_ticks=sum(v['ticks']for v in old.values())if retry==0 else 0)
                onset=l['mesh'][0];onset_key={k:onset[k]for k in ('feature_sha','scores_sha','input_sha','frame_ticks','eventful','position')}
                if retry==0:first_onset=onset_key
                else:require(onset_key==first_onset,'retry first actual pre-write onset mismatch')
                candidate=state(core,br);require(candidate['tick']-before['tick']==l['ticks']and _source(br)==attempt.source,'candidate clock or authority changed')
                gate=ex.evaluate(A,max_tokens=4);gate_owner=ex.last_eval_owner;gate_after=state(core,br);gate_verified=ex.last_eval_verified
                require(gate_verified and gate_owner==candidate['owner_sha']and gate_after==candidate and _source(br)==attempt.source,'gate read modified state or authority')
                accepted,counts=strict_gate(gate,A,old_final)
                if accepted:after=gate_after
                else:
                    require(attempt.restore()==checkpoint_receipt(attempt),'rollback receipt mismatch');after=state(core,br);require(after==before,'full rollback mismatch')
                exact_prior=dose==1. and equal(before,prior_arm['lessons'][slot]['transaction']['before'])
                if exact_prior:
                    p=prior_arm['lessons'][slot];pt=p['transaction']
                    require(equal(l,{k:v for k,v in p.items()if k!='transaction'})and equal(candidate,pt['candidate'])and equal(gate,pt['gate'])and accepted==pt['accepted']and equal(after,pt['after']),'matched prior full dose receipt differs')
                l.update(schedule_slot=slot,retry=retry,dose=dose,witness_reused=retry>0,transaction=dict(before=before,candidate=candidate,after=after,accepted=accepted,gate=gate,gate_counts=counts,gate_owner=gate_owner,gate_after=gate_after,gate_verified=gate_verified,gate_ticks=sum(z['ticks']for z in gate.values()),prior_full_dose_exact=exact_prior))
                arm['lessons'].append(l);ex.save();print('dose',sid,dose,accepted,counts,flush=True)
            except BaseException:
                attempt.restore();raise
            if accepted:break
        del attempt
    final_before=state(core,br);final=ex.evaluate(A+AH+B+BH);require(ex.last_eval_verified and ex.last_eval_owner==final_before['owner_sha']and state(core,br)==final_before,'final eval changed accepted owner')
    arm['final_state']=final_before;arm['evaluations'][str(waves)]=final
    arm['outcome']=dict(A_previous_correct=6,A_retained=sum(final[s]['correct']for s in A+AH),B_correct=sum(final[s]['correct']for s in B+BH),accepted=sum(l['transaction']['accepted']for l in arm['lessons']),attempted=len(arm['lessons']))
    r['B_fork_restored']=cp.restore();r['B_gate']='backoff_complete';ex.save()
