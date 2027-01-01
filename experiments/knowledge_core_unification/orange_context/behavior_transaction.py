"""Experimental native owner transaction; A TRAIN behavior is the commit predicate."""
from __future__ import annotations
import json
import torch
from native_flat_scope import require,pin,trace_pin
from pilot_scope import capture_bank
from bridge_checkpoint import BridgeCheckpoint,side_digest,_source,_hash
from local_margin_credit import CreditPolicy
from verify_receipt_links_v2 import verify_free

def canonical(x): return json.dumps(x,sort_keys=True,separators=(',',':'))
def equal(a,b): return canonical(a)==canonical(b)

def state(core,br):
    return dict(owner_sha=pin(core),sidecar_sha=side_digest(br),
                bank_sha=capture_bank(br.ro).digest(),trace_sha=trace_pin(br.ro),
                source_sha=_hash(_source(br)),tick=int(core.chemistry.tick))

def checkpoint_receipt(cp):
    return dict(owner_sha=cp.owner,sidecar_sha=cp.side,bank_sha=cp.bank,trace_sha=cp.trace)

def strict_gate(rows,train,expected):
    # This recomputes strict actual content/EOS and checks receipt linkage;
    # expected ids are supplied by the existing teacher/source inventory.
    counts=verify_free(rows,train)
    require(all(v['expected_ids']==expected[s]['expected_ids'] and v['expected']==expected[s]['expected'] for s,v in rows.items()),'gate expectation mismatch')
    return all(counts.values()),counts

def run_transaction(ex,r,reference,waves=1):
    A=tuple(r['A']);AH=tuple(r['AH']);B=tuple(r['B']);BH=tuple(r['BH']);core=ex.core;br=ex.bridge
    cp=BridgeCheckpoint(core,br);initial=checkpoint_receipt(cp)
    r['B_fork_root']=initial
    require(reference['status']=='complete' and reference['root_restored']and reference['B_gate']=='matched_fork_complete','reference incomplete')
    require(all(equal(r[k],reference[k])for k in ('seed','shape','root_sha','source_pins','A','AH','B','BH','lessons','evaluations','A_gate')),'actual A differs from B reference')
    require(initial==reference['B_fork_root']and waves==reference['B_waves'],'actual B checkpoint or budget mismatch')
    r['reference_exact']=True;r['B_waves']=waves;r['B_witness_sources']=A[:2];r['gate_sources']=A
    require(len(set(A))==len(A)==4 and not set(A)&set(AH+B+BH),'gate sources not train-only')
    ctrl=reference['B_arms']['waterfill'];require(ctrl['root']==initial,'reference initial fork mismatch')
    arm=dict(root=cp.restore(),lessons=[],evaluations={});r['B_arms']['transaction_waterfill']=arm;ex.save()
    old_final=r['evaluations'][str(r['a_waves'])]
    limited=ex.evaluate(A[:2],features_for=A[:2],max_tokens=2)
    fields=('output','finish','correct','ticks','rows','preparation','reads','mesh','transport')
    parity=all(all(old_final[s][k]==limited[s][k]for k in fields)for s in A[:2])
    old_max=2 if parity else 4
    r['B_witness_budget']=dict(max_tokens=old_max,exact_initial_parity=parity,gate_max_tokens=4,initial_parity_ticks=sum(v['ticks']for v in limited.values()))
    require(old_max==reference['B_witness_budget']['max_tokens'],'reference witness budget changed')
    policy=CreditPolicy('waterfill',cap=64,freeze_history=True,guard_impl='sparse',audit_dense_limit=0)
    prefix_open=True;ex.save()
    for w in range(1,waves+1):
        for sid in B:
            i=len(arm['lessons']);before=state(core,br);attempt=BridgeCheckpoint(core,br)
            require(checkpoint_receipt(attempt)=={k:before[k]for k in initial},'checkpoint state mismatch')
            # Full pre-state authority is checked again after the lesson/read.
            require(_source(br)==attempt.source,'pre authority mismatch')
            receipts=[];history=[];old=ex.evaluate(A[:2],features_for=A[:2],max_tokens=old_max)
            require(ex.last_eval_verified and ex.last_eval_owner==before['owner_sha']and state(core,br)==before,'pre witnesses changed state')
            require(all(z['correct']for z in old.values()),'prior accepted A current witnesses lost')
            for old_sid,row in old.items():
                if row['correct'] and all(m['cue_available']for m in row['mesh']):
                    for event in row['rows']:
                        require(event['eventful']and event.get('target')==event['winner']and 'feature'in event,'old current native witness incomplete')
                        t=torch.tensor(event['feature'],dtype=core.spiking_language_loop.w_projector.dtype);col=core.spiking_language_loop.token_to_col[event['target']]
                        history.append((t,col));receipts.append(dict(source=old_sid,owner_sha=before['owner_sha'],feature_sha=event['feature_sha'],feature=event['feature'],scores_sha=event['scores_sha'],target=event['target'],target_margin=event['target_margin'],prefix=event['prefix'],frame_ticks=event['frame_ticks'],position=event['position']))
            policy.history=history;mark=len(policy.receipts)
            try:
                l=ex.teach(sid,i+len(r['lessons'])+1,policy)
                l.update(wave=w,current_owner_before=before['owner_sha'],current_side_before=before['sidecar_sha'],captured_old_witnesses=receipts,current_old_correct={s:v['correct']for s,v in old.items()},current_old_observations={s:dict(output=v['output'],finish=v['finish'],onset_eventful=v['mesh'][0]['eventful'],onset_cue=v['mesh'][0]['cue_available'],onset_trace=v['mesh'][0]['trace_status'],onset_margin=v['rows'][0].get('target_margin'),onset_winner=v['rows'][0]['winner'])for s,v in old.items()},witness_read_ticks=sum(v['ticks']for v in old.values()))
                if prefix_open:require(equal(l,ctrl['lessons'][i]),'ungated control prefix native receipt mismatch')
                candidate=state(core,br);require(candidate['tick']-before['tick']==l['ticks']and _source(br)==attempt.source,'candidate clock or authority changed')
                gate=ex.evaluate(A,max_tokens=4)
                gate_owner=ex.last_eval_owner;gate_after=state(core,br);gate_verified=ex.last_eval_verified
                require(gate_verified and gate_owner==candidate['owner_sha'] and gate_after==candidate and _source(br)==attempt.source,'gate read modified candidate state or authority')
                accepted,counts=strict_gate(gate,A,old_final)
                if accepted:after=state(core,br)
                else:
                    require(attempt.restore()==checkpoint_receipt(attempt),'rollback receipt mismatch');after=state(core,br);require(after==before,'full rollback mismatch')
                    # Keep immutable receipt only in external attempt journal.
                    del policy.receipts[mark:]
                    policy.history=[]
                l.update(transaction=dict(before=before,candidate=candidate,after=after,accepted=accepted,gate=gate,gate_counts=counts,gate_owner=gate_owner,gate_after=gate_after,gate_verified=gate_verified,gate_ticks=sum(z['ticks']for z in gate.values()),control_prefix_exact=prefix_open))
                prefix_open=prefix_open and accepted
                arm['lessons'].append(l);ex.save()
                print('transaction',sid,accepted,counts,flush=True)
            except BaseException:
                # The checkpoint itself refuses rewinding external authority.
                attempt.restore()
                raise
            del attempt
    final_before=state(core,br);final=ex.evaluate(A+AH+B+BH);require(ex.last_eval_verified and ex.last_eval_owner==final_before['owner_sha']and state(core,br)==final_before,'final eval changed accepted owner');arm['final_state']=final_before;arm['evaluations'][str(waves)]=final
    arm['outcome']=dict(A_previous_correct=6,A_retained=sum(final[s]['correct']for s in A+AH),B_correct=sum(final[s]['correct']for s in B+BH),accepted=sum(l['transaction']['accepted']for l in arm['lessons']),attempted=len(arm['lessons']))
    r['B_fork_restored']=cp.restore();r['B_gate']='transaction_complete';ex.save()
