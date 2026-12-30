"""Common acquired A owner, matched current-witness B retention fork.
No held-out features inform updates. On each B lesson, reacquire current
natural free training-source traces at exact current owner. Stock norm bound,
all-vocabulary exact sparse guard, no output injection or forced cue.
"""
import importlib,torch
from native_flat_scope import require,pin
from bridge_checkpoint import BridgeCheckpoint,side_digest

def run_b_fork(ex,slots,waves=3):
    # The A process may have loaded the earlier CreditPolicy; reload the
    # explicit opt-in implementation only between completed training scopes.
    import local_margin_credit as lc
    lc=importlib.reload(lc);Credit=lc.CreditPolicy
    r=ex.report;A=tuple(r['A']);AH=tuple(r['AH']);B=tuple(r['B']);BH=tuple(r['BH']);core=ex.core;br=ex.bridge
    checkpoint=BridgeCheckpoint(core,br);r['B_fork_root']=dict(owner_sha=checkpoint.owner,sidecar_sha=checkpoint.side,bank_sha=checkpoint.bank,trace_sha=checkpoint.trace)
    witness_sids=tuple(f'train-{slot}-0-giver-0'for slot in slots);r['B_witness_sources']=witness_sids;r['B_waves']=waves;r['B_full_eval_waves']=[waves];ex.save()
    # Exact parity against the already captured full A free result before
    # shortening a known one-token + EOS witness assay. No output-driven
    # change to training, full held evaluation stays four token budget.
    legacy=r.get('legacy_b_witness',False);parity_ok=False
    if not legacy:
        old_final=r['evaluations'][str(r['a_waves'])];limited=ex.evaluate(witness_sids,features_for=witness_sids,max_tokens=2)
        parity_fields=('output','finish','correct','ticks','rows','preparation','reads','mesh','transport')
        parity_ok=all(all(old_final[s][k]==limited[s][k]for k in parity_fields)for s in witness_sids)
    witness_max_tokens=2 if parity_ok else 4;r['B_witness_budget']=dict(max_tokens=witness_max_tokens,exact_initial_parity=parity_ok,legacy=legacy);ex.save()
    for mode in ('waterfill','guarded_waterfill'):
        start=checkpoint.restore();arm=dict(root=start,lessons=[],evaluations={});r['B_arms'][mode]=arm;ex.save();policy=Credit(mode,cap=64,freeze_history=True,guard_impl='sparse',audit_dense_limit=2 if mode=='guarded_waterfill'and not legacy else 0)
        for wave in range(1,waves+1):
            for sid in B:
                side=side_digest(br)
                old=ex.evaluate(witness_sids,features_for=witness_sids,max_tokens=witness_max_tokens);before=ex.last_eval_owner;require(ex.last_eval_verified and side_digest(br)==side,'current witness read altered exact B owner')
                history=[];receipts=[]
                for old_sid,row in old.items():
                    # No imposed teacher prefix. Only an actually correct old
                    # free answer + learned EOS may donate current old features.
                    if row['correct'] and all(m['cue_available']for m in row['mesh']):
                        for event in row['rows']:
                            require(event['eventful']and event.get('target')==event['winner']and 'feature'in event,'old current native witness incomplete')
                            tensor=torch.tensor(event['feature'],dtype=core.spiking_language_loop.w_projector.dtype);col=core.spiking_language_loop.token_to_col[event['target']];history.append((tensor,col));receipts.append(dict(source=old_sid,owner_sha=before,feature_sha=event['feature_sha'],feature=event['feature'],scores_sha=event['scores_sha'],target=event['target'],target_margin=event['target_margin'],prefix=event['prefix'],frame_ticks=event['frame_ticks'],position=event['position']))
                policy.history=history;lesson=ex.teach(sid,len(arm['lessons'])+len(r['lessons'])+1,policy);lesson.update(wave=wave,current_owner_before=before,current_side_before=side,captured_old_witnesses=receipts,current_old_correct={s:v['correct']for s,v in old.items()},current_old_observations={s:dict(output=v['output'],finish=v['finish'],onset_eventful=v['mesh'][0]['eventful'],onset_cue=v['mesh'][0]['cue_available'],onset_trace=v['mesh'][0]['trace_status'],onset_margin=v['rows'][0].get('target_margin'),onset_winner=v['rows'][0]['winner'])for s,v in old.items()},witness_read_ticks=sum(v['ticks']for v in old.values()));arm['lessons'].append(lesson);ex.save()
            # Current training-source behavior is already recaptured before
            # every lesson; full blinded A/B inventory only at the fixed final
            # wave, to avoid costly repeated held-out evaluation.
            if wave==waves:
                out=ex.evaluate(A+AH+B+BH);arm['evaluations'][str(wave)]=out;ex.save();print('B',r['seed'],mode,wave,{k:v['correct']for k,v in out.items()},flush=True)
        last=arm['evaluations'][str(waves)];prev=r['evaluations'][str(r['a_waves'])];old_success=[s for s in A+AH if prev[s]['correct']]
        arm['outcome']=dict(A_previous_correct=len(old_success),A_retained=sum(last[s]['correct']for s in old_success),A_all_correct=sum(last[s]['correct']for s in A+AH),B_correct=sum(last[s]['correct']for s in B+BH),guarded_old_current_rows=sum(len(l['captured_old_witnesses'])for l in arm['lessons']));ex.save()
    r['B_fork_restored']=checkpoint.restore();r['B_gate']='matched_fork_complete';ex.save()
