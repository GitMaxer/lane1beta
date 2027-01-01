"""One fixed B wave: stable full-A acquired owner, new balanced B + strict old guard.
Training-source reads only, two extra new-context onsets captured read-only.
No held-source geometry or external decoder, no default policy.
"""
import torch,json
from native_flat_scope import require
from bridge_checkpoint import BridgeCheckpoint,side_digest
from phase_projected_credit import PhaseCredit

def run_candidate(ex,r,reference,waves=1):
    A=tuple(r['A']);AH=tuple(r['AH']);B=tuple(r['B']);BH=tuple(r['BH']);br=ex.bridge;core=ex.core
    checkpoint=BridgeCheckpoint(core,br);r['B_fork_root']=dict(owner_sha=checkpoint.owner,sidecar_sha=checkpoint.side,bank_sha=checkpoint.bank,trace_sha=checkpoint.trace)
    require(reference['status']=='complete' and reference['root_restored']and reference['B_gate']=='matched_fork_complete','reference B fork incomplete')
    require(all(json.dumps(r[k],sort_keys=True)==json.dumps(reference[k],sort_keys=True)for k in ('seed','shape','root_sha','source_pins','A','AH','B','BH','lessons','evaluations','A_gate')),'candidate A receipt not exact reference')
    require(r['B_fork_root']==reference['B_fork_root']and waves==reference['B_waves'],'candidate actual B checkpoint/teacher budget mismatch')
    r['reference_exact']=True
    old_sids=A[:2];new_sids=B[:2];r['old_witness_sources']=old_sids;r['new_witness_sources']=new_sids;r['B_waves']=waves
    start=checkpoint.restore();arm=dict(root=start,lessons=[],evaluations={});r['B_arms']['balanced_guarded']=arm;ex.save()
    old_final=r['evaluations'][str(r['a_waves'])]
    limited=ex.evaluate(old_sids,features_for=old_sids,max_tokens=2)
    fields=('output','finish','correct','ticks','rows','preparation','reads','mesh','transport')
    parity=all(all(old_final[s][k]==limited[s][k]for k in fields)for s in old_sids)
    old_max=2 if parity else 4;r['B_witness_budget']=dict(max_tokens=old_max,exact_initial_parity=parity,extra_new_max_tokens=1)
    policy=PhaseCredit('phase_balanced_guarded');ex.save()
    for w in range(1,waves+1):
        for sid in B:
            side=side_digest(br)
            old=ex.evaluate(old_sids,features_for=old_sids,max_tokens=old_max);root=ex.last_eval_owner
            require(ex.last_eval_verified and side_digest(br)==side,'old witnesses altered owner sidecar')
            new=ex.evaluate(new_sids,features_for=new_sids,max_tokens=1)
            require(ex.last_eval_verified and ex.last_eval_owner==root and side_digest(br)==side,'new witnesses not exact same owner')
            history=[];old_receipts=[];onsets=[];new_receipts=[]
            for source,row in old.items():
                if row['correct'] and all(z['cue_available']for z in row['mesh']):
                    for event in row['rows']:
                        require(event['eventful']and event['winner']==event['target']and 'feature'in event,'old actual learned witness incomplete')
                        t=torch.tensor(event['feature'],dtype=core.spiking_language_loop.w_projector.dtype);label=core.spiking_language_loop.token_to_col[event['target']]
                        history.append((t,label));old_receipts.append(dict(source=source,owner=root,feature_sha=event['feature_sha'],feature=event['feature'],score_sha=event['scores_sha'],target=event['target'],target_margin=event['target_margin'],frame_ticks=event['frame_ticks'],position=event['position'],prefix=event['prefix']))
            for source,row in new.items():
                ev=row['rows'][0];p=row['preparation'][0]
                if p['bound']and ev['eventful']and 'feature'in ev:
                    require(ex.panel[source].key==ex.panel[sid].key and ex.panel[source].operation==ex.panel[sid].operation and source in B,'foreign new training source')
                    context=ex.panel[source].context.literal;t=torch.tensor(ev['feature'],dtype=core.spiking_language_loop.w_projector.dtype)
                    onsets.append(dict(source=source,context=context,feature_sha=ev['feature_sha'],feature=t,score_sha=ev['scores_sha']))
                    new_receipts.append(dict(source=source,context=context,owner=root,feature_sha=ev['feature_sha'],feature=ev['feature'],score_sha=ev['scores_sha'],frame_ticks=ev['frame_ticks'],source_bound=True))
            policy.old_history=history;policy.onsets=onsets;policy.context=ex.panel[sid].context.literal
            l=ex.teach(sid,len(arm['lessons'])+len(r['lessons'])+1,policy)
            l.update(wave=w,owner_before=root,side_before=side,old_witnesses=old_receipts,new_witnesses=new_receipts,
                     old_correct={s:z['correct']for s,z in old.items()},old_witness_ticks=sum(z['ticks']for z in old.values()),new_witness_ticks=sum(z['ticks']for z in new.values()))
            arm['lessons'].append(l);ex.save()
    final=ex.evaluate(A+AH+B+BH);arm['evaluations'][str(waves)]=final
    arm['outcome']=dict(A_previous_correct=6,A_retained=sum(final[s]['correct']for s in A+AH),B_correct=sum(final[s]['correct']for s in B+BH))
    r['B_fork_restored']=checkpoint.restore();r['B_gate']='balanced_guarded_complete';ex.save()
