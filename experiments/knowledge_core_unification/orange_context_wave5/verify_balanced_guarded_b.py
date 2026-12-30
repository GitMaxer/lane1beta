"""Audit native balanced B plus shared strict current-A margin guard."""
from verify_relation_acquisition import need,check_eval,check_lesson
from shared_pins import PINNED
import math

def verify_candidate(r,verify_feature):
    need(r['status']=='complete' and r['root_restored']and r['source_pins']==PINNED and r['B_gate']=='balanced_guarded_complete','incomplete B candidate')
    need(r['reference_exact'],'reference exact initial B fork not established')
    need(r['A_gate']['full']and r['A_gate']['held_correct']==len(r['AH']),'not full A')
    need(r['B_fork_restored']==r['B_fork_root']and set(r['B_arms'])=={'balanced_guarded'},'candidate fork owner')
    a=r['B_arms']['balanced_guarded'];need(a['root']==r['B_fork_root']and [l['sid']for l in a['lessons']]==r['B']*r['B_waves'],'B fixed schedule')
    n=0;rows=positive=retained=shadows=round_reject=excluded=0;alphas=[]
    for l in a['lessons']:
        n+=check_lesson(l)
        for w in l['old_witnesses']:
            verify_feature(w);need(w['owner']==l['owner_before']and w['source']in r['old_witness_sources']and l['old_correct'][w['source']],'old source witness')
            ids=r['evaluations'][str(r['a_waves'])][w['source']]['expected_ids'];i=w['position'];need(type(i)is int and 0<=i<len(ids)and w['target']==ids[i]and w.get('prefix')==ids[:i]and math.isfinite(w['target_margin'])and w['target_margin']>0,'old source target/prefix/margin')
        for w in l['new_witnesses']:
            verify_feature(w);need(w['owner']==l['owner_before']and w['source']in r['new_witness_sources']and w['source_bound'],'new source witness')
        rows+=len(l['old_witnesses'])
        for c in l['credit']:
            if c['local']is None:continue
            local=c['local'];verify_feature(local);q=local['certificate'];need(q['old_guard']and q['old_rows']==len(l['old_witnesses']) and q['old_label_cols']==[w['target']for w in l['old_witnesses']],'old guard actual receipt order')
            prior=q['old_pre_gaps'];post=q['old_post_gaps'];p=sum(z>0 for z in prior);k=sum(x>0 and y>0 for x,y in zip(prior,post))
            need(len(prior)==len(post)==q['old_rows']and p==q['old_positive']and k==q['old_positive_retained']==p and q['old_rounded_ok'],'old positive actual margin lost')
            need(all(a<=0 or b>=min(a,.05)-4e-6 for a,b in zip(prior,post)),'old actual margin floor')
            positive+=p;retained+=k;alphas.append(q['old_alpha'])
            need(q['protected_score_move']<=4e-6 and 0<=q['old_alpha']<=1,'protected context or guard scale')
            if q.get('excluded'):excluded+=1;need(q['actual_norm']==0.,'excluded changed W')
            else:need(q['old_dense_shadow'],'missing strict shared FP64 shadow');shadows+=1
            if q.get('rounded_rejected'):round_reject+=1
            if q['phase']=='content'and not q.get('excluded'):
                w=next(z for z in l['new_witnesses']if z['source']==q['balanced_source'])
                need(q['balanced_feature_sha']==w['feature_sha']and q['balanced_live_support']>0 and q['effective_norm']>0,'same source balanced support missing')
    final=a['evaluations'][str(r['B_waves'])];check_eval(final);need(set(final)==set(r['A']+r['AH']+r['B']+r['BH']),'B final inventory')
    result=dict(A_previous_correct=6,A_retained=sum(final[s]['correct']for s in r['A']+r['AH']),B_correct=sum(final[s]['correct']for s in r['B']+r['BH']))
    need(a['outcome']==result,'B strict outcome discrepancy')
    return dict(outcome=result,native_scored=n,train_ticks=sum(l['ticks']for l in a['lessons']),old_witness_ticks=sum(l['old_witness_ticks']for l in a['lessons']),extra_new_witness_ticks=sum(l['new_witness_ticks']for l in a['lessons']),current_old_rows=rows,positive=positive,positive_retained=retained,shared_dense_shadows=shadows,rounded_rejected=round_reject,excluded=excluded,old_alpha=alphas,applied_norm_sum=sum(c['local']['applied_norm']for l in a['lessons']for c in l['credit']if c['local']))
