"""Independent journal audit for bounded dose retries and native behavior gate."""
from __future__ import annotations
from verify_relation_acquisition import need
from verify_receipt_links_v2 import verify_teacher,verify_free,digest
from verify_behavior_transaction import verify_state
from shared_pins import PINNED
import math

DOSES=[1.,.5,.25]
EXTRA={'schedule_slot','retry','dose','witness_reused','transaction'}

def verify_backoff(r,verify_feature,prior=None):
    need(r['status']=='complete' and r['root_restored']and r['source_pins']==PINNED and r['B_gate']=='backoff_complete','incomplete behavioral backoff')
    need(r['reference_exact']and r['prior_transaction_exact']and r['A_gate']['full']and r['A_gate']['held_correct']==len(r['AH']),'not full reference A')
    A=r['A'];AH=r['AH'];B=r['B'];BH=r['BH'];old=A+AH;schedule=B*r['B_waves']
    need(r['gate_sources']==A and len(A)==4 and not set(A)&set(AH+B+BH),'held or foreign admission source')
    need(r['doses']==DOSES and r['B_fork_root']==r['B_fork_restored']and set(r['B_arms'])=={'backoff_waterfill'},'dose or fork rollback mismatch')
    a=r['B_arms']['backoff_waterfill'];need(a['root']==r['B_fork_root'],'wrong fork')
    if prior is not None:
        need(prior['B_fork_root']==r['B_fork_root'] and prior['lessons']==r['lessons']and prior['evaluations']==r['evaluations'],'prior A/B state mismatch')
    initial=r['evaluations'][str(r['a_waves'])];c=verify_free(initial,old);need(all(c.values()),'prior strict full A')
    tried=committed=rticks=gticks=wticks=attempt_scored=committed_scored=exact_count=accepted=0
    prev=None;slot=-1;retry=-1;done=True;first=None;events=[]
    for i,l in enumerate(a['lessons']):
        n=verify_teacher(l);t=l['transaction'];before,candidate,after=t['before'],t['candidate'],t['after']
        for s in (before,candidate,after,t['gate_after']):verify_state(s)
        if prev is None:
            need(all(before[k]==v for k,v in a['root'].items()),'first attempt not fork')
            if prior is not None:need(before==prior['B_arms']['transaction_waterfill']['lessons'][0]['transaction']['before'],'first actual transaction state not prior')
        else:need(before==prev,'broken accepted/rollback state continuity')
        if done:
            slot+=1;retry=0;first=l
        else:retry+=1
        need(slot<len(schedule)and retry<len(DOSES)and l['schedule_slot']==slot and l['retry']==retry and l['dose']==DOSES[retry]and l['sid']==schedule[slot]and l['wave']==slot//len(B)+1,'fixed dose and teacher schedule')
        need(l['witness_reused'] is (retry>0),'wrong witness reuse flag')
        if retry:
            need(l['witness_read_ticks']==0 and l['captured_old_witnesses']==first['captured_old_witnesses']and l['current_old_observations']==first['current_old_observations']and before==first['transaction']['before'],'reused witness not same exact owner')
            need(all(l['mesh'][0][k]==first['mesh'][0][k]for k in ('feature_sha','scores_sha','input_sha','frame_ticks','eventful','position')),'retry first actual pre-write onset mismatch')
        else:need(type(l['witness_read_ticks']) is int and l['witness_read_ticks']>0,'missing initial read cost')
        need(l['current_owner_before']==before['owner_sha']and l['current_side_before']==before['sidecar_sha'],'pre witness owner mismatch')
        need(set(l['current_old_correct'])==set(r['B_witness_sources'])and all(l['current_old_correct'].values()),'prior training witness behavior lost')
        for w in l['captured_old_witnesses']:
            verify_feature(w);need(w['source']in A and w['owner_sha']==before['owner_sha'] and digest(w['scores_sha']),'prior training witness receipt')
            ids=initial[w['source']]['expected_ids'];pos=w['position']
            need(type(pos)is int and 0<=pos<len(ids)and w['prefix']==ids[:pos]and w['target']==ids[pos]and math.isfinite(w['target_margin'])and w['target_margin']>0,'prior target/prefix/margin')
        for credit in l['credit']:
            q=credit['local']
            if q is None:continue
            verify_feature(q);z=q['certificate'];dose=l['dose'];need(z.get('dose',1.)==dose and q['applied_norm']<=z['stock_budget']*dose+2e-6,'actual dose norm mismatch')
            if dose<1:
                need(0<=z['pre_dose_norm']<=z['stock_budget']+1e-10 and abs(q['requested_norm']-z['pre_dose_norm']*dose)<=1e-10,'scaled coefficient norm mismatch')
                need(abs(z['target_coeff']-z['pre_dose_target_coeff']*dose)<=1e-10,'scaled target coefficient mismatch')
            else:need('dose' not in z,'full dose changed historical writer receipt')
        need(candidate['tick']-before['tick']==l['ticks']and candidate['source_sha']==before['source_sha'],'teacher physical clock/source change')
        need(t['gate_verified'] is True and t['gate_owner']==candidate['owner_sha']and t['gate_after']==candidate,'gate owner not exact')
        counts=verify_free(t['gate'],A)
        for sid,v in t['gate'].items():need(v['expected_ids']==initial[sid]['expected_ids']and v['expected']==initial[sid]['expected'],'gate teacher expectation changed')
        decision=all(counts.values());need(t['gate_counts']==counts and t['accepted'] is decision,'incorrect behavioral admission')
        need(t['gate_ticks']==sum(z['ticks']for z in t['gate'].values()),'gate physical work count')
        need(after==(candidate if decision else before),'candidate commit or exact rollback mismatch')
        if prior is not None:
            p=prior['B_arms']['transaction_waterfill']['lessons'][slot];pt=p['transaction'];expect=DOSES[retry]==1. and before==pt['before']
            need(t['prior_full_dose_exact'] is expect,'prior full-dose parity claim')
            if expect:
                need({k:v for k,v in l.items()if k not in EXTRA}=={k:v for k,v in p.items()if k!='transaction'}and candidate==pt['candidate']and t['gate']==pt['gate']and decision==pt['accepted']and after==pt['after'],'matching prior full-dose receipt differs')
        else:need(type(t['prior_full_dose_exact'])is bool and (not t['prior_full_dose_exact'] or retry==0),'invalid prior exact flag')
        exact_count+=t['prior_full_dose_exact'];tried+=l['ticks'];attempt_scored+=n;accepted+=decision
        if decision:committed+=l['ticks'];committed_scored+=n
        else:rticks+=l['ticks']
        gticks+=t['gate_ticks'];wticks+=l['witness_read_ticks'];prev=after;done=decision or retry==len(DOSES)-1
        events.append(dict(slot=slot,sid=l['sid'],dose=DOSES[retry],accepted=decision,gate_correct=sum(counts.values()),failed=[s for s,v in counts.items()if not v],attempt_ticks=l['ticks']))
    need(done and slot+1==len(schedule),'incomplete teacher slots')
    need(a['final_state']==prev,'final accepted owner mismatch');verify_state(prev)
    need(prev['tick']-a['lessons'][0]['transaction']['before']['tick']==committed and committed+rticks==tried,'committed versus attempted clock mismatch')
    final=a['evaluations'][str(r['B_waves'])];z=verify_free(final,old+B+BH)
    outcome=dict(A_previous_correct=6,A_retained=sum(z[s]for s in old),B_correct=sum(z[s]for s in B+BH),accepted=accepted,attempted=len(a['lessons']))
    need(a['outcome']==outcome,'incorrect outcome counters')
    return dict(outcome=outcome,attempted_train_ticks=tried,committed_train_ticks=committed,rejected_train_ticks=rticks,attempted_scored=attempt_scored,committed_scored=committed_scored,gate_read_ticks=gticks,old_witness_ticks=wticks,initial_parity_ticks=r['B_witness_budget']['initial_parity_ticks'],final_read_ticks=sum(v['ticks']for v in final.values()),exact_prior_full_dose=exact_count,attempts=events)
