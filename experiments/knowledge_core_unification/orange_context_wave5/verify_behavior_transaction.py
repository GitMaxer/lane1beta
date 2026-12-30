"""Receipt-only independent audit of attempted/accepted native lessons and reversion."""
from __future__ import annotations
from verify_relation_acquisition import need
from verify_receipt_links_v2 import verify_teacher,verify_free,digest
from shared_pins import PINNED
import math

STATE_KEYS={'owner_sha','sidecar_sha','bank_sha','trace_sha','source_sha','tick'}
def verify_state(s):
    need(set(s)==STATE_KEYS and type(s['tick'])is int and s['tick']>=0 and all(digest(s[k])for k in STATE_KEYS-{'tick'}),'invalid transaction state receipt')

def verify_transaction(r,verify_feature,reference=None):
    need(r['status']=='complete' and r['root_restored']and r['source_pins']==PINNED and r['B_gate']=='transaction_complete','incomplete behavioral transaction')
    need(r['reference_exact']and r['A_gate']['full']and r['A_gate']['held_correct']==len(r['AH']),'not full reference A')
    A=r['A'];AH=r['AH'];B=r['B'];BH=r['BH'];old=A+AH
    need(r['gate_sources']==A and len(A)==4 and not set(A)&set(AH+B+BH),'held or foreign admission source')
    need(r['B_fork_root']==r['B_fork_restored']and set(r['B_arms'])=={'transaction_waterfill'},'fork rollback mismatch')
    a=r['B_arms']['transaction_waterfill'];need(a['root']==r['B_fork_root']and [l['sid']for l in a['lessons']]==B*r['B_waves'],'fixed attempted B schedule')
    initial=r['evaluations'][str(r['a_waves'])];c=verify_free(initial,old);need(all(c.values()),'prior strict full A')
    tried=committed=rticks=gticks=wticks=attempt_scored=committed_scored=prefix_count=accepted=0
    prev=None;prefix_open=True;events=[]
    for i,l in enumerate(a['lessons']):
        n=verify_teacher(l);t=l['transaction'];before,candidate,after=t['before'],t['candidate'],t['after']
        for s in (before,candidate,after,t['gate_after']):verify_state(s)
        if prev is None:need(all(before[k]==v for k,v in a['root'].items()),'first attempt not fork')
        else:need(before==prev,'broken accepted/rollback state continuity')
        need(l['current_owner_before']==before['owner_sha']and l['current_side_before']==before['sidecar_sha'],'pre witness owner mismatch')
        need(set(l['current_old_correct'])==set(r['B_witness_sources'])and all(l['current_old_correct'].values()),'prior training witness behavior lost')
        for w in l['captured_old_witnesses']:
            verify_feature(w);need(w['source']in A and w['owner_sha']==before['owner_sha'] and digest(w['scores_sha']),'prior training witness receipt')
            ids=initial[w['source']]['expected_ids'];pos=w['position']
            need(type(pos)is int and 0<=pos<len(ids)and w['prefix']==ids[:pos]and w['target']==ids[pos]and math.isfinite(w['target_margin'])and w['target_margin']>0,'prior target/prefix/margin')
        need(candidate['tick']-before['tick']==l['ticks']and candidate['source_sha']==before['source_sha'],'teacher physical clock/source change')
        need(t['gate_verified'] is True and t['gate_owner']==candidate['owner_sha']and t['gate_after']==candidate,'gate owner not exact')
        counts=verify_free(t['gate'],A)
        for sid,v in t['gate'].items():need(v['expected_ids']==initial[sid]['expected_ids']and v['expected']==initial[sid]['expected'],'gate teacher expectation changed')
        decision=all(counts.values());need(t['gate_counts']==counts and t['accepted'] is decision,'incorrect behavioral admission')
        need(t['gate_ticks']==sum(z['ticks']for z in t['gate'].values()),'gate physical work count')
        need(after==(candidate if decision else before),'candidate commit or exact rollback mismatch')
        need(t['control_prefix_exact'] is prefix_open,'control prefix claim')
        if prefix_open and reference is not None:
            clean={k:v for k,v in l.items()if k!='transaction'}
            need(clean==reference['B_arms']['waterfill']['lessons'][i],'control prefix teacher receipt differs')
        prefix_count+=prefix_open;prefix_open=prefix_open and decision
        tried+=l['ticks'];attempt_scored+=n;accepted+=decision
        if decision:committed+=l['ticks'];committed_scored+=n
        else:rticks+=l['ticks']
        gticks+=t['gate_ticks'];wticks+=l['witness_read_ticks'];prev=after
        events.append(dict(sid=l['sid'],accepted=decision,gate_correct=sum(counts.values()),failed=[s for s,v in counts.items()if not v],attempt_ticks=l['ticks']))
    need(a['final_state']==prev,'final accepted owner mismatch');verify_state(prev)
    need(prev['tick']-a['lessons'][0]['transaction']['before']['tick']==committed and committed+rticks==tried,'committed versus attempted clock mismatch')
    final=a['evaluations'][str(r['B_waves'])];z=verify_free(final,old+B+BH)
    outcome=dict(A_previous_correct=6,A_retained=sum(z[s]for s in old),B_correct=sum(z[s]for s in B+BH),accepted=accepted,attempted=len(a['lessons']))
    need(a['outcome']==outcome,'incorrect outcome counters')
    return dict(outcome=outcome,attempted_train_ticks=tried,committed_train_ticks=committed,rejected_train_ticks=rticks,attempted_scored=attempt_scored,committed_scored=committed_scored,gate_read_ticks=gticks,old_witness_ticks=wticks,initial_parity_ticks=r['B_witness_budget']['initial_parity_ticks'],final_read_ticks=sum(v['ticks']for v in final.values()),exact_control_prefix=prefix_count,attempts=events)
