"""Independent receipt link audit of exact actual owner/W factorial."""
from verify_relation_acquisition import need
from verify_receipt_links_v2 import verify_teacher,verify_free,digest
from verify_behavior_transaction import verify_state
from shared_pins import PINNED
import math

BASE_KEYS=('owner_sha','sidecar_sha','bank_sha','trace_sha')
def base(s):return {k:s[k]for k in BASE_KEYS}
def check_factor(f):
    need(all(digest(f[k])for k in ('owner_sha','other_sha','w_sha','sidecar_sha','bank_sha','trace_sha'))and f['dtype']=='torch.float32' and len(f['shape'])==2 and f['shape'][1]==50257,'invalid factor layout')

def check_read(z,A,initial,expected_state):
    verify_state(z['owner']);need(z['owner']==expected_state and z['restored'] is True,'read owner not exact')
    counts=verify_free(z['rows'],A)
    for sid,v in z['rows'].items():need(v['expected_ids']==initial[sid]['expected_ids'] and v['expected']==initial[sid]['expected'],'read teacher expectation mismatch')
    need(z['counts']==counts and z['correct']==sum(counts.values()) and z['ticks']==sum(v['ticks']for v in z['rows'].values()),'read counters')
    return counts

def witness(l,r,initial,verify_feature,before):
    need(l['current_owner_before']==before['owner_sha']and l['current_side_before']==before['sidecar_sha'],'pre witness owner mismatch')
    need(set(l['current_old_correct'])==set(r['B_witness_sources'])and all(l['current_old_correct'].values()),'prior actual A witness lost')
    for w in l['captured_old_witnesses']:
        verify_feature(w);need(w['source']in r['A']and w['owner_sha']==before['owner_sha']and digest(w['scores_sha']),'actual old training witness source')
        ids=initial[w['source']]['expected_ids'];pos=w['position']
        need(type(pos)is int and 0<=pos<len(ids)and w['prefix']==ids[:pos]and w['target']==ids[pos]and math.isfinite(w['target_margin'])and w['target_margin']>0,'witness target/prefix/margin')

def verify_factorial(r,verify_feature,prior=None):
    need(r['status']=='complete' and r['root_restored']and r['source_pins']==PINNED and r['B_gate']=='causal_factorial_complete','incomplete factorial')
    need(r['reference_exact']and r['prior_transaction_exact']and r['A_gate']['full']and r['A_gate']['held_correct']==len(r['AH']),'not full reference A')
    A=r['A'];AH=r['AH'];B=r['B'];BH=r['BH']
    need(r['gate_sources']==A and set(r['B_witness_sources'])==set(A[:2])and not set(A)&set(AH+B+BH),'held/foreign diagnostic')
    need(r['B_fork_root']==r['B_fork_restored']and set(r['B_arms'])=={'causal_factorial'},'fork rollback mismatch')
    a=r['B_arms']['causal_factorial'];need(a['root']==r['B_fork_root']and [z['label']for z in a['lessons']]==['north_full','east_full'],'fixed teacher protocol')
    initial=r['evaluations'][str(r['a_waves'])];need(all(verify_free(initial,A+AH).values()),'prior full A')
    n,e=a['lessons'];zero=a['zero'];scored=ticks=old_read_ticks=0
    for z,sid in ((n,B[0]),(e,B[1]),(zero,B[1])):
        l=z['lesson'];verify_state(z['before']);verify_state(z['after'])
        need(l['sid']==sid and z['after']['tick']-z['before']['tick']==l['ticks']and z['before']['source_sha']==z['after']['source_sha'],'teacher source/clock mismatch')
        witness(l,r,initial,verify_feature,z['before']);scored+=verify_teacher(l);ticks+=l['ticks'];old_read_ticks+=l['witness_read_ticks']
    need(base(n['before'])==a['root']and n['after']==e['before']==zero['before'],'factorial actual teacher roots')
    if prior is not None:
        p=prior['B_arms']['transaction_waterfill']['lessons']
        need(prior['B_fork_root']==r['B_fork_root']and prior['lessons']==r['lessons']and prior['evaluations']==r['evaluations'],'prior exact root/A source mismatch')
        for z,l in zip((n,e),p[:2]):
            t=l['transaction'];need(z['lesson']=={k:v for k,v in l.items()if k!='transaction'}and z['before']==t['before']and z['after']==t['candidate'],'actual full teacher differs from prior')
    need(all(check_read(n['gate'],A,initial,n['after']).values()),'north did not preserve A')
    f0=a['before_factor'];f1=a['after_factor'];check_factor(f0);check_factor(f1)
    need(base(f0)==base(e['before'])and base(f1)==base(e['after'])and f0['w_sha']!=f1['w_sha']and f0['other_sha']!=f1['other_sha']and f0['shape']==f1['shape'],'factor roots/degenerate factors')
    need(set(a['cells'])=={'C0W0','C1W1','C0W1','C1W0'},'factorial inventory')
    outcomes={};readticks=n['gate']['ticks']
    for name,i,j in (('C0W0',0,0),('C1W1',1,1),('C0W1',0,1),('C1W0',1,0)):
        z=a['cells'][name];bf=(f0,f1)[i];df=(f0,f1)[j];s=(e['before'],e['after'])[i];h=z['hybrid']
        need(h['actual_full_sha']==h['expected_full_sha']==z['owner']['owner_sha'] and h['other_sha']==bf['other_sha']and h['w_sha']==df['w_sha'],'cross hybrid digest mismatch')
        need(all(h[k]==bf[k]==z['owner'][k] for k in ('sidecar_sha','bank_sha','trace_sha'))and z['owner']['tick']==s['tick']and z['owner']['source_sha']==s['source_sha'],'cross state provenance')
        need(z['base_restored']==base(bf),'cross base restoration mismatch')
        if i==j:need(z['owner']==s,'diagonal root mismatch')
        outcomes[name]=sum(check_read(z,A,initial,z['owner']).values());readticks+=z['ticks']
    need(a['cells']['C0W0']['rows']==n['gate']['rows'],'before diagonal not exact')
    if prior is not None:need(a['cells']['C0W0']['rows']==p[0]['transaction']['gate']and a['cells']['C1W1']['rows']==p[1]['transaction']['gate'],'diagonal historical receipt mismatch')
    need(all(zero['lesson']['mesh'][0][k]==e['lesson']['mesh'][0][k]for k in ('feature_sha','scores_sha','input_sha','frame_ticks','eventful','position')),'zero first actual onset mismatch')
    need(zero['w_sha']==f0['w_sha']and zero['other_sha']!=f0['other_sha']and digest(zero['other_sha'])and zero['restored']==base(f0),'zero factor or restoration mismatch')
    zero_local=0
    for c in zero['lesson']['credit']:
        z=c['local']
        if z is None:continue
        verify_feature(z);need(z['certificate']['dose']==0. and z['applied_norm']==0. and z['requested_norm']==0. and z['changed_columns']==0,'zero local dose changed W');zero_local+=1
    need(zero_local==2,'missing actual zero native credit')
    outcomes['zero']=sum(check_read(zero['gate'],A,initial,zero['after']).values());readticks+=zero['gate']['ticks']
    full_delta=a['full_state_delta'];zero_delta=a['zero_state_delta'];key='spiking_language_loop/w_projector'
    need(full_delta['count']==len(full_delta['changed']) and zero_delta['count']==len(zero_delta['changed']) and key in full_delta['changed'] and key not in zero_delta['changed'],'component delta inventory W mismatch')
    need(full_delta['changed'][key]=={'before':f0['w_sha'],'after':f1['w_sha']},'component delta W digest mismatch')
    need(a['outcome']==outcomes,'incorrect factorial outcome')
    return dict(outcome=outcomes,native_teacher_ticks=ticks,native_scored=scored,old_witness_ticks=old_read_ticks+ r['B_witness_budget']['initial_parity_ticks'],A_diagnostic_read_ticks=readticks,all_factor_roots_exact=True,zero_readout_bit_exact=True,root_restored=True)
