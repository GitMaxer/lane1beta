"""Verify seed83 paired native raw receipts and recompute summary."""
from pathlib import Path
import gzip,hashlib,json
dest=Path(__file__).resolve().parent
compressed=(dest/'joint_seed83.jsonl.gz').read_bytes()
raw=gzip.decompress(compressed)
rows=[json.loads(line) for line in raw.splitlines()]
assert [r['stage'] for r in rows]==['start','initial_A','capture_A','fit_sphere_ce','A_sphere_ce','capture_B','fit_sphere_ce','AB_baseline','fit_sphere_ce','AB_joint_margin','summary']
start,initial,a,fa,ar,b,fb,base,fj,joint,end=rows
assert start['source_checkout_sha']==end['source_checkout_sha']=='379921e6e7b2d89de8fcf6efa8c42941336cc5c7'
for k in ('runtime_source_sha256','diagnostic_source_sha256'):assert start[k]==end[k]
assert start['seed']==83 and start['actual_vocabulary_count']==end['actual_vocabulary_count']==50257
assert start['joint_ab_margin']==end['joint_ab_margin']==.1
assert not start['source_checkout_tracked_dirty'] and not end['source_checkout_tracked_dirty']
assert end['source_restored'] and end['all_nonW_unchanged'] and end['source_identity_unchanged']
assert start['initial_sha']==end['initial_state_sha']==end['restored_state_sha']
assert a['capture_owner_W_sha']==start['initial_W_sha'] and b['capture_owner_W_sha']==fa['W_sha']
train=[]
for g in (a,b):
    assert g['captured_events']==g['expected_positions']==8
    assert g['exact_restore'] and g['nonW_sha']==start['initial_nonW_sha']
    for c in g['rows']:
        assert c['split']=='train'
        for p in c['positions']:
            assert p['eventful'] and p['native_linear_max_abs_error']<=2e-6
            train.append((c['key'],p['position'],p['target'],p['feature_sha256']))
assert fb['joint_margin'] is None and fj['joint_margin']==.1 and fj['joint_margin_coefficient']==1.
margins={}
for label,fit in [('baseline',fb),('joint',fj)]:
    assert fit['original_anchor_W_sha']==start['initial_W_sha']
    assert fit['capture_keys']==[c['key'] for g in (a,b) for c in g['rows']]
    assert fit['train_events']==len(train)==16
    assert fit['unsupported_columns_preserved']==50252
    assert fit['max_norm_error']<2e-6 and fit['loss_after']<=fit['loss_before']
    m=fit['raw_train_joint_margins'];assert m['required_margin']==.1
    for p,(key,pos,target,sha) in zip(m['rows'],train):
        assert p['kind']==('STOP' if pos==1 else 'CONTINUE') and p['target']==target
        assert p['satisfied']==(p['margin']>=.1)
        assert p['violation']==max(0.,.1-p['margin'])
        if pos==1:assert target==start['eos'] and p['competitor']!=target
        else:assert target!=start['eos'] and p['competitor']==start['eos']
    margins[label]=m
cases={c['key']:c for c in start['cases']}
stages={}
for q in (initial,ar,base,joint):
    assert q['same_owner_restore'] and q['nonW_sha']==start['initial_nonW_sha']
    groups={}
    for r in q['rows']:
        c=cases[r['case_id']]
        assert r['family']==c['family'] and r['split']==c['split'] and r['target']==c['target']
        first=bool(r['decision_ids'] and r['decision_ids'][0]==c['target'])
        exact=r['decision_ids']==[c['target'],start['eos']] and r['learned_eos'] and not r['eventless_decisions']
        assert first==r['first_correct'] and exact==r['exact_eos']
        group=groups.setdefault(f'{r["family"]}_{r["split"]}',{'attempts':0,'first_correct':0,'exact_eos':0,'learned_eos':0,'eventless':0})
        group['attempts']+=1;group['first_correct']+=int(first);group['exact_eos']+=int(exact)
        group['learned_eos']+=int(r['learned_eos']);group['eventless']+=int(bool(r['eventless_decisions']))
    for g,counts in groups.items():assert all(q['aggregate'][g][k]==v for k,v in counts.items())
    stages[q['stage']]=dict(groups=groups,failures=[dict(key=r['case_id'],ids=r['decision_ids'],
          ranks=[p['rank'] for p in r['full_rank']],margins=[p['margin'] for p in r['full_rank']]) for r in q['rows'] if not r['exact_eos']])
summary={'raw_sha256':hashlib.sha256(raw).hexdigest(),'gzip_sha256':hashlib.sha256(compressed).hexdigest(),
         'start':{k:v for k,v in start.items() if k!='cases'},'fits':{'A':fa,'AB_baseline':fb,'AB_joint':fj},
         'physical_ticks':end['total_physical_ticks_including_discarded_scout'],'seconds':end['seconds'],
         'restored_state_sha':end['restored_state_sha'],'captured_A':a['captured_events'],'captured_B':b['captured_events'],
         'capture_max_native_linear_error':max(p['native_linear_max_abs_error'] for g in (a,b) for c in g['rows'] for p in c['positions']),
         'stages':stages}
assert json.loads((dest/'joint_seed83_summary.json').read_text())==summary, 'summary differs from raw evidence'
print(summary['raw_sha256'],summary['gzip_sha256'],summary['seconds'],summary['physical_ticks'])
for k,v in margins.items():print(k,v['groups'])
for k,v in stages.items():print(k,v['groups'])
