"""Verify exact published receipt digests and recompute compact summary."""
from pathlib import Path
import gzip, hashlib, json
dest=Path(__file__).resolve().parent
summaries={}
for seed,weighted in ((71,False),(97,False),(97,True)):
    suffix='_weight2' if weighted else ''
    key=f'{seed}{suffix}'
    compressed=(dest/f'seed{key}.jsonl.gz').read_bytes()
    raw=gzip.decompress(compressed)
    rows=[json.loads(line) for line in raw.splitlines()]
    names=['start','initial_A','capture_A','fit_sphere_ce','A_sphere_ce','capture_B','fit_sphere_ce',
           'B_only_sphere_ce','fit_sphere_ce','AB_sphere_ce'+('_weighted_eos' if weighted else ''),'summary']
    assert [r['stage'] for r in rows]==names
    start,initial,a,fa,ar,b,fb,br,fab,abr,end=rows
    expected_checkout='4181aaef31c2f8554619078c9f9f0a35aa19b45c' if weighted else 'ca605bd46647f6a3f9c317de7d65588362b6cd7f'
    assert start['source_checkout_sha']==end['source_checkout_sha']==expected_checkout
    if weighted:
        base=[json.loads(line) for line in gzip.decompress((dest/'seed97.jsonl.gz').read_bytes()).splitlines()]
        for key2 in ('initial_sha','initial_nonW_sha','initial_W_sha','cases','runtime_source_sha256','assets_sha256','vocab_order_sha256'):
            assert start[key2]==base[0][key2]
        assert a==base[2] and b==base[5]
        for q,orig in ((fa,base[3]),(fb,base[6])):
            assert {k:v for k,v in q.items() if k not in ('train_eos_weight','train_eos_id')}==orig
        assert fab['train_eos_weight']==2. and fab['train_eos_id']==start['eos']
        assert start['ab_train_eos_weight']==end['ab_train_eos_weight']==2.
        assert ar==base[4] and br==base[7]

    assert start['runtime_source_sha256']==end['runtime_source_sha256']
    assert start['diagnostic_source_sha256']==end['diagnostic_source_sha256']
    assert end['source_restored'] and end['all_nonW_unchanged'] and end['source_identity_unchanged']
    assert start['initial_sha']==end['initial_state_sha']==end['restored_state_sha']
    assert not start['source_checkout_tracked_dirty'] and not end['source_checkout_tracked_dirty']
    assert start['seed']==seed and start['actual_vocabulary_count']==end['actual_vocabulary_count']==50257
    assert a['capture_owner_W_sha']==start['initial_W_sha'] and b['capture_owner_W_sha']==fa['W_sha']
    for group in (a,b):
        assert group['expected_positions']==8
        assert group['exact_restore'] and group['nonW_sha']==start['initial_nonW_sha']
        assert all(r['split']=='train' for r in group['rows'])
    for f,group in ((fa,[a]),(fb,[b]),(fab,[a,b])):
        assert f['original_anchor_W_sha']==start['initial_W_sha']
        assert f['capture_keys']==[r['key'] for g in group for r in g['rows']]
        assert f['train_events']==sum(g['captured_events'] for g in group)
        assert f['unsupported_columns_preserved']+len(f['supported_token_ids'])==50257
        assert f['max_norm_error']<2e-6 and f['loss_after']<=f['loss_before']
    cases={r['key']:r for r in start['cases']}
    stages={}
    for q in (initial,ar,br,abr):
        assert q['same_owner_restore'] and q['nonW_sha']==start['initial_nonW_sha']
        groups={}
        for r in q['rows']:
            c=cases[r['case_id']]
            assert r['family']==c['family'] and r['split']==c['split'] and r['target']==c['target']
            expected=bool(r['decision_ids'] and r['decision_ids'][0]==c['target'])
            assert expected==r['first_correct']
            exact=r['decision_ids']==[c['target'],start['eos']] and r['learned_eos'] and not r['eventless_decisions']
            assert exact==r['exact_eos']
            group=groups.setdefault(f'{r["family"]}_{r["split"]}',{'attempts':0,'first_correct':0,'exact_eos':0,'learned_eos':0,'eventless':0})
            group['attempts']+=1;group['first_correct']+=int(expected);group['exact_eos']+=int(exact)
            group['learned_eos']+=int(r['learned_eos']);group['eventless']+=int(bool(r['eventless_decisions']))
        for g,counts in groups.items():
            assert all(q['aggregate'][g][k]==v for k,v in counts.items())
        stages[q['stage']]=dict(groups=groups,failures=[{'case':r['case_id'],'ids':r['decision_ids'],
            'first_correct':r['first_correct'],'eventless':r['eventless_decisions'],
            'target_ranks':[d['rank'] for d in r['full_rank']],
            'margins':[d['margin'] for d in r['full_rank']]} for r in q['rows'] if not r['exact_eos']])
    raw_sha=hashlib.sha256(raw).hexdigest()
    gz_sha=hashlib.sha256(compressed).hexdigest()
    summaries[key]={'raw_sha256':raw_sha,'gzip_sha256':gz_sha,'raw_bytes':len(raw),'gzip_bytes':len(compressed),
         'start':{k:v for k,v in start.items() if k!='cases'},'fits':{'A':fa,'B_only':fb,'AB':fab},
         'physical_ticks':end['total_physical_ticks_including_discarded_scout'],'seconds':end['seconds'],
         'restored_state_sha':end['restored_state_sha'],'captured_A':a['captured_events'],'captured_B':b['captured_events'],
         'stages':stages,'paired_seed97_capture_and_unweighted_fits_exact':True if weighted else None}
assert json.loads((dest/'summary.json').read_text())==summaries, 'summary differs from raw evidence'
for seed,s in summaries.items():
 print(seed,s['raw_sha256'],s['gzip_sha256'],s['seconds'],s['physical_ticks'])
 for stage,z in s['stages'].items():print(stage,z['groups'])
