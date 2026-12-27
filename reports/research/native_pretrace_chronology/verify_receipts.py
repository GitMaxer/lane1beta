"""Recompute historical-credit witness conclusions from detached JSON receipts."""
from pathlib import Path
import gzip
import hashlib
import json
import math

p=Path(__file__).with_name('evidence.json.gz')
packed=p.read_bytes()
raw=gzip.decompress(packed)
q=json.loads(raw)
assert hashlib.sha256(raw).hexdigest()=='ba246c6a853d925d0b80f600f2e97aba94896e8fe5db19f4bb828b0344d63092'
assert q['source']['actual_checkout']=='496a545e63bf7bfa157cd5f83df1892e3653990d'
assert q['source']['runtime_source_sha256']=='2277ab9a822342ce636b118daf9bfd311f48192889927aaf578c8db30a08d4dc'
assert not q['source']['actual_checkout_tracked_dirty']
assert q['source_identity_unchanged'] and q['process_rng_preserved'] and not q['release_permitted']
assert q['threads']==1 and q['device']=='cpu'
witnesses={(w['seed'],w['sparse'],w['case']):w for w in q['witnesses']}
assert len(witnesses)==len(q['witnesses'])==16
repeats=[];highs=[];dense_novels=[];same=0
for seed in (123,314):
    for sparse in (True,False):
        for case in ('repeat','repeat_high','novel','same_tick'):
            w=witnesses[seed,sparse,case];r=w['result']
            assert r['source_before_sha']==r['source_after_sha']
            assert r['same_error'] and r['process_rng_preserved'] and r['delivery_phasic_da']==0.
            assert r['exposure_spikes']==32 and r['mesh_final_zonal_count']>0
            assert max(r['independent_oracle_max_error'])==0.
            for field in ('capture_pin','full_ring_sha','historical_pretrace_sha','historical_receipt_sha'):
                assert len(r[field])==64 and all(c in '0123456789abcdef' for c in r[field])
            a=r['actual_eligibility_l1_by_feature'];b=r['exposure_control_eligibility_l1_by_feature']
            assert r['historical_pretrace'][0]==1. and r['historical_x'][0]==1.
            assert r['tick']==1
            if case in ('repeat','repeat_high'):
                assert r['teacher_clock']==2 and w['future'] is not None
                ratio=a[0]/b[0]
                assert math.isclose(ratio,.6+.4*r['current_pretrace'][0],rel_tol=1e-6)
                (repeats if case=='repeat' else highs).append(ratio)
            elif case=='novel':
                assert r['future_only_feature_ids']==[1] and b[1]==0.
                if sparse:
                    assert a[1]==0. and not r['historical_pre_gate'][1]
                else:
                    assert a[1]>0. and r['historical_pre_gate'] is None
                    dense_novels.append(a[1])
            else:
                assert a==b and r['teacher_clock']==1 and r['post_clone_state_equal']
                assert r['actual_weight_delta_l1_by_feature']==r['exposure_control_weight_delta_l1_by_feature']
                same+=1
parity=q['ordinary_observer_parity']
assert len(parity)==10
configs={(r['seed'],r['zones'],r['width']) for r in parity}
assert len(configs)==10
ticks=0
for p in parity:
    assert p['exact'] and p['plain_ticks']==p['observed_ticks']
    assert len(p['plain_ticks'])==12
    assert [r['tick'] for r in p['plain_ticks']]==list(range(1,13))
    assert all(len(r['state'])==len(r['raw'])==64 for r in p['plain_ticks'])
    ticks+=len(p['plain_ticks'])*2
print(json.dumps(dict(witnesses=16,repeat_ratios=repeats,high_repeat_ratios=highs,
                      dense_future_only_credit=dense_novels,same_tick_exact=same,
                      paired_ordinary_physical_ticks=ticks,raw_sha256=hashlib.sha256(raw).hexdigest(),
                      gzip_sha256=hashlib.sha256(packed).hexdigest()),indent=2))
