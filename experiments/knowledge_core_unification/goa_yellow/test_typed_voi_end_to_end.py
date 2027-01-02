"""Frozen actual typed end-to-end ledger and owner-level checks."""
import gzip,json,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
try:
    from benchmark_typed_voi_end_to_end import summary,PRIMARY,CAPS,MODES,POST_RESERVE,N,BASE
finally:
    sys.path.pop(0)
def test_frozen_actual_typed_end_to_end():
    d=json.loads(gzip.decompress((HERE/'TYPED_VOI_END_TO_END_RAW.json.gz').read_bytes()))
    assert sha256((HERE/'benchmark_typed_voi_end_to_end.py').read_bytes()).hexdigest()==d['source_sha256']
    assert sha256((HERE/'TYPED_VOI_END_TO_END_PROTOCOL.md').read_bytes()).hexdigest()==d['protocol_sha256']
    assert sha256((HERE/'U16_FROZEN_SWITCH_POLICY.json').read_bytes()).hexdigest()==d['policy_sha256']
    assert len(d['rows'])==N==768 and d['refused']==1 and d['production_admitted'] is False
    assert [r['seed'] for r in d['rows']]==[BASE+i*13 for i in range(N)]
    executed=0
    for i,r in enumerate(d['rows']):
        if not r['eligible']:
            assert not r['caps']
            continue
        assert set(r['caps'])=={str(c) for c in ((PRIMARY,*CAPS) if i<64 else (PRIMARY,))}
        for cap,a in r['caps'].items():
            assert set(a)==set(MODES)
            for x in a.values():
                assert x['cap']==int(cap) and x['qualified']
                assert x['work']==sum(x[k] for k in ('external_pin_work','issuer_work','adviser_work','external','post_work'))<=int(cap)
                assert x['gain'] in (0,1) and x['quality']==x['base_quality']+x['gain']
                pre=x['external_pin_work']+x['issuer_work']+x['adviser_work']
                if x['executed'] is None:
                    assert x['external']==x['post_work']==x['gain']==0
                    assert x['suggested'] is None or x['reserve_deferred'] and int(cap)-pre<POST_RESERVE
                else:
                    executed+=1
                    assert x['executed']==x['suggested'] and x['external']==17 and int(cap)-pre>=POST_RESERVE
    assert executed==d['qa_post']['revisions']==1668
    for cap in (PRIMARY,*CAPS):
        assert summary(d['rows'],cap)==d['summary'][str(cap)]
    v=d['summary'][str(PRIMARY)]
    assert v['fixture_gate'] and v['both_qualified']==767
    assert v['executed_switches']==62 and v['switched_wins']==28 and v['switched_losses']==0
    assert v['arms']['filtered_static']['quality']==535 and v['arms']['filtered_frozen']['quality']==563
    assert v['broad_mean_lower']>0
