"""Verify every frozen actual shape-reserve ledger and paired quality."""
import gzip,json,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
try:
    import benchmark_typed_shape_reserve as m
finally:
    sys.path.pop(0)
def test_shape_actual_ledger_and_primary_gate():
    d=json.loads(gzip.decompress((HERE/'TYPED_SHAPE_RESERVE_RAW.json.gz').read_bytes()))
    for name,key in (('benchmark_typed_shape_reserve.py','source_sha256'),('TYPED_SHAPE_RESERVE_PROTOCOL.md','protocol_sha256')):
        p=HERE/name;f=HERE/('frozen_'+name+'.gz')
        assert sha256(gzip.decompress(f.read_bytes()) if f.exists() else p.read_bytes()).hexdigest()==d[key]
    assert d['planned']==len(d['rows'])==768 and d['refused']==0 and d['production_admitted'] is False
    executed=0
    for i,r in enumerate(d['rows']):
        assert r['eligible'] and r['seed']==m.BASE+i*13
        assert set(r['caps'])=={str(c) for c in ((m.PRIMARY,m.SECONDARY,m.DIAG) if i<64 else (m.PRIMARY,m.SECONDARY))}
        for cap,a in r['caps'].items():
            assert set(a)==set(m.MODES)
            for x in a.values():
                assert x['qualified'] and x['post_qualified'] and not x['post_failure'] and x['cap']==int(cap)
                assert x['work']==sum(x[k] for k in ('external_pin_work','issuer_work','adviser_work','external','post_work'))<=int(cap)
                assert x['adviser_work']==sum(x['adviser_accounting'].values())
                if x['executed'] is None:
                    assert x['external']==x['post_work']==x['gain']==0
                else:
                    executed+=1
                    assert x['executed']==x['suggested'] and x['external']==17
                    assert x['post_work']==sum(x['post_accounting'].values())
                    if x['mode'].startswith('shape'):
                        assert x['actual_required_grant']+17<=x['post_grant']
                assert x['gain'] in (0,1)
            if a['fixed_static']['executed'] is not None:assert a['shape_static']['executed'] is not None
            if a['shape_static']['executed'] is not None:assert a['shape_budgeted']['executed'] is not None
    assert executed==d['qa_post']['actions']==4680
    for c in (m.PRIMARY,m.SECONDARY,m.DIAG):assert m.summary(d['rows'],c)==d['summary'][str(c)]
    p=d['summary']['3008'];a=p['arms'];s=p['comparisons']['shape_static__shape_budgeted']
    assert s['gate'] and s['executed_switches']==67 and s['switched_wins']==37 and s['switched_losses']==0
    assert a['shape_static']['quality']==549 and a['shape_budgeted']['quality']==586
    assert not p['comparisons']['fixed_budgeted__shape_budgeted']['gate']
