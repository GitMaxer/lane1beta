"""Frozen actual current synthetic HKB budget-admissibility ledger."""
import gzip,json,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
try:
    import benchmark_typed_advisory_budgeted as m
finally:
    sys.path.pop(0)
def test_budgeted_advisory_all_current_and_post_charges():
    d=json.loads(gzip.decompress((HERE/'TYPED_ADVISORY_BUDGETED_RAW.json.gz').read_bytes()))
    source=HERE/'benchmark_typed_advisory_budgeted.py'
    old=HERE/('frozen_'+source.name+'.gz')
    original=gzip.decompress(old.read_bytes()) if old.exists() else source.read_bytes()
    assert sha256(original).hexdigest()==d['source_sha256']
    proto=HERE/'TYPED_ADVISORY_BUDGETED_PROTOCOL.md'
    old=HERE/('frozen_'+proto.name+'.gz')
    original=gzip.decompress(old.read_bytes()) if old.exists() else proto.read_bytes()
    assert sha256(original).hexdigest()==d['protocol_sha256']
    assert sha256((HERE/'U16_FROZEN_SWITCH_POLICY.json').read_bytes()).hexdigest()==d['policy_sha256']
    assert len(d['rows'])==d['planned']==768 and d['refused']==0 and d['production_admitted'] is False
    executed=paid_pairs=gate_pairs=feasible=0
    for i,r in enumerate(d['rows']):
        assert r['eligible'] and r['seed']==m.BASE+i*13
        assert set(r['caps'])=={str(c) for c in ((m.PRIMARY,*m.CAPS) if i<64 else (m.PRIMARY,))}
        for cap,arms in r['caps'].items():
            assert set(arms)==set(m.MODES)
            for x in arms.values():
                assert x['qualified'] and x['post_qualified'] and not x['post_failure'] and x['cap']==int(cap)
                assert x['work']==sum(x[k] for k in ('external_pin_work','issuer_work','adviser_work','external','post_work'))<=int(cap)
                assert x['adviser_work']==sum(x['adviser_accounting'].values())
                if x['executed'] is None:
                    assert x['external']==x['post_work']==x['gain']==0
                else:
                    executed+=1
                    assert x['executed']==x['suggested'] and x['external']==17
                    assert x['post_work']==sum(x['post_accounting'].values())
                assert x['gain'] in (0,1)
            for stem in ('original','shared'):
                st,fr,g=(arms[stem+'_'+k] for k in ('static','frozen','budgeted'))
                if st['suggested'] is not None and st['executed'] is not None:
                    feasible+=1
                    assert g['executed'] is not None
                ch=fr if g['used']=='filtered_frozen' else st
                assert g['suggested']==ch['suggested'] and g['adviser_work']==ch['adviser_work']
                gate_pairs+=1
            for k in ('static','frozen'):
                a,b=(arms[x+'_'+k] for x in ('original','shared'))
                assert a['adviser_work']-b['adviser_work']==832 and a['suggested']==b['suggested']
                paid_pairs+=1
    assert executed==d['qa_post']['actions']==3245
    assert (paid_pairs,gate_pairs,feasible)==(2304,2304,1096)
    for cap in (m.PRIMARY,*m.CAPS):
        assert m.summary(d['rows'],cap)==d['summary'][str(cap)]
    s=d['summary']['3072'];a=s['arms'];p=s['comparisons']['shared_static__shared_budgeted']
    assert a['shared_static']['quality']==555 and a['shared_budgeted']['quality']==578
    assert p['gate'] and p['executed_switches']==47 and p['switched_wins']==23 and p['switched_losses']==0
    assert a['shared_frozen']['executed']==760 and a['shared_budgeted']['executed']==764
    assert not s['comparisons']['shared_static__shared_frozen']['gate']
    assert all(a[n]['executed']==0 for n in ('original_static','original_frozen','original_budgeted'))
