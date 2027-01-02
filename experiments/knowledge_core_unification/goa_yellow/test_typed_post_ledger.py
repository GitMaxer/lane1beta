"""Actual synthetic HKB budget-qualified post-read outcomes and frozen ledgers."""
import gzip,json,sys
from hashlib import sha256
from pathlib import Path
HERE=Path(__file__).parent
sys.path.insert(0,str(HERE))
try:
    import benchmark_typed_post_bound as bound
    import benchmark_typed_post_shared as shared
finally:
    sys.path.pop(0)
def test_frozen_post_budget_and_shared_quality():
    for m,n,quality,switched,gain,reserve,actions in (
        (bound,'TYPED_POST_BOUND',(524,561),70,37,2246,1792),
        (shared,'TYPED_POST_SHARED',(542,572),68,30,1334,1713)):
        d=json.loads(gzip.decompress((HERE/(n+'_RAW.json.gz')).read_bytes()))
        old='frozen_'+Path(m.__file__).name+'.gz'
        assert sha256(gzip.decompress((HERE/old).read_bytes())).hexdigest()==d['source_sha256']
        proto=HERE/('frozen_'+n+'_PROTOCOL.md.gz')
        original_protocol=gzip.decompress(proto.read_bytes()) if proto.exists() else (HERE/(n+'_PROTOCOL.md')).read_bytes()
        assert sha256(original_protocol).hexdigest()==d['protocol_sha256']
        assert sha256((HERE/'U16_FROZEN_SWITCH_POLICY.json').read_bytes()).hexdigest()==d['policy_sha256']
        assert d['planned']==len(d['rows'])==768 and d['refused']==0 and d['action_reserve']==reserve
        assert d['production_admitted'] is False
        executed=0
        for i,r in enumerate(d['rows']):
            assert r['eligible'] and r['seed']==m.BASE+i*13
            assert set(r['caps'])=={str(c) for c in ((m.PRIMARY,*m.CAPS) if i<64 else (m.PRIMARY,))}
            for cap,a in r['caps'].items():
                assert set(a)==set(m.MODES)
                for x in a.values():
                    assert x['cap']==int(cap) and x['qualified'] and x['post_qualified'] and not x['post_failure']
                    keys=['external_pin_work','issuer_work','adviser_work','external','post_guard','post_logical','post_menu','post_final']
                    keys+=['post_catalog'] if m is bound else ['post_shared_declaration','post_subject_checks']
                    assert x['work']==sum(x[k] for k in keys)<=int(cap)
                    pre=x['external_pin_work']+x['issuer_work']+x['adviser_work']
                    if x['executed'] is None:
                        assert x['external']==x['gain']==0
                        assert x['suggested'] is None or x['reserve_deferred'] and int(cap)-pre<reserve
                    else:
                        executed+=1
                        assert x['executed']==x['suggested'] and x['external']==17 and int(cap)-pre>=reserve
                    assert x['gain'] in (0,1)
        assert executed==d['qa_post']['actions']==actions
        for cap in (m.PRIMARY,*m.CAPS):assert m.summary(d['rows'],cap)==d['summary'][str(cap)]
        p=d['summary'][str(m.PRIMARY)]
        assert p['fixture_gate'] and p['both_qualified']==768
        assert p['executed_switches']==switched and p['switched_wins']==gain and p['switched_losses']==0
        assert tuple(p['arms'][mode]['quality'] for mode in m.MODES)==quality
        assert p['broad_mean_lower']>0
        if m is shared:
            low=d['summary']['3840']
            assert low['gain']==-18 and low['losses']==19 and not low['fixture_gate']
            assert d['qa_post']['paired_original_post_actions']==128
            assert d['qa_post']['paired_original_post_work']-d['qa_post']['paired_shared_post_work']==128*912
