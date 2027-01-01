"""Verify immutable compressed experiment output; execute independently of fit."""
import json
from .records import load
from pathlib import Path
from .routes import descriptor,arity

def verify():
    d={r['rep']:r for r in load(Path(__file__).parent)}
    assert len(d)==11
    for r in d.values():
        for key in ('factor','pair','lookup2','lookup3','guided'):
            a=r['actual'][key]
            assert a['outside']==r['actual']['fixed']['outside']
            assert sum(a['scope'].values())+sum(a['outside'].values())==192
            assert r[key]['split']['heap']<=4096
            assert r[key]['split']['work']<=30_000_000
            for g in r[key]['split']['guard'].values():
                if g['active']:
                    assert g['full'] and g['joint'] and g['guard_span']['ok']
        for route,discovery in [('lookup2','discovery2'),('lookup3','discovery3'),('guided','discovery3')]:
            assert r[route]['split']['work']+r[discovery]['work']<=30_000_000
        assert all(not x['guard_active'] for x in r['local_given_route_controls'].values())
        assert all(not v['scope']['near_exact'] for v in r['global_actual'].values())
        if 'after' in r['lifecycle']:
            q=r['lifecycle']
            assert q['old_handles_stale'] and q['sibling_exact']
            assert q['after']['scope']==r['actual'][r['lifecycle_arm']]['scope']
            assert q['after']['outside']==r['actual']['fixed']['outside']
    for rep in (290100,290300,290400,291100):
        r=d[rep]
        assert descriptor(r['factor']['route'])==descriptor(r['hidden'])
        assert r['actual']['factor']['scope']['refused']==0
        assert r['actual']['pair']['scope']['near_exact']==r['actual']['lookup2']['scope']['near_exact']==0
    r=d[290500]
    assert descriptor(r['lookup3']['route'])==descriptor(r['hidden'])
    assert r['actual']['lookup3']['scope']=={'near_exact':24,'refused':0}
    assert r['actual']['factor']['scope']=={'near_exact':0,'refused':24}
    for rep in (290200,290700,290800,290900):
        assert all(not a['scope']['near_exact'] for a in d[rep]['actual'].values())
    r=d[290600];a=r['guard_acquisition'];assert a['acquired_receipts']==6 and a['exact_unaffected'] and a['recovered']
    assert r['actual']['factor']['scope']=={'near_exact':13,'refused':17}
    assert a['after']['scope']==a['restore']['actual']['scope']=={'near_exact':30,'refused':0}
    assert a['revoke']['affected']==[a['child']] and a['restore']['old_stale'] and a['restore']['exact_all']
    assert arity(d[291000]['factor']['route'])==2
    r=d[291100];assert r['screen_compare'] and r['factor']['route']==r['screen_reference']['route']
    assert r['factor']['split']['work']<r['screen_reference']['split']['work']
    print("verified",len(d),"actual-source cohorts; all exact/refusal, cap, work, lifecycle gates")
if __name__=="__main__":verify()
