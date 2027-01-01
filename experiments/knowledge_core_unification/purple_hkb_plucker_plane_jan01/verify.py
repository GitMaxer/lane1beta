import json
from pathlib import Path

def verify():
    p=Path(__file__).parent
    files=sorted(p.glob('final_*.json'))+sorted(p.glob('exposed_*.json'))
    assert len(files)==8
    exact=0
    for f in files:
        assert f.stat().st_size<400000
        d=json.loads(f.read_text()); n=sum(d['actual']['global']['scope'].values()); o=d['actual']['global']['outside']
        assert n+sum(o.values())==192
        for k,r in d['actual'].items():
            assert r['outside']==o and sum(r['scope'].values())==n and set(r['scope'])<={'near_exact','refused'}
        for k,eps in [('global_plane',5e-8),('tight_plane',1e-8),('exact_plane',1e-12)]:
            if not d[k]: continue
            a=d[k]['adapter']; assert d[k]['heap']<=4096
            if a['accepted']:
                c=a['attempts'][f"{a['selected'][0]}:{a['selected'][1]}"]
                assert a['global_bound']<=1e-6 and c['fit_max']<=eps and a['params']==14
                assert a['guard']['guard_max']<=1e-6
                assert d['actual'][{'global_plane':'global','tight_plane':'tight','exact_plane':'exact'}[k]]['scope']['near_exact']==n
                if k=='exact_plane': exact+=n
        if 'local_revoke' in d:
            r=d['local_revoke']; assert r['old_stale'] and r['exact_all'] and r['actual']['scope']['near_exact']==n and r['actual']['outside']==o
    assert exact==77
    print('8/8 transparent records; 77 exact-author scoped hypotheses; source lifecycle and exterior parity verified')
if __name__=='__main__':verify()
