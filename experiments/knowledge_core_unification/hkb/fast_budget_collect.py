"""Collect measured raw controls; assert exact stress/replay and cache equality."""
import json
from pathlib import Path
D=Path(__file__).parent

def load(name):return json.loads((D/name).read_text())

def collect():
    stress=[]
    for n,seed in ((100,20411),(300,20417),(1000,20431)):
        a=load(f'fast_stress_{n}_{seed}_stockplanner.json');b=load(f'fast_stress_{n}_{seed}_fast.json')
        for p in ('initial','revision','growth','revocation'):
            x,y=a[p],b[p];assert x['generation']==y['generation'] and x['alloc']['total']==y['alloc']['total']<=a['budget']==b['budget']
            assert x['verify']['correct']==y['verify']['correct']==n+(p=='growth')
            for row in (x,y):
                assert row['verify']['max_abs_error']<1e-8
                if 'sample_recover' in row:assert not sum(row['sample_recover'][k] for k in ('wrong','refused','negative_wrong'))
        stress.extend((a,b))
    replay=load('fast_budget_replay_results.json');assert len(replay)==12
    for r in replay:
        for p in ('initial','growth','revocation'):
            a=r['results'][p];assert not sum(a['score'][k] for k in ('wrong','refused','negative_wrong')) and a['alloc']['total']<=r['budget']
    caches={m:load(f'fast_cache_{m}.json') for m in ('none','small','default','full')};assert len({r['cold_digest'] for r in caches.values()})==1 and len({r['warm_digest'] for r in caches.values()})==1
    # Historical controlled full-key variant, same Cholesky algorithm; 100
    # full-key preceded Cholesky and is deliberately not included in comparison.
    fullkey=[]
    for n,seed in ((300,20417),(1000,20431)):
        p=D/f'fast_stress_{n}_{seed}_fast_fullkey.json'
        if p.exists():
            earlier=json.loads(p.read_text());final=next(x for x in stress if x['n']==n and x['method']=='fast')
            assert all(earlier[q]['generation']==final[q]['generation'] for q in ('initial','revision','growth','revocation'))
            fullkey.append(earlier)
    result=dict(stress=stress,replay=replay,cache_pressure=caches,fullkey_history=fullkey)
    (D/'fast_budget_results.json').write_text(json.dumps(result,indent=2)+'\n')
    return result
if __name__=='__main__':
    r=collect();print('stress pairs',len(r['stress'])//2,'replay arms',len(r['replay']),'cache ablations',len(r['cache_pressure']))
