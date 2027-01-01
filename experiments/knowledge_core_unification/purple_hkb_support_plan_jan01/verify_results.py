"""Inspect exact transparent actual-source records, independent of solver."""
from pathlib import Path
import json
def verify():
    d={}
    for f in Path(__file__).parent.glob('final*.json'):
        if f.stat().st_size:
            q=json.loads(f.read_text());d.setdefault(q['rep'],[]).append(q)
    assert all(k in d for k in (292600,292700,292900,293200))
    for rep in (292600,292700,292900):
        q=d[rep][-1];a=q['arms'];assert set(a)=={'milp','greedy','passive'}
        for name,r in a.items():
            assert r['acq']==60 and r['preserved'] and r['old_handle_stale'] and r['heap']<=4096
            assert r['after']['outside']==r['before']['outside']
            for part in ('scope','outside'):assert 'false_precision' not in r['after'][part]
            assert sum(map(len,r['plan']['picked'].values()))==10
            cells=[tuple(z)for xs in r['plan']['picked'].values()for z in xs];assert len(set(cells))==10
            if rep!=292600:assert r['eligibility_duplicate_and_stale_refused']
            if r['recovered']:
                c=r['revoke_restore'];assert c['old_stale'] and c['exact_all'] and c['actual']['scope']==r['after']['scope']
        assert a['milp']['plan']['state']==a['greedy']['plan']['state']=='feasible'
        assert a['passive']['plan']['state']=='unsupported'
        if rep!=292900:
            assert a['milp']['recovered']and a['greedy']['recovered']and not a['passive']['recovered']
            assert a['milp']['after']['scope']['refused']==0
            assert a['milp']['lookup']['triple_lookup']['scope']==a['milp']['after']['scope']
            assert not a['milp']['lookup']['pair_lookup']['scope']['near_exact']
        else:assert all(not r['recovered'] and r['after']['scope']==r['before']['scope']for r in a.values())
    q=d[293200][-1];assert q['rare']['state']=='infeasible_capacity'and q['actual_source_no_acquisition']
    assert sum(q['rare']['min_count'].values())>q['rare']['pool']
    for rep,rows in d.items():
        for q in rows:
            for r in q.get('arms',{}).values():
                if 'after'in r:
                    assert r['heap']<=4096 and r['before']['outside']==r['after']['outside'] and 'false_precision'not in r['after']['scope']
    e=Path(__file__).parent/'exposed_290100_repair.json'
    if e.exists():
        a=json.loads(e.read_text())['arms'];assert a['milp']['plan']['state']=='unknown_rank'and 'acq'not in a['milp']
        assert a['greedy']['after']['scope']=={'near_exact':22,'refused':0} and a['passive']['after']['scope']=={'near_exact':11,'refused':11}
    for q in d.get(292100,[]):
        a=q['arms'];assert all(not v['initially_active'] and v['acq']==60 for v in a.values())
        assert a['milp']['after']['scope']==a['greedy']['after']['scope']=={'near_exact':23,'refused':0} and a['passive']['after']['scope']=={'near_exact':11,'refused':12}
    for r in d.get(292800,[]):
        if 'flexible_cap'in r:assert r['flexible_cap']['state']=='feasible'and sum(r['flexible_cap']['result']['budget'].values())==8 and r['actual_source_no_acquisition']
    print('verified',sum(map(len,d.values())),'transparent actual-source records plus exposed negative when present')
if __name__=='__main__':verify()
