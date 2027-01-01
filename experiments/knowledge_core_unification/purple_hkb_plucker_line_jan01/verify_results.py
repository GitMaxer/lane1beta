"""Verify transparent full actual global line proof and noise refusal."""
import json
from pathlib import Path
def verify():
    records=[(f.name,json.loads(f.read_text()))for f in Path(__file__).parent.glob('*.json')if f.stat().st_size]
    by={name:d for name,d in records}
    expected=['exposed_296300_incidence.json','final_298200_arbitrary_sparse.json','final_298300_arbitrary.json','final_298400_ordinal.json','final_298500_dense.json','final_298600_geometry_rank2.json','final_298700_exact_author.json','final_298800_nonstationary.json','final_298900_thin.json','final_299100_exact_sparse.json','locked_296300_dual_bound.json','locked_298500_dual_bound.json','final_299200_exact_dense_dual.json']
    assert all(f in by for f in expected)
    for name,d in records:
        a=d['actual'];assert all(v['outside']==a['global']['outside']for v in a.values())
        for k,r in a.items():
            assert 'false_precision'not in r['scope']and 'false_precision'not in r['outside'] and sum(r['scope'].values())+sum(r['outside'].values())==192
        for key in ('global_line','tight_line','exact_line'):
            if not d.get(key):continue
            r=d[key]['adapter']
            if r['accepted']:
                assert r['global_bound']<=1e-6 and r['heap']<=4096 and r['params']==10
                m=r['attempts'][f"{r['selected'][0]}:{r['selected'][1]}"]
                assert m['global_accepted']and m['incidence']['robust_kernel_dim1']and m['bound']['uncertainty_ok']and m['fit_max']<=m['fit_eps']
        q=d.get('local_revoke')
        if q:assert q['old_stale']and q['exact_all']and q['admitted']['accepted']and q['actual']['scope']['refused']==0
    for name,n in [('exposed_296300_incidence.json',21),('final_298200_arbitrary_sparse.json',20),('final_298300_arbitrary.json',25),('final_298400_ordinal.json',24),('final_298500_dense.json',27),('locked_296300_dual_bound.json',21)]:
        d=by[name];assert d['actual']['global']['scope']==d['actual']['tight']['scope']=={'near_exact':0,'refused':n}
        assert d['incidence_diagnostic']=={'near_exact':n,'wrong':0,'refused':0}
    for name,n in [('final_298700_exact_author.json',22),('final_299100_exact_sparse.json',13),('final_299200_exact_dense_dual.json',23)]:
        d=by[name];assert d['exact_line']['adapter']['accepted']and d['actual']['exact']['scope']=={'near_exact':n,'refused':0}
    d=by['locked_298500_dual_bound.json'];assert d['global_line']['adapter']['accepted']and d['actual']['global']['scope']=={'near_exact':27,'refused':0}
    ref=by['final_298500_dense.json']['global_line']['adapter']['attempts']['0:2'];new=d['global_line']['adapter']['attempts']['0:2']
    assert ref['fit_max']==new['fit_max']and ref['bound']['global_output_bound']>1e-6>=new['bound']['global_output_bound']
    assert not d['tight_line']['adapter']['accepted']
    for name,n in [('final_298600_geometry_rank2.json',22),('final_298800_nonstationary.json',27),('final_298900_thin.json',23)]:
        d=by[name];assert d['actual']['global']['scope']=={'near_exact':0,'refused':n}and d['incidence_diagnostic']['refused']==n
    if 'final_299300_exact_drift.json'in by:
        d=by['final_299300_exact_drift.json'];r=d['exact_drift'];assert d['exact_line']['adapter']['accepted']and not r['delayed']['accepted']and r['admitted']['accepted']and r['old_stale']and r['outside_exact']and r['restore_exact']
        assert r['actual']['scope']==r['actual_restored']['scope']=={'near_exact':27,'refused':0}
    print('verified',len(records),'actual source global rank-one records')
if __name__=='__main__':verify()
