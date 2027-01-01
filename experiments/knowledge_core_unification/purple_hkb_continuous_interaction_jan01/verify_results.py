"""Verify transparent full actual continuous interaction source evidence."""
from pathlib import Path
from .records import load
def verify():
    records=list(load(Path(__file__).parent));by={}
    for d in records:by.setdefault(d['rep'],[]).append(d)
    assert all(r in by for r in range(297100,298100,100))
    for d in records:
        a=d['actual'];assert all(v['outside']==a['interaction']['outside']for v in a.values())
        for k,r in a.items():
            assert 'false_precision'not in r['scope']and 'false_precision'not in r['outside'] and sum(r['scope'].values())+sum(r['outside'].values())==192
            assert d[k]['heap']<=4096
        if d.get('screen_compare'):
            assert d['screen_reference']['adapter'].get('selected')==d['interaction']['adapter'].get('selected')
            assert d['interaction']['adapter']['work']<d['screen_reference']['adapter']['work']
        l=d.get('lifecycle')
        if l and not l.get('refused'):
            assert not l['delayed']['accepted']and l['admitted']['accepted']and l['restore_exact']and l['old_stale']
            assert l['after']['scope']==a['interaction']['scope']and l['after']['outside']==a['interaction']['outside']
            assert not l['nonstationary_refusal']['accepted']and l['nonstationary_parent_refused']==sum(a['interaction']['scope'].values())
            for q in l.get('source_lifecycle',[]):assert q['all_categorical_exact']
        if d['mode']=='guard_hole':
            r=d['guard_acquisition'];assert r['acquired_receipts']==6 and r['admission']['accepted']and r['restore']['accepted']and not r['revoke']['accepted']and r['old_stale']
            assert r['after']['scope']==r['actual']['scope']=={'near_exact':24,'refused':0}
    for rep,n,k,p in [(297100,26,26,8),(297200,27,34,8),(297300,21,43,8),(297500,26,26,16)]:
        d=by[rep][0];r=d['interaction']['adapter'];assert r['accepted']and r['selected'][0]==0 and r['selected'][1]==k and r['params']==p
        assert d['actual']['interaction']['scope']=={'near_exact':n,'refused':0}
        assert all(d['actual'][key]['scope']=={'near_exact':0,'refused':n}for key in ('single_axis','additive','unrestricted_pair'))
        assert all(not c['guard_active']for c in d['whole_controls'].values())
    d=by[297400][0];assert d['interaction']['adapter']['params']==12 and d['actual']['interaction']['scope']==d['actual']['additive']['scope']=={'near_exact':27,'refused':0}
    d=by[297900][0];assert d['interaction']['adapter']['selected'][1:]==[2,1] and d['actual']['interaction']['scope']==d['actual']['single_axis']['scope']==d['actual']['additive']['scope']=={'near_exact':25,'refused':0}
    for rep,n in [(297600,24),(297800,25),(298000,24)]:
        assert all(r['scope']=={'near_exact':0,'refused':n}for r in by[rep][0]['actual'].values())
    for d in by.get(297600,[]):
        if 'rank_acquisition'in d:
            r=d['rank_acquisition'];assert r['state']=='metadata support not certifiable'and 'receipts'not in r and r['proposal']['fit_rank']==63 and r['metadata']['fit']['span']['fit_rank']==63
            assert not d['learned_pair_control']['global_identifiability']and d['learned_pair_held']=={'near_exact':24,'wrong':0,'refused':0}
    if 298100 in by:
        d=by[298100][0];assert d['actual']['interaction']['scope']=={'near_exact':23,'refused':0} and d['interaction']['adapter']['params']==16
        assert not d['learned_pair_control']['global_identifiability']and d['learned_pair_held']=={'near_exact':23,'wrong':0,'refused':0}
    f=Path(__file__).parent/'capacity_297600.json'
    if f.exists():
        import json
        d=json.loads(f.read_text());assert len(d['eligible_pool'])==16 and d['eligible_union']['fit']['span']['fit_rank']==63 and not d['eligible_union']['fit']['ok']and d['eligible_union']['guard']['ok']and d['held_outcomes_not_read']
    print('verified',len(records),'actual Cartesian interaction source records plus capacity audit if present')
if __name__=='__main__':verify()
