"""Verify transparent actual source typed adapter records without fitting."""
import json
from pathlib import Path
def load():
    for f in Path(__file__).parent.glob('*.json'):
        if f.stat().st_size:yield json.loads(f.read_text())
def verify():
    records=list(load());by={}
    for d in records:by.setdefault(d['rep'],[]).append(d)
    assert all(r in by for r in range(295100,295900,100))
    for d in records:
        a=d['actual'];assert a['typed']['outside']==a['single']['outside']==a['unrestricted']['outside']
        for k,r in a.items():
            assert 'false_precision'not in r['scope']and 'false_precision'not in r['outside']
            assert sum(r['scope'].values())+sum(r['outside'].values())==192
            assert d[k]['heap']<=4096
        if d.get('screen_compare'):
            assert d['screen_reference']['adapter'].get('selected')==d['typed']['adapter'].get('selected')
        l=d.get('lifecycle')
        if l and not l.get('refused'):
            assert not l['delayed']['accepted']and l['admitted']['accepted']and l['restore_exact']and l['old_stale']
            assert l['after']['scope']==a['typed']['scope'] and l['after']['outside']==a['typed']['outside']
            assert not l['nonstationary_refusal']['accepted']and l['nonstationary_parent_refused']==sum(a['typed']['scope'].values())
            for q in l.get('source_lifecycle',[]):assert q['all_categorical_exact']
        if d['mode']=='guard_hole':
            r=d['guard_acquisition'];assert r['acquired_receipts']==6 and r['admission']['accepted']and r['restore']['accepted']and not r['revoke']['accepted']and r['old_stale']
            assert r['after']['scope']==r['actual']['scope']=={'near_exact':24,'refused':0}
    for rep,n,k,p in [(295100,26,2,8),(295200,24,3,8),(295300,21,2,8),(295400,19,3,12)]:
        d=by[rep][0];r=d['typed']['adapter'];assert r['accepted']and r['selected'][0]==0 and r['selected'][1]==k and r['params']==p
        assert d['actual']['typed']['scope']=={'near_exact':n,'refused':0}
        assert d['actual']['single']['scope']==d['actual']['unrestricted']['scope']=={'near_exact':0,'refused':n}
        assert all(not c['guard_active']for c in d['whole_controls'].values())
    d=by[295500][0];assert d['actual']['typed']['scope']=={'near_exact':0,'refused':22}and d['actual']['unrestricted']['scope']=={'near_exact':22,'refused':0}
    for rep,n in [(295600,27),(295800,30)]:
        assert all(r['scope']=={'near_exact':0,'refused':n}for r in by[rep][0]['actual'].values())
    if 296000 in by:assert all(v['scope']=={'near_exact':0,'refused':22}for v in by[296000][0]['actual'].values())
    if 296100 in by:assert by[296100][0]['actual']['typed']['scope']=={'near_exact':15,'refused':0}and not by[296100][0]['typed']['adapter']['accepted']
    for rep,n in [(295900,25),(296200,32)]:
        if rep in by:
            d=by[rep][0];assert d['actual']['typed']['scope']=={'near_exact':n,'refused':0}and d['typed']['adapter']['work']<d['screen_reference']['adapter']['work']
            q=d['lifecycle']['source_lifecycle'];assert len(q)==2 and not q[0]['adapter_dependent']and q[0]['adapter_exact_preserved']and q[1]['adapter_dependent']
    for rep,n in [(296200,32),(296300,21),(295500,22)]:
        for d in by.get(rep,[]):
            if d.get('learned_control'):
                assert not d['learned_control']['global_identifiability']and d['learned_held']=={'near_exact':n,'wrong':0,'refused':0}
                if rep==295500:assert d['whole_held_diagnostic']['warm_A_tt']=={'near_exact':22,'wrong':0,'refused':0}
    print('verified',len(records),'actual source records, typed scope proof and local lifecycle')
if __name__=='__main__':verify()
