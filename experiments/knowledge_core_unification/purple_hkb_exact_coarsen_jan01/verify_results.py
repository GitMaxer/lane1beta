"""Verify transparent full actual-source records without model fitting."""
from pathlib import Path
import json
def verify():
    directory=Path(__file__).parent
    records=[json.loads(f.read_text())for f in sorted(directory.glob('*.json'))if f.stat().st_size]
    primary=[r for r in records if r['rep'] in (290100,291100,294100,294200,294300,294400,294500,294600,294700)]
    assert {r['rep']for r in primary}=={290100,291100,294100,294200,294300,294400,294500,294600,294700}
    for d in records:
        a,b=d['ordinary'],d['shared']
        if 'skipped'in a or 'skipped'in b:continue
        assert a['after']['scope']==b['after']['scope'] and a['after']['outside']==b['after']['outside']
        assert not a['coarsen']['accepted']
        for k,r in [('ordinary',a),('shared',b)]:
            assert r['old_sibling_exact']and r['old_stale']and r['final_heap']<=4096
            assert r['after']['scope']==r['restored']['scope'] and r['after']['outside']==r['restored']['outside']
            assert 'false_precision'not in r['after']['scope'] and 'false_precision'not in r['after']['outside']
            assert r['after']['scope']['refused']==0
            if 'final_modes'in r:assert r['initial_modes']==r['final_modes']
            if 'categorical_sha256'in r:assert r['categorical_sha256']==r['final_categorical_sha256']
        s=b['source_lifecycle'];assert s['restored_exact']and s['old_stale']and 0 in s['affected']and 1 in s['affected']
        assert s['actual']['scope']==b['after']['scope']and s['actual']['outside']==b['after']['outside']
        if b.get('unrelated_source_lifecycle'):
            q=b['unrelated_source_lifecycle'];assert q['whole_proof_exact']and q['all_categorical_exact'] and 0 in q['unaffected']and 1 in q['unaffected']
        if d['mode']=='compatible':
            assert b['shared']and b['coarsen']['accepted']and b['coarsen']['exact'] and b['coarsen']['changed']==0
            assert not a['coarsen']['exact'] and a['coarsen']['changed']>0
            assert b['stats']['saved_row_bytes']==32 and b['stats']['references']==1 and b['revoke_stats']['references']==0
            assert b['coarsen_reissue']['accepted'] and s['whole_before']and s['whole_after']
            if 'extended'in d and not d['extended']:
                p,q=b['footprint_before_coarsen'],b['footprint_after_coarsen']
                assert p['state_heap']==p['plain_equivalent_state_heap']-32
                assert q['state_heap']==q['plain_equivalent_state_heap']+2 and q['whole_tail_bytes']==34
        else:
            assert not b['shared']and not b['coarsen']['accepted']and b['explicit_alternative'] is not None
            assert b['stats']['references']==0 and b['coarsen']['max_delta']>.01
        if d.get('mixed'):assert b['initial_modes']['0']=='scope'and b['initial_modes']['1']=='strict' and b['coarsen']['modes']==['scope','strict']
    # Exact same-source compact vs extended representation replay, when present.
    lock=[r for r in records if r['rep']==294100 and 'extended'in r and 'categorical_sha256'in r['ordinary']]
    if len(lock)==2:
        assert {r['extended']for r in lock}=={False,True}
        for k in ('ordinary','shared'):assert lock[0][k]['categorical_sha256']==lock[1][k]['categorical_sha256']
    print('verified',len(records),'actual-source transparent records, exact categorical/proof lifecycle')
if __name__=='__main__':verify()
