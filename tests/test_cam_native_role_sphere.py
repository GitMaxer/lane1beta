"""Small actual native role geometry; no synthetic event fabrication."""
import numpy as np
from tools.probes.cam_native_role_sphere import run, inventory, FAMILIES


def test_predeclared_disjoint_role_2x2_inventory():
    rows,old=inventory()
    assert len(rows)==20 and len(old)==3
    assert {r.case.family_id for r in rows if r.split=='train'}.isdisjoint(
           {r.case.family_id for r in rows if r.split=='fresh'})
    assert len({r.case.prompt for r in rows})==20
    assert len({r.case.family_id for r in rows})==5
    assert all(len(e)>=4 for f in FAMILIES for e in f)


def test_native_role_full_event_receipts_and_no_detached_inference():
    r=run(17,visits=1,train_families=1,fresh_families=1,final_controls=False,max_seconds=120.)
    assert r['initial_restored'] and not r['detached_candidate_installed'] and not r['release_permitted']
    assert r['peak_process_rss_mib']<1536 and r['physical_ticks']>0
    before,after=r['stages']
    assert before['evaluation']['fixed_old_train_span']==after['evaluation']['fixed_old_train_span']
    assert after['training']['targets']==8
    for m in after['evaluation']['modes'].values():
        assert len(m['rows'])==8
        for row in m['rows']:
            observed=row['capture']['records'][0]
            assert observed['native_dot_exact'] and observed['physical_tick_ids']
            assert 'fresh_source_mask' in observed['frames']
            assert observed['eventful']==bool(observed['frames']['fresh_source_mask']['nonzero'])
            if observed['eventful']:
                assert len(observed['feature'])==516
            else:
                assert observed['feature'] is None
            assert row['free']['physical_ticks']>0
        for typ in ('same_scene_query','assignment_swap'):
            for split in ('train','fresh'):
                assert m['summary'][typ][split]['pairs']==2
        # Fit may honestly abstain if a real native event is absent. Any
        # detached candidate remains diagnostic and never a free response.
        for fit in m['detached_joint'].values():
            if isinstance(fit,dict) and 'release_permitted' in fit:
                assert fit['release_permitted'] is False
