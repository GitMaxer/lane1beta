"""No native training/ticks: current HKB source + frozen native archives."""
from dataclasses import replace
import pytest
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external
from experiments.knowledge_core_unification.hkb.contract import LABELS
from .diagnostic import GeometryObservationSession,compare_live_input,compare_archived_events
from .witness import run,spec_for


def test_current_geometry_and_historical_policy_never_grant_live_source():
    r=run();assert r['native_ticks_added']==0 and not r['training_performed']and not r['live_positive_path_qualified']and r['positive_archive_unchanged']
    assert len(r['event_key_collisions'])==3 and all(x['status']=='event_key_collision_distinct_owner_refused'for x in r['event_key_collisions'])
    assert r['positive_archive']['natural_eos']and r['positive_archive']['old_retention_archived']and not r['positive_archive']['discriminative_skill_qualified']
    assert sum(map(len,r['positive_archive']['archived_role_frame_joins'].values()))==16
    for row in r['rows']:
        a,b=row['fresh'],row['other_directed_source_same_anchor'];assert a['anchor']==b['anchor']and a['address']!=b['address']and a['pins']!=b['pins']
        assert len(row['refusals'])==18 and row['native_ticks_added']==0
        for k in ('archived_policy_compatibility','archived_distinct_source_policy'):
            x=row[k];assert x['status']=='historical_input_match_only'and not x['execution_permitted']and not x['joined_authority']and not x['actual_admission_performed']
        assert row['archived_distinct_source_policy']['stock_lane_record']=='input-0'and row['archived_distinct_source_policy']['prospective_lane_record']=='source'


def test_absent_live_issuer_and_detached_equal_observation_refuse_without_native_ticks():
    _,m,state,a,_,q,_=setup_external(28461);s=spec_for(q,tuple(LABELS[k]for k in sorted(state[a])));g=GeometryObservationSession(m,q,s);o=g.observation
    with pytest.raises(ValueError):g.validate(replace(o),m,q,s)
    with pytest.raises(ValueError):compare_live_input(g,o,None,None,memory=m,qualified=q,spec=s,adapter=None,reader=None,results=(),activation=None)
    assert compare_archived_events((14,1,'10:0:carrier'),(15,2,'10:0:carrier'))=='event_key_collision_distinct_owner_refused'
    assert compare_archived_events((14,1,'10:0:carrier'),(15,1,'10:0:carrier'))=='historical_event_identity_unbound'
