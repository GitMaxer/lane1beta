"""Physical regression plus detached trace corruption negative controls."""
from copy import copy,deepcopy
from dataclasses import replace
import tempfile
import pytest
from experiments.knowledge_core_unification.goa_orange_native_authority_gap.witness import setup_external
from experiments.knowledge_core_unification.goa_orange_native_positive import positive as n4
from experiments.knowledge_core_unification.nkb2_coordinate.receiver import carrier
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,Layout
from .audit import audit_session
from .witness import run_pair


def test_actual_new_source_event_can_select_old_page_lane_despite_eligible_alternatives():
    with tempfile.TemporaryDirectory()as d:r=run_pair(28461,14011,n4._root(d))
    assert r['empty']['actual_chosen']['source_lane_consistent']
    x=r['new_distinct_overlap'];assert x['status']=='acquired'and not x['actual_chosen']['source_lane_consistent']
    assert x['actual_chosen']['observed_lane_record']=='input-0'and x['audit']['actual_source_eligible']>0
    assert x['actual_chosen']['event_read_record']=='observed_source'and not x['actual_chosen']['execution_permitted']
    assert r['existing_same_h_foreign_input_read']['audit']['same_page_eligible']>0
    mixed=r['mixed_role_read']['audit'];assert mixed['mixed_pages']and not mixed['event_authority']and {z['page_key']for z in mixed['rows']}=={'input-0','input-1'}


def test_detached_corrupt_raw_frame_event_counts_or_lane_never_qualify():
    _,m,_,_,_,q,_=setup_external(28461);h,_=carrier(m,q.address,Layout())
    with tempfile.TemporaryDirectory()as d:
        owner=n4.setup(14019,n4._root(d));bank=NativeKnowledgeCore(2,h.layout,capacity=2)
        try:
            wave,_,key=next(n4.schedule(14019));mapping=n4.mapping_for(14019)
            with n4.n2.observed_physics(owner)as (_,raw):
                with owner.native_knowledge_session(bank,h,mode='observe',budget=2)as s:n4.baseline._train_lesson(owner,None,'stock',key,mapping,wave,'A')
            good=audit_session(s,raw);assert good['event_joins']>0 and good['eligible']>0 and not good['execution_permitted']
            broken=deepcopy(raw);broken[0]['spikes'].flat[0]+=1
            with pytest.raises(ValueError):audit_session(s,broken)
            with pytest.raises(ValueError):audit_session(s,raw[1:])
            bad=copy(s);bad.events=list(s.events);a,e=bad.events[0];bad.events[0]=(a,replace(e,spikes=e.spikes+1))
            with pytest.raises(ValueError):audit_session(bad,raw)
            bad=copy(s);bad.windows=deepcopy(s.windows);bad.windows[0]['deliveries'][0]['record']='unknown-page'
            with pytest.raises(ValueError):audit_session(bad,raw)
            bad=copy(s);bad.windows=deepcopy(s.windows);bad.windows[0]['deliveries'][0]['dose']=.01
            with pytest.raises(ValueError):audit_session(bad,raw)
            assert not bank.pages and bank.fingerprint()==s.core_before
        finally:owner.close()
