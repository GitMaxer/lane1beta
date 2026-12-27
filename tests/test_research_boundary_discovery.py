from contextlib import nullcontext
import copy
from collections import Counter

import pytest
import torch

from ziwago.research.boundary_discovery import (
    align_equivalent,discover_boundaries,validate_discovery,fit_discovered_scaffold,extend_discovered_scaffold,
)
from ziwago.research.discovered_role_inventory import panel,FAMILIAR,JOINT,CALIBRATION,NEW,SUPPORTED
from ziwago.research.dual_role_inventory import matched,MARKERS,dual_contrasts
from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,compute_projector_proposal
from ziwago.research.shared_probe import projector_binding
from ziwago.organism.trainer_handoff import data_sha256


class Toy:
    def encode_text(self,text):return [int(x) for x in text.split()]
    def evaluation_context(self):return nullcontext()


def test_maximal_ordered_remainder_and_explicit_abstention():
    a=(1,2,3,90,7,91);b=(92,8,9,93,1,2,3)
    r=align_equivalent(a,b)
    assert r['status']=='unique' and r['remainder']==(1,2,3)
    assert r['left']==(3,6,(90,91)) and r['right']==(0,4,(92,93))
    ambiguous=align_equivalent((1,2,3,4,5,6),(1,2,9,4,5,6))
    assert ambiguous['status']=='ambiguous_longest_remainder' and ambiguous['alternatives']>1
    assert align_equivalent((1,2,3,4,5),(11,12,13,14,15))['status']=='no_common_ordered_remainder'
    with pytest.raises(ValueError):align_equivalent(a,a)


def test_support_counts_distinct_remainders_not_repeated_variants():
    toy=Toy()
    pairs=tuple((f'1 2 3 90 {10+i} 91',f'92 {20+i} 93 1 2 3') for i in range(4))
    with pytest.raises(ValueError,match='independent'):discover_boundaries(toy,pairs)
    pairs=tuple((f'{i+1} {i+10} 3 90 40 91',f'92 41 42 93 {i+1} {i+10} 3') for i in range(4))
    r,sha=discover_boundaries(toy,pairs)
    assert r['marker_pairs']==((90,91),(92,93))
    assert r['support']==(((90,91),4),((92,93),4))
    assert validate_discovery(r,sha)==r
    wrong=copy.deepcopy(r);wrong['support']=(((90,91),3),((92,93),4))
    with pytest.raises(ValueError):validate_discovery(wrong,sha)
    with pytest.raises(ValueError):validate_discovery(wrong,data_sha256(wrong))
    with pytest.raises(ValueError):discover_boundaries(toy,pairs+(pairs[0],))


def fixture(seed=87):
    from tools.probes.deep_research_v_dual_role import make_core
    ids,_,groups=panel(seed);core=make_core(seed,ids)
    anchors=tuple(c.sequence.prompt for c in groups['train1',*FAMILIAR])
    pairs=tuple((a.sequence.prompt,b.sequence.prompt) for a,b in matched(groups['train1',*FAMILIAR],groups['fit_B',*JOINT]))
    before=data_sha256(core.export_runtime_state())
    d,sha=discover_boundaries(core,pairs)
    profile,pin=fit_discovered_scaffold(core,anchors,d,expected_discovery_sha256=sha)
    assert data_sha256(core.export_runtime_state())==before
    core.research_boundary_profile=profile;core.research_boundary_profile_sha256=pin
    return core,ids,groups,anchors,d,sha,profile,pin


def test_fresh_calibration_disjoint_reserve_variable_length_and_dual_role():
    ids,_,g=panel(87)
    assert len(g['train1',*FAMILIAR])==44 and len(g['fit_B',*JOINT])==44
    assert len(g['calibrate_C',*FAMILIAR][::4])==4
    cal={tuple(sorted(c.operands)) for c in g['calibrate_C',*FAMILIAR]}
    reserve={tuple(sorted(c.operands)) for c in g['reserve',*FAMILIAR]}
    assert not cal&reserve
    for cell in SUPPORTED+NEW:
        cases=g['reserve',*cell]
        assert len(cases)==44
        assert all(len(c.sequence.prompt.split())==5+cell[2] for c in cases)
        for i in range(0,44,4):
            assert Counter(cases[i].sequence.prompt.split())==Counter(cases[i+2].sequence.prompt.split())
            assert cases[i].sequence.target_ids!=cases[i+2].sequence.target_ids


def test_discovery_recovers_input_only_new_boundary_at_fixed_native_projector():
    core,ids,g,anchors,d,sha,p,pin=fixture()
    assert set(d['marker_pairs'])=={tuple(ids[t] for t in s) for s in MARKERS[:2]}
    assert set(d['span_lengths'])=={(3,4)}
    # Fit a tiny genuine native W before the new boundary is learned.
    loop=core.spiking_language_loop
    observed=[capture_training_sequence(core,c.sequence,query_preparation_mode='role_marker')
              for c in g['train1',*FAMILIAR][:4]]
    loop.w_projector.copy_(compute_projector_proposal(loop,observed)['candidate'])
    w=projector_binding(loop);before=data_sha256(core.export_runtime_state())
    new_cases=g['reserve',*NEW[0]][:4]
    prior=score_closed_loop(core,[c.sequence for c in new_cases],query_preparation_mode='role_marker')
    assert all(r['research_role_boundary']['fallback_reason'] for r in prior['rows'])
    ca=g['calibrate_C',*FAMILIAR][::4];cb=g['calibrate_C',*CALIBRATION][::4]
    new,nsha=discover_boundaries(core,tuple((a.sequence.prompt,b.sequence.prompt) for a,b in matched(ca,cb)))
    expanded,expanded_sha,receipt=extend_discovered_scaffold(core,anchors,p,expected_prior_sha256=pin,
        prior_discovery=d,expected_prior_discovery_sha256=sha,new_discovery=new,expected_new_discovery_sha256=nsha)
    assert data_sha256(core.export_runtime_state())==before and projector_binding(loop)==w
    assert set(expanded['marker_pairs'])=={tuple(ids[t] for t in s) for s in MARKERS}
    assert receipt['added_marker_pairs']==(tuple(ids[t] for t in MARKERS[2]),)
    core.research_boundary_profile=expanded;core.research_boundary_profile_sha256=expanded_sha
    old=g['reserve',*FAMILIAR][:4]
    r=score_closed_loop(core,[c.sequence for c in old],query_preparation_mode='role_marker')
    q=score_closed_loop(core,[c.sequence for c in new_cases],query_preparation_mode='role_marker')
    assert all(row['research_role_boundary']['fallback_reason'] is None for row in q['rows'])
    assert [row['decision_ids'] for row in r['rows']]==[row['decision_ids'] for row in q['rows']]
    assert [row['research_role_boundary']['chosen_pole_sha256'] for row in r['rows']]==[row['research_role_boundary']['chosen_pole_sha256'] for row in q['rows']]
    assert dual_contrasts(new_cases,q)['dual_role_distinct_chosen_poles']==2
    assert projector_binding(loop)==w
