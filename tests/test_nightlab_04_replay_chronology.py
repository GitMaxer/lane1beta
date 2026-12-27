"""Round04 joint witness consistency at the actual strict SWR entry point."""
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree, load_runtime_tree
from ziwago.memory.hippocampus import Hippocampus
from ziwago.memory.address_diagnostics import (
    audit_chronological_replay_candidate,
    audit_dht_transition_provenance,
    audit_swr_provenance_expectation,
)
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _row(traj, step, tick, prev, source='a'):
    return {'source_sha256':source*64,'trajectory_id':traj,'step':step,
            'tick':tick,'previous_tick':prev}


def _bank(records):
    h=Hippocampus(HippocampusCfg(n_ec=16,n_dg=48,n_ca3=64,
                              n_replay_batch=len(records)),seed=5)
    for i,rec in enumerate(records):
        c=torch.zeros(1,64);c[0,i]=1
        assert h.store_episode(torch.ones(1,16),torch.zeros(1,48),c,.4+i*.1,.1,
            chronology=rec,language_payload={'query':torch.ones(64),
              'target_ids':[17+i],'key':str(i)})
    return h


def _baseline_pair():
    return [_row('A',0,12,None),_row('A',1,17,12)]


@pytest.mark.parametrize('third,reason',[
    (_row('A',2,17,13),'conflicting_step_tick'),
    (_row('A',4,18,16),'insufficient_tick_spacing'),
])
@pytest.mark.parametrize('direction',['forward','reverse','auto'])
def test_jointly_impossible_attestations_cannot_qualify_a_locally_valid_transition(third,reason,direction):
    # Each record is well-formed and intentionally still admitted (legacy
    # capture can be incomplete); do not resolve contradictory claims by
    # silently choosing the first matching pair.
    h=_bank(_baseline_pair()+[third]);before=_sha(h)
    expected=audit_swr_provenance_expectation(h,direction)
    guided=audit_chronological_replay_candidate(h,direction)
    graph=audit_dht_transition_provenance(h)
    assert _sha(h)==before
    calls=[];receipt={};before_weights=h.w_ca3_seq.clone()
    ids=h.swr_replay(lambda _, e:calls.append(e),direction=direction,
                     transition_policy='provenance_only',transition_report=receipt)
    assert len(ids)==len(calls)==3  # independent cortical replay unchanged
    assert receipt=={'policy':'provenance_only','eligible':2,'accepted':0,'skipped':2}
    assert torch.equal(h.w_ca3_seq,before_weights)
    for report in (expected,guided,graph):
        assert report['contradictory_trajectory_count']==1
        assert report['chronology_conflict_classes'][reason]==1
    assert expected['expected_proven']==0 and expected['expected_eligible']==pytest.approx(2)
    assert guided['attested_bank_pairs']==guided['candidate']['expected_proven']==0
    assert graph['link_classes']['consistent_forward_observation']==0
    assert graph['link_classes']['consistent_reverse_observation']==0
    assert graph['directed_graph_edges']==graph['link_classes']['missing_or_ambiguous_provenance']


def test_locally_adjacent_steps_without_room_for_their_unobserved_origin_abstain():
    h=_bank([_row('A',2,1,0),_row('A',3,2,1)])
    report=audit_swr_provenance_expectation(h,'forward')
    receipt={};h.swr_replay(direction='forward',transition_policy='provenance_only',
                           transition_report=receipt)
    assert receipt['accepted']==0 and torch.count_nonzero(h.w_ca3_seq)==0
    assert report['chronology_conflict_classes']['insufficient_origin_ticks']==1
    assert report['observed_adjacent_pairs_in_bank']==0


@pytest.mark.parametrize('direction',['forward','reverse'])
def test_consistent_source_namespace_remains_eligible_and_legacy_learning_is_unchanged(direction):
    # Same trajectory name and overlapping ticks are legal in a different
    # independently attested source. Quarantine only source a/A.
    records=_baseline_pair()+[_row('A',2,17,13),
                              _row('A',0,12,None,source='b'),
                              _row('A',1,17,12,source='b')]
    h=_bank(records);state=export_runtime_tree(h)
    legacy=load_runtime_tree(None,state)
    strict=load_runtime_tree(None,state)
    receipt={};ids=strict.swr_replay(direction=direction,transition_policy='provenance_only',transition_report=receipt)
    expected=torch.zeros_like(strict.w_ca3_seq);expected[4,3]=.03
    assert torch.equal(strict.w_ca3_seq,expected)
    assert receipt['eligible']==4 and receipt['accepted']==1
    legacy_receipt={};legacy_ids=legacy.swr_replay(direction=direction,transition_report=legacy_receipt)
    assert legacy_ids==ids and legacy_receipt['accepted']==4
    assert torch.count_nonzero(legacy.w_ca3_seq)==4


def test_sparse_but_consistent_attestation_does_not_invent_missing_steps():
    h=_bank(_baseline_pair()+[_row('A',4,40,36)])
    before=_sha(h);expect=audit_swr_provenance_expectation(h,'forward')
    guided=audit_chronological_replay_candidate(h,'forward')
    assert _sha(h)==before
    assert 'chronology_conflict_classes' not in expect and 'chronology_conflict_classes' not in guided
    assert expect['expected_proven']==pytest.approx(1) and guided['attested_bank_pairs']==1
    report={};h.swr_replay(direction='forward',transition_policy='provenance_only',transition_report=report)
    assert report['accepted']==1 and report['skipped']==1
    expected=torch.zeros_like(h.w_ca3_seq);expected[1,0]=.03
    assert torch.equal(h.w_ca3_seq,expected)


def test_consistent_chronology_inserted_out_of_order_remains_an_offline_chain():
    h=_bank([_row('A',2,30,17),*_baseline_pair()])
    before=_sha(h);report=audit_chronological_replay_candidate(h,'forward')
    assert _sha(h)==before and report['attested_bank_pairs']==2
    assert report['native']['expected_proven']==pytest.approx(1)
    assert report['candidate']['expected_proven']==pytest.approx(2)


def test_exact_duplicate_owner_blocks_its_own_edge_but_does_not_invent_other_conflicts():
    h=_bank([*_baseline_pair(),_row('A',2,30,17),_row('A',3,40,30)])
    # Legacy corruption: duplicate a well-formed identical source row. It is
    # an ambiguous owner, not a contradictory assignment. Unrelated unique
    # step0->step1 can still be attested; edges involving step2 cannot.
    h.episodes[3][6].update(h.episodes[2][6])
    before=_sha(h);report=audit_swr_provenance_expectation(h,'forward')
    assert _sha(h)==before and 'chronology_conflict_classes' not in report
    assert report['expected_proven']==pytest.approx(1)


def test_small_integer_constraint_oracle_exhausts_possible_timelines():
    """Independent exact satisfiability oracle (not the same gap formula)."""
    from itertools import combinations, combinations_with_replacement
    from random import Random
    from ziwago.memory.hippocampus import _chronology_conflicts

    possible=[_row('A',0,t,None) for t in range(7)]
    possible.extend(_row('A',s,t,p) for s in range(1,4) for t in range(1,7) for p in range(t))
    rng=Random(4104)
    cases=list(combinations_with_replacement(possible,2))
    cases.extend(tuple(rng.choice(possible) for _ in range(3+i%3)) for i in range(512))
    feasible_count=0
    for records in cases:
        max_step=max(r['step'] for r in records)
        max_tick=max(r['tick'] for r in records)
        # Enumerate every complete strictly increasing integer timeline on
        # this finite domain; require both explicit and predecessor receipts.
        feasible=any(all(ticks[r['step']]==r['tick'] and
                          (r['step']==0 or ticks[r['step']-1]==r['previous_tick'])
                          for r in records)
                     for ticks in combinations(range(max_tick+1),max_step+1))
        feasible_count+=int(feasible)
        conflicts=_chronology_conflicts(records)
        assert bool(conflicts) == (not feasible)
        assert conflicts==_chronology_conflicts(reversed(records))
    assert len(cases)==2997 and 0<feasible_count<len(cases)
