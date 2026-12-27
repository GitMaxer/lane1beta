from collections import Counter
from dataclasses import replace

import pytest

from ziwago.research.compositional import WORDS, inventory, score_contrasts


def test_composition_balanced_with_no_pair_leakage():
    groups = inventory(42)
    assert len(WORDS) == len(set(WORDS)) == 32
    names = ('train1','train2','train3','development','reserve')
    pairsets = [set(c.pair for c in groups[n]) for n in names]
    assert sum(map(len,pairsets)) == len(set.union(*pairsets)) == 55
    for name in names:
        cases = groups[name]
        assert len(cases)==44
        assert Counter(c.operation for c in cases)=={'copy':22,'swap':22}
        assert Counter(t for c in cases for t in c.sequence.target_ids[:-1])==dict.fromkeys(range(11,22),8)
        assert all(c.sequence.target_ids[-1]==31 for c in cases)
        assert all(set(c.sequence.target_ids[:2]).isdisjoint(
            WORDS.index(w) for w in c.sequence.prompt.split()) for c in cases)
    for i in range(1,4):
        assert {c.pair for c in groups[f'train{i}']}=={c.pair for c in groups[f'known{i}']}
        assert {c.sequence.prompt for c in groups[f'train{i}']}.isdisjoint(
            c.sequence.prompt for c in groups[f'known{i}'])
    assert inventory(42)==groups
    assert inventory(43)['train1'][0].sequence.target_ids!=groups['train1'][0].sequence.target_ids


def report(cases, invariant=False):
    outputs={}
    rows=[]
    for c in cases:
        target=c.sequence.target_ids
        key=(c.pair,c.operation)
        observed=outputs.setdefault(key,target) if invariant else target
        rows.append(dict(case_id=c.sequence.case_id,family_id=c.sequence.family_id,
                         expected_ids=target,decision_ids=observed,completed_exact=observed==target,
                         finish_reason='learned_eos',eventless_decisions=0))
    return dict(rows=rows)


def test_same_bag_invariant_cannot_pass_order_pair_gate():
    cases=inventory(42)['reserve']
    perfect=score_contrasts(cases,report(cases))
    assert perfect['order_pair_exact']==perfect['operation_pair_exact']==22
    assert perfect['quadruple_exact']==11 and perfect['order_pair_collapsed']==0
    assert perfect['bag_exact']==44 and perfect['wrong_order_given_correct_bag']==0
    invariant=score_contrasts(cases,report(cases,True))
    assert invariant['order_pair_exact']==0 and invariant['order_pair_collapsed']==22
    assert invariant['quadruple_exact']==0
    assert invariant['bag_exact']==44 and invariant['wrong_order_given_correct_bag']==22
    forged=report(cases,True);forged['rows'][2]['completed_exact']=True
    with pytest.raises(ValueError,match='inconsistent'):score_contrasts(cases,forged)
    with pytest.raises(ValueError):score_contrasts(cases,report(cases[:-1]))
    with pytest.raises(ValueError):score_contrasts(cases[:-1],report(cases[:-1]))
    tampered=replace(cases[0],sequence=replace(cases[0].sequence,prompt='wrong cue0 cue1 tag0'))
    modified=(tampered,)+cases[1:]
    with pytest.raises(ValueError):score_contrasts(modified,report(modified))


@pytest.mark.parametrize('mode',['native','consistent','angle_control'])
def test_actual_native_preparation_and_free_rollout(mode):
    from tools.probes.deep_research_v_composition import make_composition_core
    from ziwago.research.native_continual import capture_training_sequence,score_closed_loop,compute_projector_proposal
    from ziwago.organism.trainer_handoff import data_sha256
    core=make_composition_core(42);groups=inventory(42)
    before=data_sha256(core.export_runtime_state())
    training=[capture_training_sequence(core,c.sequence,query_preparation_mode=mode)
              for c in groups['train1'][:4]]
    assert all(t.observed_positions==3 and t.physical_ticks>=3 for t in training)
    assert data_sha256(core.export_runtime_state())==before
    core.spiking_language_loop.w_projector.copy_(compute_projector_proposal(core.spiking_language_loop,training)['candidate'])
    before=data_sha256(core.export_runtime_state())
    cases=groups['known1'][:4]
    r=score_closed_loop(core,[c.sequence for c in cases],query_preparation_mode=mode)
    assert r['cases']==4 and r['physical_ticks']>0
    assert score_contrasts(cases,r)['order_pairs']==2
    assert data_sha256(core.export_runtime_state())==before
    with pytest.raises(ValueError):capture_training_sequence(core,groups['train1'][0].sequence,query_preparation_mode='phase')
    with pytest.raises(ValueError):score_closed_loop(core,[cases[0].sequence],query_preparation_mode='phase')
