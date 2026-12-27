"""Frozen diagnostic math, source pin, eventless exclusions, negative controls."""
from types import SimpleNamespace
import copy
import pytest
import numpy as np
import torch

from tools.probes.role_factorial_geometry import (
    analyze_geometry,exact_source_loss_aware_method,fresh_loss_aware_scope,panel,rank_report,
)


def fixture(heldout_sign=1):
    rows=[]
    for r in panel():
        x=copy.deepcopy(r)
        if r['kind']=='factorial':
            a,q=r['assignment'],r['ask'];sgn=1 if r['split']=='train' else heldout_sign
            # Additive assignment/question coordinates cannot fake the XNOR
            # interaction. Every heldout family may reverse the role axis.
            f=[1.,float(a),float(q),sgn*float(1 if r['target']=='red' else -1)]
        elif r['kind']=='reorder':
            f=[1.,0.,0.,1. if r['split']=='train' else float(heldout_sign)]
        else:f=[1.,3.,3.,0.]
        x.update(event=True,decoder_input=f,raw=f,query=f)
        rows.append(x)
    return rows


def test_factorial_geometry_distinguishes_directional_transfer_from_rank():
    aligned=analyze_geometry(fixture(),'decoder_input')
    reversed_role=analyze_geometry(fixture(-1),'decoder_input')
    assert aligned['interaction_rank']['rank']==reversed_role['interaction_rank']['rank']==1
    assert aligned['pair_summary']['assignment']['exact']==0
    assert aligned['holdout_against_train']['available']==12
    assert aligned['holdout_against_train']['positive']==12
    assert reversed_role['holdout_against_train']['negative']==12
    assert len(aligned['holdout_sign_null_positive_counts'])==8
    assert all(c['reorder_same_target_l2']==0 for c in aligned['reorder_controls'])
    assert aligned['identical_question_control']==dict(both_eventful=True,exact=True)


def test_eventless_rows_never_fabricate_feature_direction_or_rank():
    rows=fixture();next(x for x in rows if x['key']=='D00')['event']=False
    result=analyze_geometry(rows,'decoder_input')
    assert result['per_family']['D']['complete'] is False
    assert result['per_family']['D']['interaction_l2'] is None
    assert result['interaction_rank']['n']==5
    assert result['holdout_against_train']['available']==10
    assert result['pair_summary']['assignment']['joint_events']==11
    assert result['pair_summary']['assignment']['total']==12


def test_additive_only_has_no_interaction_signal_even_when_all_rows_distinct():
    rows=fixture()
    for r in rows:r['decoder_input'][3]=0.
    result=analyze_geometry(rows,'decoder_input')
    assert result['interaction_rank']['rank']==0
    assert result['pair_summary']['assignment']['exact']==0 and result['pair_summary']['query']['exact']==0
    assert result['holdout_against_train']['available']==0
    assert rank_report([])['rank']==0


def test_source_pinned_disposable_method_and_scope_fail_closed():
    method=exact_source_loss_aware_method();assert method.__name__=='compute_clause_attractor_poles'
    core=SimpleNamespace(_evaluation_depth=0,learning_enabled=False,
                         dendritic_plateau_readout=SimpleNamespace(w_ca3_attractors=torch.zeros(0,64)))
    with pytest.raises(ValueError):
        with fresh_loss_aware_scope(core,method):pass
    core._evaluation_depth=1
    with pytest.raises(RuntimeError):
        with fresh_loss_aware_scope(core,method):raise RuntimeError('probe abort')
    assert 'compute_clause_attractor_poles' not in vars(core)
    core.dendritic_plateau_readout.w_ca3_attractors=torch.zeros(1,64)
    with pytest.raises(ValueError):
        with fresh_loss_aware_scope(core,method):pass


def test_necessary_gate_vetoes_distinct_rows_with_wrong_role_sign():
    from tools.probes.role_factorial_summary import role_gate,energies
    good=fixture();bad=fixture(-1)
    assert role_gate(analyze_geometry(good,'decoder_input'))['pass_necessary_only']
    veto=role_gate(analyze_geometry(bad,'decoder_input'))
    assert not veto['pass_necessary_only'] and not veto['gates']['heldout_pair_direction_all_positive']
    assert not veto['release_permitted']
    assert all(x['interaction_fraction']==pytest.approx(2/3) for x in energies(good,'decoder_input'))
