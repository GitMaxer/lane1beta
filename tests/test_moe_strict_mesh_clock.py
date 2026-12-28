"""Opt-in external event-continuity preflight on an actual tiny MoE.

No implicit gap fill, duration assertion, or integrated-owner mutation claim.
"""
from copy import deepcopy
from unittest.mock import patch

import pytest
import torch

from test_v20_cortical_clock import _moe, _context, _bias
from ziwago.cortex.moe_cortex import export_runtime_tree, CorticalSynapticMesh
from ziwago.organism.trainer_handoff import data_sha256


def digest(value):
    return data_sha256(export_runtime_tree(value))


def forward(cortex, tick, *, strict=None, time_ms=None, active=0):
    kwargs={} if strict is None else {"require_contiguous_mesh_clock":strict}
    # time_ms is observable chemistry metadata only; it is not the event ID.
    ctx=_context(tick, learning_enabled=False)
    if time_ms is not None:ctx['time_ms']=time_ms
    return cortex.step(torch.full((32,),.1),learn=False,organism_context=ctx,
                       routing_bias=_bias(active),**kwargs)


def compare_pair(left,right,tick,*,strict,time_ms=None,active=0):
    torch.manual_seed(321+tick);a=forward(left,tick,time_ms=time_ms,active=active)
    torch.manual_seed(321+tick);b=forward(right,tick,strict=strict,time_ms=time_ms,active=active)
    assert digest(a)==digest(b)
    assert digest(left)==digest(right)
    assert left.global_clock_tick==right.global_clock_tick==tick
    assert left.synaptic_mesh.last_tick_id==right.synaptic_mesh.last_tick_id==tick


def test_omitted_and_explicit_off_exact_across_established_external_gap():
    a=_moe();b=deepcopy(a)
    assert digest(a)==digest(b)
    compare_pair(a,b,1,strict=False,time_ms=1.)
    compare_pair(a,b,8,strict=False,time_ms=100.,active=1)
    # No hidden silent Mesh integration: exactly two actual transitions.
    assert a.synaptic_mesh.total_steps==b.synaptic_mesh.total_steps==2
    compare_pair(a,b,9,strict=False,time_ms=101.)
    assert a.synaptic_mesh.total_steps==3


def test_strict_first_arbitrary_anchor_and_adjacent_match_default():
    a=_moe();a.global_clock_tick=4;a.column_last_active_tick=[4,4]
    b=deepcopy(a);assert a.synaptic_mesh.last_tick_id==-1 and a.synaptic_mesh.total_steps==0
    compare_pair(a,b,8,strict=True,time_ms=200.)
    assert a.synaptic_mesh.total_steps==1
    compare_pair(a,b,9,strict=True,time_ms=400.,active=1)
    # Adjacent event IDs, not milliseconds, are admitted.
    assert b.synaptic_mesh.total_steps==2


def test_strict_established_gap_rejects_before_owner_mutation_and_retry():
    c=_moe();forward(c,1,strict=True);control=deepcopy(c)
    assert c.synaptic_mesh.total_steps==1
    before=digest(c);rng=torch.random.get_rng_state().clone()
    tracked=[(v,id(v),v._version) for v in (c.w_router,c.synaptic_mesh.population_state,
             c.synaptic_mesh.eligibility,c.synaptic_mesh.recurrent_eligibility,
             c.columns[0].w_ff.z_pre,c.columns[0].pyr.v_s)]
    with patch.object(CorticalSynapticMesh,'integrate',side_effect=AssertionError('unexpected integration')) as call:
        with pytest.raises(ValueError,match='strict Mesh continuity refuses unknown external event gap'):
            forward(c,8,strict=True,time_ms=8.)
        call.assert_not_called()
    assert digest(c)==before and torch.equal(torch.random.get_rng_state(),rng)
    live=(c.w_router,c.synaptic_mesh.population_state,c.synaptic_mesh.eligibility,
          c.synaptic_mesh.recurrent_eligibility,c.columns[0].w_ff.z_pre,c.columns[0].pyr.v_s)
    assert all(v is old and id(v)==ident and v._version==version for v,(old,ident,version) in zip(live,tracked))
    compare_pair(control,c,2,strict=True,time_ms=2.)


@pytest.mark.parametrize('bad',['repeat','backward','bool_tick','fractional_tick','nonbool_flag',
                                'no_external','mesh_ahead','mesh_behind','bad_first_history',
                                'bad_established_history','bad_mesh_tick','bad_cortex_tick'])
def test_strict_invalid_chronology_is_state_neutral(bad):
    c=_moe();forward(c,1,strict=True);tick=2;flag=True;external=True
    if bad=='repeat':tick=1
    elif bad=='backward':tick=0
    elif bad=='bool_tick':tick=True
    elif bad=='fractional_tick':tick=2.5
    elif bad=='nonbool_flag':flag=1
    elif bad=='no_external':external=False
    elif bad=='mesh_ahead':c.synaptic_mesh.last_tick_id=2
    elif bad=='mesh_behind':c.global_clock_tick=2;tick=3
    elif bad=='bad_first_history':c.synaptic_mesh.last_tick_id=-1
    elif bad=='bad_established_history':c.synaptic_mesh.total_steps=0
    elif bad=='bad_mesh_tick':c.synaptic_mesh.last_tick_id=True
    elif bad=='bad_cortex_tick':c.global_clock_tick=1.0
    before=digest(c);rng=torch.random.get_rng_state().clone()
    with pytest.raises(ValueError):
        if external:forward(c,tick,strict=flag)
        else:c.step(torch.ones(32),require_contiguous_mesh_clock=flag)
    assert digest(c)==before and torch.equal(torch.random.get_rng_state(),rng)


def test_strict_does_not_infer_or_repair_a_previous_default_gap():
    c=_moe();forward(c,1);forward(c,8)
    before_count=c.synaptic_mesh.total_steps;assert before_count==2
    forward(c,9,strict=True,time_ms=18.)
    assert c.synaptic_mesh.last_tick_id==9 and c.synaptic_mesh.total_steps==before_count+1


def test_legacy_unclocked_omitted_and_off_are_exact():
    a=_moe();b=deepcopy(a)
    for i in range(2):
        torch.manual_seed(44+i);x=a.step(torch.ones(32),learn=False)
        torch.manual_seed(44+i);y=b.step(torch.ones(32),learn=False,require_contiguous_mesh_clock=False)
        assert digest(x)==digest(y) and digest(a)==digest(b)


@pytest.mark.parametrize('bad',[None,{}, {'time_ms':1.}, [], True])
def test_strict_missing_external_tick_rejects_before_any_write(bad):
    c=_moe();forward(c,1);before=digest(c)
    with pytest.raises(ValueError,match="requires external organism_context with tick"):
        c.step(torch.ones(32),organism_context=bad,require_contiguous_mesh_clock=True)
    assert digest(c)==before


@pytest.mark.parametrize('flag',[None,1,0,"true",torch.tensor(True)])
def test_strict_flag_requires_literal_boolean(flag):
    c=_moe();before=digest(c)
    with pytest.raises(ValueError,match="must be a bool"):
        c.step(torch.ones(32),organism_context=_context(1),require_contiguous_mesh_clock=flag)
    assert digest(c)==before
