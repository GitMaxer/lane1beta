"""Wave40 public request admission, exact physical owner state and credit."""
from types import SimpleNamespace
import pytest
import torch
from test_v19_spiking_language import tiny_core
from test_wave34_action_admission import committed
from ziwago.organism_core import ZiwagoOrganism
from ziwago.organism.integrated import TornOrganismTickError
from ziwago.organism.trainer_handoff import data_sha256


def fixture():
    core = tiny_core(); core.enable_integrated_organism()
    return core, core.life, SimpleNamespace(core_organism=core)


def digest(core):
    return data_sha256(core.export_runtime_state())


def select(facade, x=None, evidence=None):
    if x is None: x = torch.ones(64) * .1
    if evidence is None: evidence = torch.tensor([0.,0.,0.,0.,0.,0.,1.])
    return ZiwagoOrganism.select_action(facade, x, evidence)


@pytest.mark.parametrize('bad',[0, -1, 1.5, True, float('nan')])
def test_mutated_budget_rejects_before_request_publishes_any_state(bad):
    c,l,f=fixture(); l.cfg.decision_budget_ms=bad
    l.action_context.fill_(.25); l.action_evidence[2]=.5;l.actions.acc.fill_(.2)
    before=digest(c)
    with pytest.raises(ValueError,match='decision_budget_ms'): select(f)
    assert digest(c)==before


def test_rejected_first_tick_preserves_previous_proposal_and_accumulator():
    c,l,f=fixture();l.previous_load_tick=-1
    l.action_context.fill_(.25);l.action_evidence[2]=.5;l.actions.acc.fill_(.2)
    before=digest(c)
    with pytest.raises(ValueError,match='source tick'):select(f)
    assert digest(c)==before
    assert l.torn_tick_report is None


def test_torn_request_cannot_publish_new_context_or_clear_old_accumulator():
    c,l,f=fixture();l._torn_tick={'error_type':'test','error_message':'failure','contract':'fail_stop'}
    l.action_context.fill_(.25);l.action_evidence[2]=.5;l.actions.acc.fill_(.2)
    before=digest(c)
    with pytest.raises(TornOrganismTickError,match='select_action'):select(f)
    assert digest(c)==before


@pytest.mark.parametrize('kind',['context','evidence','sensory'])
def test_complex_physical_evidence_rejects_without_projection(kind):
    c,l,f=fixture(); before=digest(c)
    bad=torch.ones(7 if kind=='evidence' else 64,dtype=torch.complex64)*(1+2j)
    with pytest.raises((TypeError,ValueError),match='real'):
        if kind=='context':select(f,x=bad)
        elif kind=='evidence':select(f,evidence=bad)
        else:l.tick(c,bad)
    assert digest(c)==before


@pytest.mark.parametrize('bad',[1,'false',None])
def test_integrated_settlement_rejects_nonbool_learning_switch(bad):
    c,l,decision=committed(); before=digest(c)
    with pytest.raises(TypeError,match='learn'):l.settle(c,decision,1.,learn=bad)
    assert digest(c)==before
    assert l.actions.pending['decision_id']==decision
    assert l.settle(c,decision,1.,learn=False)['consumed']
