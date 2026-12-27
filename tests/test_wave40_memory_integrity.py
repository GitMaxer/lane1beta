"""Wave40 data admission before live memory clocks and sleep writes."""
import pytest
import torch

from ziwago.config import HippocampusCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.memory.dual_hippocampus import DualHippocampus, MergedLaplaceBank
from ziwago.memory.hippocampus import Hippocampus, SBCVSAShardedHippocampus
from ziwago.memory.laplace import LaplaceBank
from ziwago.memory.nsm import NarrativeSelfModule
from ziwago.memory.working import SilentWorkingMemory
from ziwago.organism.trainer_handoff import data_sha256


def _sha(x):
    return data_sha256(export_runtime_tree(x))


def _hippo():
    return Hippocampus(HippocampusCfg(n_ec=32, n_dg=96, n_ca3=64), seed=5)


@pytest.mark.parametrize('method', ['swr','rem','combined'])
def test_finite_overflowing_ca3_bank_is_rejected_before_weights_age_rng_or_callback(method):
    h=_hippo()
    for _ in range(2):
        assert h.store_episode(torch.ones(1,32),torch.zeros(1,96),torch.full((1,64),1e38),.1,.1)
    before=_sha(h); calls=[]; report={'previous':1}
    callback=lambda *args: calls.append(args)
    with pytest.raises(ValueError,match='unsafe native arithmetic'):
        if method=='swr': h.swr_replay(callback, transition_report=report)
        elif method=='rem': h.rem_recombine(callback)
        else: h.sleep_cycle(callback,adenosine=.9,ach=.1,rem=True,
                            cortical_bridge_fn=callback,transition_report=report)
    assert _sha(h)==before and calls==[] and report=={'previous':1}


def test_finite_but_unsafe_ec_norm_is_rejected_before_rem_writes():
    h=_hippo()
    for _ in range(2):
        assert h.store_episode(torch.full((1,32),1e30),torch.zeros(1,96),torch.ones(1,64),.1,.1)
    before=_sha(h)
    with pytest.raises(ValueError,match='REM populations EC.*unsafe native arithmetic'):
        h.rem_recombine()
    assert _sha(h)==before


def _graph():
    d=SBCVSAShardedHippocampus()
    for i in range(2):d.store_composite_episode([(i,)*16]*4)
    return d


@pytest.mark.parametrize('bad',[1.9,1.0,True,torch.tensor(True)])
def test_ppr_seed_and_graph_replay_ids_do_not_coerce_noninteger_values(bad):
    d=_graph();before=_sha(d)
    for fn in (lambda:d.ppr_associative_recall(seed_episode_ids=[bad]),
               lambda:d.link_episodes(0,bad),lambda:d.two_clock_replay_step(bad)):
        with pytest.raises(ValueError,match='episode ID must be an integer'):fn()
        assert _sha(d)==before


def test_corrupt_concept_index_cannot_fabricate_ppr_seed():
    d=_graph();d.concept_to_episodes['false']=[1.9];before=_sha(d)
    with pytest.raises(ValueError,match='episode ID must be an integer'):
        d.ppr_associative_recall(seed_concepts=['false'])
    assert _sha(d)==before
    assert d.ppr_associative_recall(seed_episode_ids=[1])['ranked_episode_ids'][0]==1


@pytest.mark.parametrize('bank_cls',[LaplaceBank,MergedLaplaceBank])
def test_temporal_recurrence_overflow_rejected_without_state_or_dtype_changes(bank_cls):
    bank=bank_cls(4);bank.step(torch.full((1,4),2e38));before=_sha(bank)
    with pytest.raises(ValueError,match='finite'):
        bank.step(torch.full((1,4),2e38))
    assert _sha(bank)==before
    # Lazy precision/shape reset is also a transaction.
    with pytest.raises(ValueError,match='finite'):
        bank.step(torch.full((2,4),float('nan'),dtype=torch.float64))
    assert _sha(bank)==before


def test_dual_temporal_overflow_does_not_spend_clock_or_write_other_owner():
    d=DualHippocampus(_hippo().cfg,input_dim=32,seed=5)
    d.laplace.reset_state();d.laplace.state.fill_(2e38);before=_sha(d)
    with pytest.raises(ValueError,match='finite'):
        d.tick(torch.full((1,32),2e38),.8,.1)
    assert _sha(d)==before


def test_nsm_historical_query_never_uses_future_experience_or_prior():
    m=NarrativeSelfModule(4,4);q=torch.ones(4)
    m.record_episode(q,100,1,1);before=_sha(m)
    assert m.retrieve(q,10)[0].numel()==0
    assert m.mood(10)==0.0 and m.self_vector(10).count_nonzero()==0
    assert m.additive_prior(10).count_nonzero()==0 and _sha(m)==before
    m.record_episode(q,5,-1,1)
    assert m.retrieve(q,10)[0].tolist()==[1]
    assert m.mood(10)<0 and m.retrieve(q,100)[0].numel()==2


def test_silent_working_memory_zero_strength_never_materializes_overflowing_outer():
    m=SilentWorkingMemory(4);m.write(torch.ones(4));before=m.facil.clone();bump=m.bump.clone()
    m.write(torch.full((4,),1e30),strength=0.)
    assert torch.equal(m.facil,before) and torch.equal(m.bump,bump) and m.writes==2
