"""Wave40 owner admission and exact fixed-shape winner-count proof."""
from copy import deepcopy
import pytest
import torch
from ziwago.cortex import moe_cortex as mc
from ziwago.organism.trainer_handoff import data_sha256


def owner():
    return mc.SparselyGatedCorticalMoE(3, 32, 8, seed=121)


def context(**changes):
    ctx = dict(tick=1, zone_atp=torch.tensor([.9]*3), zone_ado=torch.tensor([.1]*3),
               p_release=.6, is_sleep_tick=False, learning_enabled=True)
    ctx.update(changes)
    return ctx


def digest(m):
    return data_sha256(m.export_state_dict())


@pytest.mark.parametrize('bad', [torch.ones(8, dtype=torch.int64),
                                 torch.ones(8, dtype=torch.float64),
                                 torch.ones(8, dtype=torch.complex64),
                                 torch.ones(8, dtype=torch.bool)])
def test_invalid_router_input_before_physical_commit(bad):
    m = owner()
    before = digest(m)
    with pytest.raises(ValueError):
        m.step(bad, organism_context=context())
    assert m.global_clock_tick == 0
    assert digest(m) == before
    with pytest.raises(ValueError):
        m.route_top_k_columns(bad)
    assert digest(m) == before


@pytest.mark.parametrize('field', ['zone_atp','zone_ado'])
def test_wide_chemical_scalar_overflow_before_clock(field):
    m=owner(); before=digest(m)
    with pytest.raises(ValueError,match='physical state dtype'):
        m.step(torch.ones(8),organism_context=context(**{field:torch.tensor([1e308]*3,dtype=torch.float64)}))
    assert digest(m)==before


@pytest.mark.parametrize('bad',[ [.9,1.9], [True,2], ['0', '1'], [0,float('nan')], [0,0]])
def test_direct_route_does_not_coerce_fractional_locks(bad):
    m=owner();before=digest(m)
    with pytest.raises(ValueError):
        m.route_top_k_columns(torch.ones(8),forced_expert_ids=bad)
    assert digest(m)==before


def old_count(winners, zones):
    return torch.bincount(winners[winners >= 0],minlength=zones).gt(0).sum()


@pytest.mark.parametrize('geometry',[(1,1,1),(4,1,32),(16,1,1024),(16,8,1024)])
@pytest.mark.parametrize('silence',[0,.5,.95,1.0])
def test_fixed_histogram_exact(geometry,silence):
    z,b,p=geometry;g=torch.Generator().manual_seed(7)
    winners=torch.randint(0,z,(b,p),generator=g)
    winners[torch.rand(b,p,generator=g)<silence]=-1
    assert torch.equal(mc._count_winning_zones_fixed(winners,z),old_count(winners,z))
    assert torch.equal(mc._count_winning_zones_fixed(winners.t(),z),old_count(winners.t(),z))


def test_mesh_telemetry_and_state_exact_across_event_patterns(monkeypatch):
    g=torch.Generator().manual_seed(111)
    a=mc.CorticalSynapticMesh(4,512,seed=12,connections_per_source=4,collect_telemetry=True)
    b=deepcopy(a)
    fast=mc._count_winning_zones_fixed
    for tick in range(24):
        events=torch.rand(4,1,512,generator=g)
        events *= torch.rand(events.shape,generator=g) < (tick%4)*.1
        gates=torch.rand(4,generator=g)
        kw=dict(chemistry=None,tick_id=tick,capture_eligibility=True)
        monkeypatch.setattr(mc,'_count_winning_zones_fixed',fast)
        left=a.integrate(events,gates,**kw)
        monkeypatch.setattr(mc,'_count_winning_zones_fixed',old_count)
        right=b.integrate(events,gates,**kw)
        assert data_sha256(mc.export_runtime_tree(left))==data_sha256(mc.export_runtime_tree(right))
        if tick%5==0:
            credit=torch.randn(512,generator=g)
            assert a.learn(credit, dopamine=.7)==b.learn(credit,dopamine=.7)
        assert data_sha256(mc.export_runtime_tree(a))==data_sha256(mc.export_runtime_tree(b))


@pytest.mark.skipif(not torch.cuda.is_available(),reason='CUDA not available')
def test_cuda_fixed_histogram_deterministic_candidate():
    old=torch.are_deterministic_algorithms_enabled()
    warn=torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.use_deterministic_algorithms(True)
        winners=torch.randint(-1,16,(8,1024),device='cuda')
        assert torch.equal(mc._count_winning_zones_fixed(winners,16),old_count(winners,16))
    finally: torch.use_deterministic_algorithms(old,warn_only=warn)


@pytest.mark.parametrize('bad',[{'k_active':float('nan')}, {'k_active':float('inf')},
                                  {'routing_bias':torch.tensor([1e308]*3,dtype=torch.float64)},
                                  {'broadcast':torch.ones(32,dtype=torch.complex64)}])
def test_invalid_dispatch_controls_rejected_before_commit(bad):
    m=owner();before=digest(m)
    with pytest.raises(ValueError):
        m.step(torch.ones(8),organism_context=context(),**bad)
    assert digest(m)==before


@pytest.mark.parametrize('dtype',[torch.float16,torch.bfloat16])
def test_mixed_float_router_still_valid_inside_autocast(dtype):
    m=owner()
    with torch.autocast('cpu',dtype=dtype):
        ids, gates=m.route_top_k_columns(torch.ones(8,dtype=dtype),forced_expert_ids=[0,1])
    assert set(ids)=={0,1} and torch.isfinite(gates).all()
