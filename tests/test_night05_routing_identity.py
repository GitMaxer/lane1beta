"""Physical routing identities must be validated and owned independently."""
import json
import random

import numpy as np
import pytest
import torch

from test_v19_spiking_language import tiny_core
from ziwago.organism.integrated import IntegrationConfig
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import SparselyGatedCorticalMoE, export_runtime_tree


def fixture():
    random.seed(131); np.random.seed(131); torch.manual_seed(131)
    c = tiny_core()
    c.enable_integrated_organism(IntegrationConfig(ticks_per_token=2))
    return c


def cortex():
    return SparselyGatedCorticalMoE(3, 32, 8, seed=121, collect_telemetry=True)


@pytest.mark.parametrize('path', ['tick', 'present'])
@pytest.mark.parametrize('lock', [
    [torch.tensor(False), torch.tensor(True)],
    [np.bool_(False), np.bool_(True)],
    [0.0, 1.0],
    {0: 'not a route', 1: 'not a route'},
    {0, 1},
    torch.tensor([False, True]),
])
def test_integrated_lock_never_forges_integer_zone_identity(path, lock):
    c = fixture()
    before = data_sha256(c.export_runtime_state())
    with pytest.raises((ValueError, TypeError)):
        getattr(c.life, path)(c, torch.ones(64)*.1, route_lock_ids=lock)
    assert c.chemistry.tick == c.moe_cortex.global_clock_tick == 0
    assert data_sha256(c.export_runtime_state()) == before
    assert getattr(c.life, '_torn_tick', None) is None


@pytest.mark.parametrize('path', ['step', 'route_top_k_columns'])
@pytest.mark.parametrize('lock', [
    [torch.tensor(False), torch.tensor(True)],
    [np.bool_(False), np.bool_(True)],
    [0.0, 1.0],
])
def test_cortex_lock_never_forges_integer_zone_identity(path, lock):
    m = cortex()
    before = data_sha256(m.export_state_dict())
    keyword = 'route_lock_ids' if path == 'step' else 'forced_expert_ids'
    with pytest.raises((ValueError, TypeError)):
        getattr(m, path)(torch.ones(8), **{keyword: lock})
    assert data_sha256(m.export_state_dict()) == before


@pytest.mark.parametrize('path', ['step', 'route_top_k_columns'])
def test_returned_route_list_cannot_mutate_live_state(path):
    m = cortex()
    if path == 'step':
        result = m.step(torch.ones(8), route_lock_ids=[0, 1], learn=False)
        returned = result.active_expert_ids
        assert set(result.zone_event_frames[0].active_zone_ids) == {0,1}
    else:
        returned, _ = m.route_top_k_columns(torch.ones(8), forced_expert_ids=[0,1])
    expected = list(returned)
    before = data_sha256(m.export_state_dict())
    returned.append(99)
    assert m._last_active_ids == expected
    assert data_sha256(m.export_state_dict()) == before
    # Native next tick must not receive the forged lag-router zone.
    result = m.step(torch.ones(8), learn=False)
    assert all(0 <= i < 3 for i in result.active_expert_ids)


def test_integrated_valid_numpy_integer_tuple_preserves_identity():
    c = fixture()
    result = c.life.present(c, torch.ones(64)*.1,
                            route_lock_ids=(np.int64(0), np.int32(1)))
    assert all(set(row.active_zone_ids) == {0,1} for row in result.zone_event_frames)
    assert c.chemistry.tick == c.moe_cortex.global_clock_tick == 2


def parity_receipt():
    c = fixture()
    generator = torch.Generator().manual_seed(7)
    rows = []
    for lock, learn in [([0,1],False),(None,False),((1,0),True),(None,True),(None,False)]:
        out = c.life.present(c, torch.rand(64,generator=generator)*.2,
                             route_lock_ids=lock, plastic_override=learn)
        rows.append(dict(runtime=data_sha256(c.export_runtime_state()),
                         output=data_sha256(export_runtime_tree(out)),
                         ticks=[f.tick_id for f in out.zone_event_frames],
                         ids=out.active_expert_ids))
    # A larger native routed owner exposes actual route differences.
    m=cortex()
    for lock, learn in [([0,1],False),([2,1],True),(None,True),([2,0],False),(None,False)]:
        out=m.step(torch.rand(8,generator=generator)*.2,route_lock_ids=lock,learn=learn)
        rows.append(dict(runtime=data_sha256(m.export_state_dict()),
                         output=data_sha256(export_runtime_tree(out)),
                         ticks=[f.tick_id for f in out.zone_event_frames],
                         ids=out.active_expert_ids))
    return rows


if __name__ == '__main__':
    print(json.dumps(parity_receipt(), sort_keys=True))
