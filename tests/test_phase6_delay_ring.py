"""No native wiring change: exact detached event storage vs dense history."""
from copy import deepcopy
import random

import pytest
import torch

from tools.probes.phase6_delay_ring import BitPackedDelayRing, deterministic_edge_delay


def same(a, b):
    assert a.keys() == b.keys()
    for key in a:
        if key == 'buffer':
            assert torch.equal(a[key], b[key])
        else:
            assert a[key] == b[key]


DEVICES = ['cpu', pytest.param('cuda', marks=pytest.mark.skipif(
    not torch.cuda.is_available(), reason='CUDA unavailable'))]


@pytest.mark.parametrize('device', DEVICES)
@pytest.mark.parametrize('width', [1, 7, 8, 9, 127, 1024])
def test_dense_history_missing_silence_wrap_and_restore(device, width):
    rng = random.Random(72)
    g = torch.Generator().manual_seed(7)
    ring = BitPackedDelayRing(4, width, 5, device=device)
    history = {}
    tick = 0
    for step in range(28):
        tick += rng.choice([1, 1, 2, 9])
        rows = {z: torch.randint(0, 2, (1, width), generator=g) if z else torch.zeros(1, width)
                for z in range(4) if rng.random() < .65}
        history[tick] = {z: t.clone() for z, t in rows.items()}
        ring.push_tick(tick, rows)
        for value in rows.values(): value.zero_()  # ownership: later caller writes don't change ring
        for now in range(max(0, tick-6), tick+2):
            for delay in range(1, 6):
                for zone in range(4):
                    target = now-delay
                    expected = history.get(target, {}).get(zone) if target >= tick-5 else None
                    value, observed = ring.read_delayed(now, zone, delay, device='cpu')
                    assert observed is (expected is not None)
                    if observed:
                        assert torch.equal(value, expected.float())
                        value.fill_(1)  # result is also independent
                    else:
                        assert value is None
        if step % 4 == 0:
            snapshot = ring.export_state()
            restored = BitPackedDelayRing(4, width, 5, device=device)
            restored.load_state(snapshot)
            same(restored.export_state(), snapshot)
            snapshot['buffer'].fill_(255)
            same(restored.export_state(), ring.export_state())
            ring = restored


@pytest.mark.parametrize('device', DEVICES)
def test_rejected_second_zone_does_not_destroy_wraparound_slot(device):
    ring = BitPackedDelayRing(2, 9, 2, device=device)
    ring.push_tick(1, {0: torch.ones(1, 9), 1: torch.zeros(9)})
    old = ring.export_state()
    for bad in [torch.ones(2, 9), torch.ones(3, 3), torch.full((9,), float('nan')),
                torch.full((9,), .25), torch.full((9,), -1.), torch.full((9,), 2.)]:
        with pytest.raises(ValueError):
            ring.push_tick(4, {0: torch.zeros(9), 1: bad})
        same(ring.export_state(), old)
        val, seen = ring.read_delayed(2, 0, 1)
        assert seen and bool(val.all())
    for tick in (True, 1.9, 1, -1):
        with pytest.raises(ValueError): ring.push_tick(tick, {})
    with pytest.raises(ValueError): ring.push_tick(4, {0: torch.zeros(9), 2: torch.zeros(9)})
    same(ring.export_state(), old)
    ring.push_tick(4, {0: torch.zeros(9)})
    assert ring.read_delayed(5, 1, 1) == (None, False)
    val, seen = ring.read_delayed(5, 0, 1)
    assert seen and not bool(val.any())


@pytest.mark.parametrize('device', DEVICES)
def test_snapshot_validation_transaction_before_write(device):
    source = BitPackedDelayRing(2, 9, 2, device=device)
    source.push_tick(4, {0: torch.ones(9)})
    ring = BitPackedDelayRing(2, 9, 2, device=device)
    ring.push_tick(0, {1: torch.ones(9)})
    old, valid = ring.export_state(), source.export_state()
    mutants = [lambda s: s['slot_tick'].__setitem__(1, 4.9),
               lambda s: s['slot_tick'].__setitem__(1, True),
               lambda s: s['slot_tick'].__setitem__(1, 3),
               lambda s: s['slot_tick'].__setitem__(0, 6),
               lambda s: s.__setitem__('last_tick', 7),
               lambda s: s.__setitem__('n_zones', 2.0),
               lambda s: s.__setitem__('schema', 1),
               lambda s: s['observed'][1].__setitem__(0, 1),
               lambda s: s['observed'][0].__setitem__(0, True),
               lambda s: s['buffer'][1, 1].fill_(1),
               lambda s: s['buffer'][1, 0, -1].fill_(255),
               lambda s: s.pop('observed')]
    for mutate in mutants:
        bad = deepcopy(valid)
        mutate(bad)
        with pytest.raises(ValueError): ring.load_state(bad)
        same(ring.export_state(), old)
    ring.load_state(valid)
    same(ring.export_state(), valid)


def test_payload_geometry_and_edge_addresses():
    ring = BitPackedDelayRing(16, 1024, 63)
    assert ring.storage_bytes == 131072  # payload only; 32x smaller than dense FP32
    assert len({deterministic_edge_delay(i, 2, 16) for i in range(16)}) == 16
    assert deterministic_edge_delay(0, 0, 1) == 1
    for invalid in (False, 1.2, -1):
        with pytest.raises(ValueError): deterministic_edge_delay(invalid, 0, 4)
    empty = BitPackedDelayRing(1, 1)
    empty.load_state(empty.export_state())
