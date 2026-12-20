from __future__ import annotations

import pytest
import torch

from ziwago.config import USNeuronCfg, USSynapseCfg, ZoneCfg
from ziwago.cortex.column import CorticalColumn
from ziwago.cortex.column_accelerator import resident_synapses


def _column(seed: int = 29) -> CorticalColumn:
    col = CorticalColumn(ZoneCfg(name="SENS", g=0.5, n_neurons=8,
                                 n_pv=2, n_sst=2, n_vip=2), 4, 8,
                         USNeuronCfg(stochastic=False),
                         USSynapseCfg(density=1.0), seed=seed)
    col.reset_state(1, device="cpu")
    col._mod_ctx = {"ach": 0.5, "ne": 0.3}
    return col


def _pair():
    # Constructors use explicit per-synapse seeds; reset_state gives matching
    # initial dynamics without relying on a module-style state_dict API.
    return _column(), _column()


def _tick(col, tick, *, learn=True, x=None):
    col._mod_ctx = {"ach": 0.5, "ne": 0.3, "clock_tick": tick,
                    "learning_enabled": True, "da_phasic": 0.2, "a1_gain": 1.0}
    if x is None:
        x = torch.ones(1, 4)
    return col.step(x, torch.ones(1, 8), f_mod=1.0, vip_mod=0.0,
                    learn=learn)


def _assert_synapses_equal(a, b):
    for path in ("w_fb", "w_rec"):
        sa, sb = getattr(a, path), getattr(b, path)
        for field in vars(sa):
            va, vb = getattr(sa, field), getattr(sb, field, None)
            if isinstance(va, torch.Tensor):
                assert isinstance(vb, torch.Tensor), (path, field)
                torch.testing.assert_close(va, vb, rtol=0, atol=0)
            elif isinstance(va, (float, int, bool)):
                assert va == vb, (path, field)


def test_resident_synapses_preserves_outputs_traces_gates_and_learning():
    baseline, resident = _pair()
    inputs = [torch.ones(1, 4), torch.zeros(1, 4), torch.ones(1, 4) * 0.25]
    for tick, (x, learn) in enumerate(zip(inputs, (True, False, True)), 1):
        for col in (baseline, resident):
            for syn in (col.w_ff, col.w_fb, col.w_rec):
                syn.learning_enabled = learn
        expected = _tick(baseline, tick, learn=learn, x=x)
        identities = {p: id(getattr(resident, p).w_fast) for p in ("w_fb", "w_rec")}
        with resident_synapses([resident], "cpu", paths=("w_rec", "w_fb")):
            actual = _tick(resident, tick, learn=learn, x=x)
        torch.testing.assert_close(actual.s, expected.s, rtol=0, atol=0)
        assert identities == {p: id(getattr(resident, p).w_fast) for p in identities}
        _assert_synapses_equal(baseline, resident)

    # A real elapsed idle interval advances the same synaptic physiology path.
    baseline._advance_synaptic_clock(inputs[-1], torch.ones(1, 8),
                                     torch.ones(1, 8), baseline._last_s,
                                     decay_weights=False, plasticity_enabled=False)
    with resident_synapses([resident], "cpu", paths=("w_rec", "w_fb")):
        resident._advance_synaptic_clock(inputs[-1], torch.ones(1, 8),
                                         torch.ones(1, 8), resident._last_s,
                                         decay_weights=False, plasticity_enabled=False)
    _assert_synapses_equal(baseline, resident)


def test_resident_synapses_restores_host_tensor_identity_after_exception():
    col = _column()
    tensors = {p: getattr(col, p).w_fast for p in ("w_rec", "w_fb")}
    before = {p: tensor.clone() for p, tensor in tensors.items()}
    with pytest.raises(RuntimeError, match="sentinel"):
        with resident_synapses([col], "cpu", paths=("w_rec", "w_fb")):
            for p in tensors:
                getattr(col, p).w_fast.add_(1.0)
            raise RuntimeError("sentinel")
    for p, tensor in tensors.items():
        assert getattr(col, p).w_fast is tensor
        torch.testing.assert_close(tensor, before[p] + 1.0)


@pytest.mark.parametrize("paths", [("w_ff",), ("w_rec.w_fast",), ("w_rec", "w_rec")])
def test_resident_synapses_rejects_bad_paths(paths):
    with pytest.raises(ValueError):
        with resident_synapses([_column()], "cpu", paths=paths):
            pass


def test_resident_synapses_rejects_duplicate_column_owners():
    col = _column()
    with pytest.raises(ValueError):
        with resident_synapses([col, col], "cpu", paths=("w_rec",)):
            pass


def test_nested_leases_do_not_leak_storage_or_break_aliases():
    col = _column()
    original = col.w_rec.w_slow
    with resident_synapses([col], "cpu") as stats:
        assert stats["synapses"] == 2 and stats["staged_bytes"] > 0
        inside = col.w_rec.w_slow
        assert original is not inside
        with pytest.raises(ValueError):
            with resident_synapses([col], "cpu", paths=("w_rec",)):
                pass
        assert col.w_rec.w_slow is inside
    assert original is col.w_rec.w_slow
    assert stats["written_bytes"] == 0


def test_staging_rejects_split_views_and_restores_aliases_after_rebinding():
    col = _column()
    host = col.w_rec.w_fast
    col.w_rec.view = host[:, :2]
    with pytest.raises(ValueError,match="storage"):
        with resident_synapses([col], "cpu"):
            pytest.fail("view cannot be copied independently")
    assert col.w_rec.w_fast is host
    col.w_rec.view = host
    with pytest.raises(ValueError,match="rebound"):
        with resident_synapses([col], "cpu"):
            assert col.w_rec.view is col.w_rec.w_fast
            col.w_rec.view = torch.zeros_like(host)
    assert col.w_rec.view is col.w_rec.w_fast is host


def test_host_matvec_scope_preserves_open_rows_and_heap_and_releases_callback():
    from ziwago.cortex.column_accelerator import host_projection
    col = _column()
    syn = col.w_rec
    syn.enable_block_sparse = True
    x = torch.linspace(0,1,8).unsqueeze(0)
    expected, gates = syn.drive_pdsr(x,return_transmission_gate=True)
    heap = list(syn.sparseprop_heap)
    assert host_projection(syn) is None
    with resident_synapses([col],"cpu",paths=("w_rec",),host_matvec=True) as stats:
        assert host_projection(col.w_fb) is None
        out,mask = syn.drive_pdsr(x,return_transmission_gate=True,host_projection=host_projection(syn))
        assert stats["host_matvecs"]==1 and stats["host_block_bytes"]>0
        assert syn.sparseprop_heap==heap
        torch.testing.assert_close(out,expected,rtol=0,atol=0)
        torch.testing.assert_close(mask,gates)
    assert host_projection(syn) is None


def test_bad_input_does_not_leave_resident_synapse_storage_installed():
    col = _column()
    original = col.w_rec.w_fast
    with resident_synapses([col], "cpu", paths=("w_rec",)):
        with pytest.raises((ValueError, RuntimeError)):
            _tick(col, 1, x=torch.zeros(1, 5))
    assert col.w_rec.w_fast is original
