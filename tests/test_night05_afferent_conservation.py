"""Finite-range conservation of opt-in recovery conductance, not new wiring."""
from unittest.mock import patch

import pytest
import torch

from ziwago.cortex.afferent_delivery import (
    current_delivery, delivery_experiment, recovery_window, redistribute_ff, route,
)
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.trainer_handoff import data_sha256


def apply(ff, mode, down=None, cue_threshold=.2, layers=None):
    if down is None:
        down = torch.ones_like(ff, dtype=torch.bool)
    return redistribute_ff(
        ff, down=down, refractory=torch.zeros_like(down),
        can_recover=torch.ones_like(down), wake=torch.zeros_like(down),
        layers=layers or {"all": slice(0, ff.shape[1])},
        mode=mode, cue_threshold=cue_threshold)


@pytest.mark.parametrize("dtype,x", [
    (torch.float16, 1e-4), (torch.bfloat16, 1e-23),
    (torch.float32, 1e-23), (torch.float64, 1e-180),
    (torch.float16, 300.0), (torch.bfloat16, 1e20),
    (torch.float32, 1e20), (torch.float64, 1e180),
])
def test_compete_preserves_finite_nonzero_donor_geometry(dtype, x):
    ff = torch.tensor([[x, 2*x, 0]], dtype=dtype)
    state = ff.clone()
    out = apply(ff, "compete")
    # Ratio is defined by the actual represented inputs, not nominal x.
    actual = ff.double()
    scale = actual.max(dim=1, keepdim=True).values
    weights = (actual / scale).square()
    expected = ((weights / weights.sum(dim=1, keepdim=True)) *
                (actual / scale).sum(dim=1, keepdim=True) * scale).to(dtype)
    assert torch.isfinite(out).all()
    assert out[0, 0] > 0 and out[0, 1] > 0 and out[0, 2] == 0
    torch.testing.assert_close(out, expected, rtol=2*torch.finfo(dtype).eps, atol=0)
    assert torch.equal(ff, state)


@pytest.mark.parametrize("dtype,large", [
    (torch.float16, 40000.), (torch.bfloat16, 2e38),
    (torch.float32, 2e38), (torch.float64, 1.2e308),
])
def test_available_true_donor_mass_overflows_but_equal_recipient_values_fit(dtype, large):
    ff = torch.tensor([[large, large, large/10, large/10]], dtype=dtype)
    down = torch.tensor([[True, True, False, False]])
    out = apply(ff, "available", down)
    # Sum of sources is too large for the native dtype; each recipient is not.
    expected = torch.tensor([[0., 0., ff[0,0].item()+ff[0,2].item(),
                              ff[0,1].item()+ff[0,3].item()]], dtype=dtype)
    assert torch.isfinite(out).all()
    torch.testing.assert_close(out, expected, rtol=torch.finfo(dtype).eps, atol=0)


@pytest.mark.parametrize("dtype,large", [
    (torch.float16, 40000.), (torch.float32, 2e38), (torch.float64, 1.2e308),
])
def test_unrepresentable_receiver_is_rejected_not_silently_emitted(dtype, large):
    ff = torch.tensor([[large, large, large/10]], dtype=dtype)
    with pytest.raises(ValueError, match="representable|finite"):
        apply(ff, "available", torch.tensor([[True, True, False]]))


def test_cohort_overflow_does_not_invent_additional_slots():
    # 1.75 slots mathematically, whereas FP64 total overflow gives inf slots.
    # Only the largest donor should be selected, but its resulting mass cannot fit.
    ff = torch.tensor([[1e308, 7.5e307, 7.5e307]], dtype=torch.float64)
    with pytest.raises(ValueError, match="representable|finite"):
        apply(ff, "cohort", cue_threshold=1.5e308)


def test_native_column_route_receipt_uses_correct_low_mass_competition():
    # The actual core/column owner and actual metabolic/phase masks, no mock pool.
    from test_v19_spiking_language import tiny_core
    c = tiny_core()
    col = c.moe_cortex.columns[0]
    pool = col.pyr
    pool.enable_elif_metabolic_gate = True
    pool.down_phase_mask.fill_(True)
    pool.energy.fill_(1)
    pool.refr.zero_()
    ff = torch.zeros_like(pool.energy)
    first = next(s for s in col.layer_slices.values() if s.stop-s.start >= 2)
    ff[0, first.start:first.start+2] = torch.tensor([1e-23, 2e-23])
    before = data_sha256(export_runtime_tree(c.moe_cortex))
    with delivery_experiment(c, "compete") as log, recovery_window(c, 1, False):
        after, delta, down, receipt = route(
            col, current_delivery(), ff, ff.clone(), torch.zeros_like(ff), False)
        assert log == [receipt]
        assert receipt["moved"] > 0
        assert torch.isfinite(after).all()
        assert bool(down.all())
        values = after[0, first.start:first.start+2]
        torch.testing.assert_close(values, torch.tensor([.6e-23, 2.4e-23]), rtol=1e-5, atol=0)
        assert receipt["after_basal"] == pytest.approx(receipt["before_basal"], rel=1e-6, abs=0)
    assert data_sha256(export_runtime_tree(c.moe_cortex)) == before
    assert current_delivery() is None


def test_native_route_rejects_nonfinite_physical_receipt_before_log():
    from test_v19_spiking_language import tiny_core
    c = tiny_core()
    col = c.moe_cortex.columns[0]
    pool = col.pyr
    pool.enable_elif_metabolic_gate = True
    ff = torch.full_like(pool.energy, .1)
    basal = ff.clone(); basal[0,0] = float("inf")
    before = data_sha256(export_runtime_tree(c.moe_cortex))
    with delivery_experiment(c, "observe") as log, recovery_window(c, 1, False):
        with pytest.raises(ValueError, match="finite"):
            route(col, current_delivery(), ff, basal, torch.zeros_like(ff), False)
        assert not log
    assert data_sha256(export_runtime_tree(c.moe_cortex)) == before


def reference(ff, down, refractory, can_recover, wake, layers, mode, cue_threshold):
    # The previous exact ordinary rule and operation ordering, independent copy.
    out = ff.clone()
    if mode == "observe":
        return out
    ready = can_recover & ~refractory
    donor = ready & down & ~wake
    for span in layers.values():
        if span.start == span.stop:
            continue
        x = ff[:, span]
        src = torch.where(donor[:, span], x, 0)
        if mode == "available":
            w = torch.where((ready & ~down)[:, span], x, 0)
        elif mode == "cohort":
            slots = (src.double().sum(1,keepdim=True) / cue_threshold).floor().clamp(max=src.shape[1])
            cutoff = src.sort(1, descending=True).values.gather(1, (slots.long()-1).clamp_min(0))
            w = torch.where((slots>0) & (src>=cutoff),src,0)
        else:
            w = src.square()
        denom = w.sum(dim=1, keepdim=True)
        mass = src.sum(dim=1, keepdim=True)
        shares = w / torch.where(denom > 0, denom, 1)
        out[:, span] = torch.where(denom > 0, (x-src) + mass*shares, x)
    return out


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["observe","available","compete","cohort"])
def test_ordinary_rowwise_results_preserve_exact_bits(dtype, mode):
    g = torch.Generator().manual_seed(22)
    for count in (1, 3, 8):
        ff = (.1+torch.rand(count, 24, generator=g)).to(dtype)
        mask = [torch.rand(count,24,generator=g) < p for p in (.45,.12,.8,.25)]
        opts = dict(zip(("down","refractory","can_recover","wake"), mask))
        opts.update(layers={"a":slice(0,7),"empty":slice(7,7),"b":slice(7,24)},mode=mode,cue_threshold=.2)
        a=redistribute_ff(ff,**opts); b=reference(ff,**opts)
        assert torch.equal(a.contiguous().view(torch.uint8),b.contiguous().view(torch.uint8))

def test_mixed_exceptional_row_does_not_change_ordinary_neighbor_bits():
    ff = torch.tensor([[.1,.2,0],[1e-23,2e-23,0]],dtype=torch.float32)
    result = apply(ff,"compete")
    ordinary = apply(ff[:1],"compete")
    assert torch.equal(result[:1].contiguous().view(torch.uint8),
                       ordinary.contiguous().view(torch.uint8))
    torch.testing.assert_close(result[1],torch.tensor([.6e-23,2.4e-23,0]),rtol=1e-6,atol=0)


@pytest.mark.parametrize("mode", ["observe","available","compete","arbor","last-arbor","last-cohort"])
@pytest.mark.parametrize("one_down", [False, True])
def test_native_recovery_ordinary_and_unobserved_state_exact(mode, one_down):
    from test_night02_mesh_recovery_exposure import native_fixture, route_windows
    import ziwago.cortex.afferent_delivery as delivery
    c=native_fixture()
    for col in c.moe_cortex.columns:
        p=col.pyr
        p.enable_elif_metabolic_gate=True
        p.down_phase_mask.fill_(True)
        if one_down:
            p.down_phase_mask[:,::2]=False
        p.refr.zero_()
        p.energy.fill_(1)
        p.wake_cue_threshold=.25
        col.w_ff.w_slow.zero_(); col.w_ff.w_fast.zero_()
        col.w_ff.mask.fill_(True); col.w_ff.enable_block_sparse=False
        for i in range(col.zcfg.n_neurons):
            col.w_ff.w_slow[i,:]=.0002*(i%4+1)
        col.w_rec.w_slow.zero_();col.w_rec.w_fast.zero_()
        col.w_fb.w_slow.zero_();col.w_fb.w_fast.zero_()
        col.dendrite.w_syn.zero_();col.dendrite.alpha.zero_()
    anchor=data_sha256(c.export_runtime_state())
    receipts=[]
    for fn in (reference, redistribute_ff):
        with patch.object(delivery,"redistribute_ff",fn), c.evaluation_context(), delivery_experiment(c,mode) as log:
            out, windows, onsets, _ = route_windows(c,([0,1],[1,2]))
            assert c.chemistry.tick == 2 and onsets==[True,False]
            assert len(log)==2 and {r["column"] for r in log}=={1,2}
            if mode=="compete" and not one_down:
                assert all(r["moved"]>0 for r in log)
            receipts.append((data_sha256(c.export_runtime_state()),
                             data_sha256(export_runtime_tree(out)),
                             [data_sha256(export_runtime_tree(w)) for w in windows],
                             data_sha256(log)))
        assert data_sha256(c.export_runtime_state())==anchor
    assert receipts[0]==receipts[1]


def test_float64_tiny_receiver_fraction_can_underflow_before_amount():
    # Normalized receiver ratio 1e-400 rounds to zero, but donor allocation
    # to the tiny receptor is 1e-100 and has to survive at the output.
    ff = torch.tensor([[1e300, 1e300, 1e-100]],dtype=torch.float64)
    out = apply(ff,"available",torch.tensor([[True,False,False]]))
    torch.testing.assert_close(out,torch.tensor([[0,2e300,2e-100]],dtype=torch.float64),
                               rtol=1e-14,atol=0)


def test_float64_squared_receiver_share_underflow_but_amount_representable():
    ff = torch.tensor([[1e300,1e100]],dtype=torch.float64)
    out=apply(ff,"compete")
    torch.testing.assert_close(out,torch.tensor([[1e300,1e-100]],dtype=torch.float64),
                               rtol=1e-14,atol=0)


def test_float32_subnormal_share_preserves_small_recipient_geometry():
    ff=torch.tensor([[1e38,2e38,2.1e-7]],dtype=torch.float32)
    result=apply(ff,"available",torch.tensor([[True,False,False]]))
    # float32 ratio is tiny/subnormal yet the amount is easily representable.
    input64=ff.double()
    expected=(input64[0,2]+input64[0,0]*(input64[0,2]/input64[0,1])).float()
    torch.testing.assert_close(result[0,2],expected,rtol=2e-7,atol=0)
