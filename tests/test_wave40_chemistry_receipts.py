"""Wave40 chemistry numerical tails, mutable-kinetics admission and receipts."""
import math
from decimal import Decimal, localcontext

import pytest
import torch

from ziwago.chemistry.agents import ExtendedChemistry
from ziwago.chemistry.modulators import NeuroChemistry
from ziwago.chemistry.volume import VolumeTransmission
from ziwago.config import ChemistryCfg
from ziwago.cortex.moe_cortex import export_runtime_tree
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig
from ziwago.organism.trainer_handoff import data_sha256


LEGACY_DRIVES = dict(activity=.1, rpe=.2, novelty=.3, attention=.4,
                     drive=.5, stress=.2, spikes=.3)
EXTENDED_DRIVES = dict(spikes=.1, stress=.2, arousal=.6, social=.4,
                       threat=.3, damage=.2)


def digest(owner):
    return data_sha256(export_runtime_tree(owner))


@pytest.mark.parametrize("elapsed,initial", [(20., 1.), (40., 1.), (750., 1e308)])
def test_exact_no_tail_for_long_held_zero_source(elapsed, initial):
    p = OrganismPhysiology(1, PhysiologyConfig(integration_step_ms=elapsed),
                            ChemistryCfg(no_tau=1.))
    p.s.no = initial
    p.advance(torch.zeros(1), dt_ms=elapsed)
    with localcontext() as ctx:
        ctx.prec = 100
        expected = float(Decimal(initial) * Decimal(-elapsed).exp())
    assert expected > 0.
    assert p.s.no == pytest.approx(expected, rel=2e-13, abs=0.)
    assert p.tick == 1 and p.time_ms == elapsed


def test_long_relaxation_retains_tiny_held_no_target():
    p = OrganismPhysiology(1, PhysiologyConfig(integration_step_ms=100.),
                            ChemistryCfg(no_tau=1.))
    p.s.no = 1.
    p.advance(torch.zeros(1), ca_mean=1e-20, dt_ms=100.)
    expected = 1e-20 / (.5 + 1e-20)
    assert p.s.no == pytest.approx(expected, rel=1e-14, abs=0.)


@pytest.mark.parametrize("calcium", [1e-20, 1e-15, 5e-9])
def test_scalar_ecb_tiny_held_source_against_decimal(calcium):
    chem = NeuroChemistry(ChemistryCfg())
    dt = 1.
    with localcontext() as ctx:
        ctx.prec = 100
        ca = Decimal(calcium)
        base = 1 / (1 + Decimal(4).exp())
        sigmoid = 1 / (1 + (Decimal(4) - 8 * ca).exp())
        tau = Decimal(min(chem.cfg.ecb_tau, 250.))
        expected = float(Decimal(chem.cfg.ecb_synth) * (sigmoid-base) / 20
                         * tau * (1 - (-Decimal(dt)/tau).exp()))
    assert expected > 0.
    assert chem.ecb_update(calcium, dt_ms=dt) == pytest.approx(expected, rel=1e-13, abs=0.)


@pytest.mark.parametrize("name,bad", [("ht_tau", 0.), ("cort_tau_nongenomic", -1.),
                                       ("lactate_recover", float("nan")),
                                       ("ox_tau", "1.0")])
def test_mutated_legacy_kinetics_fail_before_any_axis_or_clock(name, bad):
    c = NeuroChemistry(ChemistryCfg())
    setattr(c.cfg, name, bad)
    before = digest(c)
    with pytest.raises(ValueError, match=name):
        c.update(**LEGACY_DRIVES)
    assert digest(c) == before


@pytest.mark.parametrize("owner,drives,axis", [(NeuroChemistry, LEGACY_DRIVES, "spikes"),
                                                (ExtendedChemistry, EXTENDED_DRIVES, "threat")])
@pytest.mark.parametrize("bad", ["0.5", True])
def test_scalar_admission_is_not_implicit_coercion(owner, drives, axis, bad):
    c = owner(ChemistryCfg()) if owner is NeuroChemistry else owner()
    before = digest(c)
    with pytest.raises(ValueError, match=axis):
        c.update(**dict(drives, **{axis: bad}))
    assert digest(c) == before


def test_finite_legacy_drive_overflow_is_not_hidden_by_clamp():
    c = NeuroChemistry(ChemistryCfg())
    before = digest(c)
    with pytest.raises(ValueError, match="cort"):
        c.update(**dict(LEGACY_DRIVES, stress=1e308))
    assert digest(c) == before


@pytest.mark.parametrize("field,bad", [("tau_no", -1000.), ("tau_no", 0.),
                                        ("tau_h2s", float("nan")),
                                        ("tau_h2s", "60000")])
def test_bad_restored_volume_kinetics_cannot_advance_fields(field, bad):
    v = VolumeTransmission(1, radius=0)
    v.no.fill_(1.)
    setattr(v, field, bad)
    before = digest(v)
    with pytest.raises(ValueError, match=field):
        v.step(torch.zeros(1), torch.zeros(1), dt_ms=1000.)
    assert digest(v) == before


@pytest.mark.parametrize("name,bad", [("reward_events", "bad"), ("reward_events", -1),
                                       ("ticks_awake", True), ("ticks_asleep", "bad")])
def test_corrupt_physiology_receipt_counts_fail_before_any_mutation(name,bad):
    p = OrganismPhysiology(1)
    setattr(p, name, bad)
    before = digest(p)
    with pytest.raises(ValueError, match=name):
        p.reward(1.)
    assert digest(p) == before
    with pytest.raises(ValueError, match=name):
        p.advance(torch.ones(1))
    assert digest(p) == before


def test_admitted_fixed_width_counter_does_not_wrap_or_corrupt_receipt():
    import numpy as np
    p = OrganismPhysiology(1)
    maximum = np.iinfo(np.int64).max
    p.reward_events = np.int64(maximum)
    p.tick = np.int64(maximum)
    p.ticks_awake = np.int64(maximum)
    p.reward(1.)
    assert type(p.last_reward["tick"]) is int
    receipt = p.advance(torch.zeros(1))
    assert type(receipt["tick"]) is int and receipt["tick"] == int(maximum) + 1
    for name in ("reward_events", "ticks_awake", "tick"):
        assert type(getattr(p, name)) is int
        assert getattr(p, name) == int(maximum) + 1


@pytest.mark.parametrize("drives,message", [({"damage":1.7e308,"spikes":1.7e308},"atp_ext"),
                                             ({"damage":1e308,"arousal":1e308},"BDNF")])
def test_finite_extended_drive_overflow_is_not_hidden_by_clamp(drives,message):
    c = ExtendedChemistry()
    before = digest(c)
    with pytest.raises(ValueError, match=message):
        c.update(**dict(EXTENDED_DRIVES, **drives))
    assert digest(c) == before
