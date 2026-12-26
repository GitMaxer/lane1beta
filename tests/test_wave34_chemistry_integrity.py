"""Wave34 physical numerical boundaries and reward transaction regression."""
import math
import copy
import pytest
import torch

from ziwago.config import ChemistryCfg
from ziwago.chemistry.modulators import NeuroChemistry
from ziwago.chemistry.agents import ExtendedChemistry, AgentLevels
from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig


@pytest.mark.parametrize("ecb,ic50,p0,expected",[
    (1.2,1e-10,1.,(1e-10/1.2)**2),
    (1e-200,1e-200,1.,.5),
    (.2,1e200,1.,1.),
    (0.,1e-200,1.,1.),
    (1.,1e-200,1e308,1e-92),
])
def test_release_hill_2_numerical_range(ecb,ic50,p0,expected):
    c=NeuroChemistry(ChemistryCfg(ecb_ic50=ic50));c.s.ecb=ecb
    assert c.p_release(p0)==pytest.approx(expected,rel=1e-14,abs=0.)


@pytest.mark.parametrize("ecb,ic,p0",[(float("nan"),.32,1.),(.2,0.,1.),(.2,.32,float("nan")),(-.1,.32,1.)])
def test_release_rejects_bad_inputs(ecb,ic,p0):
    c=NeuroChemistry(ChemistryCfg(ecb_ic50=ic));c.s.ecb=ecb
    with pytest.raises(ValueError,match="release requires"):
        c.p_release(p0)


def test_legacy_2ag_integrator_preserves_tiny_held_source():
    c=NeuroChemistry(ChemistryCfg())
    dt=1e-15
    source=c.cfg.ecb_synth*((1/(1+math.exp(-4.)))-(1/(1+math.exp(4.))))/20.
    assert c.ecb_update(1.,dt)==pytest.approx(source*dt,rel=1e-14,abs=0.)


def test_legacy_2ag_invalid_state_is_not_silently_clamped():
    c=NeuroChemistry(ChemistryCfg())
    c.s.ecb=float("nan")
    with pytest.raises(ValueError,match="2-AG state"):
        c.ecb_update(1.)
    assert math.isnan(c.s.ecb)


def test_organism_large_finite_calcium_half_saturation_is_correct():
    p=OrganismPhysiology(2,PhysiologyConfig(calcium_half_saturation=1e308))
    p.advance(torch.zeros(2),ca_mean=1e308,
              ca_by_zone=torch.tensor([1e308,0.],dtype=torch.float64))
    assert p.last_inputs["calcium_load_signal"]==.5
    assert p.last_inputs["calcium_load_signal_by_zone"]==[.5,0.]
    assert p.last_inputs["effective_load"]==[.125,0.]
    assert p.s.ecb>0 and p.s.no>0


def test_positive_duration_must_advance_physical_time_before_state_write():
    p=OrganismPhysiology(1)
    p.time_ms=1e15
    before=p.zone_atp.clone()
    with pytest.raises(ValueError,match="represented physiology clock"):
        p.advance(torch.ones(1),dt_ms=.001)
    assert p.tick==0 and p.phase_elapsed_ms==0 and not p.last_inputs
    assert torch.equal(p.zone_atp,before)


def test_huge_duration_is_rejected_if_float_remaining_cannot_decrement():
    p=OrganismPhysiology(1)
    # This fixture would never terminate at the old step-size arithmetic.
    # Establish the reason analytically, without running a hanging baseline.
    dt=1e20
    assert dt-p.physiology_cfg.integration_step_ms==dt
    with pytest.raises(ValueError,match="represented physiology clock"):
        p.advance(torch.zeros(1),dt_ms=dt)
    assert p.tick==0 and p.time_ms==0


@pytest.mark.parametrize("config",[
    {"atp_recovery_tau_ms":1e-310},
    {"ado_clearance_tau_ms":1e-310},
    {"process_s_tau_ms":1e-310},
    {"atp_recovery_tau_ms":1e-308,"atp_burn_per_ms":1e308,"sleep_recovery_multiplier":1.},
])
def test_rate_overflow_rejected_before_physical_write(config):
    p=OrganismPhysiology(1,PhysiologyConfig(**config))
    with pytest.raises(ValueError,match="physiology clock or rates"):
        p.advance(torch.ones(1))
    assert p.tick==0 and p.time_ms==0 and p.phase_elapsed_ms==0
    assert torch.equal(p.zone_atp,torch.ones_like(p.zone_atp))


@pytest.mark.parametrize("field,bad",[("ecb",float("nan")),("ne",float("nan"))])
def test_reward_bundle_failure_precedes_reward_commit(field,bad):
    p=OrganismPhysiology(1)
    setattr(p.s,field,bad)
    with pytest.raises(ValueError):
        p.reward(-1.)
    assert p.s.da_phasic==0 and p.s.ht==.3 and p.reward_events==0 and p.last_reward is None


def test_reward_bundle_invalid_ic50_does_not_consume_reward():
    p=OrganismPhysiology(1)
    p.cfg.ecb_ic50=0.
    with pytest.raises(ValueError):
        p.reward(-1.)
    assert p.s.da_phasic==0 and p.s.ht==.3 and p.reward_events==0 and p.last_reward is None


@pytest.mark.parametrize("method,args",[("d1_d2_profile",(float("nan"),)),("d1_d2_profile",(float("inf"),)),
                                          ("ne_receptor_profile",(float("nan"),.1)),
                                          ("ne_receptor_profile",(.3,float("nan")))])
def test_invalid_receptor_evidence_does_not_look_like_plausible_gain(method,args):
    with pytest.raises(ValueError,match="finite"):
        getattr(ExtendedChemistry(),method)(*args)


def test_extreme_finite_dopamine_has_limiting_gaussian_value():
    assert ExtendedChemistry().d1_d2_profile(1e308)["d1_act"]==0.


def test_receptor_reference_fallback_preserves_custom_kernel_dispatch():
    # A user-defined extended chemistry with altered reference calculation
    # still gets its own baseline, not the native fixed constant.
    class Custom(ExtendedChemistry):
        @staticmethod
        def _nmda_coagonist_drive(l, *, d_serine_override=None):
            return 2. + (l.d_serine if d_serine_override is None else d_serine_override)
    x=Custom()
    assert x.nmda_gain()==1.
    assert x.nmda_gain(d_serine_override=1.2)==pytest.approx(3.2/2.8)
