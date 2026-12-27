"""Wave37 configuration admission and dimensionless coupled-filter precision."""
from decimal import Decimal, localcontext
import math
import pytest
import torch

from ziwago.organism.physiology import OrganismPhysiology, PhysiologyConfig


@pytest.mark.parametrize("axis,bad",[
    ("ne_tau",0.),("ecb_ic50",0.),("ach_tau",float("nan")),
    ("cort_tau_nongenomic",-1.),("sleep_threshold",.1),
])
def test_bad_mutable_chemistry_config_precedes_restore_and_tick(axis,bad):
    p=OrganismPhysiology(1)
    setattr(p.cfg,axis,bad)
    # Both previous migration and live step must refuse it without
    # concealing a bad scalar axis through normalization.
    p.s.da=2.1
    with pytest.raises(ValueError):
        p.normalize_restored_state()
    assert p.s.da==2.1
    p.s.da=.5
    with pytest.raises(ValueError):
        p.advance(torch.ones(1))
    assert p.tick==0 and p.time_ms==0 and not p.last_inputs
    assert torch.equal(p.zone_atp,torch.ones_like(p.zone_atp))
    assert torch.equal(p.zone_ado,torch.zeros_like(p.zone_ado))


@pytest.mark.parametrize("axis,bad",[("vlpo_tau_ms",0.),("ox_tau_ms",float("nan")),
                                      ("ach_nrem_tau_ms",0.),("ecb_target_max",2.0),
                                      ("integration_step_ms",0.)])
def test_bad_mutable_physiological_config_precedes_positive_tick(axis,bad):
    p=OrganismPhysiology(1)
    if axis=="ach_nrem_tau_ms":p.request_sleep()
    setattr(p.physiology_cfg,axis,bad)
    with pytest.raises(ValueError):
        p.advance(torch.ones(1))
    assert p.tick==0 and p.time_ms==0 and not p.last_inputs
    assert torch.equal(p.zone_atp,torch.ones_like(p.zone_atp))


@pytest.mark.parametrize("axis,bad",[
    ("ne",float("nan")),("da",3.),("ach",-1.),("ht",float("nan")),
    ("cort",float("inf")),("ecb",float("nan")),("no",-1.),("da_phasic",3.),
])
def test_bad_scalar_chemistry_owner_state_precedes_tick(axis,bad):
    p=OrganismPhysiology(1)
    setattr(p.s,axis,bad)
    with pytest.raises(ValueError,match=axis):
        p.advance(torch.ones(1))
    assert p.tick==0 and p.time_ms==0 and not p.last_inputs
    assert torch.equal(p.zone_atp,torch.ones_like(p.zone_atp))


@pytest.mark.parametrize("k,r,dt",[(1e-13,5e-14,1e13),(1.,1.+2e-12,1e-8)])
def test_convolution_uses_dimensionless_coincidence_not_erased_difference(k,r,dt):
    p=OrganismPhysiology(1,PhysiologyConfig(process_s_tau_ms=1./k,
        ado_clearance_tau_ms=1./r,integration_step_ms=dt))
    p.zone_ado.fill_(.5)
    receipt=p.advance(torch.zeros(1),dt_ms=dt)
    # The independent exact pressure state at no production, initially
    # S=0/A=.5 is .5*k*(exp(-r*dt)-exp(-k*dt))/(k-r).
    with localcontext() as ctx:
        ctx.prec=100
        k=Decimal(1./p.physiology_cfg.process_s_tau_ms)
        r=Decimal(1./p.physiology_cfg.ado_clearance_tau_ms)
        t=Decimal(dt)
        expected=Decimal(".5")*k*((-r*t).exp()-(-k*t).exp())/(k-r)
    assert receipt["ado"]==pytest.approx(float(expected),rel=2e-13,abs=0.)
    assert p.tick==1 and p.time_ms==dt


def test_underflowed_exp_can_retain_representable_coincident_limit():
    p=OrganismPhysiology(1,PhysiologyConfig(process_s_tau_ms=1.,
        ado_clearance_tau_ms=1.,integration_step_ms=750.))
    p.zone_ado.fill_(.5)
    receipt=p.advance(torch.zeros(1),dt_ms=750.)
    with localcontext() as ctx:
        ctx.prec=100
        expected=float(Decimal(".5")*Decimal(750)*Decimal(-750).exp())
    assert expected>0
    assert receipt["ado"]==expected


def test_valid_mutable_config_preserves_public_tick_contract():
    p=OrganismPhysiology(2)
    p.cfg.ne_tau=80.
    p.physiology_cfg.atp_recovery_tau_ms=6500.
    assert p.normalize_restored_state()=={}
    before=p.s.ne
    p.advance(torch.ones(2),novelty=.7)
    target=p.physiology_cfg.ne_baseline+p.physiology_cfg.ne_novelty_gain*.7
    assert p.s.ne==before+(target-before)*-math.expm1(-1./80.)
    assert p.tick==1 and p.time_ms==1

def test_config_validation_memo_rejects_mutation_after_validated_tick():
    p=OrganismPhysiology(1)
    p.advance(torch.ones(1))
    original=p.cfg.ne_tau
    p.cfg.ne_tau=0.
    before_atp=p.zone_atp.clone()
    before_ado=p.zone_ado.clone()
    before_tick=p.tick
    with pytest.raises(ValueError,match="ne_tau"):
        p.advance(torch.ones(1))
    assert p.tick==before_tick
    assert torch.equal(p.zone_atp,before_atp) and torch.equal(p.zone_ado,before_ado)
    # Equal-valued mutable tensor must not bypass validation via __eq__.
    p.cfg.ne_tau=torch.tensor(original)
    with pytest.raises(TypeError,match="ne_tau"):
        p.advance(torch.ones(1))
    assert p.tick==before_tick
    p.cfg.ne_tau=original
    p.advance(torch.ones(1))
    assert p.tick==before_tick+1


def test_config_memo_is_not_an_owner_attribute():
    p=OrganismPhysiology(1)
    keys=set(vars(p))
    p._validate_configuration()
    assert set(vars(p))==keys
    # Replacing a config cannot reuse the previous object's admission.
    p.physiology_cfg=PhysiologyConfig()
    p.physiology_cfg.vlpo_tau_ms=0.
    with pytest.raises(ValueError,match="vlpo_tau_ms"):
        p.advance(torch.ones(1))
    assert p.tick==0
