"""DCC-only legacy readout boundaries: independently tested on CPU."""
import pytest
import torch
from test_nightlab_09_acl_admission import fixture, raw, teach


def dcc_only():
    ro=fixture(dcc=True)
    ro.acl_enabled=False
    return ro


@pytest.mark.parametrize('mode',['sequence','batch','token'])
@pytest.mark.parametrize('field,bad',[('acl_dt',0.),('acl_dt',float('nan')),('acl_tile_size',1.5),('acl_tile_size',0),('acl_tile_size',True)])
def test_dcc_only_configuration_yields_no_credit_or_pole_on_invalid_input(mode,field,bad):
    ro=dcc_only();setattr(ro,field,bad);before=raw(ro)
    with pytest.raises(ValueError):teach(ro,mode)
    assert raw(ro)==before
    assert ro._dcc is None


@pytest.mark.parametrize('mode',['sequence','batch','token'])
def test_dcc_only_partition_count_mismatch_rejected_before_episode(mode):
    ro=dcc_only();teach(ro,'token');assert ro._dcc.n_zones==4
    ro.acl_tile_size=16;before=raw(ro)
    with pytest.raises(ValueError):teach(ro,mode)
    assert raw(ro)==before


def test_disabled_both_does_not_consume_unused_configuration():
    ro=dcc_only();ro.dcc_enabled=False;ro.acl_dt=0.;ro.acl_tile_size=0
    stats=teach(ro,'token')
    assert stats['readout_token_updates']==1 and ro._dcc is None and ro._acl is None


@pytest.mark.parametrize('field,bad',[('acl_itpc_half_sat',float('nan')),('acl_inh_tone',-1.)])
def test_direct_bad_dcc_observation_does_not_publish_lazy_owner(field,bad):
    ro=dcc_only();setattr(ro,field,bad);before=raw(ro)
    d=torch.ones(32);rows=torch.arange(32)
    with pytest.raises(ValueError):ro._regulators.dcc_readiness(ro,d,rows,.5,4,8)
    assert raw(ro)==before and ro._dcc is None


@pytest.mark.parametrize('drive',[torch.full((32,),-1.),torch.full((32,),float('nan')),torch.ones(32,dtype=torch.complex64),torch.ones(1,32)])
def test_dcc_only_raw_drive_preflight_before_lazy_state(drive):
    ro=dcc_only();before=raw(ro);q=torch.ones(8)/8**.5
    with pytest.raises((ValueError,RuntimeError,IndexError)):ro._learn_readout_token(drive,q,0,1.)
    assert raw(ro)==before and ro._dcc is None
