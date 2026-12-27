"""Actual readout sequence/batch/portable ACL ownership, synthetic CPU."""
import pytest
import torch
import test_v21_acl_wiring as acl_fixtures
from ziwago.organism.trainer_handoff import data_sha256
from ziwago.cortex.moe_cortex import export_runtime_tree


def fixture(*,dcc=False,d_dend=32,tile=8):
    ro=acl_fixtures.ACLWiringTests()._readout(d_dend)
    ro.acl_tile_size=tile;ro.dcc_enabled=dcc
    return ro


def raw(ro):return data_sha256(export_runtime_tree(ro))


def teach(ro,mode):
    q=acl_fixtures.ACLWiringTests()._steps()[0][1];vec=[q,q.roll(1)]
    if mode=='sequence':
        return ro.imprint_response_sequence(q,vec,[101,102],f_mod=1.,stimulus_ids=[10,20],response_content_ids=[101,102])
    if mode=='batch':return ro.imprint_response_batch_vectorized([(q,vec,[101,102],1.,[10,20],[101,102])])
    if mode=='token':
        d=torch.zeros(ro.d_dend);d[16:18]=1.
        return ro._learn_readout_token(d,q,0,1.)
    raise AssertionError(mode)


@pytest.mark.parametrize('dcc',[False,True])
def test_portable_acl_partition_resumes_same_row_gain_and_next_actual_update(dcc):
    ro=fixture(dcc=dcc)
    for d,q,t in acl_fixtures.ACLWiringTests()._steps()[:2]:ro._learn_readout_token(d,q,t,1.)
    portable=ro.export_state_dict(); clone=acl_fixtures.ACLWiringTests()._readout()
    clone.load_state_dict(portable)
    assert data_sha256(clone.export_state_dict())==data_sha256(portable)
    assert clone.acl_tile_size==ro.acl_tile_size==clone._acl.tile_size==8
    d=torch.zeros(32);d[16:18]=1.;rows=torch.nonzero(d).flatten()
    assert torch.equal(ro._acl_row_gain(d,rows,.5),clone._acl_row_gain(d,rows,.5))
    assert data_sha256(ro._acl.export_state_dict())==data_sha256(clone._acl.export_state_dict())
    stats_a=teach(ro,'token');stats_b=teach(clone,'token')
    assert stats_a==stats_b
    assert data_sha256(ro.export_state_dict())==data_sha256(clone.export_state_dict())


@pytest.mark.parametrize('mode',['sequence','batch','token'])
@pytest.mark.parametrize('field,bad',[('acl_dt',0.),('acl_tile_size',1.5),('acl_tau_c',float('nan')),('acl_min_plastic_fraction',1.5)])
def test_bad_acl_config_before_any_public_readout_commit(mode,field,bad):
    ro=fixture();setattr(ro,field,bad);before=raw(ro)
    with pytest.raises(ValueError,match=field):teach(ro,mode)
    assert raw(ro)==before
    assert ro.w_ca3_attractors.shape[0]==0
    assert (ro._acl,ro._fisher_anchor,ro._mca)==(None,None,None)


@pytest.mark.parametrize('mode',['sequence','batch','token'])
def test_existing_acl_partition_cannot_be_silently_reinterpreted(mode):
    ro=fixture();teach(ro,'token');ro.acl_tile_size=16;before=raw(ro)
    with pytest.raises(ValueError,match='ACL tile layout'):teach(ro,mode)
    assert raw(ro)==before
    assert ro._acl.n_tiles==4 and ro._acl.tile_size==8


@pytest.mark.parametrize('rows',[torch.tensor([32]),torch.tensor([-1]),torch.tensor([2,2]),torch.tensor([2.]),torch.tensor([[2]])])
def test_illegal_acl_row_receipt_never_advances_lazy_owner(rows):
    ro=fixture();d=torch.ones(32);before=raw(ro)
    with pytest.raises(ValueError,match='ACL rows'):ro._acl_row_gain(d,rows,.5)
    assert raw(ro)==before
    assert ro._acl is None


@pytest.mark.parametrize('drive',[torch.full((32,),-1.),torch.full((32,),float('nan')),torch.ones(32,dtype=torch.complex64),torch.ones(1,32)])
def test_bad_acl_drive_precedes_fisher_mca_and_acl_token_commit(drive):
    ro=fixture();q=acl_fixtures.ACLWiringTests()._steps()[0][1];before=raw(ro)
    with pytest.raises(ValueError,match='ACL drive'):ro._learn_readout_token(drive,q,0,1.)
    assert raw(ro)==before
    assert (ro._acl,ro._fisher_anchor,ro._mca)==(None,None,None)


def test_bad_explicit_readiness_does_not_create_lazy_acl():
    ro=fixture();d=torch.ones(32);rows=torch.tensor([1,2]);before=raw(ro)
    with pytest.raises(ValueError,match='readiness'):
        ro._regulators.acl_row_gain(ro,d,rows,.5,readiness=torch.full((4,),float('nan')))
    assert raw(ro)==before and ro._acl is None


def test_incompatible_portable_acl_is_rejected_before_public_readout_load():
    source=fixture();teach(source,'token')
    recipient=fixture(d_dend=64);teach(recipient,'token');before=raw(recipient)
    bad=recipient.export_state_dict();bad['module_presence']['acl_state']=source.export_state_dict()['module_presence']['acl_state']
    with pytest.raises(ValueError,match='ACL checkpoint tile layout'):recipient.load_state_dict(bad)
    assert raw(recipient)==before
