"""Current observation admission for a deferred DCC closure."""
import random
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from ziwago.cortex.dcc import DevelopmentalReadinessController
from ziwago.cognition.language.readout import DendriticPlateauMatrixReadout
from ziwago.organism.trainer_handoff import data_sha256


def ready_obs(n=4):
    return {'itpc':torch.ones(n),'pred_accuracy':torch.ones(n),
            'exc':torch.ones(n),'inh':torch.ones(n),'n_events':torch.full((n,),20.)}


def silent_obs(n=4):
    return {k:torch.zeros(n) for k in ready_obs(n)}


def sha(dcc):return data_sha256(dcc.export_state_dict())


@pytest.mark.parametrize('bad',['silence','no_events','low_prediction','low_itpc'])
def test_retention_reenabled_on_unready_observation_cannot_close(bad):
    d=DevelopmentalReadinessController(4,window_w=3,min_plastic_fraction=.25)
    for _ in range(8):d.tick(ready_obs(),1.,retention_ok=False)
    assert d.consecutive_ready.tolist()==[8]*4 and not d.closed.any()
    obs=ready_obs()
    if bad=='silence':obs=silent_obs()
    elif bad=='no_events':obs['n_events'].zero_()
    elif bad=='low_prediction':
        obs['pred_accuracy'].zero_();obs['exc'].fill_(100.);obs['inh'].fill_(.01)
    elif bad=='low_itpc':obs['itpc'].zero_()
    d.tick(obs,1.,retention_ok=True)
    assert not d.closed.any()
    assert d.consecutive_ready.tolist()==[7]*4  # retain established decrement, do not reset
    assert d.closure_age.tolist()==[0.]*4
    assert d.closure_reason==['']*4
    # Renewed current readiness can use the retained accumulated count.
    d.tick(ready_obs(),1.,retention_ok=True)
    assert d.closed.tolist()==[True,True,True,False]
    assert d.closure_age.tolist()==[10.,10.,10.,0.]


def test_freed_reserve_never_closes_unobserved_tile_from_old_readiness():
    d=DevelopmentalReadinessController(4,window_w=2,min_plastic_fraction=.25)
    for _ in range(5):d.tick(ready_obs(),1.)
    assert d.closed.tolist()==[True,True,True,False]
    old_ages=d.age.clone()
    assert d.reopen([0])==1
    assert torch.equal(d.age,old_ages)
    d.tick(silent_obs(),1.)
    assert d.closed.tolist()==[False,True,True,False]  # no new closure; no auto reopening
    assert d.consecutive_ready.tolist()==[0,4,4,4]
    assert d.closure_reason[0]=='reopened:distribution_shift'
    assert d.closure_reason[3]==''
    assert d.closure_age[3]==0.


def _readout_fixture():
    """Controlled readout geometry; actual native plateau, no fake NMDA output."""
    ro=DendriticPlateauMatrixReadout(d_vec=64,d_dend=64,max_pos=3,seed=19)
    for i in range(6):ro._ensure_token_col(i)
    ro.fisher_anchor_enabled=False
    ro.mca_enabled=False
    ro.acl_enabled=False
    # Deliberately lower thresholds to exercise closure with genuine
    # normalized readout drives. The ordinary default thresholds are untouched.
    ro._dcc=DevelopmentalReadinessController(4,theta_r=.02,window_w=2,
                         itpc_threshold=.01,itpc_min_events=1,min_plastic_fraction=.25)
    g=torch.Generator().manual_seed(920)
    a,b=(F.normalize(torch.randn(64,generator=g),dim=0) for _ in range(2))
    def holo(q):
        # Construct only test-fixture basal weights on two independent
        # input directions. The readout still computes its own NMDA below.
        (v2,v1,v),h_prev,s_em=ro.basal_prefix_state(q,[])
        h=F.normalize(.8*torch.roll(h_prev,1)+.2*F.normalize(v,dim=0),dim=0)
        qr=F.normalize(q-.35*s_em,dim=0)
        return F.normalize(torch.cat((torch.roll(v1,2)*torch.roll(v,1)*h*qr,
           torch.roll(v2,3)*torch.roll(v,1)*torch.roll(qr,4),
           v*h*torch.roll(qr,2),torch.roll(v1,1)*h*qr)),dim=0)
    H=torch.stack([holo(a),holo(b)]);wanted=torch.full((2,64),-1.)
    for z,v in enumerate([1.,.9,.8,.7]):wanted[0,16*z:16*z+8]=v
    wanted[1,:32]=1.
    with torch.no_grad():ro.w_basal_branch.copy_(H.T@torch.linalg.solve(H@H.T,wanted))
    def native(q):
        (v2,v1,v),h,s=ro.basal_prefix_state(q,[])
        return ro.compute_dendritic_plateau_state(v2,v1,v,0,q,h_prev=h,s_emitted=s)
    return ro,a,b,native(a),native(b)


def test_native_readout_dormant_reserve_does_not_close_after_reopen():
    ro,a,b,da,db=_readout_fixture()
    assert torch.count_nonzero(da.view(4,16),dim=1).tolist()==[8,8,8,8]
    assert torch.count_nonzero(db.view(4,16),dim=1).tolist()==[16,16,0,0]
    assert float(da.norm())==pytest.approx(1.)
    assert float(db.norm())==pytest.approx(1.)
    for _ in range(5):ro._learn_readout_token(da,a,1,1.)
    d=ro._dcc
    assert d.closed.tolist()==[True,True,True,False]
    assert d.consecutive_ready.tolist()==[5]*4
    before=d.age.clone()
    d.reopen([0])
    assert torch.equal(before,d.age)
    stats=ro._learn_readout_token(db,b,1,1.)
    assert stats['readout_token_updates']==1
    assert d.closed.tolist()==[False,True,True,False]
    assert d.consecutive_ready.tolist()==[1,6,4,4]
    assert d.readiness[3]>.02  # global pred proxy alone is insufficient: ITPC=0
    assert d.closure_age[3]==0.
    assert d.closure_reason[3]==''
    # On a renewed genuine active observation, reserve allocation is again
    # allowed. The old dormant tile remains writable rather than silently
    # losing its adaptation capacity before it has an event.
    w_before=ro.w_dend_out.clone()
    ro._learn_readout_token(da,a,2,1.)
    delta=(ro.w_dend_out-w_before).view(4,16,-1).square().sum((1,2)).sqrt()
    assert d.closed.tolist()==[True,True,True,False]
    assert float(delta[3])>0. and float(delta[0])==0.


def test_native_integrated_dcc_is_supervision_clock_not_physical_zone_owner():
    from test_v19_spiking_language import tiny_core
    from train_ziwago_v14_pure_synaptic_dialogue import TokenizedDialogPair
    random.seed(19);np.random.seed(19);torch.manual_seed(19)
    c=tiny_core()
    c._neuromod_reference=c._raw_neuromod_gains()
    c.enable_integrated_organism()
    ro=c.dendritic_plateau_readout
    assert ro._dcc is None
    c.life.training_active=True
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    assert c.chemistry.tick==1 and ro._dcc is None
    t=c.chemistry.tick
    r=c.train_wave_with_neuromodulator_reward(
        [TokenizedDialogPair('dcc-fixture',[1,3],[1,2,3],2.5)],
        training_modules=['dendritic'])
    n=r['readout_token_updates']
    assert n>0 and ro._dcc is not None
    assert ro._dcc.age.tolist()==[n*ro.acl_dt]*ro._dcc.n_zones
    assert c.chemistry.tick-t!=float(ro._dcc.age[0])
    previous=sha(ro._dcc)
    c.life.tick(c,torch.ones(64),route_lock_ids=[0,1])
    assert sha(ro._dcc)==previous
