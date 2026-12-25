import copy
from types import SimpleNamespace
import pytest
import torch
from ziwago.config import USSynapseCfg
from ziwago.core.synapse import GenesisSynapse
from ziwago.cortex.external_slot_weights import ZONE_SYNAPSES, project_slow_weights
from ziwago.cortex.external_drive_trainer import capture_native_drive, frozen_drive, fit_all_zones, fit_drive_path


def fixture(zones=3):
    g=torch.Generator().manual_seed(807)
    sources={}; trains={}; heldouts={}
    for z in range(zones):
        name=f'cortex/{z}'; paths={}; trains[name]={}; heldouts[name]={}
        for k,path in enumerate(ZONE_SYNAPSES):
            syn=GenesisSynapse(16,12,USSynapseCfg(sign='inh' if k==1 else 'exc',density=.65),seed=z*20+k)
            syn.enable_block_sparse=(k!=0);syn.block_size=4
            syn.pinned_block_mask=torch.zeros_like(syn.mask)
            pin=torch.nonzero(syn.mask)[0];syn.pinned_block_mask[pin[0],pin[1]]=True
            teacher=copy.deepcopy(syn)
            polarity=-1 if k==1 else 1
            teacher.w_slow.copy_(project_slow_weights(syn,syn.w_slow+polarity*(.1+.2*torch.rand(syn.w_slow.shape,generator=g))))
            def capture(batch):
                teacher.w_fast.copy_(.02*torch.randn(teacher.w_fast.shape,generator=g))
                teacher.u_syn.copy_(.4+.6*torch.rand(teacher.u_syn.shape,generator=g))
                teacher.stp_gain=.7+float(torch.rand((),generator=g))*.4
                x=torch.randn(batch,16,generator=g);x[x.abs()<.3]=0
                x[0]=0  # true eventless sample
                hint=(torch.rand(batch,3,generator=g)>.35).float().repeat_interleave(4,1)-1.
                hint[1]=-1  # closed PDSR sample with real input
                captured=capture_native_drive(teacher,x,hint)
                torch.testing.assert_close(frozen_drive(teacher.w_slow,teacher.mask,captured),captured.target,atol=1e-6,rtol=1e-5)
                return captured
            trains[name][path]=[capture(32) for _ in range(3)]
            heldouts[name][path]=[capture(24)]
            paths[path]=syn
        sources[name]=SimpleNamespace(**paths)
    return sources,trains,heldouts


def test_all_zone_conductance_distillation_native_replay():
    sources,trains,heldouts=fixture(); before={z:{p:getattr(c,p).w_slow.clone() for p in ZONE_SYNAPSES} for z,c in sources.items()}
    result=fit_all_zones(sources,trains,heldouts,receiver_seed=807,receiver_state_fingerprint='a'*64,epochs=80,learning_rate=.03,anchor=1e-6)
    assert result['zones']==3 and result['live_refinement_mode']=='chemistry_gain_only'
    for z,c in sources.items():
        for p in ZONE_SYNAPSES:
            syn=getattr(c,p);w=result['candidate_weights'][z][p];m=syn._mutable_weight_mask();r=result['reports'][z]['paths'][p]
            assert torch.equal(syn.w_slow,before[z][p])
            assert torch.equal(w[~m],before[z][p][~m])
            assert r['after']['heldout']['mse_all'] < .02*r['before']['heldout']['mse_all']
            assert r['after']['heldout']['native_replay_max_abs_delta'] < 1e-5
            assert r['after']['heldout']['active_samples'] < 24


def test_capture_gate_tamper_overlap_missing_zone_rejected():
    from dataclasses import replace
    sources,trains,heldouts=fixture(1);syn=sources['cortex/0'].w_fb
    train=trains['cortex/0']['w_fb'];held=heldouts['cortex/0']['w_fb']
    bad=replace(train[0],post_open=~train[0].post_open)
    with pytest.raises(ValueError,match='PDSR post gate'):fit_drive_path(syn,[bad],held,epochs=1)
    with pytest.raises(ValueError,match='overlap'):fit_drive_path(syn,train,train,epochs=1)
    with pytest.raises(ValueError,match='every canonical'):fit_all_zones(sources,{},heldouts,receiver_seed=1,receiver_state_fingerprint='a'*64)
