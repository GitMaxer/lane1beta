from test_trace_first_trainer import tiny
import pytest
import torch
from ziwago.cognition.language.eos_objective import classify_eos_prefix,eos_rank_margin,eos_metrics,UNKNOWN,CONTINUE,STOP


def test_acceptable_prefixes():
    a=(7,8); alts=(a,(7,),(9,))
    assert [classify_eos_prefix(a,alts,i) for i in range(3)]==[CONTINUE,UNKNOWN,STOP]
    assert classify_eos_prefix(a,(a,(9,)),1)==CONTINUE
    with pytest.raises(ValueError):classify_eos_prefix(a,((7,),),1)


def test_rank_margin_not_probability_and_terminal():
    x=torch.eye(2);w=torch.zeros(2,50257);w[0,2]=.1;w[1,7]=.2;w.requires_grad_()
    y=torch.tensor([7,2]);cl=torch.tensor([CONTINUE,STOP]);event=torch.ones(2,dtype=torch.bool)
    m=eos_metrics(x,w,y,cl,event,eos_column=2,chunk=8192)
    assert m['continue']['eos_top1']==1 and m['continue']['mean_eos_p']<1e-4
    assert m['stop']['eos_top1']==0 and m['stop']['mean_eos_rank']==4
    loss=eos_rank_margin(x,w,y,cl,event,eos_column=2,continue_weight=1.,stop_weight=1.,margin=.1,chunk=8192)
    assert float(loss.detach())==pytest.approx(.5,abs=1e-6)
    loss.backward();assert w.grad[0,2]>0 and w.grad[0,7]<0 and w.grad[1,2]<0 and w.grad[1,7]>0


def test_silence_unknown_and_validation():
    x=torch.eye(2);w=torch.tensor([[0.,2.,1.],[0.,3.,1.]],requires_grad=True);y=torch.tensor([0,2])
    cl=torch.tensor([CONTINUE,UNKNOWN]);event=torch.tensor([False,True])
    loss=eos_rank_margin(x,w,y,cl,event,eos_column=1);assert loss.item()==0;loss.backward();assert not w.grad.any()
    m=eos_metrics(x,w,y,cl,event,eos_column=1,chunk=1)
    assert m['unknown']==1 and m['eventless']==1 and m['continue']['n']==0 and m['continue']['mean_eos_p'] is None
    with pytest.raises(ValueError):eos_rank_margin(x,w,y,torch.tensor([STOP,CONTINUE]),event,eos_column=1)


def test_real_integrated_native_capture_and_eos_fit(tiny, tmp_path):
    import copy
    from ziwago.organism.trace_anchor import save_trace_anchor
    from ziwago.organism.native_replay_capture import capture_native_replay_cases,NativeReplayCase
    from ziwago.cortex.trace_frozen_replay import fit_frozen_replay,FrozenReplayConfig,replay_capture_sha256
    from ziwago.organism.native_slot_bundle import export_native_bundle
    cfg=copy.deepcopy(tiny.life.cfg);cfg.language_full_window=True;cfg.ticks_per_token=2
    tiny.enable_integrated_organism(cfg)
    p=tmp_path/'anchor.pt'; anchor=save_trace_anchor(tiny,p)
    def capture(case):
        return capture_native_replay_cases(tiny,[case],anchor_path=p,anchor_receipt=anchor,
                                           disposable=True,max_positions=8,max_seconds=60.)
    train,r=capture(NativeReplayCase('train','A','What neurons','neurons integrate',('neurons integrate',)))
    dev,s=capture(NativeReplayCase('dev','B','What sensory','sensory signals',('sensory signals',)))
    assert r['positions']==3 and r['physical_ticks_including_prefill']==8
    assert train.eos_class.tolist()==[CONTINUE,CONTINUE,STOP]
    assert train.targets[-1].item()==tiny.eos_token_id
    assert train.role.eventful.any() and r['source_restored']
    assert export_native_bundle(tiny)['original']==anchor['anchor']
    before=export_native_bundle(tiny)['export_sha256']
    config=FrozenReplayConfig(epochs=1,lr=.05,chunk=16,eos_diagnostics=True,
                               eos_continue_weight=.1,eos_stop_weight=.05)
    original,candidate,fit=fit_frozen_replay(tiny,train,dev,anchor_path=p,anchor_receipt=anchor,
        expected_capture_sha256=replay_capture_sha256(anchor['anchor'],train,dev),config=config)
    assert fit['changed_slots']==['decoder_sll'] and fit['eos']['native_token_id']==tiny.eos_token_id
    assert fit['status']=='NOT_ACCEPTED' and not fit['eos']['inference_modified']
    assert export_native_bundle(tiny)['export_sha256']==before


def test_split_rejects_literal_and_family_leak_before_anchor_access():
    from ziwago.organism.native_replay_capture import capture_native_replay_split,NativeReplayCase
    t=NativeReplayCase('train','A','What neurons','neurons integrate')
    for d in (NativeReplayCase('dev','B',' WHAT  neurons ','NEURONS INTEGRATE'),
              NativeReplayCase('other','A','Other','answer')):
        with pytest.raises(ValueError,match='leakage'):
            capture_native_replay_split(None,[t],[d],anchor_path=None,anchor_receipt=None)
