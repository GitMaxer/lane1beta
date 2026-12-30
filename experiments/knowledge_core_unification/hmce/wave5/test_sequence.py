"""Mechanism contracts: native rollout qualification is a separate CPU runner."""
from pathlib import Path
import sys
from types import SimpleNamespace
import pytest
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parents[3]))
from ziwago.core.dendritic_binding import BranchProfile,BranchBinding
from ziwago.core.sequence_attractor import (SequenceFrame,ContrastBinding,NativeEligibility,PhaseCredit,
    restore_contrast,role_index,current_frame,validate_memory,empty_memory,STATE)
from ziwago.cortex.spiking_language import SpikingLanguageLoop

def profile(role=1,source="1",model="2"):
    return BranchProfile(source*64,model*64,(.5,.4,float(role),.4*role,1.,0.,1.),
                         (True,True,role!=0,role!=0,True,False,True))

def owner():
    trees=tuple(SimpleNamespace(k=7) for _ in range(2))
    loop=SimpleNamespace(d_features=516,moe_cortex=SimpleNamespace(columns=[SimpleNamespace(dendrite=t) for t in trees],n_columns=2))
    return loop,trees

def binding(trees,p,grant=True):
    return BranchBinding(trees,p,mode="typed",grant=grant)

def test_frame_orthogonal_norm_and_adjoint():
    loop,_=owner();fr=SequenceFrame(loop,profile(),3,True)
    x=torch.randn(516);y=torch.randn(516)
    a=fr.transform(x)
    torch.testing.assert_close(a.norm(),x.norm())
    torch.testing.assert_close(fr.transform(a),x,rtol=0,atol=0)
    torch.testing.assert_close(a@y,x@fr.transform(y))
    assert fr.transform(torch.zeros_like(x)).count_nonzero()==0
    assert not torch.equal(a,SequenceFrame(loop,profile(-1),3,True).transform(x))
    assert not torch.equal(a,SequenceFrame(loop,profile(),2,True).transform(x))

def test_phase_role_partial_shared_path():
    loop,_=owner();x=torch.rand(516);a=SequenceFrame(loop,profile(1),2,True).transform(x)
    b=SequenceFrame(loop,profile(-1),2,True).transform(x)
    torch.testing.assert_close(a[::2],b[::2],rtol=0,atol=0)
    assert not torch.equal(a[1::2],b[1::2])

def test_native_decoder_hook_exact_owner():
    loop,_=owner();other,_=owner();x=torch.randn(516)
    assert SpikingLanguageLoop.decoder_input(loop,x) is x
    fr=SequenceFrame(loop,profile(),2,True)
    no=SequenceFrame(loop,profile(),2,False)
    with fr.activate():
        assert current_frame(loop) is fr
        torch.testing.assert_close(SpikingLanguageLoop.decoder_input(loop,x),fr.transform(x),rtol=0,atol=0)
        assert SpikingLanguageLoop.decoder_input(other,x) is x
        with no.activate():
            assert current_frame(loop) is None
            assert SpikingLanguageLoop.decoder_input(loop,x) is x
        loop.decoder_axis=x/x.norm()
        with pytest.raises(ValueError):SpikingLanguageLoop.decoder_input(loop,x)
    assert current_frame(loop) is None

@pytest.mark.parametrize("mode",["center","balance"])
def test_contrast_budget(mode):
    raw=torch.tensor([[.03,-.01,.04,-.03,.01,.02,-.04]])
    tonic=torch.ones(1,8,7)*.7
    a=tonic + raw[:,None,:]
    b=restore_contrast(a,tonic,raw,mode)
    assert torch.all(b>=0) and torch.all(b.sum(-1)<=a.sum(-1)+1e-6)
    if mode=="balance":
        assert (b-b.mean(-1,keepdim=True)).norm()>(a-a.mean(-1,keepdim=True)).norm()
        assert torch.equal(restore_contrast(a,tonic,torch.zeros_like(raw),mode),a)

def test_threshold_causal_real_prior():
    loop,trees=owner();p=profile();b=ContrastBinding(trees,p,mode="typed",grant=True,adaptive=True)
    raw=torch.tensor([[.1,-.1,0.,.05,0.,.03,.1]])
    th=torch.full((1,2,7),-25.)
    first=b.threshold(trees[0],raw,th)
    assert (th-first).min()>=0 and (th-first).max()<=12
    assert torch.equal(first[:,:,1:3],th[:,:,1:3])
    b.duty[0]=torch.ones(7)
    assert torch.equal(b.threshold(trees[0],raw,th),th)
    assert b.threshold(object(),raw,th) is th

def test_memory_recall_exact_and_novel_margin():
    loop,trees=owner();p=profile();q=torch.nn.functional.one_hot(torch.tensor(0),64).float()
    f=SequenceFrame(loop,p,0,True);mem=NativeEligibility(loop,trees,p);r=torch.ones(516)
    assert not hasattr(loop,STATE)
    assert mem.recall(binding(trees,p),q)=="abstain"
    assert mem.commit(frame=f,phase=0,read=r,query=q,trace={0:.8,1:.3})
    b=binding(trees,p);assert mem.recall(b,q)=="exact";assert b.trace=={0:.5,1:.3}
    novel=profile(source="3");new=NativeEligibility(loop,trees,novel);b=binding(trees,novel)
    assert new.recall(b,q)=="similar"
    other=torch.nn.functional.one_hot(torch.tensor(1),64).float()
    assert new.recall(binding(trees,novel),other)=="abstain"
    assert new.recall(binding(trees,novel),q,allow=False)=="withheld"
    assert new.recall(binding(trees,novel,False),q)=="withheld"
    wrong=profile(-1,source="4")
    assert NativeEligibility(loop,trees,wrong).recall(binding(trees,wrong),q)=="abstain"
    assert new.commit(frame=SequenceFrame(loop,novel,0,True),phase=0,read=r,query=q,trace={0:.4})
    third=profile(source="5")
    assert NativeEligibility(loop,trees,third).recall(binding(trees,third),q)=="abstain"
    stale=profile(source="6",model="7")
    assert NativeEligibility(loop,trees,stale).recall(binding(trees,stale),q)=="abstain"

def test_memory_actual_state_bounded_and_no_target():
    loop,trees=owner();p=profile();mem=NativeEligibility(loop,trees,p)
    f=SequenceFrame(loop,p,1,True);r=torch.ones(516)
    assert mem.commit(frame=f,phase=1,read=r)
    s=getattr(loop,STATE);validate_memory(s,516,2)
    assert set(s)=={"schema","model","anchors","episodes"}
    assert not s["episodes"]
    with pytest.raises(ValueError):validate_memory({**s,"target_id":10},516,2)
    other,_=owner()
    with pytest.raises(ValueError):NativeEligibility(other,trees,p)

def test_phase_credit_bounded_overlap_and_factors():
    loop,trees=owner();p=profile();mem=NativeEligibility(loop,trees,p)
    read=torch.ones(516);mem.commit(frame=SequenceFrame(loop,p,0,True),phase=0,read=read)
    fr=SequenceFrame(loop,p,1,True)
    kw=dict(mode="causal",grant=True,profile=p,position=1,closure=False,prototypes={},report=[],frame=fr,memory=mem)
    a=PhaseCredit(loop,trees,**kw);a.bind(SimpleNamespace(_credit_used=True))
    got=a.readout(read)
    assert got.norm()<=read.norm()+1e-6 and (got-read).norm()<=.25*read.norm()+1e-6
    assert got.norm()<read.norm()
    b=PhaseCredit(loop,trees,**kw,factor="readout_off");b.bind(SimpleNamespace(_credit_used=True))
    assert b.readout(read) is read
    c=PhaseCredit(loop,trees,**kw,factor="mesh_off");c.bind(SimpleNamespace(_credit_used=True))
    d=torch.rand(2,4);assert c.population(c.out,(),d) is d

def test_native_eligibility_checkpoint_roundtrip_and_old_state_removal():
    from ziwago.cognition.language.coincidence_sll import CoincidenceLanguageLoop
    trees=tuple(SimpleNamespace(k=7) for _ in range(2))
    moe=SimpleNamespace(n_columns=2,neurons_per_column=128,n_in=64,
                        columns=[SimpleNamespace(dendrite=t) for t in trees])
    loop=CoincidenceLanguageLoop(moe,seed=64);loop.ensure_tokens([101,102])
    before=loop.export_state_dict()
    p=profile();mem=NativeEligibility(loop,trees,p);q=torch.arange(64,dtype=torch.float32)
    assert mem.commit(frame=SequenceFrame(loop,p,0,True),phase=0,
                      read=torch.ones(loop.d_features),query=q,trace={0:.7})
    saved=loop.export_state_dict()
    loop.validate_state_dict(saved)
    with pytest.raises(ValueError):loop.validate_state_dict({**saved,STATE:{'bad':1}})
    loop.load_state_dict(before,remove_missing_attributes=False)
    assert not hasattr(loop,STATE)
    loop.load_state_dict(saved,remove_missing_attributes=True)
    b=binding(trees,p)
    assert mem.recall(b,q)=='exact' and b.trace=={0:.5}
    loop.load_state_dict(before,remove_missing_attributes=True)
    assert not hasattr(loop,STATE)


def test_scored_native_ticket_rejects_wrong_frame_then_accepts_exact_frame():
    # Real native multiframe, physical receipt and full actual prediction.
    from test_wave36_prediction_provenance import fixture
    from ziwago.organism.trainer_handoff import data_sha256
    from ziwago.cortex.spiking_language import _PREDICTIONS
    _,out,loop=fixture(compact=True)
    p=profile();fr=SequenceFrame(loop,p,1,True)
    with fr.activate():loop.predict(out,loop.token_ids)
    before=data_sha256(loop.w_projector)
    with SequenceFrame(loop,p,2,True).activate():
        with pytest.raises(ValueError,match='Changed weights, event'):
            loop.learn(out,102,loop.token_ids)
    assert data_sha256(loop.w_projector)==before and loop in _PREDICTIONS
    assert not getattr(out,'_credit_used',False)
    with fr.activate():assert loop.learn(out,102,loop.token_ids)['updated']
    assert loop not in _PREDICTIONS
