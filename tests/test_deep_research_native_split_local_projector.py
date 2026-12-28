import torch
import pytest
from tools.probes.deep_research.native_split_local_projector import local_split_delta

def fixture():
    w=torch.tensor([[.1,.2,.3],[.2,.1,.1]],dtype=torch.float32)
    x=torch.tensor([1.,0.]);norm=w.double().norm(dim=0);return w,x,norm

def test_continue_only_target_and_eos():
    w,x,n=fixture();base=w.clone()
    r=local_split_delta(w,x,x@w,0,2,gain=.2,anchor_norms=n)
    assert r["role"]=="CONTINUE" and set(r["actual_columns"])<={0,2}
    assert torch.equal(w[:,1],base[:,1]) and r["actual_delta_norm"]>0
    assert (w.double().norm(dim=0)<=n*1.25+1e-6).all()

def test_stop_only_eos_and_satisfied_no_update():
    w,x,n=fixture();base=w.clone()
    r=local_split_delta(w,x,x@w,2,2,gain=.2,anchor_norms=n,stop_margin=.2)
    assert r["role"]=="STOP" and r["actual_columns"]==[2]
    assert torch.equal(w[:,:2],base[:,:2])
    w2=w.clone();r=local_split_delta(w,x,x@w,2,2,gain=.2,anchor_norms=n,stop_margin=0)
    assert r["actual_columns"]==[] and torch.equal(w,w2)

def test_invalid_observed_feature_refused():
    w,x,n=fixture()
    with pytest.raises(ValueError):local_split_delta(w,x*0,x@w,0,2,gain=.2,anchor_norms=n)

def test_actual_native_teacher_consumes_credit_and_changes_only_supported_columns():
    from tools.probes.deep_research_v_native_continual import make_core
    from ziwago.app.data import TokenizedDialogPair
    from tools.probes.deep_research.native_split_local_projector import scoped_split_projector
    c=make_core(619)
    loop=c.spiking_language_loop
    old=loop.w_projector.clone()
    pair=TokenizedDialogPair("fixture",c.encode_text("cue0 cue0"),c.encode_text("dax"))
    with scoped_split_projector(loop,c.eos_token_id) as rows:
        result=c.train_wave_with_neuromodulator_reward([pair],training_modules=["spiking"])
    assert len(rows)==2
    assert sum(r["actual_call"] for r in rows)==result["spiking_token_updates"]
    assert sum(r["actual_call"] for r in rows)>0
    active={loop.token_to_col[t] for t in (c.eos_token_id,*pair.response_ids)}
    mask=torch.tensor([i not in active for i in range(len(loop.token_ids))])
    assert torch.equal(loop.w_projector[:,mask],old[:,mask])
    assert all(r["ticks"] for r in rows)

def test_fixed_local_content_and_termination_modes_disjoint_writes():
    w,x,n=fixture();base=w.clone()
    r=local_split_delta(w,x,x@w,0,2,gain=.2,anchor_norms=n,mode="content_only")
    assert set(r["actual_columns"])<={0} and torch.equal(w[:,2],base[:,2])
    prior=w.clone();r=local_split_delta(w,x,x@w,2,2,gain=.2,anchor_norms=n,stop_margin=.5,mode="content_only")
    assert not r["actual_columns"] and torch.equal(prior,w)
    r=local_split_delta(w,x,x@w,0,2,gain=.2,anchor_norms=n,stop_margin=.5,mode="termination_only")
    assert set(r["actual_columns"])<={2} and torch.equal(w[:,:2],prior[:,:2])
