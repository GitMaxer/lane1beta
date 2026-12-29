"""Transactional projector math, exact stage/settlement and scope."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.research.cam_transactional_pair_credit import joint_step,stage_event,finish_event,MODES
from ziwago.research.cam_yoked_training import ExposurePlan,training_manifest,yoked_training_trial
from ziwago.organism.trainer_handoff import runtime_source_sha256,data_sha256
from ziwago.app.data import TokenizedDialogPair
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha


def test_joint_delayed_sum_and_norm():
    W=torch.zeros(2,3);x=torch.tensor([1.,0.]);z=torch.tensor([0.,1.])
    a=torch.tensor([.6,-.3,-.3]);b=torch.tensor([-.2,-.4,.6])
    C,r=joint_step(W,[(x,a,.1,0),(z,b,.2,2)],eos=2)
    assert torch.allclose(C,.1*torch.outer(x,a)+.2*torch.outer(z,b))
    assert r["applied_delta_norm"]<=r["native_norm_budget"] and r["scale"]==1.
    assert torch.equal(W,torch.zeros_like(W))


def test_guard_conflicting_pair_and_history():
    W=torch.tensor([[0.,0.,.4],[0.,0.,.0]])
    x=torch.tensor([1.,0.]);z=torch.tensor([.4,1.])
    a=torch.tensor([.7,.1,-.8]);b=torch.tensor([-.6,-.1,.7])
    C,r=joint_step(W,[(x,a,.1,0),(z,b,.2,2)],eos=2,history=[(x,.2)],guarded=True)
    assert r["first_gap_after"]>=r["first_gap_before"]-2e-6
    assert r["current_eos_after"]>=r["current_eos_before"]-2e-6
    assert r["min_floor_slack"]>=-2e-6
    assert r["applied_delta_norm"]<=r["native_norm_budget"]+2e-6
    assert len(r["projection_coefficients"])==24


@pytest.mark.parametrize("eventful",[False,True])
@pytest.mark.parametrize("mode",MODES)
def test_stage_witness_then_settle(eventful,mode):
    W=torch.zeros(2,3)
    l=SimpleNamespace(w_projector=W,token_to_col={10:0,11:1,12:2})
    first=dict(position=0,index=0,target_token_id=10)
    terminal=dict(position=1,index=1,target_token_id=12)
    s=dict(core=SimpleNamespace(eos_token_id=12),mode=mode,rows=[first,terminal])
    x=torch.tensor([1.,0.]);z=torch.tensor([0.,1.]);a=torch.tensor([.6,-.3,-.3]);b=torch.tensor([-.2,-.2,.4])
    initial=data_sha256(W);assert stage_event(s,l,first,x,a,.1)==(0.,0.)
    finish_event(s,l,first,{})
    assert data_sha256(W)==initial and s["transaction"]==(0,initial)
    if eventful:stage_event(s,l,terminal,z,b,.1)
    assert data_sha256(W)==initial
    update={};finish_event(s,l,terminal,update)
    r=terminal["projector_transaction"]
    assert s["transaction"] is None and r["indices"]==([0,1] if eventful else [0])
    assert r["terminal_eventful"] is eventful and (r["current_eos_before"] is not None)==eventful
    assert r["before_sha256"]==initial and r["after_sha256"]==data_sha256(W)
    assert r["applied_delta_norm"]==update["readout_applied_delta_norm"]>0
    with pytest.raises(RuntimeError):finish_event(s,l,terminal,{})


def test_mutated_pending_owner_rejected():
    W=torch.zeros(2,3);l=SimpleNamespace(w_projector=W,token_to_col={0:0,2:2})
    first=dict(position=0,index=0,target_token_id=0);terminal=dict(position=1,index=1,target_token_id=2)
    s=dict(core=SimpleNamespace(eos_token_id=2),mode=MODES[0],rows=[first,terminal])
    finish_event(s,l,first,{})
    W[0,0]=1.
    with pytest.raises(RuntimeError,match="mutated"):finish_event(s,l,terminal,{})
    assert "projector_transaction" not in terminal


@pytest.mark.parametrize("mode",MODES)
def test_reject_multi_content_manifest_before_ticks(tiny,mode):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[1,2]);m=training_manifest([p],['spiking'],1,'native')
    with pytest.raises(ValueError,match="single-content"):
        with yoked_training_trial(c,mode=mode,positions=(0,1,2),training_sha256=m,anchor_sha256=initial,source_sha256=src,
            disposable=True,plan=ExposurePlan((0,1,2),((2,),(2,),(2,)),m)):
            c.train_wave_with_neuromodulator_reward([p],training_modules=['spiking'])
    assert sha(c)==initial


def test_archived_native_transactions_are_independently_reconstructed():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_transactional_pair_credit_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase122_transactional_pair_credit_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase122_transactional_pair_credit_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw,portable=True)
    assert [r["seed"] for r in result]==[1613,1597,1637]
    for a,b in zip(result,saved["rows"],strict=True):
        assert a["prior_reference"]==b["prior_reference"] and a["training_ticks"]==b["training_ticks"]
        for mode in ("projector_native",*MODES):
            x,y=a["arms"][mode],b["arms"][mode]
            for k in ("margins","held","candidate","status","missing"):
                assert x[k]==y[k]
            p,q=x["training"],y["training"]
            assert p["projector_sha256"]==q["projector_sha256"] and q["exact_reconstruction"]
            if mode in MODES:
                for k in ("staged_events","transactions","paired","content_only","terminal_only","empty","writes",
                          "blocked","first_gap_losses","terminal_gap_losses","historical_admitted","historical_row_checks"):
                    assert p[k]==q[k]
                if mode==MODES[1]:assert p["first_gap_losses"]==p["terminal_gap_losses"]==0
