"""CXXI exact local pair/historical floor and native scope contracts."""
import gzip,hashlib,json
from pathlib import Path
import pytest
import torch

from ziwago.research.cam_paired_terminal_credit import guarded_step,terminal_floor,MODES
from ziwago.research.cam_yoked_training import ExposurePlan,training_manifest,yoked_training_trial
from ziwago.organism.trainer_handoff import runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha

def test_projected_pair_conflict_and_native_norm():
    W=torch.zeros((2,3));x=torch.tensor([1.,0.]);e=torch.tensor([-1/3,-1/3,2/3])
    native,control=guarded_step(W,x,e,.1,eos=2,target=2,history=[])
    C,r=guarded_step(W,x,e,.1,eos=2,target=2,history=[],first=x,first_col=0)
    assert (x@native)[0]-(x@native)[2]<0
    assert r["projection_coefficient"]>0 and r["first_gap_after"]>=r["first_gap_before"]-2e-6
    assert r["current_eos_after"]>=r["current_eos_before"]-2e-6
    assert r["applied_delta_norm"]<control["applied_delta_norm"] and r["write_nonzero"]
    assert torch.equal(W,torch.zeros_like(W))

def test_historical_all_rivals_bound_and_weak_natural_floor():
    W=torch.tensor([[0.,0.,.4],[0.,0.,0.]])
    x=torch.tensor([1.,0.]);e=torch.tensor([.6,.1,-.7])
    C,r=guarded_step(W,x,e,1.,eos=2,target=0,history=[(x,.2)])
    assert r["nominal_scale"]==pytest.approx(.2/1.3,abs=1e-6)
    assert (x@C)[2]-max((x@C)[:2])>=.2-2e-6
    assert r["guard_count"]==1 and r["min_floor_slack"]>=-2e-6
    assert terminal_floor(.4)==.2 and terminal_floor(.2)==.15
    assert terminal_floor(.1)==.05 and terminal_floor(0.) is None
    with pytest.raises(ValueError):terminal_floor(float("nan"))

def test_reject_invalid_geometry_or_missing_pair():
    W=torch.zeros((2,3));x=torch.ones(2);e=torch.tensor([.5,-.25,-.25])
    with pytest.raises(ValueError):guarded_step(W,x,e,.1,eos=2,target=0,history=[],first=x,first_col=1)
    with pytest.raises(ValueError):guarded_step(W.double(),x,e,.1,eos=2,target=0,history=[])
    with pytest.raises(ValueError):guarded_step(W,x,e,.1,eos=2,target=0,history=[(x,0.)])
    with pytest.raises(RuntimeError):guarded_step(W,x,e,.1,eos=2,target=0,history=[(x,.15)])

@pytest.mark.parametrize("mode",MODES)
def test_paired_scope_rejects_non_single_terminal_manifest_before_ticks(tiny,mode):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[1,2]);m=training_manifest([p],['spiking'],1,'native')
    args=dict(mode=mode,positions=(0,1,2),training_sha256=m,anchor_sha256=initial,source_sha256=src,
        disposable=True,plan=ExposurePlan((0,1,2),((2,),(2,),(2,)),m))
    with pytest.raises(ValueError,match="single-content"):
        with yoked_training_trial(c,**args):
            c.train_wave_with_neuromodulator_reward([p],training_modules=['spiking'])
    assert sha(c)==initial

def test_paired_scope_non_native_optimizer_rejects_before_ticks(tiny):
    c=configure(tiny,True);c.spiking_language_loop.projector_optimizer="rmsprop";initial=sha(c)
    p=TokenizedDialogPair('declared',[1],[2]);m=training_manifest([p],['spiking'],1,'native')
    with pytest.raises(ValueError,match="unstacked"):
        with yoked_training_trial(c,mode=MODES[0],positions=(0,1),training_sha256=m,anchor_sha256=initial,
            source_sha256=runtime_source_sha256(),disposable=True,plan=ExposurePlan((0,1),((2,),(2,)),m)):pass
    assert sha(c)==initial


def test_nonfinite_proposal_rejected_without_owner_write():
    W=torch.zeros((2,3));x=torch.full((2,),1e30);e=torch.full((3,),1e30)
    with pytest.raises(ValueError,match="Nonfinite"):
        guarded_step(W,x,e,.1,eos=2,target=0,history=[])
    assert torch.equal(W,torch.zeros_like(W))


def test_archived_all_actual_paired_native_owners():
    from tools.probes.cam_paired_terminal_credit_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase121_paired_terminal_credit_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((root/"cam_phase121_paired_terminal_credit_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw,portable=True)
    assert [r["seed"] for r in result]==[1613,1597,1621]
    for a,b in zip(result,saved["rows"],strict=True):
        assert a["CXX_reference"]==b["CXX_reference"] and a["training_ticks"]==b["training_ticks"]
        for m in ("projector_native",*MODES):
            x,y=a["arms"][m],b["arms"][m]
            assert x["margins"]==y["margins"] and x["held"]==y["held"] and x["status"]==y["status"]
            assert x["candidate"]==y["candidate"] and x["missing"]==y["missing"]
            p,q=x["training"],y["training"]
            assert p["projector_sha256"]==q["projector_sha256"] and q["exact_reconstruction"]
            for field in ("paired_events","historical_admitted","historical_row_checks","projected","projected_nonzero","scaled","blocked_writes"):
                assert p[field]==q[field]
            assert p["paired_gap_mean_delta"]==pytest.approx(q["paired_gap_mean_delta"],abs=2e-5)
            if m in MODES:assert p["historical_end_preserved"]==p["historical_admitted"]
            if m==MODES[1]:assert p["pair_gap_losses"]==q["pair_gap_losses"]==0
