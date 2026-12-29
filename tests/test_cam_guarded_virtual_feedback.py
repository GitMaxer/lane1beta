"""CXXIV independent combination of virtual local feedback and guarded settlement."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.research.cam_pair_feedback import GUARDED_MODE,begin,feedback,finish
from ziwago.research.cam_transactional_pair_credit import stage_event,finish_event
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.research.cam_yoked_training import ExposurePlan,yoked_training_trial,training_manifest
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.app.data import TokenizedDialogPair

@pytest.mark.parametrize("terminal_eventful",[False,True])
def test_virtual_feedback_and_guarded_forward_commit(terminal_eventful):
    W=torch.zeros(2,3);l=SimpleNamespace(w_projector=W,token_to_col={0:0,1:1,2:2})
    r0=dict(position=0,index=0,target_token_id=0);r1=dict(position=1,index=1,target_token_id=2)
    s=dict(core=SimpleNamespace(eos_token_id=2),mode=GUARDED_MODE,rows=[r0,r1])
    x=torch.tensor([1.,0.]);e=torch.tensor([.6,-.3,-.3])
    z=torch.tensor([0.,1.]);err=torch.tensor([-.2,-.2,.4])
    initial=data_sha256(W);begin(s,l,r0)
    assert torch.equal(feedback(s,l,r0,e),W@e)
    stage_event(s,l,r0,x,e,.1);finish_event(s,l,r0,{});finish(s,r0,True)
    begin(s,l,r1)
    if terminal_eventful:
        virtual=torch.outer(x,e)*.1
        assert torch.allclose(feedback(s,l,r1,err),virtual@err)
        assert data_sha256(W)==initial
        stage_event(s,l,r1,z,err,.1)
    update={};finish_event(s,l,r1,update);finish(s,r1,terminal_eventful)
    q=r1["projector_transaction"]
    assert s["feedback_pair"] is s["transaction"] is None
    assert q["indices"]==([0,1] if terminal_eventful else [0])
    assert len(q["projection_coefficients"])==(24 if terminal_eventful else 12)
    assert q["first_gap_after"]>=q["first_gap_before"]-2e-6
    assert q["write_nonzero"]
    assert data_sha256(W)!=initial
    assert q["terminal_eventful"] is terminal_eventful


def test_reject_multi_content_manifest_before_ticks(tiny):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[1,2]);m=training_manifest([p],['spiking'],1,'native')
    with pytest.raises(ValueError,match="single-content"):
        with yoked_training_trial(c,mode=GUARDED_MODE,positions=(0,1,2),training_sha256=m,anchor_sha256=initial,source_sha256=src,
            disposable=True,plan=ExposurePlan((0,1,2),((2,),(2,),(2,)),m)):
            c.train_wave_with_neuromodulator_reward([p],training_modules=['spiking'])
    assert sha(c)==initial


def test_archived_actual_guarded_virtual_feedback():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_guarded_virtual_feedback_audit import audit
    from tools.probes.cam_guarded_virtual_feedback_probe import MODES
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase124_guarded_virtual_feedback_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase124_guarded_virtual_feedback_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw,portable=True)
    assert [r["seed"] for r in result]==[1613,1663]
    for a,b in zip(result,saved["rows"],strict=True):
        assert a["training_ticks"]==b["training_ticks"]
        for mode in MODES:
            x,y=a["arms"][mode],b["arms"][mode]
            for k in ("margins","held","candidate","status","missing","answer_terminal_identities"):
                assert x[k]==y[k]
            p,q=x["training"],y["training"]
            assert p["projector_sha256"]==q["projector_sha256"] and q["exact_reconstruction"]
            assert p["feedback"]==q["feedback"]
            if mode==GUARDED_MODE:assert p["first_gap_losses"]==p["terminal_gap_losses"]==0
