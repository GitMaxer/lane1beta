"""CXXIII: exact paired feedback selection and natural silent terminal."""
from types import SimpleNamespace
import pytest
import torch

from ziwago.research.cam_pair_feedback import begin,feedback,finish,MODES
from ziwago.research.cam_yoked_training import local_feedback_if_scoped,ExposurePlan,yoked_training_trial,training_manifest
from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
from ziwago.app.data import TokenizedDialogPair
from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha

@pytest.mark.parametrize("mode",MODES)
@pytest.mark.parametrize("eventful",[True,False])
def test_pair_feedback_selects_only_transport(mode,eventful):
    W=torch.tensor([[.1,.2,.3],[.4,.5,.6]])
    l=SimpleNamespace(w_projector=W)
    start=W.clone();initial=data_sha256(W)
    r0={"position":0,"index":0};r1={"position":1,"index":1}
    s=dict(rows=[r0,r1],mode=mode)
    e0=torch.tensor([.6,-.2,-.4]);e1=torch.tensor([-.2,-.3,.5]);x0=torch.tensor([.8,-.4])
    begin(s,l,r0)
    if eventful:
        assert torch.equal(feedback(s,l,r0,e0),start@e0)
        if mode==MODES[0]:W.add_(torch.outer(x0,e0),alpha=.1)
        else:r0["projector_credit"]=dict(feature=x0.tolist(),error=e0.tolist(),requested_gain=.1,
            before_sha256=initial,after_sha256=initial)
    finish(s,r0,eventful)
    begin(s,l,r1)
    before=W.clone();target=start.clone()
    if eventful and mode==MODES[1]:target.add_(torch.outer(x0,e0),alpha=.1)
    expected=target@e1
    assert torch.equal(feedback(s,l,r1,e1),expected)
    assert torch.equal(W,before)
    assert r1["local_feedback"]["feedback_sha256"]==data_sha256(target)
    assert r1["local_feedback"]["forward_sha256"]==data_sha256(before)
    assert (r1["local_feedback"]["delta_norm"]>0)==eventful
    finish(s,r1,True);assert s["feedback_pair"] is None
    with pytest.raises(RuntimeError):begin(s,l,r1)


def test_native_default_scope_is_noop():
    assert local_feedback_if_scoped(None,None,None,None) is None


@pytest.mark.parametrize("mode",MODES)
def test_reject_multi_content_manifest_before_ticks(tiny,mode):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[1,2]);m=training_manifest([p],['spiking'],1,'native')
    with pytest.raises(ValueError,match="single-content"):
        with yoked_training_trial(c,mode=mode,positions=(0,1,2),training_sha256=m,anchor_sha256=initial,source_sha256=src,
            disposable=True,plan=ExposurePlan((0,1,2),((2,),(2,),(2,)),m)):
            c.train_wave_with_neuromodulator_reward([p],training_modules=['spiking'])
    assert sha(c)==initial


def test_archived_actual_factorial_feedback():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_pair_feedback_audit import audit
    from tools.probes.cam_pair_feedback_probe import MODES as ALL
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase123_pair_feedback_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase123_pair_feedback_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw,portable=True)
    assert [r["seed"] for r in result]==[1613,1637,1657]
    for a,b in zip(result,saved["rows"],strict=True):
        assert a["training_ticks"]==b["training_ticks"]
        for mode in ALL:
            x,y=a["arms"][mode],b["arms"][mode]
            for k in ("margins","held","candidate","status","missing"):
                assert x[k]==y[k]
            p,q=x["training"],y["training"]
            assert p["projector_sha256"]==q["projector_sha256"] and q["exact_reconstruction"]
            assert p["feedback"]==q["feedback"]
