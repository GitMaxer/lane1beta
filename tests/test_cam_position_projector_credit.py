"""Research-only position projector credit gate and archived native controls."""
import gzip,json
from pathlib import Path
import pytest
import torch

from test_trace_first_trainer import tiny
from test_nightlab_07_generation_receipts import configure,sha
from ziwago.research.cam_yoked_training import (
    ExposurePlan,training_manifest,yoked_training_trial,projector_update_if_scoped,
    PROJECTOR_MODES)
from ziwago.app.data import TokenizedDialogPair
from ziwago.organism.trainer_handoff import runtime_source_sha256

def test_unscoped_projector_hook_is_identity_noop():
    assert projector_update_if_scoped(object(),None,None,None,7,1.) is None

@pytest.mark.parametrize("mode",PROJECTOR_MODES)
def test_position_scope_requires_exact_disposable_fixed_schedule(tiny,mode):
    c=configure(tiny,True);initial=sha(c);src=runtime_source_sha256()
    p=TokenizedDialogPair('declared',[1],[2]);m=training_manifest([p],['spiking'],1,'native')
    args=dict(mode=mode,positions=(0,1),training_sha256=m,anchor_sha256=initial,source_sha256=src,disposable=True,
              plan=ExposurePlan((0,1),((2,),(2,)),m))
    for override in (dict(disposable=False),dict(plan=None),dict(anchor_sha256='0'*64),dict(source_sha256='0'*64)):
        with pytest.raises(ValueError):
            with yoked_training_trial(c,**(args|override)):pass
        assert sha(c)==initial
    with pytest.raises(ValueError,match="manifest"):
        with yoked_training_trial(c,**args):
            c.train_wave_with_neuromodulator_reward([TokenizedDialogPair('changed',[1],[2])],training_modules=['spiking'])
    assert sha(c)==initial

@pytest.mark.parametrize("attr,value", [("projector_optimizer","rmsprop"),("projector_weight_decay",.1),("projector_updates_enabled",False)])
def test_position_scope_rejects_non_native_projector_before_ticks(tiny,attr,value):
    c=configure(tiny,True);setattr(c.spiking_language_loop,attr,value)
    anchor=sha(c);p=TokenizedDialogPair('declared',[1],[2]);m=training_manifest([p],['spiking'],1,'native')
    with pytest.raises(ValueError,match="unstacked native SGD"):
        with yoked_training_trial(c,mode='projector_half_eos',positions=(0,1),training_sha256=m,anchor_sha256=anchor,
            source_sha256=runtime_source_sha256(),disposable=True,plan=ExposurePlan((0,1),((2,),(2,)),m)):pass
    assert sha(c)==anchor


def test_archived_position_credit_actual_matched_native_owners():
    import hashlib
    from tools.probes.cam_position_projector_credit_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase120_position_projector_credit_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((root/"cam_phase120_position_projector_credit_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw,portable=True)
    assert [r["seed"] for r in result]==[1597,1601,1613]
    for a,b in zip(result,saved["rows"],strict=True):
        assert a["prior_reference"]==b["prior_reference"] and a["training_ticks"]==b["training_ticks"]
        for m in PROJECTOR_MODES:
            x,y=a["arms"][m],b["arms"][m]
            assert x["margins"]==y["margins"] and x["held"]==y["held"] and x["status"]==y["status"]
            assert x["candidate"]==y["candidate"] and x["natural_guards"]==y["natural_guards"]
            assert x["training"]["projector_sha256"]==y["training"]["projector_sha256"]
            assert x["training"]["norms"]==y["training"]["norms"] and y["training"]["exact_reconstruction"]
