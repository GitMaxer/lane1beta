"""Exact target-blind native modality fusion and fail-closed ambiguity."""
import pytest
import torch
from ziwago.research.cam_sensory_modal_fusion import rank_modal,_support,RAW_ONLY
from ziwago.research.cam_sensory_anchor import SensoryPolicy,select_ranked
from tools.probes.cam_native_phase35 import build,read


def test_convex_modal_rank_and_tie():
    rows=[(0,(.8,.9,.8,.8)),(1,(.8,-1.,-.9,-.9))]
    assert select_ranked(rank_modal(rows,RAW_ONLY),SensoryPolicy("modal_fusion",.75,0.)) is None
    p=SensoryPolicy("modal_fusion",.75,.1,modal_weights=(.8,.2,0.,0.))
    assert select_ranked(rank_modal(rows,p.modal_weights),p)==0
    with pytest.raises(ValueError):SensoryPolicy("modal_fusion",modal_weights=(.3,.7,0.,0.))
    assert _support(torch.zeros(2),torch.zeros(2))==-1.


def test_actual_raw_modal_equivalence_and_native_observe():
    h,x,w=build(1919,32,8)
    q=x[:4]
    a=read(h,q,SensoryPolicy("raw_scan_only",.75,.2))
    b=read(h,q,SensoryPolicy("modal_fusion",.75,.2))
    c=read(h,q,SensoryPolicy("modal_observe",.75,.2,fallback="native"))
    for x,y,z in zip(a["rows"],b["rows"],c["rows"],strict=True):
        assert x["chosen_eid"]==y["chosen_eid"]
        assert x["actual_output_sha256"]==y["actual_output_sha256"] and x["mismatch"]==y["mismatch"]
        assert x["ranks"]["raw_scan_only"]==y["ranks"]["modal_fusion"]
        assert z["chosen_eid"] is None and z["source"]=="native"
        assert len(y["modalities"])==8 and y["modal_witness"]


def test_archived_native_modal_evidence_and_dev_selection():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sensory_modal_fusion_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase133_sensory_modal_fusion_2026-12-29.json.gz").read_bytes())
    raw=json.loads(buf)
    saved=json.loads((root/"cam_phase133_sensory_modal_fusion_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw)
    for k in ("calibration","summary","training_writes","dev_read_ticks","held_read_ticks"):
        assert result[k]==saved[k]
    assert result["max_independent_modal_error"]<2e-6


def test_float_sum_boundary_portable_without_threshold_relaxation():
    from fractions import Fraction
    import math
    weights=(.7,.1,.1,.1)
    legacy=0.
    for w in weights:legacy+=w
    assert legacy<1.
    expected=float(sum((Fraction.from_float(w) for w in weights),Fraction(0)))
    assert expected==math.fsum(weights)==1.
    ranks=rank_modal([(0,(1.,1.,1.,1.)),(1,(.5,.5,.5,.5))],weights)
    assert ranks==[(0,1.),(1,.5)]
    assert select_ranked(ranks,SensoryPolicy("modal_fusion",1.,.2,modal_weights=weights))==0
    assert select_ranked([(0,legacy),(1,.5)],SensoryPolicy("modal_fusion",1.,.2,modal_weights=weights)) is None
