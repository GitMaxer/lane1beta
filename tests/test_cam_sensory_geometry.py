"""Source-relative confidence, actual native source receipts and stale scope."""
import math
import pytest
import torch
from ziwago.research.cam_sensory_geometry import geometry_metrics,geometry_choose
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from tools.probes.cam_native_phase35 import build,read
from tools.probes.cam_sensory_geometry_probe import controls


def test_all_rivals_not_only_runnerup():
    ranks=[(0,.9),(1,.8),(2,.75)]
    m=geometry_metrics(ranks,{1:.1,2:1.})
    assert m["valid"] and m["relative_rival"]==m["bisector_rival"]==2
    assert m["relative"]==pytest.approx(.15)
    assert m["bisector"]==pytest.approx(.15/math.sqrt(2))
    assert geometry_choose(ranks,m,SensoryPolicy("geometry_admit",.7,.05,geometry_threshold=.2)) is None
    assert geometry_choose(ranks,m,SensoryPolicy("geometry_admit",.7,.05,geometry_threshold=.1))==0
    assert not geometry_metrics(ranks,{1:1e-10,2:1.})["valid"]
    assert not geometry_metrics([(0,.8),(1,.8)],{1:.2})["valid"]
    with pytest.raises(ValueError):SensoryPolicy("geometry_admit",.5,0.)
    with pytest.raises(ValueError):SensoryPolicy("geometry_admit",geometry_kind="unknown")


def test_actual_native_geometry_and_observer():
    h,x,w=build(2017,32,8)
    a=read(h,x[:4],SensoryPolicy("geometry_observe",.75,.2,fallback="native"))
    b=read(h,x[:4],SensoryPolicy("geometry_admit",.5,.005,geometry_threshold=.9))
    for j,(r,s) in enumerate(zip(a["rows"],b["rows"],strict=True)):
        assert r["chosen_eid"] is None and r["source"]=="native"
        assert r["geometry"]["relative"]==pytest.approx(1.,abs=1e-12)
        assert s["chosen_eid"]==w[j]["eid"] and s["source"]=="attested_sensory_episode"
        assert s["geometry"]==r["geometry"]


def test_stale_rival_abstains_and_duplicate_actual_writes():
    h,x,w=build(2027,32,8)
    with sensory_read_trial(h,SensoryPolicy("geometry_admit",.5,.005,geometry_threshold=.1),disposable=True) as rows:
        h.cam_sensory_anchors[w[1]["eid"]]["input"].mul_(2.)
        h.step(torch.from_numpy(x[0]),ach=.8,adenosine=0.,learn=False)
    assert rows[-1]["chosen_eid"] is None and rows[-1]["geometry"]["reason"]=="stale_geometry_scope"
    c=controls()
    assert len(c["writes"])==8 and len(c["arms"])==2


def test_archived_native_geometry_evidence():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sensory_geometry_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase134_sensory_geometry_2026-12-29.json.gz").read_bytes())
    saved=json.loads((root/"cam_phase134_sensory_geometry_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(json.loads(buf))
    for k,v in result.items():
        # Independent NumPy/BLAS roundoff is a diagnostic magnitude,
        # not a historical bitwise witness. Exact decisions, counts and
        # archives remain required; independently computed residuals
        # must retain a strict numerical accuracy bound on every host.
        if k.startswith("max_independent_"):
            assert 0.<=v<1e-10 and 0.<=saved[k]<1e-10
        else:assert v==saved[k]
