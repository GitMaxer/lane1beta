"""Independent native radial novelty controls."""
import pytest
import torch
from ziwago.research.cam_sensory_geometry import geometry_metrics
from ziwago.research.cam_sensory_radial import radial_metrics,radial_choose
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from tools.probes.cam_native_phase35 import build,read


def test_radial_rejection_distinct_from_angular_margin():
    ranks=[(0,.8),(1,.7),(2,.6),(3,.5)];d={1:.2,2:.3,3:.4}
    g=geometry_metrics(ranks,d);r=radial_metrics(ranks,d,g)
    assert r["nearest"]==pytest.approx(1.) and r["third"]==pytest.approx(.5)
    assert r["query_second"]==pytest.approx(2/3)
    p=SensoryPolicy("radial_admit",.5,.005,geometry_threshold=.4,radial_kind="nearest",radial_limit=.8)
    assert radial_choose(ranks,g,r,p) is None
    p=SensoryPolicy("radial_admit",.5,.005,geometry_threshold=.4,radial_kind="third",radial_limit=.8)
    assert radial_choose(ranks,g,r,p)==0
    assert not radial_metrics(ranks[:2],d,g)["valid"]
    with pytest.raises(ValueError):SensoryPolicy("radial_admit",radial_kind="broken")


def test_actual_native_radial_observer_admit_and_stale():
    h,x,w=build(2087,32,8)
    a=read(h,x[:4],SensoryPolicy("radial_observe",.75,.2))
    b=read(h,x[:4],SensoryPolicy("radial_admit",.5,.005,geometry_threshold=.9,radial_limit=.1))
    for j,(r,s) in enumerate(zip(a["rows"],b["rows"],strict=True)):
        assert r["chosen_eid"] is None and r["source"]=="native"
        assert r["radial"]["nearest"]==pytest.approx(0.,abs=1e-12)
        assert s["chosen_eid"]==w[j]["eid"] and s["source"]=="attested_sensory_episode"
        assert s["radial"]==r["radial"]
    with sensory_read_trial(h,SensoryPolicy("radial_admit",.5,.005,geometry_threshold=.1),disposable=True) as rows:
        h.cam_sensory_anchors[w[1]["eid"]]["input"].add_(.01)
        h.step(torch.from_numpy(x[0]),ach=.8,adenosine=0.,learn=False)
    assert rows[-1]["chosen_eid"] is None and not rows[-1]["radial"]["valid"]


def test_archived_native_radial_evidence():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sensory_radial_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((root/"cam_phase135_sensory_radial_2026-12-29.json.gz").read_bytes())
    saved=json.loads((root/"cam_phase135_sensory_radial_audit_2026-12-29.json").read_text())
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
