"""Exact same/distinct source hypothesis and actual raw paired energy."""
import random
import pytest
import torch
from ziwago.research.cam_sensory_pair_energy import energy_metrics,choose_energy
from ziwago.research.cam_sensory_pair import sensory_pair_group
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from tools.probes.cam_native_phase35 import build

def test_distinct_hypothesis_exact_top_two():
    rng=random.Random(2227)
    for _ in range(100):
        ids=list(range(8));d1=[rng.randrange(10) for _ in ids];d2=[rng.randrange(10) for _ in ids]
        mid=[(a+b)*.5 for a,b in zip(d1,d2)]
        e=energy_metrics(ids,d1,d2,mid,[2.]*8,0.)
        direct=min((d1[i]+d2[j],i,j) for i in ids for j in ids if i!=j)
        assert e["joint"]["distinct_energy"]==direct[0]
        ai,bi=e["joint"]["distinct_ids"];assert ai!=bi and d1[ai]+d2[bi]==direct[0]
        assert e["joint"]["same_energy"]==min(a+b for a,b in zip(d1,d2))

def test_noise_repeat_fails_unless_exact_match():
    a=energy_metrics((0,1,2),(1.,4.,5.),(1.,4.,5.),(1.,4.,5.),(2.,2.,2.),0.)
    assert a["joint"]["valid"] and not a["joint"]["noise_valid"]
    p=SensoryPolicy("pair_energy_admit",.5,.005,energy_kind="joint_noise",energy_radius=2.,energy_ratio=.8,energy_conflict=-1.)
    assert choose_energy(dict(energy=a),p) is None
    b=energy_metrics((0,1,2),(0.,4.,5.),(0.,4.,5.),(0.,4.,5.),(2.,2.,2.),0.)
    assert b["joint"]["noise_valid"] and b["joint"]["noise_ratio"]==0.
    assert choose_energy(dict(energy=b),p)==0

def test_actual_pair_energy_and_conflict_guard():
    h,x,w=build(2257,32,8);x=torch.from_numpy(x)
    p=SensoryPolicy("pair_energy_admit",.5,.005,energy_kind="joint_radius",energy_radius=.5,energy_ratio=.65,energy_conflict=.05)
    with sensory_read_trial(h,p,disposable=True) as rows:
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            assert rows[-1]["chosen_eid"] is None
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"]==w[0]["eid"]
        assert rows[-1]["pair"]["energy"]["joint"]["same_energy"]==0.
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.step(x[1],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"] is None and rows[-1]["pair"]["energy"]["joint"]["distinct_energy"]==0.
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.cam_sensory_anchors[w[2]["eid"]]["input"].add_(.01)
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"] is None and rows[-1]["pair"]["energy"] is None


def test_archived_native_pair_energy_evidence():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sensory_pair_energy_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    parts=sorted(root.glob("cam_phase140_sensory_pair_energy_2026-12-29.json.gz.part*"))
    assert [p.name[-2:] for p in parts]==["00","01","02","03","04"]
    buf=gzip.decompress(b"".join(p.read_bytes() for p in parts))
    saved=json.loads((root/"cam_phase140_sensory_pair_energy_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(json.loads(buf))
    for k,v in result.items():
        if k.startswith("max_independent_"):
            bound=1e-8 if k=="max_independent_energy_error" else 1e-10
            assert 0.<=v<bound and 0.<=saved[k]<bound
        else:assert v==saved[k]
