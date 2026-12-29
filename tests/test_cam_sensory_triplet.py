"""Actual three-read scope, mathematical hypothesis, stale and incomplete controls."""
from itertools import product
import math,random
import pytest
import torch
from ziwago.research.cam_sensory_triplet import multi_energy_metrics,sensory_triplet_group
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from ziwago.research.cam_sensory_pair import sensory_pair_group
from tools.probes.cam_native_phase35 import build

def test_distinct_exact_three_views():
    rng=random.Random(2261);ids=list(range(7))
    for _ in range(100):
        d=[[float(rng.randrange(20)) for _ in ids] for _ in range(3)]
        mid=[math.fsum(t)/3 for t in zip(*d)]
        j=multi_energy_metrics(ids,d,mid,[2.]*len(ids),1.)["joint"]
        expected=min(math.fsum(d[k][i] for k,i in enumerate(p)) for p in product(ids,repeat=3) if len(set(p))>1)
        assert j["distinct_energy"]==expected
        assert j["same_energy"]==min(math.fsum(t) for t in zip(*d))
        assert len(set(j["distinct_ids"]))>1

def policy(kind="all_three"):
    return SensoryPolicy("triplet_admit",.5,.005,triplet_kind=kind,energy_radius=.5,energy_ratio=.65,energy_conflict=.05)

def test_actual_scope_no_early_or_extra_tick_and_distinct_conflict():
    h,x,w=build(2263,32,8);x=torch.from_numpy(x)
    with sensory_read_trial(h,policy(),disposable=True) as rows:
        t=h.tick_n
        with pytest.raises(RuntimeError):h.step(x[0],ach=.8,adenosine=0.,learn=False)
        with pytest.raises(RuntimeError):
            with sensory_pair_group(h):pass
        assert h.tick_n==t
        with sensory_triplet_group(h):
            for _ in range(2):h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert all(r["chosen_eid"] is None for r in rows)
        with sensory_triplet_group(h):
            for _ in range(3):h.step(x[1],ach=.8,adenosine=0.,learn=False)
            assert rows[-1]["chosen_eid"]==w[1]["eid"]
            with pytest.raises(RuntimeError):h.step(x[1],ach=.8,adenosine=0.,learn=False)
        with sensory_triplet_group(h):
            for j in (0,0,1):h.step(x[j],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"] is None
        assert rows[-1]["triplet"]["energy"]["all_three"]["joint"]["distinct_energy"]==0.
        assert h.tick_n==t+8

def test_invalid_third_and_stale_mutation_discard():
    h,x,w=build(2264,32,8);x=torch.from_numpy(x)
    with sensory_read_trial(h,policy("trimmed"),disposable=True) as rows:
        with sensory_triplet_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            t=h.tick_n
            with pytest.raises(ValueError):h.step(torch.zeros(32),ach=.8,adenosine=0.,learn=False)
            assert h.tick_n==t
            with pytest.raises(RuntimeError):h.step(x[0],ach=.8,adenosine=0.,learn=False)
        with sensory_triplet_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.cam_sensory_anchors[w[2]["eid"]]["input"].add_(.01)
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert all(r["chosen_eid"] is None for r in rows)
        assert rows[-1]["triplet"]["energy"] is None


def test_archived_native_triplet_evidence():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sensory_triplet_audit import audit
    from tools.probes.cam_sensory_triplet_hard_audit import audit as hard_audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    parts=sorted(root.glob("cam_phase141_sensory_triplet_2026-12-29.json.gz.part*"))
    assert [p.name[-2:] for p in parts]==["00","01","02"]
    buf=gzip.decompress(b"".join(p.read_bytes() for p in parts))
    saved=json.loads((root/"cam_phase141_sensory_triplet_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(json.loads(buf))
    for k,v in result.items():
        if k.startswith("max_independent_"):
            assert 0.<=v<1e-8 and 0.<=saved[k]<1e-8
        else:assert v==saved[k]
    buf=gzip.decompress((root/"cam_phase141_sensory_triplet_hard_2026-12-29.json.gz").read_bytes())
    hard=json.loads(buf);ref=json.loads((root/"cam_phase141_sensory_triplet_hard_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==ref["raw_sha256"]
    assert hard["policies"]=={k:v["best"] for k,v in saved["calibration"].items()}
    assert hard["dev_sha256"]=="d0446728ca88acc5ae0a35f5c8404df9d72b3e5c6c7b970c92301166e1e2d75c"
    for k,v in hard_audit(hard).items():
        if k.startswith("max_independent_"):assert 0.<=v<1e-8 and 0.<=ref[k]<1e-8
        else:assert v==ref[k]
