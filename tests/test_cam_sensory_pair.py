"""Actual two physical views, explicit boundaries, stale and incomplete controls."""
import torch
import pytest
from ziwago.research.cam_sensory_pair import aggregate_ranks,sensory_pair_group
from ziwago.research.cam_sensory_anchor import SensoryPolicy,sensory_read_trial
from tools.probes.cam_native_phase35 import build

def policy(**kw):
    return SensoryPolicy("pair_admit",.5,.005,geometry_kind="bisector",geometry_threshold=0.,
                         radial_kind="query_second",radial_limit=.8,**kw)

def test_pair_average_can_change_winner():
    a=[(1,.8),(0,.7),(2,.4),(3,.1)];b=[(0,.95),(1,.6),(2,.3),(3,.2)]
    pooled=aggregate_ranks(a,b)
    assert pooled[0][0]==0 and pooled[0][1]==pytest.approx(.825)
    assert aggregate_ranks(a,b[:-1])==[]
    with pytest.raises(ValueError):SensoryPolicy("pair_admit",pair_kind="wrong")

def test_actual_pair_boundaries_and_no_early_admission():
    h,x,w=build(2197,32,8);x=torch.from_numpy(x)
    with sensory_read_trial(h,policy(pair_kind="mean"),disposable=True) as rows:
        t=h.tick_n
        with pytest.raises(RuntimeError,match="physical pair"):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert h.tick_n==t
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"] is None and rows[-1]["pair"] is None # unavailable second
        with sensory_pair_group(h):
            h.step(x[1],ach=.8,adenosine=0.,learn=False)
            assert rows[-1]["chosen_eid"] is None and rows[-1]["pair"] is None
            h.step(x[1],ach=.8,adenosine=0.,learn=False)
            assert rows[-1]["chosen_eid"]==w[1]["eid"] and rows[-1]["pair"]["first_tick"]==t+2
            with pytest.raises(RuntimeError,match="physical pair"):
                h.step(x[1],ach=.8,adenosine=0.,learn=False)
    assert h.tick_n==t+3 and len(rows)==3

def test_conflict_consensus_and_stale_group():
    h,x,w=build(2203,32,8);x=torch.from_numpy(x)
    with sensory_read_trial(h,policy(pair_kind="consensus"),disposable=True) as rows:
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.step(x[1],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"] is None and not rows[-1]["pair"]["same_top"]
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            h.cam_sensory_anchors[w[2]["eid"]]["input"].add_(.01)
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
        assert rows[-1]["chosen_eid"] is None and not rows[-1]["pair"]["valid"]

def test_invalid_second_discarded_not_reused():
    h,x,w=build(2207,32,8);x=torch.from_numpy(x)
    with sensory_read_trial(h,policy(),disposable=True) as rows:
        with sensory_pair_group(h):
            h.step(x[0],ach=.8,adenosine=0.,learn=False)
            t=h.tick_n
            with pytest.raises(ValueError):h.step(torch.zeros(32),ach=.8,adenosine=0.,learn=False)
            assert h.tick_n==t
            with pytest.raises(RuntimeError):h.step(x[0],ach=.8,adenosine=0.,learn=False)
        with sensory_pair_group(h):h.step(x[1],ach=.8,adenosine=0.,learn=False)
    assert len(rows)==2 and all(r["chosen_eid"] is None and r["pair"] is None for r in rows)


def test_archived_actual_pair_replay():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sensory_pair_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs/archive"
    parts=sorted(root.glob("cam_phase139_sensory_pair_2026-12-29.json.gz.part*"))
    assert [p.name[-2:] for p in parts]==["00","01","02"]
    buf=gzip.decompress(b"".join(p.read_bytes() for p in parts))
    saved=json.loads((root/"cam_phase139_sensory_pair_audit_2026-12-29.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(json.loads(buf))
    for k,v in result.items():
        if k.startswith("max_independent_"):
            assert 0.<=v<1e-10 and 0.<=saved[k]<1e-10
        else:assert v==saved[k]
