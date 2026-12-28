import pytest
import torch

from ziwago.research.cam_source_availability import (
    AvailabilityPolicy, availability_cue, transport_availability,
)
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy, solve


def test_signed_first_cue_geometry_and_no_rng():
    m=torch.arange(1.,65.)
    m=m/m.norm()
    before=torch.random.get_rng_state().clone()
    yes=availability_cue(m,True,AvailabilityPolicy("signed",1.))
    no=availability_cue(m,False,AvailabilityPolicy("signed",1.))
    assert torch.equal(before,torch.random.get_rng_state())
    assert torch.equal(yes,availability_cue(m,False,AvailabilityPolicy("constant",1.)))
    assert torch.equal(no,availability_cue(m,True,AvailabilityPolicy("inverted",1.)))
    assert torch.equal(m,availability_cue(m,True,AvailabilityPolicy()))
    assert availability_cue(m,True,AvailabilityPolicy("signed",0.)) is m
    assert abs(float(yes.norm())-1)<1e-6
    assert abs(float(no.norm())-1)<1e-6
    assert abs(float(yes@no))<1e-6
    assert abs(float(yes@m)-float(no@m))<1e-6
    assert transport_availability(None,m,position=0,episodic=None,provenance=None,
                                  cortical_learning=True,include_auxiliary_heads=True) is m
    with pytest.raises(ValueError):AvailabilityPolicy("signed",1.1)
    with pytest.raises(ValueError):availability_cue(m,1,AvailabilityPolicy("signed",1.))


def test_mixed_credit_repeated_refusal_and_eos():
    w=torch.zeros(5,4);x=torch.eye(5)[:4];y=torch.tensor([1,1,2,3]);t=torch.eye(5)[4:]
    with pytest.raises(ValueError):solve(w,x,y,t)
    c,r=solve(w,x,y,t,MaxMinPolicy(row_contract="mixed"))
    assert c is not None and r["status"]=="certified_feasible"
    assert torch.equal((x@c).argmax(1),y) and torch.equal(t@c,t@w)
    w2=w.clone()
    c,r=solve(w2,x[[0,0,2,3]],torch.tensor([1,2,2,3]),t,MaxMinPolicy(row_contract="mixed"))
    assert c is None and r["status"]=="certified_infeasible" and r["dual_upper"]<.15
    with pytest.raises(ValueError):MaxMinPolicy(row_contract="arbitrary")


def test_exact_scope_rejects_foreign_or_unattested_source_and_resets():
    from types import SimpleNamespace
    from ziwago.research.cam_source_availability import source_availability_trial
    from ziwago.research.cam_dht_version import _SCOPE
    from ziwago.research.cam_scope_lease import scoped_state
    dht=object()
    core=SimpleNamespace(_evaluation_depth=1,learning_enabled=False,
        life=SimpleNamespace(hippo=SimpleNamespace(episodic=SimpleNamespace(vsa_dht=dht))))
    x=torch.arange(1.,65.);x=x/x.norm()
    def transport(owner,ids,pos=0):
        return transport_availability(owner,x,position=pos,episodic=x,
            provenance={"mesh_source_episode_ids":ids},cortical_learning=False,include_auxiliary_heads=False)
    with pytest.raises(ValueError):
        with source_availability_trial(core,AvailabilityPolicy("signed",1.),disposable=True):pass
    with scoped_state(_SCOPE,{"dht":dht,"allowed":frozenset({17})}):
        with source_availability_trial(core,AvailabilityPolicy("signed",1.),disposable=True) as rows:
            assert transport(object(),[99]) is x
            assert transport(core,[17],1) is x and rows[-1]["supported"]
            with pytest.raises(RuntimeError):transport(core,[99])
            assert not torch.equal(transport(core,[17]),transport(core,[]))
            assert [r["supported"] for r in rows]==[True,True,False]
            with pytest.raises(ValueError):
                with source_availability_trial(core,AvailabilityPolicy(),disposable=True):pass
        assert transport(core,[99]) is x


def test_archived_native_availability_retention_and_negative_controls():
    import gzip, hashlib, json
    from pathlib import Path
    from tools.probes.cam_source_availability_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    def load(cohort):
        buf=gzip.decompress((base/f"cam_phase96_availability_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf)
        saved=json.loads((base/f"cam_phase96_availability_{cohort}_audit_2026-12-28.json").read_text())
        assert saved["raw_sha256"]==hashlib.sha256(buf).hexdigest()
        rows=audit(raw)
        def compare(a,b):
            assert type(a) is type(b)
            if isinstance(a,dict):
                assert a.keys()==b.keys()
                for k in a:compare(a[k],b[k])
            elif isinstance(a,list):
                assert len(a)==len(b)
                for x,y in zip(a,b,strict=True):compare(x,y)
            elif isinstance(a,float):assert a==pytest.approx(b,abs=1e-10,rel=1e-9)
            else:assert a==b
        compare(rows,saved["rows"])
        return raw,rows
    fresh,rows=load("fresh");repeat,rep=load("replication");pilot,pil=load("pilot")
    assert [f["seed"] for f in fresh["fixtures"]]==[1079,1087,1091]
    expected={(1079,"native"):"certified_feasible",(1079,"constant"):"certified_feasible",
              (1079,"signed"):"certified_feasible",(1087,"native"):"certified_infeasible",
              (1087,"constant"):"certified_feasible",(1087,"signed"):"certified_infeasible",
              (1091,"native"):None,(1091,"constant"):None,(1091,"signed"):None}
    assert {(r["seed"],r["mode"]):r["certificate"]["status"] if r["certificate"] else None for r in rows}==expected
    assert sum(r["rollouts"] for r in rows)==250
    assert all(r["certificate"] is None for r in pil)
    matched=[r for r in rows+rep if r["seed"] in (1061,1079) and r["mode"] in ("constant","signed")]
    for mode in ("constant","signed"):
        arm=[r for r in matched if r["mode"]==mode]
        assert all(r["certificate"]["writes"]==1 for r in arm)
        assert sum(r["held_post"]["known_correct"] for r in arm)==4
        assert sum(r["held_post"]["explicit_halt_eos"] for r in arm)==0
        assert sum(r["held_post"]["invalid_other_nonempty"] for r in arm)==(4 if mode=="constant" else 0)
    signed=[r for r in matched if r["mode"]=="signed"]
    assert sum(r["fit_post"]["explicit_halt_eos"] for r in signed)==4
    assert sum(r["controls"]["native_cue"]["invalid_other_nonempty"] for r in signed)==8
    assert sum(r["controls"]["inverted"]["known_correct"] for r in signed)==0
    assert all(r["controls"]["clock_hold"]["known_supported"]==0 for r in signed)
    # Native zero-gain exact feature/logit/argmax parity vs pre-hook XCV.
    old=json.loads(gzip.decompress((base/"cam_phase95_scaled_maxmin_fresh_2026-12-28.json.gz").read_bytes()))["fixtures"][0]
    oldrows={(r["key"],r["world"]):r for r in old["arms"]["ordinary"]["evaluation"]}
    native=repeat["fixtures"][0]["arms"]["native"]
    assert len(native["fit"]+native["before"])==16
    for r in native["fit"]+native["before"]:
        prior=oldrows[r["key"],r["world"]]
        assert r["free"]["decision_ids"]==prior["free"]["decision_ids"]
        assert [(o["feature_sha256"],o["logits_sha256"]) for o in r["observed"]]==[(o["feature_sha256"],o["logits_sha256"]) for o in prior["observed"]]
    # A poisoned dual simplex must not pass independent archive validation.
    fresh["fixtures"][0]["arms"]["signed"]["update"]["simplex_weights"][0]=-1.
    with pytest.raises(AssertionError):audit(fresh)
