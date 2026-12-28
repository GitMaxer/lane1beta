import pytest
import torch

from ziwago.research.cam_epistemic_state import classify_state,epistemic_cue,STATES,PERMUTED
from ziwago.research.cam_source_availability import availability_cue,AvailabilityPolicy
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,solve


def test_scope_and_physical_attempt_distinct_from_support():
    assert classify_state("known",True,True,6,5)=="supported"
    assert classify_state("known",True,False,6,6)=="pending"
    assert classify_state("known",True,False,6,5)=="searched_miss"
    assert classify_state("conflict",False,False,6,5)=="conflict"
    assert classify_state("unknown",False,False,6,5)=="unknown"
    assert classify_state("known_not_resident",False,False,6,6)=="not_resident"
    for args in (("unknown",False,True,6,6),("known",False,False,6,5),("known",True,False,2,3),("known",True,False,False,0)):
        with pytest.raises(ValueError):classify_state(*args)


def test_same_angle_factor_and_permutation_no_rng_or_answer_embeddings():
    x=torch.arange(1.,65.);x=x/x.norm()
    rng=torch.random.get_rng_state().clone()
    outputs={k:epistemic_cue(x,k,1.) for k in STATES}
    assert torch.equal(rng,torch.random.get_rng_state())
    assert len({tuple(v.tolist()) for v in outputs.values()})==len(STATES)
    for k,v in outputs.items():
        assert abs(float(v.norm())-1)<1e-6 and abs(float(x@v)-2**-.5)<1e-6
        assert torch.equal(epistemic_cue(x,k,1.,permuted=True),outputs[PERMUTED[k]])
        assert epistemic_cue(x,k,0.) is x
    assert torch.allclose(outputs["supported"],availability_cue(x,True,AvailabilityPolicy("signed",1.)),atol=1e-7,rtol=0.)
    assert float(outputs["conflict"]@outputs["unknown"])>float(outputs["conflict"]@outputs["pending"])
    assert float(outputs["pending"]@outputs["searched_miss"])>float(outputs["pending"]@outputs["unknown"])
    with pytest.raises(ValueError):epistemic_cue(x,"answer",1.)


def test_diverse_row_contract_is_explicit_bounded_and_preserves_known_terminal():
    torch.manual_seed(101)
    W=torch.zeros((33,32))
    X=torch.eye(33)[:32].clone()
    Y=torch.tensor([i%4 for i in range(32)])
    T=torch.eye(33)[32:].clone()
    with pytest.raises(ValueError):solve(W,X,Y,T,MaxMinPolicy(row_contract="mixed"))
    # 32*31 = 992 constraints; radius 2 is sufficient for .15 on this
    # mathematical reference only, not a native quality claim.
    candidate,r=solve(W,X,Y,T,MaxMinPolicy(row_contract="diverse"))
    assert candidate is not None and r["status"]=="certified_feasible"
    assert torch.equal((X@candidate).argmax(1),Y)
    assert torch.equal(T@candidate,T@W)


def test_native_archive_multistate_geometry_and_recovery():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_epistemic_transfer_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((base/"cam_phase97_epistemic_fresh_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((base/"cam_phase97_epistemic_fresh_audit_2026-12-28.json").read_text())
    assert saved["raw_sha256"]==hashlib.sha256(buf).hexdigest()
    rows=audit(raw)
    assert len(rows)==9 and all(r["certificate"]["status"]=="certified_infeasible" for r in rows)
    assert sum(r["rollouts"] for r in rows)==306
    for r in rows:
        prior=next(p for p in saved["rows"] if (p["seed"],p["mode"])==(r["seed"],r["mode"]))
        assert r["certificate"]["upper"]==pytest.approx(prior["certificate"]["upper"],abs=1e-8)
        assert r["held_pre"]==prior["held_pre"] and r["recovery"]==prior["recovery"]
    states=[x for r in rows for x in r["recovery"]]
    known_miss=[x for x in states if x["states"]==["searched_miss","supported"]]
    assert len(known_miss)==3 and all(x["known"] and not any(x["exact"]) for x in known_miss)
    assert sum(x["states"]==["unknown","unknown"] for x in states)==6
    envelope=json.loads((base/"cam_phase97_epistemic_fresh_envelope_2026-12-28.json").read_text())
    assert envelope["raw_sha256"]==saved["raw_sha256"]
    assert all(len(r["exact_conflicting_rows"])==(0 if r["mode"]=="epistemic" else 10) for r in envelope["rows"])
    assert all(r["subsets"]["known_only"]["upper"]>.15 for r in envelope["rows"])
    coreset=json.loads((base/"cam_phase97_epistemic_fresh_coreset_2026-12-28.json").read_text())
    assert coreset["raw_sha256"]==saved["raw_sha256"]
    assert len(coreset["rows"])==3 and all(len(r["candidates"])==6 and all(c["status"]=="certified_infeasible" for c in r["candidates"]) for r in coreset["rows"])
    raw["fixtures"][0]["arms"]["epistemic"]["update"]["simplex_weights"][0]=-1.
    with pytest.raises(AssertionError):audit(raw)


def test_regular_simplex_preserves_support_and_factor_identity():
    from ziwago.research.cam_epistemic_state import SIMPLEX_CODES
    x=torch.arange(1.,65.);x=x/x.norm()
    assert torch.equal(epistemic_cue(x,"supported",1.),epistemic_cue(x,"supported",1.,geometry="simplex"))
    out={k:epistemic_cue(x,k,1.,geometry="simplex") for k in STATES}
    assert len({tuple(v.tolist()) for v in out.values()})==len(STATES)
    for k,v in out.items():
        assert abs(float(x@v)-2**-.5)<1e-6
        assert torch.equal(epistemic_cue(x,k,1.,geometry="simplex",permuted=True),out[PERMUTED[k]])
    # Three task-family axis prototypes are equiangular in the codebook.
    coords=torch.tensor([SIMPLEX_CODES[k][:2] for k in ("supported","conflict","pending")])
    assert torch.allclose(coords@coords.T,torch.eye(3)*1.5-.5,atol=1e-6)


def test_archived_simplex_no_write_and_training_only_coresets():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_epistemic_transfer_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((base/"cam_phase97_epistemic_simplex_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);checksum=hashlib.sha256(buf).hexdigest()
    rows=audit(raw)
    assert [r["seed"] for r in rows]==[1103,1123,1139]
    assert sum(r["rollouts"] for r in rows)==119
    assert all(r["certificate"]["status"]=="certified_infeasible" and r["certificate"]["writes"]==0 for r in rows)
    prior=json.loads((base/"cam_phase97_epistemic_simplex_audit_2026-12-28.json").read_text())
    assert prior["raw_sha256"]==checksum
    assert all(r["certificate"]["upper"]==pytest.approx(p["certificate"]["upper"],abs=1e-8) for r,p in zip(rows,prior["rows"],strict=True))
    for suffix in ("envelope","coreset"):
        a=json.loads((base/f"cam_phase97_epistemic_simplex_{suffix}_2026-12-28.json").read_text())
        assert a["raw_sha256"]==checksum
        if suffix=="coreset":assert all(all(x["status"]=="certified_infeasible" for x in r["candidates"]) for r in a["rows"])


def test_yoked_native_second_recovery_is_a_physical_not_output_claim():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_epistemic_yoked_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((base/"cam_phase97_yoked_recovery_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((base/"cam_phase97_yoked_recovery_audit_2026-12-28.json").read_text())
    assert saved["raw_sha256"]==hashlib.sha256(buf).hexdigest()
    rows=audit(raw)
    assert rows==saved["rows"]
    known=[p for r in rows for p in r["pairs"] if p["known"] and "expand" in p["stages"]]
    invalid=[p for r in rows for p in r["pairs"] if not p["known"]]
    assert len(known)==5 and len(invalid)==8
    assert all(not p["stages"]["native"]["supported"] and p["stages"]["expand"]["supported"] for p in known)
    assert all(not p["stages"]["expand"]["completed_correct"] for p in known)
    assert all(not s["supported"] for p in invalid for s in p["stages"].values())


def test_detached_guard_witness_keeps_required_eos_margin_but_never_installs():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_epistemic_terminal_guard_envelope import envelope
    W=torch.zeros((3,3));W[2,2]=2.;X=torch.eye(3)[:2].clone();Y=torch.tensor([0,1]);T=torch.eye(3)[2:].clone()
    before=W.clone();r=envelope(W,X,Y,T,2,.75,1.)
    assert r["status"]=="feasible_witness_no_install" and r["fit_margin"]>=.15 and r["terminal_min_margin"]>=1.5
    assert r["terminal_drift"]<=1 and r["norm"]<=2 and torch.equal(W,before)
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    entries=[]
    for cohort in ("pilot","fresh","simplex"):
        buf=gzip.decompress((base/f"cam_phase97_epistemic_{cohort}_2026-12-28.json.gz").read_bytes())
        a=json.loads((base/f"cam_phase97_epistemic_{cohort}_terminal_guard_2026-12-28.json").read_text())
        assert a["raw_sha256"]==hashlib.sha256(buf).hexdigest()
        entries.extend(a["rows"])
    assert len(entries)==7 and all(not r["installed"] for r in entries)
    strict=[g for r in entries for g in r["guards"] if g["alpha"]==.5 and g["drift_cap"]==1.5]
    assert len(strict)==7 and all(g["status"]=="feasible_witness_no_install" and g["fit_margin"]>=.15 and g["terminal_margin_slack"]>=0 and g["terminal_drift"]<=1.5 and g["norm"]<=2 for g in strict)
    assert sum(g["status"]=="feasible_witness_no_install" for r in entries for g in r["guards"] if g["alpha"]==.75 and g["drift_cap"] is None)==4
