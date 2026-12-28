"""Detached composition and atomic rollback tests, not physical evidence."""
import pytest,torch
from unittest.mock import patch
from ziwago.research.cam_source_availability import AvailabilityPolicy,source_residual_cue,source_epistemic_simplex_cue,availability_cue
from ziwago.research.cam_epistemic_state import epistemic_cue
from tools.probes.cam_orthogonal_epistemic_probe import FACTORIAL_MODES

def test_tangent_source_exact_composition_and_no_rng():
    m=torch.linspace(-1,1,64);e=torch.linspace(0,3,64)
    prior=torch.get_rng_state().clone()
    p,r=source_residual_cue(m,e,1.);want=epistemic_cue(p,"supported",1.,geometry="simplex")
    got,s=source_epistemic_simplex_cue(m,e,"supported",1.)
    assert s==dict(tangent_status="tangent",**r) and r["source_residual_status"]=="applied"
    assert torch.equal(got,want) and torch.equal(prior,torch.get_rng_state())
    assert r["source_residual_gain"]==.5
    assert tuple(FACTORIAL_MODES)==("epistemic_simplex","epistemic_simplex_source","epistemic_split","epistemic_split_source")
    policy=AvailabilityPolicy("epistemic_simplex_source",1.)
    with pytest.raises(ValueError):availability_cue(m,True,policy)

def test_tangent_source_fallback_atomic():
    m=torch.linspace(-1,1,64);e=torch.linspace(0,3,64)
    with patch("ziwago.research.cam_epistemic_state.epistemic_cue",side_effect=lambda x,*a,**kw:x):
        got,r=source_epistemic_simplex_cue(m,e,"supported",1.)
    assert got is m and r["tangent_status"]=="native_fallback" and r["source_residual_status"]=="reverted_tangent_fallback"
    z,r=source_epistemic_simplex_cue(m,e,"supported",0.)
    assert z is m and r["tangent_status"]=="native_fallback" and r["source_residual_status"]=="degenerate"
    z,r=source_epistemic_simplex_cue(m,m,"supported",1.)
    assert r["source_residual_status"]=="degenerate"
    assert torch.equal(z,epistemic_cue(m,"supported",1.,geometry="simplex"))

def test_paired_contrast_preserves_discordant_directions():
    from tools.probes.cam_source_factorial_audit import contrasts
    rows=[[False,True,False,True],[True,False,True,True]]
    r=contrasts(rows)
    assert r["cells"]==[1,1,1,2]
    assert r["effects"]["source_tangent"]==dict(wins=1,losses=1,net=0)
    assert r["effects"]["source_split"]==dict(wins=1,losses=0,net=1)
    assert r["interaction"]==1
    with pytest.raises(ValueError):contrasts([[True,False,True,1]])

def test_preregistered_alternative_labels_are_disjoint():
    from tools.probes.cam_native_phase66 import build_scaled
    from tools.probes.cam_epistemic_transfer_probe import fixture
    c,_=build_scaled(1463)
    a=fixture(c,1463);b=fixture(c,1463,variant="alternate_labels")
    assert len(a[1])==len(b[1])==24
    assert {d.value for d in a[2]}.isdisjoint({d.value for d in b[2]})
    assert all(len(p.response_ids)==1 and p.response_ids[0] not in c.encode_text(b[4][i]["query"]) for i,p in enumerate(b[1]))
    with pytest.raises(ValueError):fixture(c,1463,variant="held_selected")

def test_independent_residual_witness_rejects_tampering():
    from tools.probes.cam_source_factorial_audit import residual_witness
    m=torch.linspace(-1,1,64);e=torch.linspace(0,3,64)
    _,r=source_residual_cue(m,e,1.)
    assert residual_witness(r)
    with pytest.raises(AssertionError):residual_witness(dict(r,source_alignment_after=r["source_alignment_after"]+.05))
    assert not residual_witness(dict(source_residual_status="degenerate"))

def test_actual_native_factorial_archive_and_paired_conclusions():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_source_factorial_audit import audit,MODES
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for cohort in ("repeat","fresh","alternate"):
        buf=gzip.decompress((base/f"cam_phase114_factorial_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase114_factorial_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        result=json.loads(json.dumps(audit(raw)));cohorts[cohort]=result
        for a,b in zip(result,saved["rows"],strict=True):
            for k in ("seed","fixture_variant","paired","gating"):assert a[k]==b[k]
            for m in MODES:
                assert a["arms"][m]["arms"]==b["arms"][m]["arms"]
                ca,cb=a["arms"][m]["certificate"],b["arms"][m]["certificate"]
                if ca is None:assert cb is None
                else:assert ca["status"]==cb["status"] and ca["writes"]==cb["writes"]
                assert a["carrier"][m]["source_residual_applied"]==b["carrier"][m]["source_residual_applied"]
                assert a["carrier"][m]["train_feature_geometry"]["class_gap"]==pytest.approx(b["carrier"][m]["train_feature_geometry"]["class_gap"],abs=1e-8)
                da,db=a["infeasible_diagnostics"][m],b["infeasible_diagnostics"][m]
                if da is None:assert db is None
                else:
                    assert da["dual_upper"]<0 and da["dual_upper"]==db["dual_upper"]
                    assert da["dual_mass"]==db["dual_mass"]
                    for x,y in zip(da["train_pairs"],db["train_pairs"],strict=True):
                        assert x["key"]==y["key"] and x["labels"]==y["labels"]
                        assert x["radius_necessary"]==pytest.approx(y["radius_necessary"],abs=1e-8)
    rows=cohorts["repeat"]+cohorts["fresh"]+cohorts["alternate"]
    def cells(group,key):return [sum(r["paired"]["learned_phase_aligned"][key]["cells"][i] for r in group) for i in range(4)]
    assert [r["seed"] for r in rows]==[1283,1381,1433,1447,1451,1463,1471]
    assert cells(rows,"known")==[17,26,22,26]
    assert cells(rows,"invalid")==[21,24,24,26]
    assert cells(rows[2:],"known")==[17,20,17,20]
    assert cells(cohorts["alternate"],"known")==[6,6,6,6]
    assert sum(r["gating"]["numerical_witnesses"] for r in rows)==392
    assert sum(r["gating"]["unsupported_first"] for r in rows)==62
    assert all(r["arms"][m]["certificate"] is None for r in cohorts["alternate"][:1] for m in MODES)
    assert all(rows[0]["infeasible_diagnostics"][m]["dual_upper"]<0 for m in MODES)
    assert sum(r["paired"]["learned_phase_aligned"]["known"]["effects"]["source_tangent"]["wins"] for r in rows)==9
    assert sum(r["paired"]["learned_phase_aligned"]["known"]["effects"]["source_tangent"]["losses"] for r in rows)==0
