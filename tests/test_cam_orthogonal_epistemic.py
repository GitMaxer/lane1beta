import torch,pytest
from ziwago.research.cam_epistemic_state import epistemic_cue,epistemic_split_cue
from ziwago.research.cam_source_availability import AvailabilityPolicy

def test_split_state_carrier_exact_bounded_no_global_rng():
    x=torch.linspace(-1,1,64);y=torch.arange(1.,65.)
    rng=torch.get_rng_state().clone()
    for mesh in (x,y):
        out,r=epistemic_split_cue(mesh,"pending",1.)
        assert r["split_status"]=="split" and abs(float(out.norm())-1)<1e-6
        assert abs(r["split_content_state_cosine"])<1e-6 and r["split_basis_orthogonality_error"]<1e-6
        assert r["split_state_alignment"]==pytest.approx(1.,abs=1e-6)
        assert r["split_state_projection_norm"]==pytest.approx(2**-.5,abs=1e-6)
        assert torch.equal(out,epistemic_cue(mesh,"pending",1.,geometry="split"))
        assert epistemic_split_cue(mesh,"pending",0.)[0] is mesh
        assert not torch.equal(out,epistemic_split_cue(mesh,"supported",1.)[0])
        assert not torch.equal(out,epistemic_split_cue(mesh,"pending",1.,permuted=True)[0])
    assert torch.equal(rng,torch.get_rng_state())
    assert AvailabilityPolicy("epistemic_split",1.).mode=="epistemic_split"
    with pytest.raises(ValueError):epistemic_split_cue(x,"pending",1.01)

def test_fixed_split_projection_invariant_across_queries():
    # Independently reconstruct the fixed carrier subspace; unlike tangent
    # geometry the coordinate vector is invariant for same epistemic state.
    gen=torch.Generator().manual_seed(1962026);axes=[]
    for _ in range(4):
        v=torch.randn(64,generator=gen)
        for b in axes:v-=torch.dot(v,b)*b
        axes.append(v/v.norm())
    B=torch.stack(axes,dim=1);x=torch.linspace(-2,3,64);y=torch.arange(64.).roll(13)
    a=epistemic_split_cue(x,"searched_miss",1.)[0];b=epistemic_split_cue(y,"searched_miss",1.)[0]
    assert torch.allclose(B.T@a,B.T@b,atol=2e-6,rtol=0.)
    assert not torch.allclose(a,b)


def test_source_residual_bounded_actual_vector_alignment():
    from ziwago.research.cam_source_availability import source_residual_cue
    m=torch.tensor([1.,0.,0.,0.]);e=torch.tensor([.6,.8,0.,0.])
    out,r=source_residual_cue(m,e,1.)
    assert r["source_residual_status"]=="applied" and r["source_alignment_after"]>r["source_alignment_before"]
    assert abs(float(out.norm())-1)<1e-6 and r["source_residual_norm"]==pytest.approx(.8)
    assert source_residual_cue(m,m,1.)[0] is m
    assert source_residual_cue(m,e,0.)[0] is m

def test_archived_native_orthogonal_transfer():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_orthogonal_epistemic_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    rows=[]
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase110_orthogonal_epistemic_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase110_orthogonal_epistemic_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        result=json.loads(json.dumps(audit(raw)));rows.extend(result)
        for a,b in zip(result,saved["rows"],strict=True):
            assert a["seed"]==b["seed"]
            for mode in a["arms"]:
                assert a["arms"][mode]["arms"]==b["arms"][mode]["arms"]
                assert a["arms"][mode]["certificate"]["status"]==b["arms"][mode]["certificate"]["status"]
                assert a["carrier"][mode]["split"]==b["carrier"][mode]["split"]
                assert a["carrier"][mode]["source_residual_applied"]==b["carrier"][mode]["source_residual_applied"]
                assert a["carrier"][mode]["train_feature_geometry"]["class_gap"]==pytest.approx(b["carrier"][mode]["train_feature_geometry"]["class_gap"],abs=1e-8)
    def total(arm,key,cohort=rows):
        return sum(r["arms"][arm]["arms"]["learned_phase_aligned"][key] for r in cohort)
    modes=("epistemic_simplex","epistemic_split","epistemic_split_permuted","epistemic_split_source")
    assert [total(m,"known_supported_exact") for m in modes]==[16,18,9,24]
    assert [total(m,"invalid_halt") for m in modes]==[19,21,12,21]
    assert [total(m,"known_supported_exact",rows[2:]) for m in modes]==[13,14,7,18]
    assert total("epistemic_split_source","recovered_correct")==16 and total("epistemic_split_source","recovered")==16
    assert sum(r["carrier"]["epistemic_split_source"]["source_residual_applied"] for r in rows)==136
