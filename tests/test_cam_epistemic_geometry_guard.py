"""Pure numerical adversarial split geometry; never claims physical events."""
import torch,pytest
from ziwago.research.cam_epistemic_state import epistemic_split_cue
from ziwago.research.cam_source_availability import source_epistemic_split_cue

def basis(dtype):
    g=torch.Generator().manual_seed(1962026);axes=[]
    for _ in range(4):
        v=torch.randn(64,generator=g).to(dtype)
        for b in axes:v-=torch.dot(v,b)*b
        axes.append(v/v.norm())
    return torch.stack(axes,dim=1)

@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
@pytest.mark.parametrize("offset",[0.,1e-8,1e-7,1e-6,1e-5,1e-4,.01,1.])
def test_near_span_split_never_publishes_invalid_geometry(dtype,offset):
    b=basis(dtype);x=b[:,0]+offset*torch.arange(64,dtype=dtype)/64
    result,r=epistemic_split_cue(x,"pending",1.)
    if r["split_status"]=="split":
        assert offset>0
        assert abs(r["split_content_state_cosine"])<1e-5
        assert abs(r["split_state_projection_norm"]-r["split_expected_projection_norm"])<1e-5
        assert abs(r["split_state_alignment"]-1)<1e-5
        assert r["split_basis_orthogonality_error"]<1e-5
    else:
        assert r["split_status"] in ("degenerate_content","unstable_geometry")
        assert result is x
    if offset==0:assert r["split_status"]=="degenerate_content"

@pytest.mark.parametrize("dtype",[torch.float32,torch.float64])
def test_source_contrast_reverted_when_split_is_unproved(dtype):
    b=basis(dtype);x=b[:,0].clone();e=b[:,1].clone()
    result,r=source_epistemic_split_cue(x,e,"supported",1.)
    assert r["source_residual_status"]=="reverted_split_fallback"
    assert r["split_status"] in ("degenerate_content","unstable_geometry")
    assert result is x
    assert r["source_alignment_after"]>r["source_alignment_before"]

def test_normal_source_split_unchanged_from_composition():
    from ziwago.research.cam_source_availability import source_residual_cue
    x=torch.linspace(-1,1,64);e=torch.linspace(0,3,64)
    prep,s=source_residual_cue(x,e,1.);out,r=epistemic_split_cue(prep,"supported",1.)
    a,b=source_epistemic_split_cue(x,e,"supported",1.)
    assert r["split_status"]=="split" and s["source_residual_status"]=="applied"
    assert torch.equal(out,a) and b==dict(**r,**s)

def test_guarded_split_source_fresh_native_archive():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_split_source_replication_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    buf=gzip.decompress((base/"cam_phase113_guarded_split_source_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);saved=json.loads((base/"cam_phase113_guarded_split_source_audit_2026-12-28.json").read_text())
    assert not raw["G3_tested"] and not raw["release_permitted"]
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    rows=json.loads(json.dumps(audit(raw)))
    assert [r["seed"] for r in rows]==[1409,1423]
    for a,b in zip(rows,saved["rows"],strict=True):
        assert a["seed"]==b["seed"]
        for mode in a["arms"]:
            assert a["arms"][mode]["certificate"]["status"]==b["arms"][mode]["certificate"]["status"]
            assert a["arms"][mode]["arms"]==b["arms"][mode]["arms"]
            assert a["carrier"][mode]["fallback"]==0
            assert a["carrier"][mode]["source_residual_applied"]==b["carrier"][mode]["source_residual_applied"]
            assert a["carrier"][mode]["train_feature_geometry"]["class_gap"]==pytest.approx(b["carrier"][mode]["train_feature_geometry"]["class_gap"],abs=1e-8)
    def total(mode,key):
        return sum(r["arms"][mode]["arms"]["learned_phase_aligned"][key] for r in rows)
    assert total("epistemic_simplex","known_supported_exact")==6
    assert total("epistemic_split_source","known_supported_exact")==12
    assert total("epistemic_split_source","invalid_halt")==12
    assert total("epistemic_split_source","recovered_correct")==7
    assert total("epistemic_split_source","missed_action")==0
