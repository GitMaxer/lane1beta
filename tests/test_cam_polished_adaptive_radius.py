"""Warm-start simplex, exact first witness, adaptive proof brackets."""
import gzip,json
from pathlib import Path
import torch,pytest
from tools.probes.cam_sparse_terminal_margin_probe import original_bank
from ziwago.research.cam_certified_maxmin_credit import _dual_search
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin
from ziwago.research.cam_adaptive_terminal_radius import AdaptiveRadiusPolicy,qualify_adaptive_radius,verified_slack,_bounds,_next,_classify

def observed():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    f=json.loads(gzip.decompress((base/"cam_phase101_native_retry_phase_repeat_2026-12-28.json.gz").read_bytes()))["fixtures"][0]
    return original_bank(f)

def test_warm_simplex_rejects_nonfeasible_and_preserves_input():
    G=torch.eye(3,dtype=torch.float64);g=torch.tensor([.1,.2,.3],dtype=torch.float64);x=torch.tensor([1.,0.,0.],dtype=torch.float64)
    clone=x.clone();lam,_,_=_dual_search(G,g,2,100,initial=x)
    assert torch.equal(x,clone) and abs(float(lam.sum())-1)<1e-10
    with pytest.raises(ValueError):_dual_search(G,g,2,100,initial=torch.tensor([1.,1.,0.],dtype=torch.float64))
    with pytest.raises(ValueError):_dual_search(G,g,2,100,initial=torch.tensor([1.1,-.1,0.],dtype=torch.float64))

def test_polish_exact_first_witness_then_strictly_improves_observed_1153():
    W,X,Y,T,eos=observed();C,b=solve_sparse_terminal_margin(W,X,Y,T,eos,SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048))
    P,r=solve_sparse_terminal_margin(W,X,Y,T,eos,SparseTerminalPolicy(outer_rounds=12,inner_iterations=2048,polish_rounds=4))
    assert C is not None and P is not None
    i=r["first_admitted_round"];assert r["rounds"][:i+1]==b["rounds"]
    assert verified_slack(r)>verified_slack(b)+.01 and r["selected_round"]>i
    assert r["certified_gap_upper"]<1e-4
    for j,d in enumerate(r["rounds"]):
        if d["warm_started"]:assert d["initial_simplex_weights"]==r["rounds"][j-1]["simplex_weights"]

def test_adaptive_observed_radius_reserves_train_margin():
    W,X,Y,T,eos=observed();clone=W.clone();C,r=qualify_adaptive_radius(W,X,Y,T,eos)
    assert C is not None and torch.equal(W,clone) and r["status"]=="certified_target_feasible"
    assert 1.75<r["certified_lower"]<r["certified_upper"]<2. and r["certified_upper"]-r["certified_lower"]<=.015625
    assert r["trials"][r["selected_index"]]["classification"]=="target_feasible"
    assert verified_slack(r["trials"][r["selected_index"]]["receipt"])>=r["target_slack"]
    rows=[dict(radius=1.75,classification="target_infeasible"),dict(radius=2.,classification="target_feasible"),dict(radius=1.875,classification="unresolved")]
    assert _bounds(rows)==(1.75,2.) and _next(rows)==1.8125


def test_archived_native_polished_adaptive_transfer():
    import hashlib
    from tools.probes.cam_polished_adaptive_native_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase109_polished_adaptive_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase109_polished_adaptive_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=json.loads(json.dumps(audit(raw)));cohorts[cohort]=rows
        for a,b in zip(rows,saved["rows"],strict=True):
            for name in ("seed","fit_rollouts","fit_ticks","fit_frames","bracket"):assert a[name]==b[name]
            for arm in ("first_feasible","polished","adaptive"):
                x,y=a["arms"][arm],b["arms"][arm]
                assert x["arms"]==y["arms"] and x["matched_eligible"]==y["matched_eligible"]
                assert x["certificate"]["status"]==y["certificate"]["status"] and x["certificate"]["writes"]==1
                assert x["certificate"]["upper"]==pytest.approx(y["certificate"]["upper"],abs=1e-8)
    def total(bank,key,co=("repeat","fresh")):
        return sum(r["arms"][bank]["arms"]["learned_phase_aligned"][key] for s in co for r in cohorts[s])
    assert total("first_feasible","known_supported_exact")==18
    assert total("polished","known_supported_exact")==19
    assert total("adaptive","known_supported_exact")==18
    assert all(total(a,"known_supported_exact",("fresh",))==10 for a in ("first_feasible","polished","adaptive"))
    assert all(total(a,"actual_retry")==15 and total(a,"invalid_halt")==26 for a in ("first_feasible","polished","adaptive"))
    assert sum(r["bracket"]["upper"]<2 for s in cohorts.values() for r in s)==3


def test_real_polished_adaptive_native_archives():
    import hashlib
    from tools.probes.cam_polished_adaptive_native_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive";cohorts={}
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase109_polished_adaptive_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase109_polished_adaptive_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"] and hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=json.loads(json.dumps(audit(raw)));cohorts[cohort]=rows
        for x,y in zip(rows,saved["rows"],strict=True):
            for k in ("seed","fit_rollouts","fit_ticks","fit_frames","bracket"):assert x[k]==y[k]
            for arm in ("first_feasible","polished","adaptive"):
                a,b=x["arms"][arm],y["arms"][arm]
                assert a["arms"]==b["arms"] and a["matched_eligible"]==b["matched_eligible"]
                assert a["certificate"]["writes"]==b["certificate"]["writes"]==1
                assert a["certificate"]["upper"]==pytest.approx(b["certificate"]["upper"],abs=1e-8)
    def total(bank,key,co=("repeat","fresh")):
        return sum(r["arms"][bank]["arms"]["learned_phase_aligned"][key] for s in co for r in cohorts[s])
    assert total("first_feasible","known_supported_exact")==18 and total("polished","known_supported_exact")==19
    assert total("adaptive","known_supported_exact")==18
    assert all(total(a,"known_supported_exact",("fresh",))==10 for a in ("first_feasible","polished","adaptive"))
    assert sum(r["bracket"]["upper"]<2 for s in cohorts.values() for r in s)==3
