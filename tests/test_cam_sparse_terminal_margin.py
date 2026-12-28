"""Numerical detached tests; no synthetic native events or owner writes."""
import torch,pytest
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin

def fixture(v=17):
    W=torch.zeros((3,v),dtype=torch.float32);W[1,2]=2.;W[0,-1]=.4
    X=torch.tensor([[1.,0.,0.],[0.,0.,1.]],dtype=torch.float32);Y=torch.tensor([0,1],dtype=torch.long)
    T=torch.tensor([[0.,1.,0.]],dtype=torch.float32)
    return W,X,Y,T,2

def test_full_rival_candidate_including_last_column_and_no_mutation():
    W,X,Y,T,eos=fixture(101);original=W.clone()
    C,r=solve_sparse_terminal_margin(W,X,Y,T,eos,SparseTerminalPolicy(block_size=7,inner_iterations=2048))
    assert torch.equal(W,original) and C is not None and r["status"]=="certified_feasible"
    assert r["actual_projector_writes"]==r["physical_ticks"]==0 and not r["native_owner_installed"]
    assert r["scan"]["checked_fit_rivals"]==200 and r["scan"]["checked_terminal_rivals"]==100
    assert r["scan"]["checked_signed_terminal_drift"]==202
    logits=X@C
    for i,y in enumerate(Y):
        assert logits[i,y]-logits[i,torch.arange(101)!=y].max()>=.15
    assert torch.linalg.vector_norm(C-W)<=2 and float((T@(C-W)).abs().max())<=1.5
    assert all(x["active_gram_entries"]<=r["configured_active_cap"]**2 for x in r["rounds"])

def test_conflicting_observations_never_return_candidate():
    W,X,Y,T,eos=fixture();X[1]=X[0]
    C,r=solve_sparse_terminal_margin(W,X,Y,T,eos)
    assert C is None and r["status"] in ("certified_infeasible","unresolved_no_candidate")
    if r["status"]=="certified_infeasible":assert r["dual"]["dual_upper"]<0

def test_original_satisfied_no_candidate_and_strict_eos_guard():
    W,X,Y,T,eos=fixture();W[0,0]=2.;W[2,1]=2.
    C,r=solve_sparse_terminal_margin(W,X,Y,T,eos)
    assert C is None and r["status"]=="already_satisfied"
    assert not r["rounds"]
    with pytest.raises(ValueError):solve_sparse_terminal_margin(W,X,Y,T,1)
    with pytest.raises(ValueError):solve_sparse_terminal_margin(W.double(),X,Y,T,eos)
    with pytest.raises(ValueError):SparseTerminalPolicy(active_cap=513)
    with pytest.raises(ValueError):SparseTerminalPolicy(block_size=0)

def test_full_scan_catches_hidden_rival_with_one_round_budget():
    W,X,Y,T,eos=fixture(1001)
    # Severe distant rival cannot be hidden behind a restricted working set.
    W[0,-1]=20.
    C,r=solve_sparse_terminal_margin(W,X,Y,T,eos,SparseTerminalPolicy(outer_rounds=1,block_size=13))
    assert C is None and r["status"] in ("certified_infeasible","unresolved_no_candidate")
    assert r["scan"]["checked_fit_rivals"]==2000


def test_archived_sparse_full_rival_detached_witnesses():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_sparse_terminal_margin_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    for cohort,expected in (("scalability",20),("convex",5)):
        buf=gzip.decompress((base/f"cam_phase103_sparse_terminal_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase103_sparse_terminal_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        assert sum(len(f["cases"]) for f in saved["fixtures"])==expected
        assert all(c["status"]=="certified_feasible" and c["peak_active"]<=169 and c["scan"]["native_fp32_primal_lower"]>0 for f in saved["fixtures"] for c in f["cases"])
        # CI independently replays all genuine frozen small banks and one
        # complete 50,257-column detached stress per lift type. Full 25-case
        # independent audit is archived and reproducible via CLI.
        subset=[]
        for i,f in enumerate(raw["fixtures"]):
            cases=[c for c in f["cases"] if c["vocab"]==31 or (i==0 and c["vocab"]==50257)]
            if cases:subset.append(dict(f,cases=cases))
        rows=audit(dict(raw,fixtures=subset),base)
        reference={(f["seed"],c["vocab"]):c for f in saved["fixtures"] for c in f["cases"]}
        for f in rows:
            for c in f["cases"]:
                q=reference[f["seed"],c["vocab"]]
                assert c["status"]==q["status"] and c["checked_constraints"]==q["checked_constraints"] and c["peak_active"]==q["peak_active"]
                assert c["scan"]["native_fp32_primal_lower"]==pytest.approx(q["scan"]["native_fp32_primal_lower"],abs=2e-5)
                if c["vocab"]==50257:assert c["checked_constraints"]==2814352
