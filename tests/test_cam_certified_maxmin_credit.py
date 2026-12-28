import torch,pytest
from ziwago.research.cam_certified_maxmin_credit import MaxMinPolicy,solve

def test_certified_solver_feasible_infeasible_and_protection():
    w=torch.zeros(4,3);x=torch.eye(4)[:2].clone();t=torch.eye(4)[2:3].clone();y=torch.tensor([1,2])
    c,r=solve(w,x,y,t)
    assert c is not None and r["status"]=="certified_feasible"
    assert r["rounded_primal_lower"]>.15 and r["rounded_candidate_norm"]<=2
    assert torch.equal(t@c,t@w)
    assert r["dual_upper"]+1e-5>=r["rounded_primal_lower"]
    c,r=solve(w,x[[0,0]],y,t)
    assert c is None and r["status"]=="certified_infeasible" and r["dual_upper"]<.15
    c,r=solve(w,x,y,torch.eye(4))
    assert c is None and r["status"]=="certified_infeasible"
    with pytest.raises(ValueError):solve(w,x,torch.tensor([1,1]),t)

def test_certified_solver_already_satisfied_and_deterministic():
    w=torch.zeros(4,3);x=torch.eye(4)[:2];t=torch.eye(4)[2:3];y=torch.tensor([1,2])
    w[0,1]=1;w[1,2]=1
    c,r=solve(w,x,y,t)
    assert c is None and r["status"]=="already_satisfied"
    w.zero_();a,ra=solve(w,x,y,t);b,rb=solve(w,x,y,t)
    assert torch.equal(a,b) and ra==rb
    with pytest.raises(ValueError):MaxMinPolicy(radius=2.1)

def test_archived_actual_xciii_oracle_agreement():
    import gzip,json
    from pathlib import Path
    p=Path(__file__).resolve().parents[1]/"docs/archive/cam_phase93_source_credit_fresh_2026-12-28.json.gz"
    with gzip.open(p,"rt",encoding="utf-8") as f:raw=json.load(f)
    statuses={}
    for f in raw["fixtures"]:
        if f["admission"]!="admitted":continue
        fit={(r["key"],r["world"]):r for r in f["fit"]};vocab=f["fit"][0]["observed"][0]["vocab"]
        X=torch.tensor([fit[tuple(k)]["observed"][0]["feature"] for k in f["selected"]],dtype=torch.float32)
        Y=torch.tensor([vocab.index(fit[tuple(k)]["target"]) for k in f["selected"]],dtype=torch.long)
        T=torch.tensor([fit[tuple(k)]["conditional"][1]["feature"] for k in f["terminal_selected"]],dtype=torch.float32)
        W=torch.tensor(f["start_projector"],dtype=torch.float32)
        c,r=solve(W,X,Y,T);statuses[f["seed"]]=r["status"]
        assert r["duality_gap"]<1e-4
        if f["seed"]==1013:assert c is None and abs(r["dual_upper"]+.477790002)<1e-5
        if f["seed"]==1019:
            assert c is not None and r["rounded_primal_lower"]>.42
            short,receipt=solve(W,X,Y,T,MaxMinPolicy(max_iterations=1))
            assert short is None and receipt["status"]=="unresolved_no_write"
    assert statuses=={1013:"certified_infeasible",1019:"certified_feasible"}
    # Actual fresh evidence and independent simplex/rounded-witness audit.
    from tools.probes.cam_certified_maxmin_credit_audit import audit
    with gzip.open(p.with_name("cam_phase94_maxmin_fresh_2026-12-28.json.gz"),"rt",encoding="utf-8") as f:fresh=json.load(f)
    result=audit(fresh)
    assert result["status_counts"]=={"certified_feasible":3}
    assert result["maxmin_actual_write_metrics"]["held"]["both_correct"]==2
    assert result["maxmin_actual_write_metrics"]["held"]["free_correct"]==6
    assert result["maxmin_actual_write_metrics"]["held"]["terminal_eos_correct"]==12
    assert result["feasible_matched_controls"]["metrics"]["ce/held"]["both_correct"]==1
    # Deliberately corrupt the recorded dual witness, including the mirrored
    # summary, and require independent validation failure.
    first=fresh["fixtures"][0];first["arms"]["maxmin"]["update"]["simplex_weights"][0]=-1.
    first["certificate"]["simplex_weights"][0]=-1.
    with pytest.raises(AssertionError):audit(fresh)
    # Actual native adverse requalification: exact re-acquired banks, no
    # projector mutation at infeasible or iteration-limited admission.
    adverse=json.loads(p.with_name("cam_phase94_native_no_write_2026-12-28.json").read_text())
    assert adverse["status"]=="REAL_NATIVE_ADVERSE_NO_WRITE_PASS"
    assert {r["seed"]:r["receipt"]["status"] for r in adverse["rows"]}=={1013:"certified_infeasible",1033:"unresolved_no_write"}
    for r in adverse["rows"]:
        assert r["exact_owner_unchanged"] and r["receipt"]["actual_projector_atomic_writes"]==0 and r["receipt"]["projector_before_sha256"]==r["receipt"]["projector_after_sha256"]
