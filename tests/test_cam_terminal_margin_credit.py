import gzip,json
from pathlib import Path
import pytest
import torch

from ziwago.research.cam_terminal_margin_credit import TerminalMarginPolicy,solve_terminal_margin


def test_margin_guard_admitted_and_already_satisfied_without_writes():
    w=torch.zeros(3,3);w[2,2]=2.;x=torch.eye(3)[:2].clone();y=torch.tensor([0,1]);t=torch.eye(3)[2:].clone()
    c,r=solve_terminal_margin(w,x,y,t,2)
    assert c is not None and r["status"]=="certified_feasible"
    assert r["native_fp32_fit_margin"]>.15 and r["native_fp32_terminal_margins"][0]>=1
    assert r["native_fp32_terminal_max_logit_drift"]<=1.5 and r["rounded_candidate_norm"]<=2
    assert torch.equal((x@c).argmax(1),y)
    c2,r2=solve_terminal_margin(c,x,y,t,2)
    assert c2 is None and r2["status"]=="already_satisfied"
    assert w[0].eq(0).all() and w[2,2]==2


def test_conflicting_targets_and_strict_guard_fail_closed():
    w=torch.zeros(3,3);w[2,2]=2.;x=torch.eye(3)[:2];y=torch.tensor([0,1]);t=torch.eye(3)[2:]
    c,r=solve_terminal_margin(w,x[[0,0]],y,t,2)
    assert c is None and r["status"]=="certified_infeasible" and r["dual_upper"]<0
    with pytest.raises(ValueError):solve_terminal_margin(w,x,y,t,0)
    with pytest.raises(ValueError):solve_terminal_margin(w,x,y,t,True)
    with pytest.raises(ValueError):TerminalMarginPolicy(terminal_fraction=.49)
    with pytest.raises(ValueError):TerminalMarginPolicy(terminal_drift_cap=1.6)
    with pytest.raises(ValueError):TerminalMarginPolicy(radius=2.1)
    with pytest.raises(ValueError):solve_terminal_margin(w,x,y,t.repeat(9,1),2)


def test_archived_real_epistemic_terminal_guard_qualification():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    for cohort in ("pilot","fresh","simplex"):
        data=json.loads(gzip.decompress((base/f"cam_phase97_epistemic_{cohort}_2026-12-28.json.gz").read_bytes()))
        for f in data["fixtures"]:
            for mode,a in f["arms"].items():
                if mode not in ("epistemic","epistemic_simplex"):continue
                fit={(r["key"],r["world"]):r for r in a["fit"]};vocab=a["fit"][0]["observed"][0]["vocab"]
                W=torch.tensor(f["start_projector"],dtype=torch.float32)
                X=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["selected"]],dtype=torch.float32)
                Y=torch.tensor([vocab.index(fit[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in a["selected"]])
                T=torch.tensor([fit[j,w]["conditional"][p]["feature"] for j,w,p in a["protected"]],dtype=torch.float32)
                c,r=solve_terminal_margin(W,X,Y,T,vocab.index(f["eos_id"]))
                assert c is not None and r["status"]=="certified_feasible"
                assert r["native_fp32_fit_margin"]>=.15 and r["rounded_candidate_norm"]<=2
                assert r["constraints"]==(len(X)+len(T))*(len(vocab)-1)+2*len(T)*len(vocab)==1512
                assert all(x>=y for x,y in zip(r["native_fp32_terminal_margins"],r["terminal_required_margins"],strict=True))
                assert r["native_fp32_terminal_max_logit_drift"]<=1.5
                assert r["duality_gap"]>=-1e-5
                short,rs=solve_terminal_margin(W,X,Y,T,vocab.index(f["eos_id"]),TerminalMarginPolicy(max_iterations=1))
                assert short is None and rs["status"] in ("unresolved_no_write","certified_infeasible")


def test_real_disposable_owner_rejects_stale_or_tampered_bank_without_write():
    from tools.probes.cam_native_phase66 import build_scaled
    from ziwago.research.cam_stepwise import _identity
    from ziwago.organism.trainer_handoff import data_sha256,runtime_source_sha256
    from ziwago.research.cam_terminal_margin_credit import apply_terminal_margin
    c,_=build_scaled(1193);a=_identity(c);source=runtime_source_sha256()
    # Invalid authorization must fail before touching or evaluating any bank.
    W=c.spiking_language_loop.w_projector.detach()
    X=torch.eye(W.shape[0])[:2].clone();Y=torch.tensor([0,1]);T=X[:1].clone()
    bank=data_sha256([X,Y,T])
    common=dict(policy=TerminalMarginPolicy(),X=X,Y=Y,T=T,bank_sha256=bank,anchor_sha256=a,source_sha256=source,disposable=True)
    for changes in (dict(disposable=False),dict(anchor_sha256="0"*64),dict(source_sha256="0"*64),dict(bank_sha256="0"*64)):
        with pytest.raises(ValueError):apply_terminal_margin(c,**(common|changes))
        assert _identity(c)==a
    with c.evaluation_context(strict_content=True):
        live=_identity(c)
        with pytest.raises(ValueError):apply_terminal_margin(c,**(common|dict(anchor_sha256=live)))
        assert _identity(c)==live
    assert _identity(c)==a


def test_actual_native_guarded_transfer_archive_and_no_write_controls():
    import hashlib
    from tools.probes.cam_epistemic_transfer_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    allrows={}
    for cohort in ("pilot","fresh","replication","controls","retention"):
        buf=gzip.decompress((base/f"cam_phase98_terminal_margin_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase98_terminal_margin_{cohort}_audit_2026-12-28.json").read_text())
        assert saved["raw_sha256"]==hashlib.sha256(buf).hexdigest()
        rows=audit(raw);allrows[cohort]=rows
        assert all(r["certificate"]["exact_reference"]["status"]=="certified_infeasible" for r in rows)
        for r,p in zip(rows,saved["rows"],strict=True):
            assert r["certificate"]["upper"]==pytest.approx(p["certificate"]["upper"],abs=1e-8)
            assert r["held_post"]==p["held_post"] and r["retention"]==p["retention"] and r["recovery"]==p["recovery"]
    assert sum(r["certificate"]["writes"] for r in allrows["fresh"])==2
    assert sum(r["certificate"]["writes"] for r in allrows["replication"])==3
    assert sum(r["held_post"]["explicit_halt"] for r in allrows["replication"])==11
    assert sum(r["held_post"]["explicit_retry"] for r in allrows["replication"])==5
    assert sum(r["held_post"]["known_correct"] for r in allrows["replication"])==8
    assert sum(r["held_post"]["known_terminal_eos"] for r in allrows["replication"])==12
    assert not any(r["certificate"]["writes"] for r in allrows["controls"])
    p=allrows["pilot"][0];r=allrows["retention"][0]
    assert p["held_post"]==r["held_post"]
    assert not all(x["guard_pass"] for x in p["retention"])
    assert len(r["retention"])==12 and all(x["guard_pass"] for x in r["retention"])
    raw=json.loads(gzip.decompress((base/"cam_phase98_terminal_margin_pilot_2026-12-28.json.gz").read_bytes()))
    raw["fixtures"][0]["arms"]["epistemic_simplex"]["update"]["simplex_weights"][0]=-1.
    with pytest.raises(AssertionError):audit(raw)


def test_explicit_extended_budget_is_bounded_and_default_unchanged():
    assert TerminalMarginPolicy().max_iterations==2048
    assert TerminalMarginPolicy(max_iterations=8192).max_iterations==8192
    with pytest.raises(ValueError):TerminalMarginPolicy(max_iterations=8193)


def test_actual_extended_boundary_and_physical_event_recovery_controls():
    import hashlib
    from tools.probes.cam_epistemic_transfer_audit import audit
    from tools.probes.cam_terminal_margin_yoked_recovery_audit import audit as audit_yoke
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    def load(cohort,fn):
        buf=gzip.decompress((base/f"cam_phase98_terminal_margin_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase98_terminal_margin_{cohort}_audit_2026-12-28.json").read_text())
        assert saved["raw_sha256"]==hashlib.sha256(buf).hexdigest()
        rows=fn(raw)
        assert len(rows)==len(saved["rows"])
        return raw,rows
    fresh=json.load(gzip.open(base/"cam_phase98_terminal_margin_fresh_2026-12-28.json.gz"))
    primary=next(f for f in fresh["fixtures"] if f["seed"]==1153)["arms"]
    old=next(f for f in fresh["fixtures"] if f["seed"]==1151)["arms"]["epistemic_simplex"]["update"]
    assert old["status"]=="unresolved_no_write" and old["actual_projector_atomic_writes"]==0
    ext,rows=load("extended",audit)
    u=ext["fixtures"][0]["arms"]["epistemic_simplex"]["update"]
    assert u["iteration_budget"]==8192 and u["iterations"]>2048 and u["actual_projector_atomic_writes"]==1
    assert rows[0]["held_post"]["known_correct"]==3 and rows[0]["held_post"]["explicit_halt"]==4 and rows[0]["held_post"]["explicit_retry"]==2
    raw,rows=load("eventrecovery",audit)
    assert raw["fixtures"][0]["arms"]["epistemic"]["update"]["projector_after_sha256"]==primary["epistemic"]["update"]["projector_after_sha256"]
    assert rows[0]["held_post"]["known_terminal_eos"]==2
    for cap in ("1","2"):
        r=rows[0]["terminal_recovery_controls"][cap];m=r["metrics"]
        assert (r["extra_windows"],r["extra_ticks"])==(5,10)
        assert (m["known_correct"],m["explicit_halt"],m["explicit_retry"],m["known_terminal_eos"])==(3,4,2,4)
        assert not m["invalid_other_nonempty"] and not m["retry_other_nonempty"]
    yoke,rows=load("yoke",audit_yoke)
    assert yoke["fixtures"][0]["update"]["projector_after_sha256"]==primary["epistemic_simplex"]["update"]["projector_after_sha256"]
    known=[r for r in rows[0]["pairs"] if r["known"] and "expand" in r["stages"]]
    assert len(known)==2
    for r in known:
        s=r["stages"]
        assert s["first"]["decision_ids"]==s["native"]["decision_ids"]==[27,31]
        assert s["native"]["state"]=="searched_miss" and s["expand"]["state"]=="supported" and s["expand"]["completed_correct"]
    invalid=[r for r in rows[0]["pairs"] if not r["known"]]
    assert len(invalid)==4
    assert all(r["stages"]["native"]["decision_ids"]==r["stages"]["expand"]["decision_ids"]==[26,31] for r in invalid)
