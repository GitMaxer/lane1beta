"""Numerical policy cap and actual archived TRAIN pair selection controls."""
import gzip,json
from pathlib import Path
import pytest,torch
from tools.probes.cam_action_augmentation_selection import select_augmentation
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin

def test_augmented_fit_requires_explicit_cap_and_preserves_no_default_change():
    W=torch.zeros((3,4),dtype=torch.float32);W[1,2]=2.;X=torch.tensor([[1.,0.,0.],[0.,0.,1.]]*18);Y=torch.tensor([0,1]*18);T=torch.tensor([[0.,1.,0.]])
    with pytest.raises(ValueError):solve_sparse_terminal_margin(W,X,Y,T,2)
    C,r=solve_sparse_terminal_margin(W,X,Y,T,2,SparseTerminalPolicy(fit_cap=48,inner_iterations=2048))
    assert C is not None and r["status"]=="certified_feasible" and r["fit_cap"]==48 and r["fit_rows"]==36
    with pytest.raises(ValueError):SparseTerminalPolicy(fit_cap=49)

def test_actual_archived_train_only_novel_retry_groups():
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    raw=json.loads(gzip.decompress((base/"cam_phase102_native_retry_bank_repeat_2026-12-28.json.gz").read_bytes()))
    for f in raw["fixtures"]:
        arm=f["arms"]["original"];r,allr=select_augmentation(arm["fit"],arm["selected"],f["strict_retries"],[],train_keys=tuple(f["train_keys"]))
        assert r==allr and len(r)==2 and len(arm["selected"])+2*len(r)==36
        assert all(a["key"] in f["train_keys"] and a["key"] not in f["held_keys"] for a in r)
        with pytest.raises(ValueError):select_augmentation(arm["fit"],arm["selected"],f["strict_retries"],[],train_keys=(4,5))


def test_real_augmentation_archives():
    import hashlib
    from tools.probes.cam_action_augmentation_audit import audit
    base=Path(__file__).resolve().parents[1]/"docs/archive"
    cohorts={}
    for cohort in ("repeat","fresh"):
        buf=gzip.decompress((base/f"cam_phase108_action_augmentation_{cohort}_2026-12-28.json.gz").read_bytes())
        raw=json.loads(buf);saved=json.loads((base/f"cam_phase108_action_augmentation_{cohort}_audit_2026-12-28.json").read_text())
        assert not raw["G3_tested"] and not raw["release_permitted"]
        assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
        rows=json.loads(json.dumps(audit(raw)));cohorts[cohort]=rows
        for a,b in zip(rows,saved["rows"],strict=True):
            for name in ("seed","retry_picked","all_picked","base_rows","actual_fit_rollouts","actual_fit_ticks","actual_fit_frames"):assert a[name]==b[name]
            for arm in ("original","retry_augmented","all_augmented"):
                x,y=a["arms"][arm],b["arms"][arm]
                assert x["arms"]==y["arms"] and x["matched_eligible"]==y["matched_eligible"]
                assert x["certificate"]["status"]==y["certificate"]["status"]
                assert x["certificate"]["writes"]==y["certificate"]["writes"]
                assert x["certificate"]["upper"]==pytest.approx(y["certificate"]["upper"],abs=1e-8)
    def total(bank,key,co=("repeat","fresh")):
        return sum(r["arms"][bank]["arms"]["learned_phase_aligned"][key] for s in co for r in cohorts[s])
    assert total("original","actual_retry")==14 and total("all_augmented","actual_retry")==16
    assert total("original","missed_action")==6 and total("all_augmented","missed_action")==4
    assert total("original","known_supported_exact")==15 and total("all_augmented","known_supported_exact")==16
    assert total("original","invalid_halt")==total("all_augmented","invalid_halt")==22
    assert all(not r["all_picked"] for r in cohorts["fresh"])
    assert cohorts["fresh"][0]["arms"]["original"]["certificate"]["status"]=="certified_infeasible"
