"""Pure paired admission/guard tests; actual archive re-audit below."""
import copy
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_symmetric_pending_credit import paired_pending_banks,TRAIN_KEYS,SYMMETRIC_WORLDS
from ziwago.research.cam_staged_source_credit import train_guard

def _synthetic():
    W=torch.tensor([[.3,.1,.28],[.1,.2,.3],[.2,.25,.27],[.11,.05,.22]],dtype=torch.float32)
    X=torch.tensor([[0.,1.,0.,0.],[0.,0.,1.,0.]],dtype=torch.float32);Y=torch.tensor([1,0]);T=torch.tensor([[0.,2.,0.,0.]],dtype=torch.float32)
    def stage(x,source,*,pending=False,tick=1):
        z=x@W;ids=[] if pending else [source];norm=0. if pending else 1.
        o=dict(pos=0,prefix=[],q_sha="q",ticks=[tick],source_frame_sha256=["f"],delivery={},vocab=[10,20,30],
               logits=z.tolist(),eventful=True,argmax=[10,20,30][int(z.argmax())],logits_sha256=data_sha256(z),sources=ids,episodic_norm=norm,
               feature=x.tolist(),feature_sha256=data_sha256(x))
        raw=dict(position=0,prefix=[],query_sha256="q",ticks=[tick],frame_sha256=["f"],delivery={},vocab=o["vocab"],
                 logits=o["logits"],eventful=True,argmax=o["argmax"],raw_logits_sha256=o["logits_sha256"])
        cue=dict(position=0,source_ids=ids,episodic_norm=norm,state="pending" if pending else "supported",scope_status="known",supported=not pending,
                 actual_direct_calls_at_cue=int(not pending),gate_attempts=int(not pending))
        st=dict(free=dict(raw_decisions=[raw],decision_ids=[o["argmax"],30]),cues=[cue],decision=dict(status="known",allowed_ids=[source]),
                receipts=[] if pending else [{"actual_ids":[source]}],warm=[{"tick":tick-1}],query_identity="same",anchor_before="a" if pending else "b",anchor_after="b" if pending else "c")
        return st,[o]
    rows=[]
    for j in TRAIN_KEYS:
        for i,world in enumerate(SYMMETRIC_WORLDS):
            target=10 if world in ("A","pending") else 20 if world in ("B","pending_B") else None
            x=torch.tensor([1.,j*.1,i*.1,1.]);src=2*j+(0 if target==10 else 1)
            pending=world in ("pending","pending_B")
            first,of=stage(x,src,pending=pending,tick=2)
            if pending:
                second,os=stage(x+torch.tensor([.1,0.,0.,0.]),src,tick=3)
            else:second=os=None
            a=dict(policy="eligible",retry_dwell="phase_aligned",first_events=not pending,state_restored=True,execution_permitted=False,
                   eos_id=30,second=second,first=first,actual_retry_count=int(pending),
                   disposition=dict(eligible_incomplete=pending,admitted=pending,false_trip=False,missed_action=False))
            rows.append(dict(key=j,world=world,target=target,expected=("A" if target==10 else "B") if target is not None else None,
                             arms={"eligible_phase_aligned":a},observed={"eligible_phase_aligned":dict(first=of,second=os)}))
    return W,X,Y,T,rows

def test_paired_balanced_exact_budget_and_source_distinction():
    W,X,Y,T,rows=_synthetic()
    A,B,d=paired_pending_banks(W,X,Y,T,rows,30)
    assert d["added"]==12 and d["adopted_pairs"]==4 and d["changed"]
    assert len(A[0])==len(B[0])==len(X)+12
    for bank in (A,B):
        assert torch.equal(bank[0][:len(X)],X) and torch.equal(bank[1][:len(Y)],Y) and torch.equal(bank[2],T)
    assert {q["world"] for q in d["balanced"][:8]}=={"pending","pending_B"}

def test_missing_pair_and_invalid_ledger_refused():
    W,X,Y,T,rows=_synthetic()
    bad=copy.deepcopy(rows);bad[0]["key"]=4
    with pytest.raises(ValueError,match="28"):paired_pending_banks(W,X,Y,T,bad,30)
    bad=copy.deepcopy(rows);bad[-1]["target"]=10
    with pytest.raises(ValueError,match="ledger"):paired_pending_banks(W,X,Y,T,bad,30)
    bad=copy.deepcopy(rows);r=bad[-1];r["arms"]["eligible_phase_aligned"]["second"]["receipts"][0]["actual_ids"]=[99]
    _,_,d=paired_pending_banks(W,X,Y,T,bad,30)
    assert d["adopted_pairs"]==3 and d["pairs"][-1]["status"]=="not_complete_supported_pair"

def test_full_symmetric_guard_covers_new_supported_retry_action():
    W,X,Y,T,rows=_synthetic();a=copy.deepcopy(rows)
    assert train_guard(rows,a,30,40,50,symmetric=True)["admitted"]
    # New exact repeated next after a physically supported retry is disallowed.
    a[-1]["arms"]["eligible_phase_aligned"]["second"]["free"]["decision_ids"]=[50,30]
    g=train_guard(rows,a,30,40,50,symmetric=True)
    assert not g["admitted"] and any(f["reason"]=="new_repeat_action_after_support" for f in g["failures"])
    with pytest.raises(ValueError,match="Full TRAIN"):train_guard(rows[:-1],a[:-1],30,40,50,symmetric=True)


@pytest.mark.parametrize("cohort,seeds",[("reference",[1283,1463,1471]),("fresh",[1567,1571]),("guarded",[1463,1583])])
def test_archived_actual_symmetric_pending_credit(cohort,seeds):
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_symmetric_pending_credit_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs"/"archive"
    prefix=f"cam_phase118_symmetric_pending_{cohort}"
    buf=gzip.decompress((root/f"{prefix}_2026-12-28.json.gz").read_bytes())
    saved=json.loads((root/f"{prefix}_audit_2026-12-28.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    actual=audit(json.loads(buf));assert [x["seed"] for x in actual]==seeds
    for a,b in zip(actual,saved["rows"],strict=True):
        for k in ("seed","variant","study","refusal_guard","reference_physical_exact","prior_reference","train_cost","held_cost"):
            assert a[k]==b[k]
        for k in ("chosen","eligible_silent","actual_capture"):assert a["train"][k]==b["train"][k]
        assert a["held_before"]["arms"]==b["held_before"]["arms"]
        if a["credit"] is None:assert b["credit"] is None
        else:
            for k in ("added","complete_pairs","adopted_pairs","changed","balanced_violations","balanced_signal"):
                assert a["credit"][k]==b["credit"][k]
            assert [p["status"] for p in a["credit"]["pairs"]]==[p["status"] for p in b["credit"]["pairs"]]
        for name,c in a["arms"].items():
            old=b["arms"][name]
            for k in ("accepted","selection_reason","alias","guard","train_cost","held_cost"):assert c[k]==old[k]
            if c["certificate"] is None:assert old["certificate"] is None
            else:
                for k in ("status","writes","total_constraints"):assert c["certificate"][k]==old["certificate"][k]
            if c["held_after"] is None:assert old["held_after"] is None
            else:assert c["held_after"]["arms"]==old["held_after"]["arms"]
        if a["matched_comparison"] is not None:
            for n,m in a["matched_comparison"].items():
                assert {k:v for k,v in m.items() if k!="margin_rows"}=={k:v for k,v in b["matched_comparison"][n].items() if k!="margin_rows"}
        if a["seed"]==1283:
            assert a["credit"] is None and all(x["certificate"] is None for x in a["arms"].values())
        if a["seed"]==1463 and a["study"]=="matched":
            assert a["credit"]["added"]==6 and a["credit"]["adopted_pairs"]==3
            assert a["arms"]["asymmetric"]["accepted"] and not a["arms"]["balanced"]["accepted"]
            assert a["arms"]["balanced"]["held_after"] is None
            assert {(x["key"],x["world"],x["reason"]) for x in a["arms"]["balanced"]["guard"]["failures"]}=={(0,"unknown","lost_completed_correct"),(0,"future","lost_completed_correct")}
        if a["seed"]==1463 and a["study"]=="common_refusal_guard":
            assert a["refusal_guard"]["added"]==4 and a["refusal_guard"]["total_fit_rows"]==32
            assert a["refusal_guard"]["capacity_admitted"] and a["credit"]["added"]==6
            assert all(x["accepted"] and x["guard"]["admitted"] for x in a["arms"].values())
            asym=a["arms"]["asymmetric"]["held_after"]["arms"]["learned_phase_aligned"]
            bal=a["arms"]["balanced"]["held_after"]["arms"]["learned_phase_aligned"]
            assert (asym["known_supported_exact"],bal["known_supported_exact"])==(5,6)
            assert asym["invalid_halt"]==bal["invalid_halt"]==6 and (asym["retry_to_correct"],bal["retry_to_correct"])==(3,4)
            assert asym["actual_retry"]==bal["actual_retry"]==4 and bal["physical_ticks"]==asym["physical_ticks"]+2
            m=a["matched_comparison"]["learned_phase_aligned"]
            assert m["known_gains"]==1 and m["known_losses"]==m["invalid_losses"]==m["changed_same_prefix"]==0
            d=next(x for x in m["margin_rows"] if x["key"]==5 and x["world"]=="pending" and x["stage"]=="second")
            assert d["before_eos_margin"]==pytest.approx(-.01624054,abs=1e-6) and d["after_eos_margin"]==pytest.approx(.11335343,abs=1e-6)
            assert (d["before_argmax"],d["after_argmax"])==(31,12)
        if a["seed"]==1583:
            assert a["refusal_guard"]["added"]==0 and a["credit"]["added"]==5
