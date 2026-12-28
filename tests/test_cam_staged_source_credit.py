"""TRAIN staged source admission, full-bank preservation and native veto."""
import copy
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_staged_source_credit import TRAIN_KEYS,WORLDS,extend_staged_bank,train_guard


def _fixture():
    W=torch.tensor([[.30,.10,.28],[.1,.2,.3]],dtype=torch.float32)
    X=torch.tensor([[0.,1.],[1.,1.]],dtype=torch.float32);Y=torch.tensor([1,0]);T=torch.tensor([[0.,2.]],dtype=torch.float32)
    x=torch.tensor([1.,0.]);z=x@W
    o=dict(pos=0,prefix=[],q_sha="q",ticks=[1],source_frame_sha256=["f"],delivery={},vocab=[10,20,30],
           logits=z.tolist(),eventful=True,argmax=10,logits_sha256=data_sha256(z),sources=[7],episodic_norm=1.,
           feature=x.tolist(),feature_sha256=data_sha256(x))
    raw=dict(position=0,prefix=[],query_sha256="q",ticks=[1],frame_sha256=["f"],delivery={},vocab=o["vocab"],
             logits=o["logits"],eventful=True,argmax=10,raw_logits_sha256=o["logits_sha256"])
    cue=dict(position=0,source_ids=[7],episodic_norm=1.,state="supported",scope_status="known",supported=True,
             actual_direct_calls_at_cue=1,gate_attempts=1)
    stage=dict(free=dict(raw_decisions=[raw],decision_ids=[10,30]),cues=[cue],
               decision=dict(status="known",allowed_ids=[7]),receipts=[{"actual_ids":[7]}],warm=[])
    rows=[]
    for j in TRAIN_KEYS:
        for world in WORLDS:
            a=dict(policy="eligible",retry_dwell="phase_aligned",state_restored=True,execution_permitted=False,
                   eos_id=30,second=None,first=copy.deepcopy(stage),actual_retry_count=0,
                   disposition=dict(eligible_incomplete=False,admitted=False,false_trip=False,missed_action=False))
            target=10 if world in ("A","B","pending") else None
            rows.append(dict(key=j,world=world,target=target,expected="answer" if target is not None else None,
                             arms={"eligible_phase_aligned":a},observed={"eligible_phase_aligned":dict(first=[copy.deepcopy(o)],second=None)}))
    return W,X,Y,T,rows

def test_staged_bank_retains_all_original_constraints_and_deduplicates():
    W,X,Y,T,rows=_fixture()
    xx,yy,tt,d=extend_staged_bank(W,X,Y,T,rows,30)
    assert d["eligible"]==12 and d["added"]==1 and d["violations"]==12 and d["signal"]
    assert torch.equal(xx[:2],X) and torch.equal(yy[:2],Y) and torch.equal(tt,T)
    assert torch.equal(xx[-1],torch.tensor([1.,0.])) and yy[-1]==0
    assert sum(r["adopted"] for r in d["diagnostics"])==1

def test_staged_bank_rejects_held_and_feature_mismatch_excludes_missing_source():
    W,X,Y,T,rows=_fixture()
    bad=copy.deepcopy(rows);bad[0]["key"]=4
    with pytest.raises(ValueError,match="TRAIN-only"):extend_staged_bank(W,X,Y,T,bad,30)
    bad=copy.deepcopy(rows);bad[0]["observed"]["eligible_phase_aligned"]["first"][0]["feature"][0]=2.
    with pytest.raises(ValueError,match="Feature"):extend_staged_bank(W,X,Y,T,bad,30)
    for r in rows:r["arms"]["eligible_phase_aligned"]["first"]["receipts"][0]["actual_ids"]=[99]
    xx,yy,tt,d=extend_staged_bank(W,X,Y,T,rows,30)
    assert d==dict(eligible=0,added=0,violations=0,signal=False,diagnostics=[])
    assert torch.equal(xx,X) and torch.equal(yy,Y) and torch.equal(tt,T)

def test_train_guard_rejects_loss_of_completed_answer_and_new_action():
    W,X,Y,T,rows=_fixture();other=copy.deepcopy(rows)
    assert train_guard(rows,other,30,20,40)["admitted"]
    a=other[0]["arms"]["eligible_phase_aligned"]
    a["first"]["free"]["decision_ids"]=[30];a["disposition"]["false_trip"]=True
    g=train_guard(rows,other,30,20,40)
    assert not g["admitted"] and {r["reason"] for r in g["failures"]}=={"new_false_trip","lost_completed_correct"}


@pytest.mark.parametrize("cohort,seeds",[("reference",[1283,1463,1471]),("fresh",[1543,1549]),("extension",[1553,1559])])
def test_archived_actual_staged_source_credit(cohort,seeds):
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_staged_source_credit_audit import audit
    root=Path(__file__).resolve().parents[1]/"docs"/"archive"
    prefix=f"cam_phase117_staged_source_{cohort}"
    buf=gzip.decompress((root/f"{prefix}_2026-12-28.json.gz").read_bytes())
    saved=json.loads((root/f"{prefix}_audit_2026-12-28.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    rows=audit(json.loads(buf));assert [x["seed"] for x in rows]==seeds
    for a,b in zip(rows,saved["rows"],strict=True):
        for k in ("seed","variant","selection_reason","accepted","reference_physical_exact","prior_reference",
                  "guard","train_cost","train_candidate_cost","held_cost","held_candidate_cost"):
            assert a[k]==b[k]
        for k in ("chosen","eligible_silent","actual_capture"):assert a["train"][k]==b["train"][k]
        for name in ("certificate","credit"):
            if a[name] is None:assert b[name] is None
            else:
                keys=("status","writes","total_constraints") if name=="certificate" else ("eligible","added","violations","signal")
                for k in keys:assert a[name][k]==b[name][k]
        for k in ("held_before","held_after"):
            if a[k] is None:assert b[k] is None
            else:assert a[k]["arms"]==b[k]["arms"]
        if a["comparison"] is not None:
            for n,m in a["comparison"].items():
                assert {k:v for k,v in m.items() if k!="margin_rows"}=={k:v for k,v in b["comparison"][n].items() if k!="margin_rows"}
        if a["seed"]==1543:
            assert a["selection_reason"]=="no_new_staged_margin_violation" and a["certificate"] is None
        if a["seed"]==1549:
            assert a["accepted"] and a["guard"]["completed_gain"]==1
            assert a["comparison"]["learned_phase_aligned"]["known_losses"]==0
        if a["seed"]==1283:
            assert a["selection_reason"]=="base_not_certified" and a["certificate"] is None
        if a["seed"]==1463:
            assert a["accepted"] and a["reference_physical_exact"]
            row=next(d for d in a["comparison"]["learned_phase_aligned"]["margin_rows"] if d["key"]==5 and d["world"]=="pending" and d["stage"]=="second")
            assert row["before_eos_margin"]==pytest.approx(-.05252951,abs=1e-6)
            assert row["after_eos_margin"]==pytest.approx(-.02174783,abs=1e-6)
            assert row["before_argmax"]==row["after_argmax"]==31
            geom=next(d for d in a["geometric_transfer"]["rows"] if d["key"]==5 and d["world"]=="pending" and d["stage"]=="second")
            assert geom["same_target_train_neighbours"]==0 and geom["added_feature_span_fraction"]==pytest.approx(.87324464,abs=1e-6)
