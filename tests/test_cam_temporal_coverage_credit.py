"""Bounded triple-coverage admission and explicit larger certificate contract."""
import copy
import pytest
import torch

from ziwago.organism.trainer_handoff import data_sha256
from ziwago.research.cam_temporal_coverage_credit import temporal_coverage_banks,TRAIN_KEYS,WORLDS
from ziwago.research.cam_staged_source_credit import train_guard
from ziwago.research.cam_sparse_terminal_margin import SparseTerminalPolicy,solve_sparse_terminal_margin

def _synthetic():
    W=torch.arange(28,dtype=torch.float32).reshape(4,7)/100
    vocab=[10,20,30,40,50,60,70];eos=70
    X=torch.tensor([[0.,1.,0.,0.],[0.,0.,1.,0.]],dtype=torch.float32);Y=torch.tensor([1,0]);T=torch.tensor([[0.,2.,0.,0.]],dtype=torch.float32)
    def stage(x,source,*,pending=False,tick=1):
        z=x@W;ids=[] if pending else [source];norm=0. if pending else 1.
        o=dict(pos=0,prefix=[],q_sha="q",ticks=[tick],source_frame_sha256=["f"],delivery={},vocab=vocab,
               logits=z.tolist(),eventful=True,argmax=vocab[int(z.argmax())],logits_sha256=data_sha256(z),sources=ids,episodic_norm=norm,
               feature=x.tolist(),feature_sha256=data_sha256(x))
        raw=dict(position=0,prefix=[],query_sha256="q",ticks=[tick],frame_sha256=["f"],delivery={},vocab=vocab,
                 logits=o["logits"],eventful=True,argmax=o["argmax"],raw_logits_sha256=o["logits_sha256"])
        cue=dict(position=0,source_ids=ids,episodic_norm=norm,state="pending" if pending else "supported",scope_status="known",supported=not pending,
                 actual_direct_calls_at_cue=int(not pending),gate_attempts=int(not pending))
        st=dict(free=dict(raw_decisions=[raw],decision_ids=[o["argmax"],eos]),cues=[cue],decision=dict(status="known",allowed_ids=[source]),
                receipts=[] if pending else [{"actual_ids":[source]}],warm=[{"tick":tick-1}],query_identity="same",anchor_before="a" if pending else "b",anchor_after="b" if pending else "c")
        return st,[o]
    rows=[]
    for j in TRAIN_KEYS:
        for i,world in enumerate(WORLDS):
            v={"A":0,"B":1,"C":2,"pending":0,"pending_B":1,"pending_C":2}.get(world)
            target=None if v is None else vocab[3*(j%2)+v]
            x=torch.tensor([1.,j*.1,i*.1,1.]);src=3*j+(v if v is not None else 0)
            pending=world.startswith("pending")
            first,of=stage(x,src,pending=pending,tick=2)
            if pending:second,os=stage(x+torch.tensor([.1,0.,0.,0.]),src,tick=3)
            else:second=os=None
            a=dict(policy="eligible",retry_dwell="phase_aligned",first_events=not pending,state_restored=True,execution_permitted=False,
                   eos_id=eos,second=second,first=first,actual_retry_count=int(pending),
                   disposition=dict(eligible_incomplete=pending,admitted=pending,false_trip=False,missed_action=False))
            rows.append(dict(key=j,world=world,target=target,expected=str(target) if target is not None else None,
                             arms={"eligible_phase_aligned":a},observed={"eligible_phase_aligned":dict(first=of,second=os)}))
    return W,X,Y,T,rows,eos

def test_triplet_coverage_fixed_source_budget_and_no_held():
    W,X,Y,T,rows,eos=_synthetic()
    A,B,d=temporal_coverage_banks(W,X,Y,T,rows,eos)
    assert d["added"]==12 and d["adopted_triplets"]==4 and d["distinct_selected_triplet_targets"]==6
    assert d["order"]==[0,1,2,3] and d["changed"]
    for bank in (A,B):
        assert len(bank[0])==len(X)+12 and torch.equal(bank[0][:len(X)],X) and torch.equal(bank[1][:len(Y)],Y) and torch.equal(bank[2],T)
    bad=copy.deepcopy(rows);bad[0]["key"]=6
    with pytest.raises(ValueError,match="54-case"):temporal_coverage_banks(W,X,Y,T,bad,eos)
    bad=copy.deepcopy(rows);bad[-1]["target"]=10
    with pytest.raises(ValueError,match="version"):temporal_coverage_banks(W,X,Y,T,bad,eos)

def test_missing_triplet_and_expanded_guard():
    W,X,Y,T,rows,eos=_synthetic()
    r=next(r for r in rows if r["key"]==0 and r["world"]=="pending_C")
    r["arms"]["eligible_phase_aligned"]["second"]["receipts"][0]["actual_ids"]=[99]
    _,_,d=temporal_coverage_banks(W,X,Y,T,rows,eos)
    assert d["triplets"][0]["status"]=="not_complete_supported_triplet" and 0 not in d["order"]
    a=copy.deepcopy(rows);assert train_guard(rows,a,eos,80,90,expanded=True)["admitted"]
    a[-1]["arms"]["eligible_phase_aligned"]["second"]["free"]["decision_ids"]=[90,eos]
    g=train_guard(rows,a,eos,80,90,expanded=True)
    assert not g["admitted"] and any(x["reason"]=="new_repeat_action_after_support" for x in g["failures"])
    with pytest.raises(ValueError,match="Full TRAIN"):train_guard(rows[:-1],a[:-1],eos,80,90,expanded=True)

def test_expanded_sparse_certificate_all_terminal_rows_explicit_only():
    W=torch.tensor([[1.,0.,-1.],[-1.,0.,1.]],dtype=torch.float32)
    X=torch.tensor([[1.,0.]]*50,dtype=torch.float32);Y=torch.zeros(50,dtype=torch.long)
    T=torch.tensor([[0.,1.]]*12,dtype=torch.float32)
    with pytest.raises(ValueError):solve_sparse_terminal_margin(W,X,Y,T,2,SparseTerminalPolicy())
    with pytest.raises(ValueError):SparseTerminalPolicy(terminal_cap=24)
    C,r=solve_sparse_terminal_margin(W,X,Y,T,2,SparseTerminalPolicy(fit_cap=96,terminal_cap=24))
    assert C is None and r["status"]=="already_satisfied" and r["terminal_rows"]==12 and r["terminal_cap"]==24
    assert r["total_constraints"]==(50+12)*2+2*12*3


def test_mixed_rowspace_preserves_energy_initial_logits_and_joint_budget():
    import math
    import numpy as np
    from tools.probes.cam_temporal_factorized_envelope import compress,lift_scan
    W=np.asarray([[1.,0.,-1.],[-1.,0.,1.]],np.float32)
    X=np.asarray([[1.,0.],[1.,0.]],np.float32);Y=np.asarray([0,0],np.int64);T=np.asarray([[0.,1.]],np.float32)
    groups=["supported_first","invalid_first","later"]
    b,V,xx,tt=compress(W,X,T,groups,"mixed_state_position")
    A=np.concatenate((xx,tt));Z=np.concatenate((X,T))
    assert np.allclose(np.linalg.norm(A,axis=1),np.linalg.norm(Z,axis=1),atol=1e-6)
    assert np.allclose(A@V,Z@W,atol=1e-6)
    C=V.copy();shared=b[0];assert shared["group"]=="shared_residual"
    C[shared["offset"],0]+=.1
    r=lift_scan(W,X,Y,T,2,groups,b,V,C)
    assert r["joint_lifted_radius"]==pytest.approx(.1,abs=1e-6)
    assert r["full_original_witness"] and r["native_fp32_lower"]>0


@pytest.mark.parametrize("cohort,seeds",[("primary",[1597,1601,1607]),("simplex",[1597,1601])])
def test_archived_expanded_actual_temporal_coverage(cohort,seeds,monkeypatch):
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_temporal_coverage_credit_audit import audit,check_archived_observation
    from ziwago.research import cam_temporal_coverage_credit,cam_symmetric_pending_credit
    # The archive has already been independently authenticated below. Only
    # the detached historical selection replay uses portable numerical
    # verification; real native capture and every live gate remain exact.
    monkeypatch.setattr(cam_temporal_coverage_credit,"_check_observation",check_archived_observation)
    monkeypatch.setattr(cam_symmetric_pending_credit,"_check_observation",check_archived_observation)
    def compare(a,b):
        if isinstance(a,dict):
            assert a.keys()==b.keys()
            for k,v in a.items():
                if k=="norm":assert v==pytest.approx(b[k],abs=2e-6,rel=1e-7)
                else:compare(v,b[k])
        elif isinstance(a,list):
            assert len(a)==len(b)
            for x,y in zip(a,b,strict=True):compare(x,y)
        else:assert a==b
    root=Path(__file__).resolve().parents[1]/"docs"/"archive"
    prefix=f"cam_phase119_temporal_coverage_{cohort}"
    buf=gzip.decompress((root/f"{prefix}_2026-12-28.json.gz").read_bytes());raw=json.loads(buf)
    saved=json.loads((root/f"{prefix}_audit_2026-12-28.json").read_text())
    assert hashlib.sha256(buf).hexdigest()==saved["raw_sha256"]
    result=audit(raw);assert [r["seed"] for r in result]==seeds
    for f,a,b in zip(raw["fixtures"],result,saved["rows"],strict=True):
        assert a["availability_mode"]==b["availability_mode"] and a["train"]["chosen"] is None
        assert a["held_before"]["arms"]==b["held_before"]["arms"]
        assert a["train_cost"]==b["train_cost"] and a["held_cost"]==b["held_cost"]
        assert a["dual_diagnosis"]["upper"]<0 and a["dual_diagnosis"]["approximate_radius_floor"]>2
        assert all(q["certificate"] is None and not q["accepted"] and q["held_after"] is None for q in a["arms"].values())
        # Actual physical TRAIN observations, but deliberately detached and
        # only to verify candidate bank coverage; global base is infeasible.
        sel=f["train_attempts"][-1];m={(r["key"],r["world"]):r for r in sel["fit"]};vocab=sel["fit"][0]["observed"][0]["vocab"]
        W=torch.tensor(f["projector"],dtype=torch.float32)
        X=torch.tensor([m[j,w]["conditional"][p]["feature"] for j,w,p in sel["selected"]],dtype=torch.float32)
        Y=torch.tensor([vocab.index(m[j,w]["target"] if p==0 else f["eos_id"]) for j,w,p in sel["selected"]])
        T=torch.tensor([m[j,w]["conditional"][p]["feature"] for j,w,p in sel["protected"]],dtype=torch.float32)
        A,B,credit=temporal_coverage_banks(W,X,Y,T,f["train_before"],f["eos_id"])
        compare(credit,a["unadmitted_coverage"]);compare(credit,b["unadmitted_coverage"])
        assert credit["distinct_selected_triplet_targets"]==6 and 0<credit["added"]<=12
        for bank in (A,B):
            assert len(bank[0])==len(X)+credit["added"] and torch.equal(bank[0][:len(X)],X) and torch.equal(bank[1][:len(Y)],Y) and torch.equal(bank[2],T)

def test_archived_detached_capacity_and_factorization_envelopes():
    import gzip,hashlib,json
    from pathlib import Path
    from tools.probes.cam_temporal_capacity_envelope import audit as capacity
    from tools.probes.cam_temporal_factorized_envelope import audit as factorized
    root=Path(__file__).resolve().parents[1]/"docs"/"archive"
    buf=gzip.decompress((root/"cam_phase119_temporal_coverage_primary_2026-12-28.json.gz").read_bytes())
    raw=json.loads(buf);sha=hashlib.sha256(buf).hexdigest()
    d=json.loads((root/"cam_phase119_temporal_capacity_envelope_2026-12-28.json").read_text())
    a=capacity(raw,d,sha)
    assert all(r["cases"]["content_only"]["status"]=="certified_feasible" for r in a)
    assert all(r["cases"]["first_two_keys"]["status"]=="certified_infeasible" for r in a)
    r=json.loads(gzip.decompress((root/"cam_phase119_temporal_factorized_envelope_2026-12-28.json.gz").read_bytes()))
    b=factorized(raw,r,sha)
    assert all(all(x["status"]=="certified_infeasible" for x in t["cases"].values()) for t in b)
    assert all(t["cases"]["shared"]["compressed_dimension"]==72 for t in b)


def test_portable_archived_projection_bound_remains_strict_about_receipts():
    from tools.probes.cam_temporal_coverage_credit_audit import check_archived_observation
    from ziwago.research.cam_staged_source_credit import _check_observation
    W,_,_,_,rows,_=_synthetic()
    row=rows[0];st=row["arms"]["eligible_phase_aligned"]["first"];obs=row["observed"]["eligible_phase_aligned"]["first"]
    _check_observation(W,st,obs);check_archived_observation(W,st,obs)
    # One ULP difference can be a different CPU reduction order; it is
    # tolerated only in archive replay when both exact receipt hashes bind.
    o=obs[0];r=st["free"]["raw_decisions"][0]
    z=torch.tensor(o["logits"]);z[0]=torch.nextafter(z[0],torch.tensor(float("inf")))
    o["logits"]=r["logits"]=z.tolist();o["logits_sha256"]=r["raw_logits_sha256"]=data_sha256(z)
    check_archived_observation(W,st,obs)
    with pytest.raises(ValueError,match="Feature, logits"):_check_observation(W,st,obs)
    z[0]+=.001;o["logits"]=r["logits"]=z.tolist();o["logits_sha256"]=r["raw_logits_sha256"]=data_sha256(z)
    with pytest.raises(AssertionError):check_archived_observation(W,st,obs)
    r["raw_logits_sha256"]="wrong"
    with pytest.raises(AssertionError):check_archived_observation(W,st,obs)
