"""Independent numerical and native receipt audit for certified max-min experiment."""
import argparse,collections,copy,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
from tools.probes.cam_source_pair_credit_audit import audit as previous_audit,check_rows,summarize

def prior_view(raw,only=None):
    rows=[]
    for f in raw["fixtures"]:
        if only is not None and f["seed"] not in only:continue
        row={**f,"arms":{k:v for k,v in f["arms"].items() if k!="maxmin"}}
        rows.append(row)
    if not rows:return None
    return dict(raw,status="ACTUAL_NATIVE_SOURCE_CONDITIONED_PROJECTOR_CREDIT_DIAGNOSTIC",fixtures=rows)

def verify_certificate(f):
    r=f["arms"]["maxmin"];u=r["update"]
    assert u==f["certificate"] and u["protected_exact"] and u["physical_ticks"]==u["native_learn_batch_updates"]==0
    assert u["radius"]==2 and u["margin"]==.15 and 0<=u["iterations"]<=1024
    old=torch.tensor(f["start_projector"],dtype=torch.float32);W=torch.tensor(r["projector"],dtype=torch.float32)
    fit={(v["key"],v["world"]):v for v in f["fit"]};vocab=f["fit"][0]["observed"][0]["vocab"]
    X=torch.tensor([fit[tuple(k)]["observed"][0]["feature"] for k in f["selected"]],dtype=torch.float32)
    Y=torch.tensor([vocab.index(fit[tuple(k)]["target"]) for k in f["selected"]],dtype=torch.long)
    T=torch.tensor([fit[tuple(k)]["conditional"][1]["feature"] for k in f["terminal_selected"]],dtype=torch.float32)
    assert data_sha256([X,Y,T])==f["bank_sha256"]==u["bank_sha256"]
    assert data_sha256(old)==u["projector_before_sha256"] and data_sha256(W)==u["projector_after_sha256"]
    w=old.numpy().astype(np.float64);x=X.numpy().astype(np.float64);t=T.numpy().astype(np.float64);y=Y.tolist()
    _,s,Vh=np.linalg.svd(t,full_matrices=False)
    rank=int((s>max(1e-10,float(s.max())*1e-7)).sum());assert rank==u["protected_rank"]
    Q=Vh[:rank].T;xp=x-(x@Q)@Q.T;z=x@w
    lam=np.asarray(u["simplex_weights"],dtype=np.float64)
    assert len(lam)==u["constraints"]==len(y)*(len(vocab)-1) and np.isfinite(lam).all() and (lam>=0).all() and abs(lam.sum()-1)<1e-10
    k=0;g=[];rows=[];dual=np.zeros_like(w)
    for i,ti in enumerate(y):
        for j in range(len(vocab)):
            if j==ti:continue
            g.append(z[i,ti]-z[i,j]);rows.append((i,ti,j))
            dual[:,ti]+=lam[k]*xp[i];dual[:,j]-=lam[k]*xp[i];k+=1
    nn=np.linalg.norm(dual);a0=float(lam@np.asarray(g));upper=a0+2*nn
    delta=dual*(2*(1-1e-6)/nn) if nn>1e-14 else np.zeros_like(w)
    candidate=(w+delta).astype(np.float32);actual=candidate.astype(np.float64)-w
    lower=min(float((x@candidate.astype(np.float64))[i,ti]-(x@candidate.astype(np.float64))[i,j]) for i,ti,j in rows)
    norm=float(np.linalg.norm(actual));drift=float(np.max(np.abs(t@actual)))
    assert abs(a0-u["dual_a"])<1e-7 and abs(nn-u["dual_b"])<1e-7 and abs(upper-u["dual_upper"])<1e-7
    assert abs(lower-u["rounded_primal_lower"])<2e-6 and abs(norm-u["rounded_candidate_norm"])<2e-6 and abs(drift-u["protected_terminal_max_logit_drift"])<2e-6
    support=[dict(row=i,target=ti,rival=j,weight=float(l)) for (i,ti,j),l in zip(rows,lam,strict=True) if l>1e-12]
    assert support==u["dual_support"]
    # Reconstruct the native per-row FP32 arithmetic guard. Pilot before
    # this guard is retained as exploratory with its old source package.
    cb=torch.from_numpy(candidate.copy())
    fpre=torch.stack([row@old for row in X]);fpost=torch.stack([row@cb for row in X])
    native_pre=min(float(fpre[i,ti]-fpre[i,j]) for i,ti,j in rows)
    native_lower=min(float(fpost[i,ti]-fpost[i,j]) for i,ti,j in rows)
    native_drift=float((torch.stack([row@cb for row in T])-torch.stack([row@old for row in T])).abs().max())
    if "native_fp32_primal_lower" in u:
        assert abs(native_lower-u["native_fp32_primal_lower"])<2e-6 and abs(native_pre-u["native_fp32_original_min_margin"])<2e-6
        assert abs(native_drift-u["native_fp32_terminal_max_logit_drift"])<2e-6
        admissible_pre=min(min(g),native_pre)
        admissible_lower=min(lower,native_lower)
        admissible_drift=max(drift,native_drift)
    else:
        admissible_pre=min(g);admissible_lower=lower;admissible_drift=drift
    if admissible_pre>=.15:status="already_satisfied"
    elif norm<=2+1e-8 and admissible_drift<=1e-5 and admissible_lower>=.150001:status="certified_feasible"
    elif upper<.15-1e-5:status="certified_infeasible"
    else:status="unresolved_no_write"
    assert status==u["status"],(status,u["status"])
    if status=="certified_feasible":
        assert u["actual_projector_atomic_writes"]==1 and not r["ordinary_reference"] and len(r["evaluation"])==16
        assert np.allclose(candidate,W.numpy(),atol=2e-6,rtol=1e-6)
        assert abs(float((W.double()-old.double()).norm())-2)<1e-5
    else:
        assert u["actual_projector_atomic_writes"]==0 and torch.equal(W,old) and r["ordinary_reference"] and not r["evaluation"]
    return dict(seed=f["seed"],status=status,lower=lower,upper=float(upper),tightness=float(upper-lower),norm=norm,drift=drift,native_fp32_lower=native_lower,native_fp32_terminal_drift=native_drift,iterations=u["iterations"])

def metrics_on(f,arm,rows):
    """Actual rows only, or explicitly marked ordinary reference for policy ITT."""
    totals=collections.defaultdict(collections.Counter)
    W=torch.tensor(f["arms"][arm]["projector"],dtype=torch.float32);eos=f["eos_id"]
    records=[{**a,**b} for a,b in zip(f["specs"],f["records"],strict=True)]
    ev={(r["key"],r["world"]):r for r in rows};assert len(ev)==16
    for r in ev.values():
        check_rows(r,W,eos,records,f["train_ticks"]);g="train" if r["key"] in (0,1) else "held"
        summarize(r,totals[g],eos)
    for k in range(4):
        ra,rb=ev[k,"A"],ev[k,"B"];m=totals["train" if k in (0,1) else "held"];m["pairs"]+=1
        oa,ob=ra["observed"][0],rb["observed"][0];assert ra["prompt"]==rb["prompt"]
        za=dict(zip(oa["vocab"],oa["logits"],strict=True));zb=dict(zip(ob["vocab"],ob["logits"],strict=True));ta,tb=ra["target"],rb["target"]
        m["both_correct"]+=ra["free"]["completed_correct"] and rb["free"]["completed_correct"]
        m["both_first_sources"]+=bool(oa["sources"] and ob["sources"])
        m["both_correct_content_pair_signs"]+=za[ta]>za[tb] and zb[tb]>zb[ta]
        m["pair_contrast_sum"]+=(za[ta]-za[tb])-(zb[ta]-zb[tb])
    return totals

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_CERTIFIED_MAXMIN_CREDIT_DIAGNOSTIC" and not raw["G3_tested"] and not raw["release_permitted"]
    # Existing independent audit requalifies all baseline/control writes.
    controls=previous_audit(prior_view(raw));certificates=[];feasible=set()
    intent=collections.defaultdict(collections.Counter);actual=collections.defaultdict(collections.Counter);status=collections.Counter()
    for f in raw["fixtures"]:
        if f["admission"]!="admitted":
            assert f["certificate"] is None and set(f["arms"])=={"ordinary"}
            s=f["admission"];arm="ordinary";certificates.append(dict(seed=f["seed"],status=s))
        else:
            c=verify_certificate(f);s=c["status"];certificates.append(c)
            if f["seed"]!=1021:assert "native_fp32_primal_lower" in f["certificate"]
            if s=="certified_feasible":arm="maxmin";feasible.add(f["seed"])
            else:arm="ordinary"
        status[s]+=1
        result=metrics_on(f,arm,f["arms"][arm]["evaluation"])
        for g,m in result.items():
            intent[g].update(m)
            if arm=="maxmin":actual[g].update(m)
    return dict(status_counts=dict(status),certificates=certificates,all_source_admitted_controls=controls,
        feasible_matched_controls=(previous_audit(prior_view(raw,feasible)) if feasible else None),
        maxmin_actual_write_metrics={k:dict(v) for k,v in actual.items()},
        maxmin_policy_intent_to_treat_metrics={k:dict(v) for k,v in intent.items()},
        intent_to_treat_no_write_uses_ordinary_reference=True)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes();data=json.loads(buf);r=dict(status="PASS",raw_sha256=hashlib.sha256(buf).hexdigest(),source_sha256=sorted({f["source_sha256"] for f in data["fixtures"]}),**audit(data))
    with a.out.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
