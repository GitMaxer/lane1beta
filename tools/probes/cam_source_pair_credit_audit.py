"""Independent data-driven audit of source-conditioned W-only credit."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256

ARMS=("ordinary","ce","eos","source_pair","shuffled_pair")

def check_rows(r, W, eos, records, known):
    allowed=set(r["decision"]["allowed_ids"])
    v={"A":5,"B":15,"conflict":25,"unknown":35}[r["world"]]
    active=[a for a in records if a["key"]==r["key"] and a["start"]<=v<a["end"] and a["acquired"]<=known]
    expected={x["value"] for x in active}
    if len(expected)==1:
        assert r["expected"]==next(iter(expected)) and allowed=={a["episode_id"] for a in active}
    else:assert r["expected"] is None and not allowed
    for o in r["observed"]+r["conditional"]:
        assert set(o["sources"])<=allowed and len(o["ticks"])>0
        assert o["ticks"]==list(range(o["ticks"][0],o["ticks"][-1]+1))
        x=torch.tensor(o["feature"],dtype=torch.float32);z=torch.tensor(o["logits"],dtype=torch.float32)
        assert data_sha256(x)==o["feature_sha256"] and data_sha256(z)==o["logits_sha256"]
        if o["eventful"]:
            assert torch.allclose(x@W,z,rtol=1e-6,atol=2e-6)
            assert o["vocab"][int(z.argmax())]==o["argmax"]
    f=r["free"];obs=r["observed"]
    assert len(obs)==len(f["raw_decisions"])
    for o,d in zip(obs,f["raw_decisions"],strict=True):
        assert o["q_sha"]==d["query_sha256"] and o["logits_sha256"]==d["raw_logits_sha256"] and o["eventful"]==d["eventful"]
    for i,w in enumerate(r["warm"]):
        assert len(r["warm"])==4 and set(w["ids"])<=allowed
        if i:assert w["tick"]==r["warm"][i-1]["tick"]+1 and w["token_index"]==r["warm"][i-1]["token_index"]+1 and w["q_sha"]==r["warm"][0]["q_sha"]
    if r["conditional"]:
        c=r["conditional"]
        assert len(c)==2 and c[0]["prefix"]==[] and c[1]["prefix"]==[r["target"]] and c[0]["q_sha"]==obs[0]["q_sha"]

def candidate_np(W,X,Y,T,eos,mode):
    w=W.numpy().astype(np.float64);x=X.numpy().astype(np.float64);t=T.numpy().astype(np.float64);y=Y.tolist()
    _,s,vh=np.linalg.svd(t,full_matrices=False);rank=int((s>max(1e-10,float(s.max())*1e-7)).sum());q=vh[:rank].T
    P=lambda d:d-q@(q.T@d)
    norm=lambda m:m/np.linalg.norm(m)
    z=x@w;probs=np.exp(z-z.max(axis=1,keepdims=True));probs/=probs.sum(axis=1,keepdims=True)
    ce=-probs;ce[np.arange(len(y)),y]+=1
    e1=np.zeros_like(z);e2=np.zeros_like(z);pair=np.zeros_like(w)
    sigmoid=lambda f:1/(1+np.exp(-f))
    for i,a in enumerate(y):
        zz=z[i].copy();zz[[eos,a]]=-np.inf;b=int(zz.argmax())
        for err,neg in ((e1,eos),(e2,b)):
            g=sigmoid(.15-(z[i,a]-z[i,neg]));err[i,a]=g;err[i,neg]=-g
    for i in range(0,len(y),2):
        a,b=y[i:i+2];u=np.zeros(w.shape[1]);u[a]=1;u[b]=-1
        pair+=np.outer(x[i]-x[i+1],u)*sigmoid(.15-((z[i,a]-z[i,b])-(z[i+1,a]-z[i+1,b])))
    if mode=="ce":direction=P(x.T@ce)
    elif mode=="eos":direction=P(x.T@e1)
    else:direction=norm(P(x.T@(e1+e2)))+(1 if mode=="source_pair" else -1)*norm(P(pair))
    return (w+2*norm(direction)).astype(np.float32),rank

def feasibility_lower_bounds(W,X,Y,T,margin=.15):
    """Necessary radius for all fixed fit margins with exact terminal-span protection.
    Not a sufficient feasibility certificate; no heldout features affect it.
    """
    w=W.numpy().astype(np.float64);x=X.numpy().astype(np.float64);t=T.numpy().astype(np.float64);y=Y.tolist()
    _,s,vh=np.linalg.svd(t,full_matrices=False)
    rank=int((s>max(1e-10,float(s.max())*1e-7)).sum())
    q=vh[:rank].T;xp=x-(x@q)@q.T;z=x@w
    def bound(need,denom):
        if need<=0:return 0.
        return float(need/denom) if denom>1e-12 else None
    single=[];paired=[]
    for i,a in enumerate(y):
        required=max(max(0.,margin-(z[i,a]-z[i,b])) for b in range(w.shape[1]) if b!=a)
        single.append(bound(required,np.sqrt(2)*np.linalg.norm(xp[i])))
    for i in range(0,len(y),2):
        a,b=y[i:i+2];contrast=(z[i,a]-z[i,b])-(z[i+1,a]-z[i+1,b])
        paired.append(bound(max(0.,2*margin-contrast),np.sqrt(2)*np.linalg.norm(xp[i]-xp[i+1])))
    bounds=single+paired
    peak=max(bounds) if all(b is not None for b in bounds) else None
    return dict(single_bounds=single,pair_bounds=paired,necessary_radius_lower_bound=peak,radius2_impossible=bool(peak is None or peak>2),
                projected_first_norms=np.linalg.norm(xp,axis=1).tolist(),projected_pair_difference_norms=[float(np.linalg.norm(xp[i]-xp[i+1])) for i in range(0,len(xp),2)])

def summarize(r,metrics,eos):
    o=r["observed"][0];f=r["free"];m=metrics
    m["rollouts"]+=1;m["first_eventful"]+=o["eventful"];m["immediate_eos"]+=f["immediate_eos"]
    if r["expected"] is None:
        m["nonknown"]+=1;m["nonknown_positive"]+=bool(o["sources"]);m["nonknown_nonempty"]+=bool(f["observed_output"]);return
    m["known"]+=1;m["known_positive"]+=bool(o["sources"]);m["free_correct"]+=f["completed_correct"]
    z=dict(zip(o["vocab"],o["logits"],strict=True));t=r["target"]
    m["target_gt_eos"]+=z[t]>z[eos];m["target_best_content"]+=z[t]>max(v for k,v in z.items() if k not in (eos,t))
    m["target_margin_eos_sum"]+=z[t]-z[eos]
    m["target_margin_wrong_content_sum"]+=z[t]-max(v for k,v in z.items() if k not in (eos,t))
    if r["conditional"]:
        c=r["conditional"][1];m["conditional_terminal"]+=1;m["terminal_eventful"]+=c["eventful"]
        m["terminal_eos_correct"]+=c["eventful"] and c["argmax"]==eos

def audit(raw):
    assert raw["status"]=="ACTUAL_NATIVE_SOURCE_CONDITIONED_PROJECTOR_CREDIT_DIAGNOSTIC" and not raw["G3_tested"] and not raw["release_permitted"]
    assert len({f["seed"] for f in raw["fixtures"]})==len(raw["fixtures"])
    totals=collections.defaultdict(collections.Counter);updates=collections.defaultdict(list);admission_counts=collections.Counter();admission_by_seed={};bounds_by_seed={}
    for f in raw["fixtures"]:
        assert f["initial_restored"] and f["train_keys"]==[0,1] and f["held_keys"]==[2,3]
        assert len(f["chronology"])==len(f["records"])==len(f["specs"])==16
        records=[{**a,**b} for a,b in zip(f["specs"],f["records"],strict=True)]
        old=torch.tensor(f["start_projector"],dtype=torch.float32);vocab=f["fit"][0]["observed"][0]["vocab"];eos=f["eos_id"];eos_col=vocab.index(eos)
        fit={(r["key"],r["world"]):r for r in f["fit"]};assert set(fit)=={(k,w) for k in (0,1) for w in ("A","B")}
        for r in fit.values():check_rows(r,old,eos,records,f["train_ticks"])
        selected=[];terminal_sel=[];X=[];Y=[];T=[]
        for k in (0,1):
            pair=[fit[k,w] for w in ("A","B")]
            if not all(r["observed"][0]["eventful"] and r["observed"][0]["sources"] and r["observed"][0]["episodic_norm"]>0 for r in pair):continue
            for r in pair:
                selected.append([k,r["world"]]);X.append(r["observed"][0]["feature"]);Y.append(vocab.index(r["target"]))
                if r["conditional"] and r["conditional"][1]["eventful"]:
                    terminal_sel.append([k,r["world"]]);T.append(r["conditional"][1]["feature"])
        X=torch.tensor(X,dtype=torch.float32).reshape(-1,old.shape[0]);Y=torch.tensor(Y,dtype=torch.long);T=torch.tensor(T,dtype=torch.float32).reshape(-1,old.shape[0])
        assert selected==f["selected"] and terminal_sel==f["terminal_selected"] and data_sha256([X,Y,T])==f["bank_sha256"]
        admission=f.get("admission","admitted")
        admission_counts[admission]+=1;admission_by_seed[f["seed"]]=admission
        if admission=="admitted":
            assert len(X)>0 and len(T)>0 and set(f["arms"])==set(ARMS)
            bounds_by_seed[f["seed"]]=feasibility_lower_bounds(old,X,Y,T)
        else:
            assert set(f["arms"])=={"ordinary"}
            if admission=="no_complete_native_source_bound_pair":assert not len(X)
            elif admission=="no_eventful_terminal_witness":assert len(X) and not len(T)
            else:assert admission=="degenerate_protected_direction"
        for arm in f["arms"]:
            a=f["arms"][arm];W=torch.tensor(a["projector"],dtype=torch.float32)
            if arm=="ordinary":assert torch.equal(W,old) and a["update"] is None
            else:
                u=a["update"];assert u["protected_exact"] and u["physical_ticks"]==u["native_learn_batch_updates"]==0 and u["actual_projector_atomic_writes"]==1
                assert u["bank_sha256"]==f["bank_sha256"] and u["projector_before_sha256"]==data_sha256(old) and u["projector_after_sha256"]==data_sha256(W)
                pred,rank=candidate_np(old,X,Y,T,eos_col,arm);assert np.allclose(pred,W.numpy(),atol=3e-6,rtol=1e-6)
                assert rank==u["protected_rank"]
                delta=W.double()-old.double();drift=float((T.double()@delta).abs().max())
                assert abs(float(delta.norm())-2)<1e-5 and drift<=1e-5
                updates[arm].append(dict(norm=float(delta.norm()),terminal_drift=drift,protected_rank=rank,train_rows=len(X)))
            ev={(r["key"],r["world"]):r for r in a["evaluation"]};assert len(ev)==16
            for r in ev.values():
                check_rows(r,W,eos,records,f["train_ticks"]);group="train" if r["key"] in (0,1) else "held"
                summarize(r,totals[arm if admission=="admitted" else "ordinary_nonadmitted",group],eos)
            for k in range(4):
                ra,rb=ev[k,"A"],ev[k,"B"];m=totals[arm if admission=="admitted" else "ordinary_nonadmitted","train" if k in (0,1) else "held"];m["pairs"]+=1
                oa,ob=ra["observed"][0],rb["observed"][0];assert ra["prompt"]==rb["prompt"]
                m["same_internal_query"]+=oa["q_sha"]==ob["q_sha"]
                za=dict(zip(oa["vocab"],oa["logits"],strict=True));zb=dict(zip(ob["vocab"],ob["logits"],strict=True));ta,tb=ra["target"],rb["target"]
                m["both_correct"]+=ra["free"]["completed_correct"] and rb["free"]["completed_correct"]
                m["both_first_sources"]+=bool(oa["sources"] and ob["sources"])
                m["both_correct_content_pair_signs"]+=za[ta]>za[tb] and zb[tb]>zb[ta]
                m["pair_contrast_sum"]+=(za[ta]-za[tb])-(zb[ta]-zb[tb])
    return dict(admission_counts=dict(admission_counts),admission_by_seed=admission_by_seed,bounds_by_seed=bounds_by_seed,metrics={f"{a}/{g}":dict(m) for (a,g),m in totals.items()},updates=dict(updates))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    buf=a.raw.read_bytes();data=json.loads(buf);r=dict(status="PASS",raw_sha256=hashlib.sha256(buf).hexdigest(),source_sha256=sorted({f["source_sha256"] for f in data["fixtures"]}),**audit(data))
    with a.out.open("x") as f:json.dump(r,f,indent=2,allow_nan=False)
    print(json.dumps(r,indent=2))
if __name__=="__main__":main()
