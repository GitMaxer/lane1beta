"""Actual Y64 cross-phase failure localization; no teacher/read intervention."""
import argparse,base64,hashlib,json
from collections import Counter
from pathlib import Path
import numpy as np
import torch
from ziwago.organism.trainer_handoff import data_sha256
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
    b=base64.b64decode(r["b64"],validate=True)
    assert sha(b)==r["sha256"]
    return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).copy()
def norm(a):return float(np.linalg.norm(a.astype(np.float64)))
def cosine(a,b):
    na,nb=norm(a),norm(b)
    return float(a.astype(np.float64)@b.astype(np.float64)/(na*nb)) if na and nb else None
def classification(scores,target,known):
    assert np.isfinite(scores).all() and len(scores)==50257
    winner=int(scores.argmax()); rival=scores.copy();rival[target]=-np.inf
    return dict(winner=winner,margin=float(scores[target])-float(rival.max()),error_kind="correct_onset" if winner==target else "EOS" if winner==50256 else "known_other_content" if winner in known else "outside_content")
def read(path):
    H=hashlib.sha256();features={};P={};cases=None;t=None;contexts={}
    for l in path.open("rb"):
        H.update(l);d=json.loads(l);st=d["stage"]
        if st=="start":
            cases={c["key"]:c for c in d["cases"]};known={x for c in cases.values() if c["response_ids"] for x in c["response_ids"]}
        elif st=="population_gain" and d["kind"]=="feature" and not d["training"] and d["source"]:
            a=decode(d["after"]);features[(d["source"],data_sha256(torch.from_numpy(a)))]=a
        elif st=="panel" and d["tag"].startswith("phase-"):
            k=d["key"];ph=int(d["tag"].split("-")[1]);r=d["ranks"][0];assert r["eventful"] and r["position"]==0
            x=features[(k,r["feature_sha256"])];b=base64.b64decode(r["score_f32_b64"],validate=True);assert sha(b)==r["score_f32_sha256"]
            scores=np.frombuffer(b,np.float32);target=cases[k]["response_ids"][0];c=classification(scores,target,known)
            assert c["winner"]==r["winner"]==d["actual"]["decision_ids"][0] and abs(c["margin"]-r["margin"])<2e-6
            rows=[s["row"]for s in d["scoped"] if s["stage"]=="relation_selected" and s["authority"]]
            assert len(rows)<=1;row=rows[0]if rows else None
            expected=d["actual"]["decision_ids"]==[target,50256] and d["actual"]["learned_eos"] and d["actual"]["eventless_decisions"]==0 and d["actual"]["observed_output"].strip()==cases[k]["response"]
            assert expected==d["exact"]
            P[ph,k]=dict(x=x,target=target,exact=expected,context=int(k.split("-")[1]),row=row,feature_sha=r["feature_sha256"],score_sha=r["score_f32_sha256"],**c)
        elif st=="terminal":t=d
    assert t["status"]=="COMPLETE" and len(P)==180 and all(sum(p["exact"]for (ph,k),p in P.items()if ph==i)==t["phases"][i-1]["exact"]for i in range(1,5))
    return H.hexdigest(),t,P
def transition(a,b):
    return dict(from_exact=a["exact"],to_exact=b["exact"],authority_row_same=a["row"] is not None and a["row"]==b["row"],exact_feature_same=a["feature_sha"]==b["feature_sha"],score_same=a["score_sha"]==b["score_sha"],feature_cos=cosine(a["x"],b["x"]),read_delta_norm=norm(a["x"][:384]-b["x"][:384]),population_delta_norm=norm(a["x"][384:512]-b["x"][384:512]),aux_delta_norm=norm(a["x"][512:]-b["x"][512:]),margin_delta=b["margin"]-a["margin"],before_margin=a["margin"],after_margin=b["margin"],error_kind=b["error_kind"],winner=b["winner"],target=b["target"])
def geometry(P,ph):
    ks=sorted(k for n,k in P if n==ph);r=[P[ph,k]for k in ks];X=np.stack([x["x"]for x in r]).astype(np.float64);Y=X/np.maximum(np.linalg.norm(X,axis=1,keepdims=True),1e-300);S=Y@Y.T
    eq=0;bad=0;nearest=[];mins=[]
    for i,x in enumerate(r):
        for j in range(i):
            z=r[j]
            if x["context"]!=z["context"] and x["target"]!=z["target"] and x["feature_sha"]==z["feature_sha"]:eq+=1
        good=[j for j,z in enumerate(r)if i!=j and x["target"]==z["target"]]
        diff=[j for j,z in enumerate(r)if i!=j and x["target"]!=z["target"] and x["context"]!=z["context"]]
        if good and diff:
            g=max(S[i,j]for j in good);b=max(S[i,j]for j in diff);bad+=int(b>=g);mins.append(float(g-b))
    return dict(probes=len(r),cross_context_cross_target_exact_collisions=eq,rank=int(np.linalg.matrix_rank(X)),nearest_comparable=len(mins),nearest_cross_context_wrong_target_not_further=bad,min_geometry_gap=min(mins)if mins else None,unique_source_rows=len({x["row"]for x in r if x["row"] is not None}))
def run(path):
    h,t,P=read(path);phases=[];trans=[]
    for ph in range(1,5):
        phase=[v for (n,k),v in P.items()if n==ph];kinds=Counter(v["error_kind"]for v in phase)
        phases.append(dict(phase=ph,errors=dict(kinds),exact=sum(v["exact"]for v in phase),**geometry(P,ph)))
        if ph==1:continue
        for n,k in sorted(P):
            if n==ph and (ph-1,k)in P:trans.append(dict(phase=ph,key=k,**transition(P[ph-1,k],P[ph,k])))
    loss=[z for z in trans if z["from_exact"] and not z["to_exact"]]
    return dict(arm=t["arm"],seed=t["seed"],raw_sha256=h,phases=phases,transitions=trans,losses=dict(count=len(loss),same_source=sum(x["authority_row_same"]for x in loss),same_feature=sum(x["exact_feature_same"]for x in loss),types=dict(Counter(x["error_kind"]for x in loss))),execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",required=True,type=Path);a=p.parse_args();torch.set_num_threads(1);R=[run(x)for x in a.raw]
    with a.out.open("x")as f:json.dump(R,f,sort_keys=True,indent=2);f.write("\n")
    for r in R:
        print(r["arm"],r["losses"],r["phases"])
        for x in r["transitions"]:
            if x["phase"]==4 and x["from_exact"] and not x["to_exact"]:print({k:v for k,v in x.items()if k in ("key","authority_row_same","exact_feature_same","feature_cos","margin_delta","error_kind")})
if __name__=="__main__":main()
