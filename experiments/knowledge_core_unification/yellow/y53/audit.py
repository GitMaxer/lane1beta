"""Independent full-vocabulary rank-two scan, no screening helpers."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
def dep(r):
    b=base64.b64decode(r["b64"],validate=True);assert hashlib.sha256(b).hexdigest()==r["sha256"]
    return np.frombuffer(b,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
def read(p):
    hist={};last=None;h=hashlib.sha256()
    for line in p.open("rb"):
        h.update(line);r=json.loads(line);st=r["stage"]
        if st=="relation_token_result":last=r
        elif st=="margin_guard":
            sid=r["lesson_id"].split("-",2)[2];pos=int(r["role"]!="ONSET")
            assert last["source"]==sid and last["pos"]==pos and last["eventful"]
            raw=base64.b64decode(last["score_f32_b64"],validate=True);assert hashlib.sha256(raw).hexdigest()==last["score_f32_sha256"]
            score=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.tensor(score),dim=0);e[r["target"]]+=1
            assert hashlib.sha256(e.numpy().tobytes()).hexdigest()==r["native_error_sha"]
            hist.setdefault(sid,{})[pos]=(dep(r["feature"]),dep(r["projected"]),score.astype(np.float64),e.numpy().astype(np.float64),r["gain"],r["target"])
        elif st=="risk_snapshot":break
    return hist,h.hexdigest()
def audit(path,expect):
    H,sha=read(path);assert sha==expect["prefix_sha256"]
    K=sorted(H);n=len(K);S=np.stack([H[s][0][2]for s in K]);y=np.array([H[s][0][5]for s in K]);I=np.arange(n)
    X=np.stack([H[s][0][0]for s in K]);C=[];E=[]
    for s in K:
        C.append(np.stack([np.sum(X*H[s][p][1],axis=1)*H[s][p][4]for p in (0,1)],axis=1));E.append(np.stack([H[s][p][3]for p in(0,1)]))
    def margin(j=None):
        target=S[I,y].copy();rivals=np.full(n,-np.inf)
        if j is not None:target+=np.sum(C[j]*E[j][:,y].T,axis=1)
        for start in range(0,S.shape[1],4096):
            end=min(start+4096,S.shape[1]);v=S[:,start:end].copy()
            if j is not None:v+=C[j]@E[j][:,start:end]
            own=(y>=start)&(y<end);v[I[own],y[own]-start]=-np.inf
            rivals=np.maximum(rivals,v.max(axis=1))
        return target-rivals
    m0=margin()
    def obj(m):return float(-sum(np.logaddexp(0,-v) for v in m)-4*sum(max(min(x,.05)-v,0)for x,v in zip(m0,m)if x>0))
    ch=[];checks=0
    for _ in range(6):
        for c in(0,1):
            pool=[i for i,k in enumerate(K)if int(k.split("-")[1])==c and i not in ch]
            vals={j:obj(margin(j))for j in pool};checks+=len(pool)
            j=min(pool,key=lambda i:(-vals[i],K[i]));ch.append(j)
            S+=C[j]@E[j]
    assert [K[j]for j in ch]==expect["screen"]["chosen"]
    err=float(np.max(np.abs(margin()-expect["screen"]["after"])));assert err<1e-10
    return dict(raw=path.name,exact_choices=len(ch),independent_full_candidate_checks=checks,margin_max_abs_delta=err,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--results",type=Path,required=True);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    results=json.loads(a.results.read_text());out=[audit(p,r)for p,r in zip(a.raw,results)];assert len(out)==len(results)==len(a.raw)
    with a.out.open("x")as f:json.dump(out,f,indent=2,sort_keys=True);f.write("\n")
    print(out)
if __name__=="__main__":main()
