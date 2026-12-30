"""Actual native frozen-source rank-one credit decomposition by SLL block."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
B={"afferent":slice(0,64),"history":slice(64,128),"transition":slice(128,384),"population":slice(384,512),"rates":slice(512,516)}
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
    raw=base64.b64decode(r["b64"],validate=True);assert sha(raw)==r["sha256"]
    return np.frombuffer(raw,dtype=np.float32).reshape(r["shape"]).astype(np.float64)
def margin(S,y):
    mask=np.eye(S.shape[1],dtype=bool)[y];return S[np.arange(len(y)),y]-np.max(np.where(mask,-np.inf,S),axis=1)
def analyze(path):
    H=hashlib.sha256();hist={};last=None;S=None;updates=0;selected=None
    for l in path.open("rb"):
        H.update(l);d=json.loads(l);st=d["stage"]
        if st=="start":seed=d["seed"];arm=d["arm"];ids=sorted({x["response_ids"][0]for x in d["cases"]if x["split"]=="train"}|{50256})
        elif st=="relation_token_result":last=d
        elif st=="margin_guard":
            sid=d["lesson_id"].split("-",2)[2];w=int(d["lesson_id"].split("-")[0][4:]);pos=0 if d["role"]=="ONSET"else 1
            if w<=6:
                if pos==0:hist[sid]=(decode(d["feature"]),d["target"])
            else:
                assert S is not None and last["source"]==sid and last["pos"]==pos and last["eventful"]
                raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
                e=-torch.softmax(torch.tensor(np.frombuffer(raw,np.float32).copy()),dim=0);e[d["target"]]+=1.
                assert sha(e.numpy().tobytes())==d["native_error_sha"]
                z=decode(d["projected"]);gain=d["gain"];ev=e.numpy()[ids].astype(np.float64)
                actual=gain*np.outer(X@z,ev);whole+=actual
                pieces={k:gain*np.outer(X[:,sl]@z[sl],ev)for k,sl in B.items()}
                assert np.max(np.abs(actual-sum(pieces.values())))<1e-12
                for k,v in pieces.items():delta[k]+=v
                for k,v in pieces.items():absolute[k]+=float(np.abs(v).sum())
                # Counterfactual dose: remove population from native z and re-scale
                # all remaining actual blocks to original update feature norm.
                no=z.copy();no[384:512]=0.;nn=np.linalg.norm(no)
                factor=np.linalg.norm(z)/nn if nn>1e-12 else 0.
                match+=gain*np.outer(X@no*factor,ev)
                updates+=1
        elif st=="risk_snapshot":
            sources=sorted(hist);assert ids==[c["token"]for c in d["candidate_columns"]]
            M=np.stack([decode(c["weight"])for c in d["candidate_columns"]],axis=1);X=np.stack([hist[s][0]for s in sources]);y=np.array([ids.index(hist[s][1])for s in sources]);S=X@M;orig=margin(S,y)
            assert np.max(np.abs(orig-[d["risk"][s]["margin"]for s in sources]))<1e-10
            whole=np.zeros_like(S);delta={k:np.zeros_like(S)for k in B};absolute={k:0. for k in B};match=np.zeros_like(S)
        elif st=="selection":selected=d["chosen"]
        elif st=="terminal":terminal=d
    assert terminal["status"]=="COMPLETE"and selected==terminal["chosen"]and updates>0 and np.max(np.abs(whole-sum(delta.values())))<1e-11
    m=margin(S+whole,y);v={"baseline":orig,"realized":m,"no_population":margin(S+whole-delta["population"],y),"matched_no_population":margin(S+match,y)}
    for k,d in delta.items():v["only_"+k]=margin(S+d,y)
    metrics={k:dict(positive=int((x>0).sum()),lost_positive=int(((orig>0)&(x<=0)).sum()),recovered=int(((orig<=0)&(x>0)).sum()),mean=float(x.mean()))for k,x in v.items()}
    yidx=np.arange(len(y));comp=np.argmax(np.where(np.eye(S.shape[1],dtype=bool)[y],-np.inf,S),axis=1)
    # Exact additive fixed-original-rival margin components, distinct from max-rival nonlinear outcome.
    fixed={k:(d[yidx,y]-d[yidx,comp])for k,d in delta.items()}
    return dict(raw=path.name,raw_sha256=H.hexdigest(),seed=seed,arm=arm,actual_updates=updates,absolute_update_share={k:v/sum(absolute.values())for k,v in absolute.items()},fixed_original_rival_margin_mean={k:float(v.mean())for k,v in fixed.items()},metrics=metrics,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[analyze(path)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for x in res:print(x["raw"],x["actual_updates"],x["absolute_update_share"]["population"],[(k,x["metrics"][k]["positive"],x["metrics"][k]["lost_positive"])for k in ("baseline","realized","no_population","matched_no_population")])
if __name__=="__main__":main()
