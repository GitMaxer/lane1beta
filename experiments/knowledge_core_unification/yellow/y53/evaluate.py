"""Actual historical full training score/feature receipts, not common-time W."""
import argparse,base64,hashlib,json,time
from pathlib import Path
import numpy as np
import torch
from bounded_utility import choose
def sha(x):return hashlib.sha256(x).hexdigest()
def decode(r):
    s=base64.b64decode(r["b64"],validate=True);assert sha(s)==r["sha256"]
    return np.frombuffer(s,np.float32).reshape(r["shape"]).astype(np.float64)
def run(path):
    history={};last=None;h=hashlib.sha256();snap=None
    with path.open("rb")as f:
        for l in f:
            h.update(l);d=json.loads(l);st=d["stage"]
            if st=="relation_token_result":last=d
            elif st=="margin_guard":
                sid=d["lesson_id"].split("-",2)[2];pos=0 if d["role"]=="ONSET"else 1
                assert last["source"]==sid and last["pos"]==pos and last["eventful"]
                raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
                S=np.frombuffer(raw,np.float32).copy();e=-torch.softmax(torch.from_numpy(S),dim=0);e[d["target"]]+=1.
                assert sha(e.numpy().tobytes())==d["native_error_sha"]
                history.setdefault(sid,{})[pos]=(decode(d["feature"]),decode(d["projected"]),S,e.numpy().astype(np.float64),d["gain"],d["target"])
            elif st=="risk_snapshot":snap=d;break
    assert snap and len(history)==36 and all(set(x)=={0,1}for x in history.values())
    sources=sorted(history);X=np.stack([history[s][0][0]for s in sources]);S=np.stack([history[s][0][2]for s in sources]);y=np.array([history[s][0][5]for s in sources])
    coef=np.array([[(X@history[s][pos][1])*history[s][pos][4]for pos in (0,1)]for s in sources]).transpose(0,2,1)
    E=np.array([[history[s][pos][3]for pos in(0,1)]for s in sources]);short=sorted(c["token"]for c in snap["candidate_columns"])
    ctx=[int(s.split("-")[1])for s in sources];args=(sources,S,y,coef,E,ctx,[0,1],6,short)
    t=time.perf_counter();a=choose(*args);T=time.perf_counter()-t
    t=time.perf_counter();b=choose(*args,screen=False);B=time.perf_counter()-t
    assert a["chosen"]==b["chosen"] and a["after"]==b["after"] and a["objective"]==b["objective"]
    # Previous shortlist on exactly the same heterogeneous historical score panel.
    from selection import choose as old
    D=np.array([sum(np.outer(coef[j,:,p],E[j,p,short])for p in (0,1))for j in range(len(sources))])
    c=old(sources,S[:,short],[short.index(i)for i in y],D,ctx)
    return dict(raw=path.name,prefix_sha256=h.hexdigest(),actual_source_count=len(sources),vocab=S.shape[1],shortlist=len(short),native_historical_score_not_common_time_W=True,screen=a,exhaustive=b,shortlist_chosen=c["chosen"],overlap=len(set(a["chosen"])&set(c["chosen"])),screen_s=T,exact_s=B,speedup=B/T,execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args();torch.set_num_threads(1)
    results=[run(p)for p in a.raw]
    with a.out.open("x")as f:json.dump(results,f,indent=2,sort_keys=True);f.write("\n")
    for r in results:print(r["raw"],r["screen"]["screened"],r["screen"]["direct"],r["overlap"],r["speedup"],flush=True)
if __name__=="__main__":main()
