"""Retrospective comparison of historical update model against realized native update receipts."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
from selection import choose,margins,utility
torch.set_num_threads(1)
def sha(x):return hashlib.sha256(x).hexdigest()
def arr(d):
    x=base64.b64decode(d["b64"],validate=True);assert sha(x)==d["sha256"]
    return np.frombuffer(x,dtype=np.float32).reshape(d["shape"]).astype(np.float64)
def read(path):
    history={};last=None;S=None;real=None;selected=None;H=hashlib.sha256()
    with path.open("rb")as f:
        for l in f:
            H.update(l);r=json.loads(l);stage=r["stage"]
            if stage=="start":
                ids=sorted({x["response_ids"][0]for x in r["cases"]if x["split"]=="train"}|{50256});seed=r["seed"];arm=r["arm"]
            elif stage=="relation_token_result":last=r
            elif stage=="margin_guard":
                sid=r["lesson_id"].split("-",2)[2];w=int(r["lesson_id"].split("-")[0][4:]);pos=0 if r["role"]=="ONSET"else 1
                assert last["source"]==sid and last["pos"]==pos and last["eventful"]
                raw=base64.b64decode(last["score_f32_b64"],validate=True);assert sha(raw)==last["score_f32_sha256"]
                val=np.frombuffer(raw,dtype=np.float32).copy();e=-torch.softmax(torch.from_numpy(val),dim=0);e[r["target"]]+=1.
                assert sha(e.numpy().tobytes())==r["native_error_sha"]
                z=arr(r["projected"]);feature=arr(r["feature"]);ec=e.numpy()[ids].astype(np.float64);gain=r["gain"]
                assert abs(gain*np.linalg.norm(z)*np.linalg.norm(e.numpy().astype(np.float64))-r["native_update_norm"])<2e-6
                if w<=6:history.setdefault(sid,{})[pos]=(feature,z,ec,gain,r["target"])
                else:
                    assert S is not None
                    real+=gain*np.outer(X@z,ec)
            elif stage=="risk_snapshot":
                sources=sorted(r["risk"]);assert len(sources)==36 and set(sources)==set(history)and all(set(v)=={0,1}for v in history.values())
                assert ids==[c["token"]for c in r["candidate_columns"]]
                M=np.stack([arr(c["weight"])for c in r["candidate_columns"]],axis=1);X=np.stack([history[s][0][0]for s in sources]);y=np.array([ids.index(history[s][0][4])for s in sources]);S=X@M;real=S.copy()
                assert np.max(np.abs(margins(S,y)-[r["risk"][s]["margin"]for s in sources]))<1e-10
                D=np.stack([sum(g*np.outer(X@z,e)for _,z,e,g,_ in history[s].values())for s in sources]);context=[int(s.split("-")[1])for s in sources]
                proposal=choose(sources,S,y,D,context)
            elif stage=="selection":selected=r["chosen"];assert r["selection_preheld"]
            elif stage=="terminal":terminal=r
    assert selected==terminal["chosen"] and terminal["status"]=="COMPLETE"
    pred=S+D[[sources.index(s)for s in selected]].sum(0);alt=S+D[[sources.index(s)for s in proposal["chosen"]]].sum(0)
    m=margins(S,y);p=margins(pred,y);a=margins(real,y);c=margins(alt,y)
    def metric(x):return dict(positive=int((x>0).sum()),lost_positive=int(((m>0)&(x<=0)).sum()),recovered=int(((m<=0)&(x>0)).sum()),mean=float(x.mean()))
    return dict(seed=seed,arm=arm,raw_sha256=H.hexdigest(),chosen=selected,proposal=proposal,baseline=metric(m),prediction=metric(p),realized=metric(a),hypothetical_alt=metric(c),delta_correlation=float(np.corrcoef(p-m,a-m)[0,1]),delta_mae=float(np.mean(np.abs(p-a))),held_actual=terminal["final"],execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    res=[read(path)for path in a.raw]
    with a.out.open("x")as f:json.dump(res,f,indent=2,sort_keys=True);f.write("\n")
    for r in res:print({k:v for k,v in r.items()if k not in ("proposal","chosen","held_actual")})
if __name__=="__main__":main()
