"""Read-only retrospective native training risk: no new model weights/held fit."""
import argparse,base64,hashlib,json
from pathlib import Path
import numpy as np
import torch
torch.set_num_threads(1)
def sha(b):return hashlib.sha256(b).hexdigest()
def arr(d):
    x=base64.b64decode(d["b64"],validate=True);assert sha(x)==d["sha256"]
    return np.frombuffer(x,dtype=np.dtype(d["dtype"])).reshape(d["shape"]).copy()
def score(r):
    x=base64.b64decode(r["score_f32_b64"],validate=True);assert sha(x)==r["score_f32_sha256"]
    return np.frombuffer(x,dtype=np.float32).copy()
def hashfile(f):
    h=hashlib.sha256()
    with f.open("rb")as s:
        for chunk in iter(lambda:s.read(1024*1024),b""):h.update(chunk)
    return h.hexdigest()
def auc(risk,wrong):
    a=risk[wrong];b=risk[~wrong]
    return float(((a[:,None]>b)+(a[:,None]==b)*.5).mean())if len(a)and len(b)else None
def analyze(f):
    bank={};held={};cases={};latest=None;n=0;worst=0.;lastwave=0
    for l in f.open():
        r=json.loads(l);s=r["stage"]
        if s=="start":
            cases={v["key"]:v for v in r["cases"]};ids=sorted({v["response_ids"][0]for v in cases.values()if v["split"]=="train"}|{50256});assert len(ids)==10
        elif s=="relation_token_result":latest=r
        elif s=="margin_guard":
            sid=r["lesson_id"].split("-",2)[2];w=int(r["lesson_id"].split("-")[0][4:]);lastwave=max(lastwave,w)
            pos=0 if r["role"]=="ONSET"else 1
            assert latest["source"]==sid and latest["pos"]==pos and latest["eventful"]
            v=score(latest);e=-torch.softmax(torch.from_numpy(v),dim=0);e[r["target"]]+=1.
            assert sha(e.numpy().tobytes())==r["native_error_sha"]
            z=arr(r["projected"]).astype(np.float64);feature=arr(r["feature"]).astype(np.float64);assert z.shape==feature.shape==(516,)
            en=e.numpy()[ids].astype(np.float64);gain=r["gain"]
            observed_norm=gain*np.linalg.norm(e.numpy().astype(np.float64))*np.linalg.norm(z)
            err=abs(observed_norm-r["native_update_norm"]);worst=max(worst,err)
            if pos==0:
                target=ids.index(r["target"]);vv=v[ids].astype(np.float64)
                bank[sid]=dict(feature=feature,scores=vv.copy(),initial=vv.copy(),target=target,wave=w)
            for x in bank.values():x["scores"]+=gain*float(x["feature"]@z)*en
            n+=1
        elif s=="panel" and r["tag"]=="phase-4":
            if r["ranks"] and r["ranks"][0]["eventful"]:
                v=score(r["ranks"][0]);y=r["ranks"][0]["target"];held[r["key"]]=dict(exact=bool(r["exact"]),margin=float(v[y]-max(v[j]for j in ids if j!=y)),rank=r["ranks"][0]["rank"])
    def margin(v,y):return float(v[y]-np.delete(v,y).max())
    records=[]
    for sid,x in bank.items():
        key="held-"+sid.split("-",1)[1].rsplit("-",1)[0]
        if key not in held:continue
        y=x["target"];m=margin(x["scores"],y);initial=margin(x["initial"],y)
        records.append(dict(source=sid,held=key,predicted_margin=m,initial_margin=initial,margin_change=m-initial,recency=lastwave-x["wave"],actual_held_margin=held[key]["margin"],actual_held_exact=held[key]["exact"],actual_held_rank=held[key]["rank"]))
    out={}
    for name,rows in [("all",records),("nonlatest_scored_wave",[x for x in records if x["recency"]>0]),("earlier_contexts",[x for x in records if int(x["source"].split("-")[1])<6])]:
        wrong=np.array([not x["actual_held_exact"]for x in rows]);r={}
        for key,direction in [("predicted_margin",-1),("initial_margin",-1),("margin_change",-1),("recency",1)]:
            v=np.array([x[key]*direction for x in rows]);r[key+"_auc"]=auc(v,wrong)
            k=min(12,len(v));top=np.argsort(-v,kind="stable")[:k];r[key+"_top12_wrong"]=int(wrong[top].sum())
        out[name]=dict(cases=len(rows),wrong=int(wrong.sum()),**r)
    return dict(raw=f.name,raw_sha256=hashfile(f),training_updates=n,reconstructed_norm_max_error=worst,training_bank=len(bank),metrics=out,records=records,detached=True,held_used_only_for_diagnostic=True)
p=argparse.ArgumentParser();p.add_argument("raw",nargs="+",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
results=[analyze(f)for f in a.raw]
with a.out.open("x")as f:json.dump(results,f,indent=2,sort_keys=True);f.write("\n")
print(json.dumps([{k:v for k,v in x.items()if k!="records"}for x in results],indent=2))
