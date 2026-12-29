"""Observational diagnosis: B update effect on frozen A training read features.
No fit, no intervention, no held outcome used to choose geometry or direction."""
import argparse,base64,json,hashlib
from pathlib import Path
from collections import defaultdict
import numpy as np
import torch

def req(v,m):
    if not v:raise RuntimeError(m)
def arr(r):
    b=base64.b64decode(r["b64"],validate=True)
    req(hashlib.sha256(b).hexdigest()==r["sha256"],"typed raw hash")
    return np.frombuffer(b,dtype=np.dtype(r["dtype"])).reshape(r["shape"])
def scores(r):
    b=base64.b64decode(r["score_f32_b64"],validate=True)
    req(hashlib.sha256(b).hexdigest()==r["score_f32_sha256"],"actual CE score digest")
    s=np.frombuffer(b,dtype=np.float32).copy();req(s.shape==(50257,),"full vocabulary")
    return s
def audit(path):
    torch.set_num_threads(1)
    past={};by_score={};effects=defaultdict(list);cross=[];native_steps=0;pending=[];rivals=defaultdict(lambda:defaultdict(float));all_targets=set();B_targets=defaultdict(set)
    # Writer results are emitted after guard. Join ordered actual token results to
    # native writer lesson IDs via the writer receipt; never use held targets.
    with open(path)as f:
        for line in f:
            r=json.loads(line);s=r["stage"]
            if s=="relation_token_result":pending.append(r)
            elif s=="writer":
                w=r["receipt"];result=pending.pop(0)
                req(result["pos"]==w["position"] and result["source"]==w["lesson_id"].split("-",2)[2],"actual writer/result position")
                if w["scored"]:by_score[(w["lesson_id"],w["position"])]=scores(result)
                if w["position"]==0:
                    all_targets.add(w["target"])
                    if int(w["lesson_id"].split("-")[0][4:])>3:B_targets[result["source"].split("-")[2]].add(w["target"])
            elif s=="margin_guard":
                # actual guard emitted before the original native writer receipt
                g=r;lesson=g["lesson_id"];wave=int(lesson.split("-")[0][4:]);pos=0 if g["role"]=="ONSET"else 1
                source=lesson.split("-",2)[2]
                if wave<=3 and pos==0:past[source]=(arr(g["feature"]).copy(),g["target"])
                if wave>3:
                    # delayed join until all scores collected
                    effects["guard"].append(g)
            elif s=="terminal":req(r["status"]=="COMPLETE","completed owner only")
    req(len(all_targets)==5 and all(len(v)==2 for v in B_targets.values()),"actual separate B teacher rivals")
    for g in effects.pop("guard",[]):
        pos=0 if g["role"]=="ONSET"else 1
        v=by_score[g["lesson_id"],pos];e=-torch.softmax(torch.from_numpy(v),dim=0);e[g["target"]]+=1.
        req(hashlib.sha256(e.numpy().tobytes()).hexdigest()==g["native_error_sha"],"independent CE reconstruct")
        z=arr(g["projected"]).astype(np.float64);src=g["lesson_id"].split("-",2)[2];native_steps+=1
        for k,(x,y)in past.items():
            f=x.astype(np.float64);dot=float(f@z);den=np.linalg.norm(f)*np.linalg.norm(z)
            if den:cross.append(abs(dot/den))
            coeff=float(e[y])-float(e[50256]);delta=g["gain"]*coeff*dot
            effects[k].append((g["role"],src,delta))
            for other in all_targets-{y}:rivals[k][other]+=g["gain"]*(float(e[y])-float(e[other]))*dot
    # One value per frozen A actual source; changes predicted solely from B's
    # archived rank-one updates, not from unobserved representational drift.
    by={}
    for k,v in sorted(effects.items()):
        by[k]=dict(ONSET=sum(d for role,_,d in v if role=="ONSET"),STOP=sum(d for role,_,d in v if role=="STOP"),total=sum(d for _,_,d in v),worst_competing_margin_change=min(rivals[k].values()),B_same_cue_competing_margin_change={str(other):rivals[k][other]for other in sorted(B_targets[k.split("-")[2]]) if other in rivals[k]})
    return dict(observed_frozen_A_sources=len(past),actual_B_scored_updates=native_steps,mean_abs_cross_cosine=float(np.mean(cross)),mean_total_margin_change=float(np.mean([x["total"]for x in by.values()])),negative_total=sum(x["total"]<0 for x in by.values()),mean_worst_competing_margin_change=float(np.mean([x["worst_competing_margin_change"]for x in by.values()])),negative_worst_competing=sum(x["worst_competing_margin_change"]<0 for x in by.values()),mean_B_same_cue_competing_margin_change=float(np.mean([v for x in by.values()for v in x["B_same_cue_competing_margin_change"].values()])),by_source=by,interpretation="frozen actual A training features; not live held margin or causal retention proof",execution_permitted=False)
def main():
    p=argparse.ArgumentParser();p.add_argument("raw",type=Path);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    with a.out.open("x")as f:json.dump(audit(a.raw),f,indent=2,sort_keys=True);f.write("\n")
if __name__=="__main__":main()
