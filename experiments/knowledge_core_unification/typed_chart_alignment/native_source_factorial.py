"""Actual frozen Blue03M source factorial + authentic score audit.
No owner/W reconstruction; source-only fit and separate outcome measurement.
Fixed partner groups Jack/Emma vs Noah/Lucy, each held entirely from map fit.
Wrappers 0 fit and 2 evaluation, no independent CAL cohort => diagnostic
only; no transport authority. Score labels used only for evaluation.
"""
import argparse,json,hashlib,gzip,base64
from pathlib import Path
import numpy as np
from native_partial_chart_v4 import load, STAGES, unit, need, PINS
GROUPS=(("Jack","Emma"),("Noah","Lucy"))
ROLES=("giver","receiver")
CT=("north","south")
def rawscores(path,mode,pins):
    rows={}
    with gzip.open(path,"rt") as f:
        for ln in f:
            a=json.loads(ln)
            if a["stage"]=="start":
                dec={x["source_id"]:x for x in a["source_declaration"]}
                ctx={x["source_id"]:x for x in a["context_declaration"]}
            elif a["stage"]=="panel" and a["tag"]=="post-A":
                d=dec[a["key"]];c=ctx[a["key"]]
                role=d["requested_role"];o=[v for v in d["occurrences"] if v["role"]==role]
                need(len(o)==1,"actual source literal")
                k=(d["template"],(role,c["literal"]),o[0]["literal"])
                need(k in pins and pins[k]["source"]==a["key"],"exact source join")
                q=a["ranks"][0];act=a["actual"];blob=base64.b64decode(q["score_f32_b64"],validate=True)
                need(q["eventful"] and q["position"]==0 and q["prefix"]==[] and q["full_vocabulary_count"]==50257 and q["native_linear_max_abs_error"]<=2e-6 and len(blob)==50257*4 and hashlib.sha256(blob).hexdigest()==q["score_f32_sha256"],"actual native full score receipt")
                s=np.frombuffer(blob,dtype='<f4').copy()
                need(np.isfinite(s).all() and int(np.argmax(s))==q["winner"]==act["raw_decisions"][0]["selected"],"native winner")
                target=a["expected"][0];need(q["target"]==target,"only evaluator target")
                rank=int(1+np.sum(s>s[target]))
                need(rank==q["rank"],"actual full rank")
                rival=float(np.max(np.delete(s,target)));margin=float(s[target])-rival
                rows[k]=dict(score=s,winner=q["winner"],target=target,rank=rank,margin=margin,exact=bool(a["exact"]),learned_eos=bool(act["learned_eos"]),read_pin=pins[k]["tensors"]["read"],score_pin=q["score_f32_sha256"])
    need(len(rows)==48,"all actual first decisions")
    return rows
def stats(v):return dict(n=len(v),mean=float(np.mean(v)),minimum=float(np.min(v)),maximum=float(np.max(v)))
def contrast(X, pairs):
    return np.stack([X[b]-X[a] for a,b in pairs])
def cos(a,b):
    na=np.linalg.norm(a);nb=np.linalg.norm(b)
    return float((a@b)/(na*nb)) if na>1e-10 and nb>1e-10 else None
def factor_pairs(group,w,axis):
    if axis=="context":
        return [((w,(r,"north"),n),(w,(r,"south"),n))for n in group for r in ROLES]
    if axis=="role_keep_identity":
        return [((w,("giver",c),n),(w,("receiver",c),n))for n in group for c in CT]
    if axis=="role_same_scene":
        return [((w,("giver",c),g),(w,("receiver",c),h)) for g,h in (group,group[::-1])for c in CT]
    raise ValueError(axis)
AXES=("context","role_keep_identity","role_same_scene")
def diagnostic(data,sc,mode):
    result={};raw=[]
    for st in STAGES:
        X={k:v[st]for k,v in data.items()};dest=[]
        for axis in AXES:
            for fitg,heldg in (GROUPS,GROUPS[::-1]):
                fp=factor_pairs(fitg,0,axis);hp=factor_pairs(heldg,2,axis)
                delta=contrast(X,fp).mean(0)
                for a,b in hp:
                    z=unit(X[a]+delta) if np.linalg.norm(X[a]+delta)>1e-10 else None
                    sham=unit(X[a]-delta) if np.linalg.norm(X[a]-delta)>1e-10 else None
                    row=dict(mode=mode,stage=st,axis=axis,fit_group=fitg,held_group=heldg,
                             source=a,destination=b,delta_norm=float(np.linalg.norm(delta)),
                             raw_cos=cos(X[a],X[b]),translated_cos=None if z is None else cos(z,X[b]),opposite_cos=None if sham is None else cos(sham,X[b]),
                             held_delta_cos=cos(delta,X[b]-X[a]),actual_delta_norm=float(np.linalg.norm(X[b]-X[a])))
                    raw.append(row)
        for axis in AXES:
            sel=[r for r in raw if r["stage"]==st and r["axis"]==axis]
            result.setdefault(st,{})[axis]={k:stats([r[k]for r in sel if r[k]is not None]) if any(r[k]is not None for r in sel)else None for k in ("raw_cos","translated_cos","opposite_cos","held_delta_cos","actual_delta_norm","delta_norm")}
    # Independent score relation diagnostics, never fit a map to these labels.
    actual={}
    for axis in AXES:
        rr=[]
        for g in GROUPS:
            for a,b in factor_pairs(g,2,axis):
                u,v=sc[a],sc[b];ta,tb=u["target"],v["target"]
                # Target changes are evaluator only. Contrast signed score
                # swing toward the correct alternate token under same W.
                if ta==tb:continue
                sd=(float(v["score"][tb])-float(v["score"][ta]))-(float(u["score"][tb])-float(u["score"][ta]))
                r=dict(mode=mode,axis=axis,source=a,destination=b,source_target=ta,destination_target=tb,source_winner=u["winner"],destination_winner=v["winner"],source_rank=u["rank"],destination_rank=v["rank"],source_margin=u["margin"],destination_margin=v["margin"],pair_exact=u["exact"]and v["exact"],pair_first=u["winner"]==ta and v["winner"]==tb,score_swing=sd,source_score_pin=u["score_pin"],destination_score_pin=v["score_pin"],read_cos=cos(data[a]["read"],data[b]["read"]))
                rr.append(r)
        actual[axis]=dict(n=len(rr),pair_exact=sum(r["pair_exact"]for r in rr),pair_first=sum(r["pair_first"]for r in rr),positive_swing=sum(r["score_swing"]>0 for r in rr),score_swing=stats([r["score_swing"]for r in rr]),read_cos=stats([r["read_cos"]for r in rr]))
        raw.extend(dict(kind="score_pair",**r)for r in rr)
    return dict(geometry=result,score=actual),raw
def main():
    p=argparse.ArgumentParser();p.add_argument("directory",type=Path);p.add_argument("--raw",type=Path);a=p.parse_args()
    result={};rr=[]
    for m in ("scope_only","event_geometry"):
        path=a.directory/(m+".jsonl.gz");d,pins,ch,names,anc=load(path,m)
        need(set(names)==set(n for g in GROUPS for n in g),"four exact observed names")
        sc=rawscores(path,m,pins);result[m],r=diagnostic(d,sc,m);rr.extend(r)
    raw=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n'for r in rr)
    print("RAW",len(rr),hashlib.sha256(raw.encode()).hexdigest(),len(raw))
    if a.raw is not None:
        with a.raw.open("x")as f:f.write(raw)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
if __name__=="__main__":main()
