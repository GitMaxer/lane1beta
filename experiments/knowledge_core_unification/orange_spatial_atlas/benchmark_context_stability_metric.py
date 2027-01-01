"""A39 train paired-context metric on known target types, held new types."""
from pathlib import Path
import argparse,json
import numpy as np
import torch
from .benchmark_blue_hmt_roles import ASSETS,UD,verify,unit
from ziwago.core.sdr import CompositionalVSABPEEncoder
from .benchmark_context_geometry import TRAIN,sentences,counts,held_labels
from .factor_context_chart import ContextChart
from .benchmark_unseen_context_types import score
from .context_stability_metric import select_metric,retrieval

def run(seed,assets):
    rng=np.random.default_rng(seed);vp=assets/"data/gpt2/vocab.json";mp=assets/"data/gpt2/merges.txt";verify(vp,ASSETS["vocab.json"]);verify(mp,ASSETS["merges.txt"])
    enc=CompositionalVSABPEEncoder(str(vp),str(mp),seed=seed);v=enc.vocab_size
    fit=sentences(assets/"ud-ewt/en_ewt-ud-train.conllu",TRAIN,enc);X,F=counts(fit,v);eligible=np.flatnonzero(np.asarray(X.sum(1)).ravel()>=8)
    unseen=rng.choice(eligible,size=len(eligible)//4,replace=False);known=np.setdiff1d(eligible,unseen);chart=ContextChart.fit(X[known],F,v,seed=seed)
    ref=chart.encode(X);A,_=counts(fit[::2],v,F);B=X-A;a,b=chart.encode(A),chart.encode(B)
    common=known[(a.mass[0][known]>=2)&(a.mass[1][known]>=2)&(b.mass[0][known]>=2)&(b.mass[1][known]>=2)]
    common=common[np.logical_and.reduce([m[common]for m in a.observed+b.observed])]
    order=rng.permutation(common);split=int(len(order)*.75);fi,ca=order[:split],order[split:]
    models={"raw":None};cal={}
    for name,p in (("local",(24,24,16)),("dense",(64,))):
        g,x,y=select_metric(a.values[fi],b.values[fi],a.values[ca],b.values[ca],parts=p);models[name]=g
        cal[name]=dict(raw=x,selected=y,mode=g.mode if g else "raw",ridge=g.ridge if g else None)
    out={}
    for src,sha in UD.items():
        ss=sentences(assets/f"ud-{src}"/f"en_{src}-ud-test.conllu",sha,enc)
        A,_=counts(ss[:len(ss)//2],v,F);B,_=counts(ss[len(ss)//2:],v,F);a,b=chart.encode(A),chart.encode(B)
        ok=(a.mass[0]>=2)&(a.mass[1]>=2)&(b.mass[0]>=2)&(b.mass[1]>=2)
        for m in a.observed+b.observed:ok&=m
        ids=unseen[ok[unseen]];lab=held_labels(ss[len(ss)//2:],set(map(int,eligible)))
        labelled=np.asarray(sorted(i for i in ids if i in lab),int);refs=np.asarray(sorted(i for i in known if i in lab and all(m[i]for m in ref.observed)),int)
        result={}
        for name,g in models.items():
            f=lambda x:x if g is None else g.apply(x)
            x=f(a.values);y=f(b.values);r=f(ref.values)
            result[name]=dict(repeat_top1=retrieval(x[ids],y[ids]),mean_same_cos=float(np.mean(np.sum(unit(x[ids])*unit(y[ids]),axis=1))),pos=score(r,x,refs,labelled,lab)if len(labelled)and len(refs)else None)
        out[src]=dict(n=len(ids),labelled=len(labelled),metrics=result)
    return dict(seed=seed,fit_metric=len(fi),cal_metric=len(ca),cal=cal,results=out)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--assets",type=Path,required=True);a=p.parse_args()
    torch.set_num_threads(1);rows=[]
    for seed in (10201,10202,10203):
        q=run(seed,a.assets);rows.append(q);print(seed,q["cal"],{s:{k:round(v["repeat_top1"],3)for k,v in c["metrics"].items()}for s,c in q["results"].items()},flush=True)
        Path(__file__).with_name("A39_RESULTS.json").write_text(json.dumps(dict(scope="paired actual unlabeled source context metric; unseen target types and independent source halves",rows=rows,complete=len(rows)==3),indent=2,sort_keys=True)+"\n")
