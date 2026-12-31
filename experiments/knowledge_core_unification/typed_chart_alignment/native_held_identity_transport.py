"""Actual Blue03M archived-source leave-identity-out geometry diagnostic.
Not a native owner, factual retrieval, W reconstruction, or language claim.
Two fit names, one independent identity calibration, one untouched identity
for each fixed cyclic fold; all 4 folds, 12 directed chart pairs, two owners.
Maps use only observed source-equal literal witnesses, never answer IDs.
"""
import argparse,json,hashlib
from pathlib import Path
import numpy as np
from native_partial_chart_v4 import load, STAGES, unit, partial, projected, need
COS=.8
COVER=.5
MODES=("raw","partial","translation","centered_partial","sham_translation")
def candidate(x, fit_x, fit_y, mode):
    if mode=="raw":return x,1.
    if mode=="translation" or mode=="sham_translation":
        yy=fit_y if mode=="translation" else fit_y[::-1]
        # Permuting Y leaves mean unchanged: invalid as translation sham!
        # Use fixed reversed correspondence sign on actual observed mean delta.
        d=(yy-fit_x).mean(0)
        if mode=="sham_translation":d=-d
        z=x+d
        return (unit(z) if np.linalg.norm(z)>1e-10 else None),1.
    if mode=="partial":
        U,V,r,_=partial(fit_x,fit_y)
        return projected(x,U,V)
    if mode=="centered_partial":
        # Transport rank-1 observed within-identity direction, preserve the
        # input residual only in its original physical coordinates.
        cx=fit_x.mean(0);cy=fit_y.mean(0)
        X=fit_x-cx;Y=fit_y-cy
        U,V,r,_=partial(X,Y);y=x-cx;p=y@U
        local=y-p@U.T;z=cy+p@V+local
        denom=np.linalg.norm(y)
        return (unit(z) if np.linalg.norm(z)>1e-10 else None),float(np.linalg.norm(p)/denom) if denom>1e-10 else 0.
    raise ValueError(mode)
def scores(z,c,names,keys,ident,protos):
    if z is None:return dict(correct=False,cos=None,margin=None,cover=c)
    key=keys.index(ident);v=protos@z;rival=float(np.max(np.delete(v,key)))
    return dict(correct=bool(v[key]>rival),cos=float(v[key]),margin=float(v[key]-rival),cover=float(c))
def run(path,mode):
    d,p,charts,names,anchor=load(path,mode);rows=[]
    for st in STAGES:
        for a in charts:
            for b in charts:
                if a==b:continue
                for off,hold in enumerate(names):
                    cal=names[(off+1)%4]
                    fit=tuple(n for n in names if n not in (hold,cal))
                    need(len(set((*fit,cal,hold)))==4,"independent source identity split")
                    X=np.stack([d[0,a,n][st] for n in fit]);Y=np.stack([d[0,b,n][st] for n in fit])
                    allhall=tuple(names);calhall=tuple(n for n in names if n!=hold)
                    train_protos=np.stack([d[1,b,n][st] for n in calhall])
                    eval_protos=np.stack([d[2,b,n][st] for n in allhall])
                    for meth in MODES:
                        z,c=candidate(d[1,a,cal][st],X,Y,meth);cs=scores(z,c,names,calhall,cal,train_protos)
                        qualified=bool(cs["correct"] and cs["cos"] is not None and cs["cos"]>=COS and cs["cover"]>=COVER)
                        h,hc=candidate(d[2,a,hold][st],X,Y,meth);hs=scores(h,hc,names,allhall,hold,eval_protos)
                        # No extrapolation on rank-limited maps outside
                        # predeclared measured span, even if posthoc target close.
                        held_admit=bool(qualified and hc>=COVER and h is not None)
                        rows.append(dict(mode=mode,stage=st,source=a,destination=b,fit=fit,cal=cal,held=hold,method=meth,qualified=qualified,held_admit=held_admit,cal_result=cs,held_result=hs))
    return rows
def aggregate(rows):
    out={}
    for mode in sorted(set(r['mode']for r in rows)):
        out[mode]={}
        for st in STAGES:
            out[mode][st]={}
            for meth in MODES:
                rs=[r for r in rows if (r['mode'],r['stage'],r['method'])==(mode,st,meth)]
                admits=[r for r in rs if r['held_admit']]
                h=[r['held_result'] for r in rs]
                out[mode][st][meth]=dict(n=len(rs),qualified=sum(r['qualified']for r in rs),held_admitted=len(admits),held_correct=sum(x['correct']for x in h),admitted_correct=sum(r['held_result']['correct']for r in admits),held_cos=float(np.mean([x['cos']for x in h if x['cos']is not None])),mean_cover=float(np.mean([x['cover']for x in h])))
    return out
def tests():
    X=np.eye(4)[:2];Y=np.roll(X,1,axis=1)
    z,c=candidate(np.eye(4)[3],X,Y,"partial");need(z is None and c==0,"unseen outside fit span")
    a,b=candidate(X[0],X,Y,"partial");need(np.allclose(a,Y[0]) and b>.999,"fit mapping")
    z,_=candidate(X[0],X,Y,"translation");v,_=candidate(X[0],X,Y,"sham_translation");need(not np.allclose(z,v),"opposite displacement")
    return 3
def main():
    p=argparse.ArgumentParser();p.add_argument('directory',type=Path);p.add_argument('--raw',type=Path);a=p.parse_args()
    print("controls",tests())
    rows=[r for m in ("scope_only","event_geometry") for r in run(a.directory/(m+".jsonl.gz"),m)]
    raw=''.join(json.dumps(r,sort_keys=True,separators=(',',':'),allow_nan=False,default=lambda x:x.item())+'\n'for r in rows)
    print("rows",len(rows),"raw_sha",hashlib.sha256(raw.encode()).hexdigest(),"bytes",len(raw))
    if a.raw is not None:
        with a.raw.open("x") as f:f.write(raw)
    print(json.dumps(aggregate(rows),sort_keys=True,allow_nan=False))
if __name__=="__main__":main()
