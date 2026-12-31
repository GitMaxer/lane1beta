"""Fixed exploratory next actual event diagnosis from audited Y272 receipts."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from ..y268.audit import decode
from ..y272.identify import paired
from ..y270.identify import ANCHORS,LAMBDAS
MODES=('history','last','sham','mean','identity','direct','input_last','shared')

def collect(d):
    _,checks=paired(d);groups={}
    for r in d['capture']['rows']:
        groups.setdefault((r['split'],r['source'],r['gains'][1]),{})[r['sign']]=r
    out=[];refused=[]
    for (split,source,g),p in groups.items():
        a,b=p[-1],p[1];wm=np.array(a['winners']);wp=np.array(b['winners'])
        i=np.flatnonzero(wm[:4]>0);j=np.flatnonzero(wm[4:]>0)+4
        if len(i)!=1 or len(j)!=2 or not np.array_equal(i,np.flatnonzero(wp[:4]>0)) or not np.array_equal(j,np.flatnonzero(wp[4:]>0)+4):
            refused.append((split,source,g));continue
        odd=(decode(b['vectors']).astype(float)-decode(a['vectors']).astype(float))/2
        u=(decode(b['inputs']).astype(float)-decode(a['inputs']).astype(float))/2
        out.append(dict(split=split,source=source,gain=g,z0=odd[i[0]],z1=odd[j[0]],z2=odd[j[1]],input=u[1],events=[int(i[0]+1),int(j[0]+1),int(j[1]+1)]))
    return out,dict(original_physical_ticks=checks['physical_ticks'],pairs=len(groups),admitted=len(out),refused=refused)

def feature(row,mode):
    if mode in ('history','shared','sham'):return np.r_[row['z0'],row['z1']]
    if mode=='input_last':return np.r_[row['input'],row['z1']]
    if mode=='direct':return row['input']
    return row['z1']

class Model:
    def __init__(self,rows,mode,l):
        self.mode=mode;self.params=[]
        grouped=[[v for v in rows if v['gain']==g] for g in ANCHORS]
        if any(len(x)!=12 for x in grouped):raise ValueError('fit anchors')
        tmp=[]
        for rr in grouped:
            X=np.stack([feature(v,mode) for v in rr])
            if mode=='sham':X[:,:256]=np.roll(X[:,:256],5,axis=0)
            Y=np.stack([v['z2'] if mode=='direct' else v['z2']-v['z1'] for v in rr])
            mx=X.mean(0);my=Y.mean(0);x=X-mx;y=Y-my
            tmp.append((mx,my,x,y))
        if mode=='shared':
            x=np.concatenate([t[2] for t in tmp]);y=np.concatenate([t[3] for t in tmp])
            scale=max(float(np.mean(np.sum(x*x,axis=1))),1e-12);K=x@x.T/scale
            alpha=np.linalg.solve(K+l*np.eye(len(x)),y)
            for mx,my,_,_ in tmp:self.params.append((mx,my,x,scale,alpha))
        else:
            for mx,my,x,y in tmp:
                scale=max(float(np.mean(np.sum(x*x,axis=1))),1e-12);K=x@x.T/scale
                alpha=np.zeros_like(y) if mode in ('mean','identity') else np.linalg.solve(K+l*np.eye(len(x)),y)
                self.params.append((mx,my,x,scale,alpha))
    def read(self,row):
        if self.mode=='identity':return row['z1'].copy()
        x=feature(row,self.mode);g=row['gain'];i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));a=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
        if not 0<=a<=1+1e-12:raise ValueError('gain')
        def one(i):
            mx,my,X,s,A=self.params[i];return my+((x-mx)@X.T/s)@A
        y=(1-a)*one(i)+a*one(i+1)
        return y if self.mode=='direct' else row['z1']+y

def evaluate(rows):
    by={p:[r for r in rows if r['split']==p] for p in ('fit','val','gaincal','held')}
    if list(map(len,by.values()))!=[36,24,8,8]:return dict(status='phase_refused',counts={k:len(v) for k,v in by.items()})
    def score(m,part):
        e=[float(np.mean((m.read(x)-x['z2'])**2)) for x in by[part]]
        return dict(mse=float(np.mean(e)),cases=e)
    result={}
    for mode in MODES:
        models=[Model(by['fit'],mode,l) for l in LAMBDAS]
        grid=[score(m,'val')['mse'] for m in models];i=int(np.argmin(grid))
        result[mode]=dict(ridge=LAMBDAS[i],val_grid=grid,**{p:score(models[i],p) for p in ('val','gaincal','held')})
    gate=all(result['history']['gaincal']['mse']<v['gaincal']['mse'] and result['history']['held']['mse']<v['held']['mse'] for k,v in result.items() if k!='history')
    rank={}
    for mode in ('history','last','direct','input_last'):
        rank[mode]=[int(np.linalg.matrix_rank(x-x.mean(0))) for x in (np.stack([feature(v,mode) for v in by['fit'] if v['gain']==g]) for g in ANCHORS)]
    return dict(status='exploratory',gate=gate,results=result,fit_rank=rank)

def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    res=[]
    for path in a.paths:
        d=json.loads(path.read_text());rows,checks=collect(d);res.append(dict(seed=d['capture']['seed'],checks=checks,evaluation=evaluate(rows)))
    a.out.write_text(json.dumps(res,indent=2,sort_keys=True,allow_nan=False)+'\n')
    for r in res:print(r['seed'],r['checks'],r['evaluation'].get('gate'),{k:(v['gaincal']['mse'],v['held']['mse']) for k,v in r['evaluation'].get('results',{}).items()})
if __name__=='__main__':main()
