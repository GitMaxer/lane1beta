"""Detached controlled population-response diagnosis, protocol Y270."""
from __future__ import annotations
import argparse,json
from pathlib import Path
import numpy as np
from .observability import bounds
from ..y268.audit import decode

def windows(v,width):
    if width==256:return [v[i] for i in range(3,len(v),4)]
    if width==512:return [np.r_[v[i-2],v[i]] for i in range(3,len(v),4)]
    raise ValueError('native working width')
ANCHORS=np.array([.35,.55,.75])
LAMBDAS=(.01,.1,1.,10.)
MODES=('candidate','shared','sham','nearest','mean','identity')


class Response:
    """Three-anchor source-local ridge maps; no extrapolation."""
    def __init__(self,x,y,mode,ridge):
        x=np.asarray(x,float);y=np.asarray(y,float)
        if x.ndim!=2 or len(x)<8 or y.shape!=(3,*x.shape) or not np.isfinite(x).all() or not np.isfinite(y).all():raise ValueError('fit shapes')
        if mode not in MODES or ridge not in LAMBDAS:raise ValueError('mode or ridge')
        self.mode=mode;self.center=x.mean(axis=0);self.x=x-self.center
        self.scale=max(float(np.mean(np.sum(self.x**2,axis=1))),1e-12)
        gram=self.x@self.x.T/self.scale
        d=y-x[None];self.offset=d.mean(axis=1);res=d-self.offset[:,None]
        if mode=='shared':res=np.broadcast_to(res.mean(axis=0),res.shape)
        elif mode=='sham':res=np.roll(res,7,axis=1)
        elif mode in ('mean','identity'):res=np.zeros_like(res)
        self.dual=np.stack([np.linalg.solve(gram+ridge*np.eye(len(x)),r) for r in res])
    def at_anchors(self,x):
        x=np.asarray(x,float)
        if x.ndim!=1 or x.shape!=self.center.shape or not np.isfinite(x).all():raise ValueError('cue shape')
        if self.mode=='identity':return np.broadcast_to(x,self.offset.shape)
        k=(x-self.center)@self.x.T/self.scale
        return x+self.offset+np.einsum('n,gnw->gw',k,self.dual)
    def read(self,x,g):
        if not np.isfinite(g) or not ANCHORS[0]-1e-12<=g<=ANCHORS[-1]+1e-12:raise ValueError('gain outside support')
        table=self.at_anchors(x)
        if self.mode=='nearest':return table[np.argmin(abs(ANCHORS-g))]
        i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)))
        a=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i])
        return (1-a)*table[i]+a*table[i+1]


def group(rows,width,split):
    result={}
    for r in rows:
        if r['split']!=split:continue
        v=windows(decode(r['vectors']).astype(float),width)
        source=r['source'];x=v[0];g,y=r['gains'][1:],v[1:]
        if source not in result:result[source]=(x,{})
        np.testing.assert_array_equal(result[source][0],x)
        for a,b in zip(g,y,strict=True):
            if a in result[source][1]:raise ValueError('duplicate gain for source')
            result[source][1][a]=b
    return result


def examples(groups):
    return [(s,x,g,y) for s,(x,ts) in groups.items() for g,y in sorted(ts.items())]


def matrix(grouped):
    x=np.stack([x for x,_ in grouped.values()])
    y=np.stack([np.stack([t[float(g)] for _,t in grouped.values()]) for g in ANCHORS])
    return x,y


def score(m,rows):
    err=[float(np.mean((m.read(x,g)-y)**2)) for _,x,g,y in rows]
    return dict(mse=float(np.mean(err)),case_mse=err)


def held_cases(rows,width):
    result=[]
    for r in rows:
        if r['split']!='held':continue
        v=windows(decode(r['vectors']).astype(float),width)
        result.append((r['source'],v[0],r['gains'][1],v[1]))
    return result


def evaluate(c,width):
    rows=c['rows'];fit=group(rows,width,'fit');val=group(rows,width,'val');cal=group(rows,width,'gaincal')
    assert len(fit)==len(val)==len(cal)==16
    assert not(set(fit)&set(val) or set(fit)&set(cal) or set(val)&set(cal))
    x,y=matrix(fit);xv,yv=matrix(val)
    ev=examples(val);ec=examples(cal);eh=held_cases(rows,width);assert len(eh)==8 and not (set(s for s,*_ in eh)&(set(fit)|set(val)|set(cal)))
    models={};results={}
    for mode in MODES:
        if mode=='nearest':continue
        options=[Response(x,y,mode,l) for l in LAMBDAS]
        scores=[score(m,ev)['mse'] for m in options];idx=int(np.argmin(scores));models[mode]=options[idx]
        results[mode]=dict(ridge=LAMBDAS[idx],anchor_validation_grid=scores)
    grid=results['candidate']['ridge'];models['nearest']=Response(x,y,'nearest',grid)
    results['nearest']=dict(ridge=grid)
    for mode,m in models.items():
        pred=np.stack([m.at_anchors(v) for v in xv],axis=1)
        contrasts=(pred[1:]-pred[:1])-(yv[1:]-yv[:1])
        results[mode].update(anchor_validation=score(m,ev),anchor_contrast_mse=float(np.mean(contrasts**2)),
                             intermediate=score(m,ec),held_first_diagnostic=score(m,eh))
    controls=[m for m in MODES if m!='candidate']
    gate=all(results['candidate']['intermediate']['mse']<results[m]['intermediate']['mse'] for m in controls)
    heldbetter=all(results['candidate']['held_first_diagnostic']['mse']<results[m]['held_first_diagnostic']['mse'] for m in controls)
    return dict(width=width,fit_rank=int(np.linalg.matrix_rank(x-x.mean(axis=0))),fit_unique=len({v.tobytes() for v in x}),
                validation_unique=len({v.tobytes() for v in xv}),fit_response_norm_range=[float(np.min(np.linalg.norm(y-x[None],axis=-1))),float(np.max(np.linalg.norm(y-x[None],axis=-1)))],
                results=results,observability={split:[dict(gain=float(g),**bounds(xx,yy[i])) for i,g in enumerate(ANCHORS)] for split,xx,yy in (('fit',x,y),('val',xv,yv))},
                intermediate_gate=gate,held_gate=gate and heldbetter,rollout_qualified=False)


def main():
    p=argparse.ArgumentParser();p.add_argument('paths',nargs='+',type=Path);p.add_argument('--out',type=Path,required=True);a=p.parse_args()
    out=[]
    for path in a.paths:
        c=json.loads(path.read_text())['capture'];out.append(dict(seed=c['seed'],results=[evaluate(c,w) for w in (256,512)]))
    a.out.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')
if __name__=='__main__':main()
