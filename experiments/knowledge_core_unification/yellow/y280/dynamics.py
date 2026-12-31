"""Fixed gain-anchored affine residual, optional nonexpansive projection."""
from __future__ import annotations
import numpy as np
from ..y270.identify import ANCHORS,LAMBDAS
MODES=('candidate','local','shared','shared_clipped','nearest','identity','mean','sham','direct','velocity')
def contraction(A):
    U,s,V=np.linalg.svd(A,full_matrices=False)
    return (U*np.minimum(s,1.))@V,float(s[0]),float(np.min(s))

def ridge(x,y,l):
    scale=max(float(np.mean(np.sum(x*x,axis=1))),1e-12);K=x@x.T/scale
    return (x.T/scale)@np.linalg.solve(K+l*np.eye(len(x)),y)

def interval(g):
    if not ANCHORS[0]-1e-12<=g<=ANCHORS[-1]+1e-12:raise ValueError('gain outside anchor support')
    i=min(1,max(0,int(np.searchsorted(ANCHORS,g,side='right')-1)));a=(g-ANCHORS[i])/(ANCHORS[i+1]-ANCHORS[i]);return i,a

class Transition:
    def __init__(self,rows,mode,l):
        self.mode=mode;self.params=[];self.norms=[];self.support=[]
        groups=[[r for r in rows if r['gain']==g] for g in ANCHORS]
        if any(len(g)!=12 for g in groups):raise ValueError('fit anchors')
        tmp=[];d=len(groups[0][0]['z'][0])
        for rr in groups:
            X=np.concatenate([r['z'][:2] for r in rr]);Y=np.concatenate([r['z'][1:3] for r in rr])
            if mode=='direct':
                X=np.stack([r['input'] for r in rr]);Y=np.stack([r['z'][1:3].reshape(-1) for r in rr])
                mx=X.mean(0);my=Y.mean(0);tmp.append((mx,my,X-mx,Y-my));continue
            R=Y-X;mx=X.mean(0);my=R.mean(0);x=X-mx;y=R-my
            if mode=='sham':y=np.roll(y.reshape(len(rr),2,d),5,axis=0).reshape(y.shape)
            tmp.append((mx,my,x,y))
        if mode in ('shared','shared_clipped'):
            B=ridge(np.concatenate([t[2] for t in tmp]),np.concatenate([t[3] for t in tmp]),l)
        for mx,my,x,y in tmp:
            if mode=='direct':A=ridge(x,y,l);bias=my-mx@A
            else:
                if mode in ('identity','mean'):A=np.eye(d)
                else:A=np.eye(d)+(B if mode in ('shared','shared_clipped') else ridge(x,y,l))
                target_mean=mx+my
                if mode in ('candidate','shared_clipped'):A,_,_=contraction(A)
                bias=np.zeros(d) if mode=='identity' else target_mean-mx@A
            self.params.append((A,bias));self.support.append((mx,float(np.max(np.linalg.norm(x,axis=1)))))
            self.norms.append(float(np.linalg.svd(A,compute_uv=False)[0]))
    def mixed(self,g):
        i,a=interval(g)
        if self.mode=='nearest':
            A,b=self.params[int(np.argmin(abs(ANCHORS-g)))];return A,b
        A,b=self.params[i];C,d=self.params[i+1]
        return (1-a)*A+a*C,(1-a)*b+a*d
    def step(self,x,g):
        A,b=self.mixed(g);return x@A+b
    def direct(self,r):
        pair=self.step(r['input'],r['gain']).reshape(2,-1)
        return np.vstack((pair,2*pair[1]-pair[0]))
    def predict(self,r,teacher=False):
        if self.mode=='direct':return self.direct(r)
        z=r['z'];g=r['gain'];out=[]
        if teacher:return np.stack([self.step(x,g) for x in z[:3]])
        q=z[0];A,b=self.mixed(g)
        if self.mode=='velocity':
            first=q@A+b;d=first-q;return np.stack([q+(i+1)*d for i in range(3)])
        for _ in range(3):
            q=q@A+b;out.append(q)
        return np.stack(out)
    def support_ratio(self,r,pred):
        if self.mode=='direct':return None
        # Diagnostic only: distance from anchor fit input centers relative to
        # maximum fitted radius, not an acceptance certificate.
        i,a=interval(r['gain']);out=[]
        for x in np.vstack((r['z'][0],pred[:2])):
            out.append(max(float(np.linalg.norm(x-self.support[j][0])/max(self.support[j][1],1e-12)) for j in (i,i+1)))
        return out

def evaluate(rows):
    by={p:[r for r in rows if r['split']==p] for p in ('fit','val','gaincal','held')}
    if list(map(len,by.values()))!=[36,24,8,8]:return dict(status='phase_refused',counts={k:len(v) for k,v in by.items()})
    def validation(m):
        return float(np.mean([np.mean((m.predict(r,True)[:2]-r['z'][1:3])**2) for r in by['val']]))
    def score(m,part,teacher):
        preds=[m.predict(r,teacher) for r in by[part]]
        e=np.stack([np.mean((p-r['z'][1:])**2,axis=1) for p,r in zip(preds,by[part],strict=True)])
        support=[m.support_ratio(r,p) for r,p in zip(by[part],preds,strict=True)] if not teacher else []
        return dict(mse=float(e.mean()),horizon_mse=e.mean(0).tolist(),case_mse=e.tolist(),max_support_ratio=None if not support or support[0] is None else float(np.max(support)))
    result={}
    for mode in MODES:
        models=[Transition(by['fit'],mode,l) for l in LAMBDAS]
        scores=[validation(m) for m in models];i=int(np.argmin(scores));m=models[i]
        result[mode]=dict(ridge=LAMBDAS[i],val_grid=scores,anchor_operator_norms=m.norms,
                          **{k:dict(rollout=score(m,k,False),teacher=score(m,k,True)) for k in ('gaincal','held')})
    def wins(k):
        a=result['candidate'][k]['rollout']
        return all(a['mse']<v[k]['rollout']['mse'] and a['horizon_mse'][2]<v[k]['rollout']['horizon_mse'][2] for h,v in result.items() if h!='candidate')
    return dict(status='diagnostic',intermediate_gate=wins('gaincal'),held_gate=wins('gaincal') and wins('held'),results=result)
