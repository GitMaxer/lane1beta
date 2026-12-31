"""Fresh phase-conditioned event transition diagnostic, no future target fitting."""
from __future__ import annotations
import numpy as np
from ..y270.identify import ANCHORS,LAMBDAS
from ..y280.dynamics import ridge,contraction,interval
MODES=('phase','phase_clipped','phase_shared','phase_sham','stationary','stationary_clipped','stationary_shared','phase_mean','identity','direct','repeat3')

class Model:
    def __init__(self,rows,mode,l):
        self.mode=mode;self.params={};self.norms={}
        groups=[[r for r in rows if r['gain']==g] for g in ANCHORS]
        if any(len(g)!=12 for g in groups):raise ValueError('fit anchors')
        d=len(rows[0]['z'][0])
        if mode=='direct':
            for i,rr in enumerate(groups):
                x=np.stack([r['input'] for r in rr]);y=np.stack([r['z'][1:6].reshape(-1) for r in rr]);mx=x.mean(0);my=y.mean(0)
                A=ridge(x-mx,y-my,l);self.params[i,0]=(A,my-mx@A)
            return
        phase_mode=mode in ('phase','phase_clipped','phase_shared','phase_sham','phase_mean')
        for p in (range(3) if phase_mode else (0,)):
            tmp=[]
            for rr in groups:
                xs=[];ys=[]
                for si,r in enumerate(rr):
                    for j in range(5): # only events 1..6; never 6->7 or 7->8
                        label=(j+si%3)%3 if mode=='phase_sham' else j%3
                        if phase_mode and label!=p:continue
                        xs.append(r['z'][j]);ys.append(r['z'][j+1]-r['z'][j])
                X=np.stack(xs);Y=np.stack(ys);mx=X.mean(0);my=Y.mean(0);tmp.append((mx,my,X-mx,Y-my))
            shared=ridge(np.vstack([t[2] for t in tmp]),np.vstack([t[3] for t in tmp]),l) if mode in ('phase_shared','stationary_shared') else None
            for i,(mx,my,x,y) in enumerate(tmp):
                if mode in ('identity','phase_mean'):A=np.eye(d)
                else:A=np.eye(d)+(shared if shared is not None else ridge(x,y,l))
                if mode in ('phase_clipped','stationary_clipped'):A,_,_=contraction(A)
                b=np.zeros(d) if mode=='identity' else mx+my-mx@A
                self.params[i,p]=(A,b);self.norms[f'{i}:{p}']=float(np.linalg.norm(A,2))
    def step(self,x,g,p):
        i,a=interval(g)
        if self.mode not in ('phase','phase_clipped','phase_shared','phase_sham','phase_mean'):p=0
        A,b=self.params[i,p];C,d=self.params[i+1,p];return x@((1-a)*A+a*C)+(1-a)*b+a*d
    def predict(self,r,teacher=False):
        z=r['z'];g=r['gain']
        if self.mode=='direct':
            p=self.step(r['input'],g,0).reshape(5,-1)
            return np.vstack((p,p[2],p[3]))
        out=[];q=z[0];history=[q.copy()]
        for j in range(7):
            if self.mode=='repeat3' and j>=2:
                pred=z[j-2] if teacher else history[j-2]
            else:pred=self.step(z[j] if teacher else q,g,j%3)
            out.append(pred);q=pred;history.append(q)
        return np.stack(out)

def evaluate(rows):
    by={p:[r for r in rows if r['split']==p] for p in ('fit','val','gaincal','held')}
    if list(map(len,by.values()))!=[36,24,8,8]:return dict(status='phase_refused',counts={k:len(v) for k,v in by.items()})
    def validation(m):
        return float(np.mean([np.mean((m.predict(r,True)[:5]-r['z'][1:6])**2) for r in by['val']]))
    def score(m,k,teacher):
        e=np.stack([np.mean((m.predict(r,teacher)-r['z'][1:])**2,axis=1) for r in by[k]])
        return dict(mse=float(e.mean()),time_held_mse=float(e[:,-2:].mean()),horizon_mse=e.mean(0).tolist(),case_mse=e.tolist())
    result={}
    for mode in MODES:
        models=[Model(by['fit'],mode,l) for l in LAMBDAS];scores=[validation(m) for m in models];i=int(np.argmin(scores));m=models[i]
        result[mode]=dict(ridge=LAMBDAS[i],val_grid=scores,norms=m.norms,**{k:dict(rollout=score(m,k,False),teacher=score(m,k,True)) for k in ('gaincal','held')})
    def gate(p):
        a=result['phase'][p]['rollout'];return all(a['mse']<v[p]['rollout']['mse'] and a['time_held_mse']<v[p]['rollout']['time_held_mse'] for k,v in result.items() if k!='phase')
    return dict(status='diagnostic',intermediate_gate=gate('gaincal'),held_gate=gate('gaincal') and gate('held'),results=result)
