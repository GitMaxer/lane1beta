"""Fit-only factor readout and calibrated agreement of correlated physical views."""
import numpy as np
from collections import Counter
from .composition import AXES,NAMES,field,partial,retrieve,equal
MODES=('dendrite','mesh','spikes','combined',*(f'D{i+1}' for i in range(7)))

def feature(a,k):return np.concatenate([a[x] for x in ('dendrite','mesh','spikes')]) if k=='combined' else a[k]

def fit(xs,ys):
    models={}
    y=np.asarray(ys)
    for k in MODES:
        a=np.stack([feature(x,k) for x in xs]);center=a.mean(0);a=a-center
        scale=max(float(np.linalg.norm(a,axis=1).mean()),1e-8);a/=scale;gram=a@a.T+.5*np.eye(len(a))
        models[k]=(center,scale,a,[np.linalg.solve(gram,np.eye(len(AXES[i]))[y[:,i]]) for i in range(4)])
    return models

def predict(models,x,k):
    center,scale,a,cs=models[k];q=a@((feature(x,k)-center)/scale);out=[]
    for c in cs:
        z=q@c;order=np.argsort(z);j=int(order[-1]);out.append((j,float(z[j]),float(z[j]-z[order[-2]])))
    return out

def calibrate(models,cal):
    th={};counts={}
    for k in MODES:
        p=[(predict(models,x,k),y) for x,y in cal];tt=[];cc=[]
        for i in range(4):
            q=[(z[i],y[i]) for z,y in p];good=[z[0]==y and z[2]>1e-6 for z,y in q];best=None
            for sc in {z[1] for (z,y),ok in zip(q,good) if ok}:
                for ma in {z[2] for (z,y),ok in zip(q,good) if ok}:
                    accept=[z[1]>=sc-1e-12 and z[2]>=max(1e-6,ma-1e-12) for z,y in q]
                    if any(a and not b for a,b in zip(accept,good)):continue
                    v=(sum(accept),ma,sc)
                    if best is None or v>best:best=v
            tt.append(None if best is None else (best[2]-1e-12,max(1e-6,best[1]-1e-12)));cc.append(0 if best is None else best[0])
        th[k]=tt;counts[k]=cc
    # Distinct native views, not independent factual witnesses. Exclude aggregate
    # dendrite/combined when selecting a branch-level agreement pair.
    pool=('mesh','spikes',*(f'D{i+1}' for i in range(7)))
    choices=[sorted((k for k in pool if counts[k][i]>0),key=lambda k:(-counts[k][i],pool.index(k)))[:2] for i in range(4)]
    return th,counts,choices

def decode(models,thresholds,choices,x,mem):
    outs={}
    for k in MODES:
        pr=predict(models,x,k)
        for qual in ('raw','qualified'):
            fs=[]
            for i,(j,s,m) in enumerate(pr):
                th=thresholds[k][i];ok=m>1e-6 and (qual=='raw' or (th is not None and s>=th[0] and m>=th[1]))
                fs.append(retrieve(mem,NAMES[i],field(i,j)) if ok else None)
            outs[k+':'+qual]=fs
    single=[];agreement=[]
    for i,ks in enumerate(choices):
        a=outs[ks[0]+':qualified'][i] if ks else None
        b=outs[ks[1]+':qualified'][i] if len(ks)>1 else None
        single.append(a);agreement.append(a if equal(a,b) else None)
    outs['selected']=single;outs['agreement']=agreement
    return outs

def score(fs,truth):
    c=Counter();n=0
    for p,f,w in zip(NAMES,fs,truth):
        k='correct' if equal(f,w) else 'refused' if f is None else 'wrong' if w is not None else 'unknown_admit'
        c[k]+=1;n+=f is not None;c[p+'_'+k]+=1
    c['complete_correct']+=c['correct']==4;c['complete_wrong']+=n==4 and c['correct']!=4
    c['partial_correct']+=0<n<4 and c['wrong']==c['unknown_admit']==0;c['partial_wrong']+=0<n<4 and c['wrong']+c['unknown_admit']>0;c['empty']+=n==0
    return c

def branch_assign(xs,ys,causal):
    y=np.asarray(ys);scores=np.zeros((7,4));sens=np.mean(np.asarray(causal),axis=0)
    for k in range(7):
        a=np.stack([x[f'D{k+1}'] for x in xs]);a=a-a.mean(0)
        for i in range(4):
            groups=[a[y[:,i]==j] for j in range(len(AXES[i]))]
            if any(not len(g) for g in groups):continue
            between=np.mean([float((g.mean(0)**2).sum()) for g in groups]);within=np.mean([float(((g-g.mean(0))**2).sum(1).mean()) for g in groups])
            scores[k,i]=min(100.,between/max(within,1e-10))*float(sens[k])
    result=[None]*7;unused=set(range(7))
    # Coverage if supported; never activate a zero-evidence branch.
    for i in sorted(range(4),key=lambda i:-float(scores[:,i].max())):
        k=max(unused,key=lambda k:(scores[k,i],-k))
        if scores[k,i]>1e-10:result[k]=i;unused.remove(k)
    for k in unused:
        i=int(np.argmax(scores[k]))
        if scores[k,i]>1e-10:result[k]=i
    return result,scores.tolist(),sens.tolist()
