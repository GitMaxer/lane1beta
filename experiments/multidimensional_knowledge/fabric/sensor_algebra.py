"""Sensor grounded factor coordinate candidates and learned relational algebra."""
import json, math
from itertools import product
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import ExtraTreesClassifier
from algebra_relations import AXES,CARDS,X,F,world,local_alg

SEEDS=(7103,7109,7121,7127,7129,7151,7159,7177)
D=64
CONDITIONS=(('known',-1),)+tuple((kind,a) for kind in ('missing','novel') for a in range(3))
RANKS=(10,12)
UNKNOWN=tuple(AXES)

class Sensor:
    def __init__(self,seed,kind):
        r=np.random.default_rng(seed+300001)
        self.r=r; self.kind=kind
        self.base=[r.normal(size=(n,D)) / np.sqrt(D) for n in AXES]
        self.unknown={stage:[r.normal(size=(5,D))/np.sqrt(D) for _ in AXES] for stage in ('fit','cal','test')}
        self.context=r.normal(size=(6,D))/np.sqrt(D)
        self.proj=r.normal(size=(D,D))/np.sqrt(D)
    def view(self,coord,cond,stage):
        kind,a=cond; vectors=[self.base[i][v].copy() for i,v in enumerate(coord)]
        if kind=='missing':vectors[a]=np.zeros(D)
        if kind=='novel':vectors[a]=self.unknown[stage][a][self.r.integers(5)]
        raw=sum(vectors)+.15*self.context[self.r.integers(6)]
        if self.kind=='entangled':
            raw=np.tanh(2.5*(raw@self.proj))+.75*np.sqrt(D)*(vectors[0]*vectors[1]+vectors[1]*vectors[2])
        return (raw+self.r.normal(0,.075,D)).astype(np.float32)
    def pair(self,coord,cond,stage):return np.stack([self.view(coord,cond,stage),self.view(coord,cond,stage)])

def dataset(sensor,ids,stage,n):
    raw=[]; coords=[]; conds=[]; truths=[]
    for i in ids:
        for cond in CONDITIONS:
            for j in range(n):
                raw.append(sensor.pair(X[i],cond,stage));coords.append(int(i));conds.append(cond)
                target=X[i].copy()
                if cond[0]!='known':target[cond[1]]=AXES[cond[1]]
                truths.append(target)
    return np.asarray(raw),np.asarray(coords),conds,np.asarray(truths)

def fit_axes(raw,truth):
    flat=raw.reshape(-1,D); yy=np.repeat(truth,2,axis=0)
    return [LogisticRegression(C=8,max_iter=400).fit(flat,yy[:,a]) for a in range(3)]

def probabilities(models,raw):
    return [m.predict_proba(raw.reshape(-1,D)).reshape(len(raw),2,-1) for m in models]

def calib_quantile(probs,models,truth,coords,rank):
    cuts=[]
    for a,(p,m) in enumerate(zip(probs,models)):
        index=np.searchsorted(m.classes_,truth[:,a])
        score=(1-p[np.arange(len(p))[:,None],np.arange(2)[None,:],index[:,None]]).max(1)
        grouped=[max(score[coords==i]) for i in sorted(set(coords))]
        assert len(grouped)==12
        cuts.append(sorted(grouped)[rank-1])
    return cuts

def coordinate_candidates(probs,models,cuts,j):
    sets=[];unknown=[]
    for a,(p,m,t) in enumerate(zip(probs,models,cuts)):
        accepted=set(m.classes_[(1-p[j,0])<=t]) & set(m.classes_[(1-p[j,1])<=t])
        unknown.append(AXES[a] in accepted)
        if AXES[a] in accepted: accepted|=set(range(AXES[a]))
        sets.append(tuple(sorted(v for v in accepted if v<AXES[a])))
    return sets,unknown

def point_candidates(probs,models,j):
    sets=[];unknown=[]
    for a,(p,m) in enumerate(zip(probs,models)):
        label=int(m.classes_[p[j].mean(0).argmax()])
        unknown.append(label==AXES[a])
        sets.append(tuple(range(AXES[a])) if label==AXES[a] else (label,))
    return sets,unknown

INDEX={tuple(x):i for i,x in enumerate(X)}
def compose(q,sets,unknown):
    if any(not s for s in sets): return -1
    # Admit only candidate-consensus and explicit independence under novel/absent
    # sentinel. When unknown axis is accepted, all schema values are considered.
    ids=[INDEX[c] for c in product(*sets)]
    vals=set(int(v) for v in q[ids]);return vals.pop() if len(vals)==1 and -1 not in vals else -1

def target(Y,i,cond,r):
    kind,a=cond
    if Y[i,0,r]!=Y[i,1,r]: return None
    if kind=='known':return int(Y[i,0,r])
    # Missing: relevant relation must be constant across all known completions.
    if kind=='missing':
        match=np.all(X[:,[k for k in range(3) if k!=a]]==X[i,[k for k in range(3) if k!=a]],axis=1)
        labels=set(Y[match,:,r].ravel())
        return int(next(iter(labels))) if len(labels)==1 else None
    # Novel: conservative rule, require global independence of novel axis.
    # This is an evaluation oracle for declared synthetic world law only.
    groups={}
    for j,x in enumerate(X):
        k=tuple(v for k,v in enumerate(x) if k!=a)
        groups.setdefault(k,set()).update(Y[j,:,r])
    return int(Y[i,0,r]) if all(len(v)==1 for v in groups.values()) else None

def metric(out,t):
    return 3 if out<0 else 2 if t is None else 0 if out==t else 1

def direct_models(raw,ids,conds,Y):
    valid=np.array([cond[0]!='novel' for cond in conds])
    models={}
    feat=raw[valid].mean(1);ii=ids[valid]
    for r in range(len(CARDS)):
        if np.any(Y[ii,0,r]!=Y[ii,1,r]):continue
        y=Y[ii,0,r]
        if len(set(y))==1:
            models[r]={'direct_logistic':int(y[0]),'direct_extra':int(y[0])};continue
        models[r]={'direct_logistic':LogisticRegression(C=8,max_iter=400).fit(feat,y),
                   'direct_extra':ExtraTreesClassifier(n_estimators=64,n_jobs=1,random_state=123).fit(feat,y)}
    return models

def direct_predict(models,raw):
    out={}
    for r,ms in models.items():
        out[r]={}
        for name,m in ms.items():
            if isinstance(m,int):out[r][name]=(np.full(len(raw),m),np.ones(len(raw)));continue
            p=m.predict_proba(raw.mean(1));out[r][name]=(m.classes_[p.argmax(1)],p.max(1))
    return out

def direct_gates(outs,ids,conds,Y):
    cuts={}
    for r,ms in outs.items():
        cuts[r]={};truth=np.array([target(Y,i,c,r) if target(Y,i,c,r) is not None else -1 for i,c in zip(ids,conds)])
        for k,(pred,conf) in ms.items():
            use=sorted(set(conf));valid=[]
            for cut in use:
                sel=conf>=cut
                if len(set(ids[sel]))>=3 and np.all(pred[sel]==truth[sel]):valid.append(cut)
            cuts[r][k]=min(valid) if valid else float('inf')
    return cuts

def run(seed,kind):
    Y,fit,val,test=world(seed);sensor=Sensor(seed,kind)
    # Dataset chronology: all parameter fitting happens before final sensor episodes.
    tr,tri,trc,try_=dataset(sensor,fit,'fit',4)
    cv,cvi,cvc,cvy=dataset(sensor,val,'cal',4)
    models=fit_axes(tr,try_); cal=probabilities(models,cv)
    cuts={rank:calib_quantile(cal,models,cvy,cvi,rank) for rank in RANKS}
    rel=[local_alg(fit,Y[fit,:,r],p,val,Y[val,:,r]) for r,p in enumerate(CARDS)]
    direct=direct_models(tr,tri,trc,Y)
    dc=direct_gates(direct_predict(direct,cv),cvi,cvc,Y)
    te,tei,tec,tey=dataset(sensor,test,'test',4)
    pp=probabilities(models,te); dp=direct_predict(direct,te)
    # oracle target/known relation is read only after all predictions/calibration frozen.
    modes=['oracle','point']+[f'set{r}' for r in RANKS]+['direct_logistic','direct_extra','direct_logistic_gated','direct_extra_gated']
    counts={k:np.zeros((len(CONDITIONS),len(CARDS),4),int) for k in modes}
    factor={k:np.zeros((len(CONDITIONS),3,5),int) for k in ['point']+[f'set{r}' for r in RANKS]}
    for j,(i,cond) in enumerate(zip(tei,tec)):
        ci=CONDITIONS.index(cond)
        oracle=[(int(v),) for v in X[i]]
        if cond[0]!='known':oracle[cond[1]]=tuple(range(AXES[cond[1]]))
        candidates={'oracle':(oracle,[cond[0]!='known' and a==cond[1] for a in range(3)]),'point':point_candidates(pp,models,j)}
        for rank,cut in cuts.items():candidates[f'set{rank}']=coordinate_candidates(pp,models,cut,j)
        for k,(sets,u) in candidates.items():
            if k!='oracle':
                for a,(s,unk) in enumerate(zip(sets,u)):
                    label=int(tey[j,a]);known=label<AXES[a];f=factor[k][ci,a]
                    f[0]+=1;f[1]+=int(label in s if known else unk);f[2]+=int(len(s)==1 and known and label in s and not unk);f[3]+=int(unk);f[4]+=len(s)
            for r,q in enumerate(rel):counts[k][ci,r,metric(compose(q,sets,u),target(Y,i,cond,r))]+=1
        for r in range(len(CARDS)):
            for name in ('direct_logistic','direct_extra'):
                if r not in dp: p=-1; g=-1
                else:
                    a,b=dp[r][name];p=int(a[j]);g=p if b[j]>=dc[r][name] else -1
                t=target(Y,i,cond,r)
                counts[name][ci,r,metric(p,t)]+=1
                counts[name+'_gated'][ci,r,metric(g,t)]+=1
    return dict(seed=seed,kind=kind,cuts={str(r):[float(x) for x in c] for r,c in cuts.items()},conditions=CONDITIONS,
        fit_sources=len(tr),cal_sources=len(cv),test_sources=len(te),counts={k:v.tolist() for k,v in counts.items()},
        factor={k:v.tolist() for k,v in factor.items()})

if __name__=='__main__':
    for s in SEEDS:
        for kind in ('additive','entangled'):
            print(json.dumps(run(s,kind),sort_keys=True,separators=(',',':')),flush=True)
