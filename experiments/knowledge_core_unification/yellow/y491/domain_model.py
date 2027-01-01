"""One-tick event opportunity forecast for independent adaptive g.
The model is observational and does not authorize a physical write. Input is
only pre-tick features plus previous observed history; explicit post label is
used only in FIT/CAL or evaluation, never in feature extraction/prediction.
"""
from dataclasses import dataclass
from hashlib import sha256
import json,math
import numpy as np
from scipy.special import expit

MODES=('chem','phys','phys_q','recurrent','history','threshold','persistence')
GROUPS=('chem','phys','q','history')

def _hash(v):return sha256(json.dumps(v,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def feature(row,mode):
    p=row['pre'];
    if mode in ('threshold','persistence'):
        v=float(p['threshold'] if mode=='threshold' else p['history'][-1]);
        if not math.isfinite(v):raise ValueError('finite pre-threshold feature')
        return np.array([v])
    groups={'chem':('chem',),'phys':('chem','phys'),'phys_q':('chem','phys','q'),'recurrent':GROUPS,'history':('history',)}[mode]
    a=[]
    for key in groups:
        v=np.asarray(p[key],dtype='f8')
        if v.ndim!=1 or not len(v) or not np.isfinite(v).all():raise ValueError('finite fixed pre features required')
        a.extend(v)
    return np.asarray(a,dtype='f8')

def _label(row):
    y=row['event'];
    if type(y) is not bool:raise ValueError('actual paired same-tick event label')
    return int(y)

def _eligible(row):
    safe=row['pre']['safe']
    if type(safe) is not bool:raise ValueError('explicit chemical safety gate')
    return safe

def _panels(panels,cohort):
    if not panels or any(p['cohort']!=cohort for p in panels):raise ValueError('explicit owner cohort')
    ids=tuple(p['owner'] for p in panels)
    if len(set(ids))!=len(ids) or any(not p['rows'] for p in panels):raise ValueError('unique nonempty owner panels')
    for p in panels:
        seen=set()
        for r in p['rows']:
            # Provenance enough to forbid current/post event entering history;
            # native capture adapter independently verifies actual tick clock.
            k=(r['episode'],r['tick'],r['column'])
            if k in seen or r['pre_tick']!=r['tick']-1 or r['history_end']!=r['pre_tick']:raise ValueError('duplicate or noncausal row clock')
            seen.add(k);_label(r);_eligible(r)
    return ids

def _owner_weights(panels):
    n=sum(len(p['rows']) for p in panels);return np.concatenate([np.full(len(p['rows']),n/(len(panels)*len(p['rows']))) for p in panels])

def _matrix(panels,mode):
    x=np.stack([feature(r,mode) for p in panels for r in p['rows']]);y=np.array([_label(r) for p in panels for r in p['rows']],dtype='f8');return x,y

def _fit_logistic(X,y,weights,alpha):
    mu=np.average(X,axis=0,weights=weights);sd=np.sqrt(np.average((X-mu)**2,axis=0,weights=weights));sd=np.maximum(sd,1e-6);Z=np.c_[np.ones(len(X)),(X-mu)/sd];R=np.eye(Z.shape[1])*alpha;R[0,0]=1e-6;w=np.zeros(Z.shape[1]);
    def loss(a):
        z=Z@a;return float(np.sum(weights*(np.logaddexp(0,z)-y*z))+.5*a@R@a)
    for _ in range(60):
        p=expit(Z@w);grad=Z.T@(weights*(p-y))+R@w;H=(Z.T*(weights*p*(1-p)))@Z+R;d=np.linalg.solve(H,grad);base=loss(w);step=1.
        while step>1e-8 and loss(w-step*d)>base:step*=.5
        w-=step*d
        if np.linalg.norm(step*d)<1e-8:break
    return mu,sd,w

def _raw(x,mu,sd,w):return np.c_[np.ones(len(x)),(x-mu)/sd]@w

def _cal_threshold(owner_scores,*,minimum=1,max_false=0):
    # Scores are empirical, owners may have dependent ticks. No binomial IID
    # guarantee: require each calibration owner to attain same fixed support
    # floor with no more than stated false positives. Refuse when impossible.
    if any(sum(eligible and not y for s,eligible,y in p)==0 or sum(eligible and y for s,eligible,y in p)<minimum for p in owner_scores):return None,[]
    candidates=sorted({float(s) for p in owner_scores for s,eligible,_ in p if eligible},reverse=True);best=None
    for t in candidates:
        nums=[(sum(eligible and s>=t and y for s,eligible,y in p),sum(eligible and s>=t and not y for s,eligible,y in p)) for p in owner_scores]
        if min(tp for tp,fp in nums)<minimum or max(fp for tp,fp in nums)>max_false:continue
        utility=(sum(tp for tp,_ in nums),-sum(fp for _,fp in nums),t)
        if best is None or utility>best[0]:best=(utility,t,nums)
    return (None,[]) if best is None else (best[1],best[2])

@dataclass(frozen=True)
class Policy:
    mode:str;mean:tuple;scale:tuple;weights:tuple;temperature:float;threshold:float|None;fit_owners:tuple;cal_owners:tuple;cal_counts:tuple;identity:str;ood_limit:float=8.
    def score(self,row):
        x=feature(row,self.mode);mu=np.asarray(self.mean);sd=np.asarray(self.scale);w=np.asarray(self.weights)
        if x.shape!=mu.shape or not np.isfinite(x).all():raise ValueError('pre feature schema mismatch')
        z=(x-mu)/sd;used=np.abs(w[1:])>1e-8;return float(expit((w[0]+z@w[1:])/self.temperature)),bool(np.max(np.abs(z[used]),initial=0.)<=self.ood_limit)
    def predict(self,row):
        s,domain=self.score(row)
        if not _eligible(row):return dict(status='chemical_refusal',score=s,accepted=False)
        if not domain:return dict(status='out_of_fit_domain',score=s,accepted=False)
        if self.threshold is None:return dict(status='calibration_refusal',score=s,accepted=False)
        return dict(status='event_opportunity' if s>=self.threshold else 'score_refusal',score=s,accepted=s>=self.threshold)

def fit(fit_panels,cal_panels,mode,*,alpha=4.,minimum=1,max_false=0,ood_limit=8.):
    if mode not in MODES or type(minimum) is not int or minimum<1 or type(max_false) is not int or max_false<0 or not math.isfinite(alpha) or alpha<=0 or not math.isfinite(ood_limit) or ood_limit<=0:raise ValueError('fixed model and calibration controls')
    fids=_panels(fit_panels,'fit');cids=_panels(cal_panels,'cal');
    if set(fids)&set(cids):raise ValueError('owner leakage')
    X,y=_matrix(fit_panels,mode);wc=_owner_weights(fit_panels);xc,yc=_matrix(cal_panels,mode);cw=_owner_weights(cal_panels)
    if len(set(y))!=2:raise ValueError('both FIT event classes required')
    mu,sd,w=_fit_logistic(X,y,wc,alpha)
    if mode in ('threshold','persistence'):
        # Predeclared monotone physical threshold/persistence direction only;
        # no learned nonlinear relation or sign reversal. If fitted slope is
        # negative, a constant score is retained as a legitimate null.
        w[1:]=np.maximum(w[1:],0.)
    lc=np.asarray([float(w[0]+((row-mu)/sd)@w[1:]) for row in xc],dtype='f8')
    def loss(t):return float(np.average(np.logaddexp(0,lc/t)-yc*lc/t,weights=cw))
    T=float(min(np.exp2(np.linspace(-2,2,41)),key=lambda t:(loss(t),abs(math.log(t)),t)));scores=np.asarray([float(expit(v/T)) for v in lc]);used=np.abs(w[1:])>1e-8;domain=np.max(np.abs(((xc-mu)/sd)[:,used]),axis=1,initial=0.)<=ood_limit;off=0;owner_scores=[]
    for p in cal_panels:
        subset=[]
        for r in p['rows']:
            subset.append((float(scores[off]),bool(domain[off] and _eligible(r)),_label(r)));off+=1
        owner_scores.append(subset)
    th,nums=_cal_threshold(owner_scores,minimum=minimum,max_false=max_false);payload=[mode,mu.tolist(),sd.tolist(),w.tolist(),T,th,fids,cids,nums,ood_limit]
    return Policy(mode,tuple(mu),tuple(sd),tuple(w),T,th,fids,cids,tuple(tuple(n) for n in nums),_hash(payload),ood_limit)

def _auc(y,s):
    p=s[y==1];n=s[y==0]
    if not len(p) or not len(n):return None
    # Rank equivalent exact pair count, ties half; avoids quadratic matrix.
    n=np.sort(n);return float(np.mean((np.searchsorted(n,p,'left')+np.searchsorted(n,p,'right'))/(2*len(n))))
def evaluate(model,panels,cohort='held'):
    ids=_panels(panels,cohort)
    if cohort=='held' and set(ids)&(set(model.fit_owners)|set(model.cal_owners)):raise ValueError('held owner leakage')
    out=[]
    for p in panels:
        r=p['rows'];y=np.array([_label(q) for q in r]);pred=[model.predict(q) for q in r];s=np.array([q['score'] for q in pred]);accept=np.array([q['accepted'] for q in pred]);safe=np.array([_eligible(q) for q in r]);tp=int((accept&(y==1)).sum());fp=int((accept&(y==0)).sum());out.append(dict(owner=p['owner'],n=len(y),positives=int(y.sum()),negatives=int((1-y).sum()),safe=int(safe.sum()),safe_positives=int((safe&(y==1)).sum()),accepted=int(accept.sum()),tp=tp,fp=fp,precision=None if tp+fp==0 else tp/(tp+fp),recall=tp/max(1,int((safe&(y==1)).sum())),auc=_auc(y,s),brier=float(np.mean((s-y)**2)),logloss=float(np.mean(-y*np.log(np.maximum(s,1e-15))-(1-y)*np.log(np.maximum(1-s,1e-15)))),chemical_refused=sum(q['status']=='chemical_refusal' for q in pred),ood_refused=sum(q['status']=='out_of_fit_domain' for q in pred)))
    return out
