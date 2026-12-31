"""Frozen supervised joint-axis/scope producer. No target label at inference.
The joint head preserves whole correlated hypotheses, not independent means.
Unsurveyed facets are not learned negatives; confidence is a proposal gate.
"""
from dataclasses import dataclass
import numpy as np
from .distributed import freeze,hashparts
from .corpus import TRIADS

def normalized(x):
    x=np.asarray(x,float)
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

@dataclass(frozen=True)
class Producer:
    weights: np.ndarray
    threshold: tuple|None
    train_pin: str
    @property
    def pin(self):
        return hashparts('hmce2.producer.v1',self.weights,self.threshold,self.train_pin)
    def score(self,x):
        x=normalized(np.atleast_2d(x))
        return np.c_[x,np.ones(len(x))]@self.weights
    def propose(self,x):
        score=self.score(x)[0]
        order=np.argsort(-score,kind='stable')
        best,runner=int(order[0]),int(order[1]);margin=float(score[best]-score[runner])
        admit=self.threshold is not None and score[best]>=self.threshold[0] and margin>=self.threshold[1]
        # Five entire (category, scope state, score) hypotheses, not the
        # product of marginal category and scope distributions.
        hypotheses=tuple((int(i//4),int(i%4),float(score[i])) for i in order[:5])
        axis,state=divmod(best,4);cue=np.zeros(64,dtype=np.float32);proposal=np.zeros(64,bool)
        if admit:
            w=np.array(TRIADS[state]);cue[axis]=w[2]-w[0];proposal[axis]=True
        return dict(axis=axis,state=state,score=float(score[best]),margin=margin,admitted=bool(admit),
                    hypotheses=hypotheses,occupancy=TRIADS[state] if admit else None,
                    cue64=tuple(map(float,cue)),proposal_mask=tuple(map(bool,proposal)),
                    factual_known_mask=(False,)*64,ordinal_known_mask=(False,)*64,
                    authority=False)

def fit(x,y,groups,cal_x,cal_y):
    x=normalized(x);y=np.asarray(y,int);cal_y=np.asarray(cal_y,int)
    if len(x)!=len(groups) or y.shape!=(len(x),) or np.any(y<0) or np.any(y>=256):
        raise ValueError('joint supervised fit data')
    _,i,counts=np.unique(groups,return_inverse=True,return_counts=True)
    wt=1/np.sqrt(counts[i]);a=np.c_[x,np.ones(len(x))]
    aa=a*wt[:,None];b=np.eye(256)[y]*wt[:,None]
    reg=np.eye(a.shape[1])*.08;reg[-1,-1]=.0001
    w=freeze(np.linalg.solve(aa.T@aa+reg,aa.T@b),'<f4')
    p=Producer(w,None,hashparts(x,y,tuple(groups)))
    s=p.score(cal_x);order=np.argsort(-s,axis=1,kind='stable');top=order[:,0];v=s[np.arange(len(s)),top];margin=v-s[np.arange(len(s)),order[:,1]]
    # Predeclared rule: 90% exact joint precision, at least 8 cal admissions.
    # Calibration only, no held labels. An empty usable set is a valid result.
    choices=[]
    for a0 in np.r_[0,np.quantile(v,np.linspace(0,1,21))]:
        for m0 in np.r_[0,np.quantile(margin,np.linspace(0,1,21))]:
            ok=(v>=a0)&(margin>=m0);n=int(ok.sum())
            if n>=8 and int((ok&(top==cal_y)).sum())/n>=.9:
                choices.append((n,float(a0),float(m0)))
    th=None if not choices else tuple(max(choices)[1:])
    return Producer(w,th,p.train_pin)

def metrics(p,x,y):
    s=p.score(x);r=np.argsort(-s,axis=1,kind='stable')
    known=y>=0;top=r[:,0];m=s[np.arange(len(s)),top]-s[np.arange(len(s)),r[:,1]]
    accept=np.zeros(len(y),bool) if p.threshold is None else (s[np.arange(len(s)),top]>=p.threshold[0])&(m>=p.threshold[1])
    correct=top==y
    return dict(n=int(len(y)),reviewed=int(known.sum()),unsurveyed=int((~known).sum()),
        raw_joint=int((known&correct).sum()),raw_axis=int((known&(top//4==y//4)).sum()),
        raw_scope=int((known&(top%4==y%4)).sum()),top5_joint=int((known&(r[:,:5]==y[:,None]).any(1)).sum()),
        accepted=int(accept.sum()),correct=int((accept&correct).sum()),wrong=int((accept&~correct).sum()),
        accepted_unsurveyed=int((accept&~known).sum()),covered_axes=int(len(set((y[accept&correct]//4).tolist()))),
        precision=None if not accept.any() else float((accept&correct).sum()/accept.sum()),
        known_coverage=float((accept&known).sum()/max(1,known.sum())))
