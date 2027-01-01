"""Hierarchical route and stock-event propensity; no physical action authority."""
from itertools import combinations
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,PAIRS,P,label as route_label
EVENTS=((),)+tuple((z,) for z in range(4))+PAIRS
GRID=(.1,.3,.6);L2=.001;DIM=1+4+4+4+3+3+1

def require(c,msg):
    if not c:raise ValueError(msg)

def sigmoid(x):return float(1/(1+np.exp(-np.clip(x,-30.,30.))))

class EventHistory:
    def __init__(self):self.ema=np.full((3,4),.25);self.last=np.zeros(4)
    def advance(self,actual):
        a=np.array(actual,dtype=float);rates=np.array([1.,.25,.0625])[:,None];self.ema=(1-rates)*self.ema+rates*a;self.last=a
    def features(self,pre,rh,z,peer):
        x=np.r_[1.,np.eye(4)[z],np.eye(4)[peer],pre['atp'][z]-.5,pre['ado'][z]-.5,np.log1p(pre['previous_load'][z]),np.log1p(pre['previous_ca_by_zone'][z]),rh.ema[:,z]-.5,self.ema[:,z]-.25,self.last[z]]
        require(x.shape==(DIM,) and np.isfinite(x).all(),'finite actual pre conditional opportunity');return x

class EventBeta:
    def __init__(self,conditioned=False,counts=None):self.conditioned=conditioned;self.counts=(np.ones((6,4,2,2)) if conditioned else np.ones((6,4,2))) if counts is None else counts.copy()
    def prob(self,r,z,eh):
        v=self.counts[r,z,int(eh.last[z])] if self.conditioned else self.counts[r,z];return float(v[1]/v.sum())
    def advance(self,r,z,eh,event):
        if self.conditioned:self.counts[r,z,int(eh.last[z]),int(event)]+=1
        else:self.counts[r,z,int(event)]+=1

def distribution(pr,q):
    a=np.zeros(len(EVENTS))
    for r,pair in enumerate(PAIRS):
        x,y=pair;u,v=q[r,x],q[r,y]
        for E,p in [((),(1-u)*(1-v)),((x,),u*(1-v)),((y,),(1-u)*v),(pair,u*v)]:a[EVENTS.index(E)]+=pr[r]*p
    require(np.isfinite(a).all() and np.all(a>0) and abs(a.sum()-1)<1e-10,'normalized positive stock-event mask probability');return a

def scores(p,actual):
    y=EVENTS.index(tuple(z for z,v in enumerate(actual) if v));marg=[sum(p[i] for i,E in enumerate(EVENTS) if z in E) for z in range(4)];top=int(np.argmax(marg));return (-float(np.log(p[y])),float(np.sum((p-np.eye(len(EVENTS))[y])**2)),int(np.argmax(p)==y),int(bool(any(actual))),int(bool(actual[top])))

def summarize(rows):
    a=np.asarray(rows);return dict(rows=len(rows),nll=float(a[:,0].mean()),brier=float(a[:,1].mean()),mask_top1=int(a[:,2].sum()),nonempty_actual=int(a[:,3].sum()),top_zone_hit=int(a[:,4].sum()))

def run_owner(rows,route_w,route_counts,eta,event_w=None,event_counts=None,freeze=False):
    rh=History();eh=EventHistory();route=Gibbs(.3,1.,route_w);mark=Counts('markov',route_counts);b=EventBeta(False,event_counts[0] if event_counts else None);bc=EventBeta(True,event_counts[1] if event_counts else None);w=np.zeros(DIM) if event_w is None else event_w.copy();s={k:[] for k in ('uniform_beta','markov_beta','gibbs_beta','gibbs_past_beta','logistic')}
    for pre,active,event in rows:
        f=rh.features(pre);pr=route.predict(f);pm=mark.predict(rh);q=np.zeros((6,4));qc=q.copy();ql=q.copy();feat={}
        for r,pair in enumerate(PAIRS):
            for z,peer in ((pair[0],pair[1]),(pair[1],pair[0])):
                x=eh.features(pre,rh,z,peer);feat[r,z]=x;q[r,z]=b.prob(r,z,eh);qc[r,z]=bc.prob(r,z,eh);ql[r,z]=sigmoid(x@w)
        for k,rp,ep in [('uniform_beta',np.ones(6)/6,q),('markov_beta',pm,q),('gibbs_beta',pr,q),('gibbs_past_beta',pr,qc),('logistic',pr,ql)]:s[k].append(scores(distribution(rp,ep),event))
        y=route_label(active);require(all(not v or z in active for z,v in enumerate(event)),'actual own event only in native active pair')
        if not freeze:
            grad=sum((feat[y,z]*(float(event[z])-ql[y,z]) for z in active),np.zeros(DIM))/2.;w=(1-eta*L2)*w+eta*grad
        for z in active:b.advance(y,z,eh,event[z]);bc.advance(y,z,eh,event[z])
        route.advance(f,pr,y);mark.advance(rh,y);rh.advance(y);eh.advance(event)
    return s,w,b.counts,bc.counts
