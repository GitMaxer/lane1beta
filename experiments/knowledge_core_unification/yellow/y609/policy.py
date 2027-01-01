"""Independent, bounded adaptive g residual trained on actual own selected outcomes.
No source h, private tensor, answer or future label is an input to g.
"""
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import digest
from experiments.knowledge_core_unification.yellow.y604.model import sigmoid
ETA=.45; RADIUS=2.; TEMPERATURE=.75; EPS=.1; DIM=12
def feature(c,pre,history):
    z=c['zone']
    # zone identity, actual local resources and causal event history
    a=np.r_[1.,np.eye(4)[z],pre['atp'][z]-.5,pre['ado'][z]-.5,
        np.log1p(pre['previous_load'][z]),np.log1p(pre['previous_ca_by_zone'][z]),
        history.ema[:,z]-.25]
    assert a.shape==(DIM,) and np.all(np.isfinite(a))
    return np.clip(a,-2,2)
def proposal(candidates,pre,predictor,pred,theta,uniform):
    assert 0<=uniform<1
    assert np.asarray(theta).shape==(DIM,) and np.linalg.norm(theta)<=RADIUS+1e-10
    cand=sorted(candidates,key=lambda c:c['zone'])
    if not cand:return None,{}
    x=np.array([feature(c,pre,predictor.eh) for c in cand])
    prior=np.clip(np.array([pred['event_marginal'][c['zone']] for c in cand]),1e-6,1-1e-6)
    y=np.log(prior/(1-prior))+x@theta
    soft=np.exp((y-y.max())/TEMPERATURE);soft=(1-EPS)*soft/soft.sum()+EPS/len(soft)
    i=min(int(np.searchsorted(np.cumsum(soft),uniform,side='right')),len(cand)-1)
    return cand[i]['zone'],dict(zone=cand[i]['zone'],features=x[i].tolist(),probability=sigmoid(y[i]),choice_probability=float(soft[i]),proposal_sha=digest(cand[i]))
def update(theta,record,success):
    assert isinstance(success,bool) and record
    x=np.asarray(record['features']); assert x.shape==(DIM,)
    t=np.asarray(theta)+ETA*(float(success)-record['probability'])*x/(1+float(x@x))
    return t*min(1,RADIUS/max(np.linalg.norm(t),1e-12))
