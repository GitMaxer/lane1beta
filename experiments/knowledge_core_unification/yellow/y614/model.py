"""Small fixed conditional actual source-qualification calibration, no physical authority."""
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.model import PAIRS
RIDGE=4.0
DIM=6
def sigmoid_array(x):
    x=np.asarray(x,float);return np.exp(-np.logaddexp(0.,-x))
def features(p,cost):
    z=p['zone']; resources=p['pre']
    x=np.array([1.,np.log(p['mass']/cost),resources['atp'][z]-.5,resources['ado'][z]-.5,np.log1p(resources['previous_load'][z]),np.log1p(resources['previous_ca_by_zone'][z])])
    if not np.isfinite(x).all():raise ValueError('finite current feature vector required')
    return np.clip(x,-2,2)
def row_features(candidates,pre,pred):
    mass=np.array([c['current_mass_units'] for c in candidates],float)
    assert np.all(mass>0)
    cost=np.exp(np.log(mass).mean());out=[]
    for c in candidates:
        z=c['zone'];a=sum(pred['route'][i] for i,p in enumerate(PAIRS) if z in p);mark=sum(pred['markov'][i] for i,p in enumerate(PAIRS) if z in p);e=pred['event_marginal'][z]
        assert 0<e<=a+1e-10 and 0<a<=1+1e-10
        cond=np.clip(e/a,.001,.999);offset=np.log(cond/(1-cond))
        f=features(dict(zone=z,pre=pre,mass=c['current_mass_units']),cost)
        out.append(dict(zone=z,mass=c['current_mass_units'],active_p=float(a),markov=float(mark),event=float(e),offset=float(offset),feature=f))
    return out
def fit(rows):
    a=[r for r in rows if r['active']]
    if not a:raise ValueError('no actual active candidate rows')
    x=np.stack([r['feature'] for r in a]);o=np.array([r['offset'] for r in a]);y=np.array([r['qualified'] for r in a],float)
    w=np.zeros(DIM); eye=np.eye(DIM)
    def loss(w):
        t=o+x@w;return float(np.sum(np.logaddexp(0,t)-y*t)+.5*RIDGE*(w@w))
    for _ in range(80):
        q=sigmoid_array(o+x@w);grad=x.T@(q-y)+RIDGE*w
        if np.max(abs(grad))<1e-9:break
        h=x.T@((q*(1-q))[:,None]*x)+RIDGE*eye
        step=np.linalg.solve(h,grad);l=loss(w);alpha=1.
        while alpha>1e-10 and loss(w-alpha*step)>l-1e-4*alpha*float(grad@step):alpha*=.5
        if alpha<=1e-10:break
        w-=alpha*step
    assert np.isfinite(w).all() and np.max(abs(x.T@(sigmoid_array(o+x@w)-y)+RIDGE*w))<1e-5
    return w,(1+y.sum())/(2+len(y))
def scores(rows,w,beta):
    out={}
    for r in rows:
        a=r['active_p'];off=r['offset'];x=r['feature']
        p=dict(event=r['event'],route=a,markov=r['markov'],beta=a*beta,conditional=a*float(sigmoid_array(off+x@w)))
        out[r['zone']]=p
    return out
def metric(p,y):
    p=float(np.clip(p,1e-8,1-1e-8));return -float(y*np.log(p)+(1-y)*np.log(1-p)),(p-float(y))**2
