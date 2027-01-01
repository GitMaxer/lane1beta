"""Locked prequential source-free actual-event model, ranking only."""
import numpy as np
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs,Counts,PAIRS,label
from experiments.knowledge_core_unification.yellow.y604.model import EventHistory,sigmoid,distribution,EVENTS,L2

class Predictor:
    def __init__(self,rw,rb,ew):
        self.rh=History();self.eh=EventHistory();self.route=Gibbs(.3,1.,rw);self.markov=Counts('markov',rb);self.ew=ew.copy()
    def predict(self,pre):
        f=self.rh.features(pre);p=self.route.predict(f);pm=self.markov.predict(self.rh);q=np.zeros((6,4));feat={}
        for r,pair in enumerate(PAIRS):
            for z,peer in ((pair[0],pair[1]),(pair[1],pair[0])):
                x=self.eh.features(pre,self.rh,z,peer);feat[r,z]=x;q[r,z]=sigmoid(x@self.ew)
        pe=distribution(p,q);marg=np.array([sum(pe[i] for i,E in enumerate(EVENTS) if z in E) for z in range(4)])
        return dict(route=p,markov=pm,event_mask=pe,event_marginal=marg,features=f,conditional=q,event_features=feat)
    def advance(self,predicted,active,event):
        y=label(active);assert all(not v or z in active for z,v in enumerate(event));q=predicted['conditional'];feat=predicted['event_features'];grad=sum((feat[y,z]*(float(event[z])-q[y,z]) for z in active),np.zeros_like(self.ew))/2
        self.ew=(1-.6*L2)*self.ew+.6*grad;self.route.advance(predicted['features'],predicted['route'],y);self.markov.advance(self.rh,y);self.rh.advance(y);self.eh.advance(event)

def choose_event(marg,candidates,safe):
    p=np.asarray(marg);assert p.shape==(4,) and np.all(p>=0) and np.all(p<=1+1e-10)
    eligible=[c for c in candidates if safe[c['zone']]]
    return min(eligible,key=lambda c:(-float(p[c['zone']]),c['current_mass_units'],c['zone']),default=None)

def prediction_material(pred):return [pred[k].tolist() for k in ('route','markov','event_mask','event_marginal')]
