from types import SimpleNamespace
import numpy as np
from experiments.knowledge_core_unification.yellow.y609.policy import proposal,update,DIM,RADIUS
def test_same_random_null_and_bounded_update():
 pre=dict(atp=[.8]*4,ado=[.2]*4,previous_load=[0]*4,previous_ca_by_zone=[0]*4)
 predictor=SimpleNamespace(eh=SimpleNamespace(ema=np.full((3,4),.25)))
 candidates=[dict(zone=z) for z in range(4)]
 pred=dict(event_marginal=np.array([.1,.2,.3,.4]))
 t=np.zeros(DIM)
 a,r=proposal(candidates,pre,predictor,pred,t,.8)
 assert (a,r)==proposal(candidates,pre,predictor,pred,t,.8)
 assert a==r['zone'] and 0<r['choice_probability']<1
 t2=update(t,r,True);assert np.linalg.norm(t2)>0 and np.linalg.norm(t)==0
 assert np.dot(np.array(r['features']),t2)>0
 for _ in range(100):t2=update(t2,r,True)
 assert np.linalg.norm(t2)<=RADIUS+1e-10
 assert proposal([],pre,predictor,pred,t,.3)==(None,{})
