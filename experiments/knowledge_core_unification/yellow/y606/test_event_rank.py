import numpy as np
from experiments.knowledge_core_unification.yellow.y606.event_rank import Predictor,choose_event,prediction_material
from experiments.knowledge_core_unification.yellow.y604.model import DIM

def test_event_rank_and_past_update_only():
 p=dict(phase='awake',atp=[.9]*4,ado=[.1]*4,previous_load=[0,1,2,3],previous_ca_by_zone=[0,.1,.2,.3]);c=[dict(zone=z,current_mass_units=5-z) for z in range(4)];r=Predictor(np.zeros(55),np.ones((7,6)),np.zeros(DIM));x=r.predict(p)
 assert np.allclose(x['route'],np.ones(6)/6) and np.allclose(x['event_marginal'],np.ones(4)/4)
 assert choose_event(x['event_marginal'],c,[True]*4)['zone']==3
 r.advance(x,[0,1],[True,False,False,False]);y=r.predict(p);assert prediction_material(x)!=prediction_material(y) and 0<=y['event_marginal'][0]<=1
