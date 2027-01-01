import numpy as np
from experiments.knowledge_core_unification.yellow.y603.context import ContextGibbs
from experiments.knowledge_core_unification.yellow.y597.model import History,Gibbs

def test_zero_context_and_actual_label_update():
    p=dict(phase='awake',atp=[.9]*4,ado=[.1]*4,previous_load=[0,1,2,3],previous_ca_by_zone=[0,.1,.2,.3]);f=History().features(p);w=np.zeros(55);base=Gibbs(.3,1.,w);m=ContextGibbs(w);a=np.eye(64)[0];b=np.eye(64)[1]
    q=m.predict(f,a);assert np.array_equal(q,base.predict(f)) and np.array_equal(q,m.predict(f,b))
    m.advance(f,a,q,0);base.advance(f,q,0);assert np.array_equal(m.predict(f,b),base.predict(f)) and m.predict(f,a)[0]>m.predict(f,b)[0]
    assert np.array_equal(m.predict(f,a),m.predict(f,2*a))
