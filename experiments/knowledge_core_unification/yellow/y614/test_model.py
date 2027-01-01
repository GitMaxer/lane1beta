import numpy as np
from experiments.knowledge_core_unification.yellow.y614.model import fit,scores,metric,DIM
def test_conditional_positive_outcomes_change_intercept_only():
 rows=[dict(active=True,qualified=True,feature=np.r_[1.,np.zeros(DIM-1)],offset=0.,zone=0,active_p=.5,markov=.5,event=.25) for _ in range(12)]
 w,b=fit(rows);assert w[0]>0 and np.all(w[1:]==0) and b>.5
 assert scores(rows[:1],w,b)[0]['conditional']>.25
 assert scores(rows[:1],w,b)[0]['conditional']<.5
 # Inactive outcomes are not conditional physiology labels.
 z=dict(rows[0],active=False,qualified=False)
 w2,b2=fit(rows+[z]);assert np.array_equal(w,w2) and b==b2
 assert metric(.9,True)[0]<metric(.2,True)[0]
