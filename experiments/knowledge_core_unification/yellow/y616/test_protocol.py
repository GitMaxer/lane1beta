import numpy as np
from experiments.knowledge_core_unification.yellow.y616.protocol import shortlist,order
def test_shortlist_exact_markov_margin_and_tie():
 c=[dict(zone=z,current_mass_units=5-z) for z in range(4)]
 p=np.array([.6,.1,.1,.05,.05,.1]);p/=p.sum()
 s=shortlist(c,p);assert len(s)==2 and {r['zone'] for r in s}=={0,1}
 assert order(28681,128)==('single','double') and order(28681,160)==('double','single')
 assert order(28683,128)==('double','single')
