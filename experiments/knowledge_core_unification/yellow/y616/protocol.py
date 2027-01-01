"""Fixed pre-shadow Markov nomination and bounded two-candidate shortlist."""
from experiments.knowledge_core_unification.yellow.y597.model import PAIRS
def shortlist(cand,p):
 assert len(cand)>0
 return sorted(cand,key=lambda c:(-sum(float(p[i]) for i,pair in enumerate(PAIRS) if c['zone'] in pair),c['current_mass_units'],c['zone']))[:2]
def order(seed,slot):
 # Counterbalance both within organism and between fixed owners.
 return ('single','double') if ((seed==28683)+((slot-128)//32))%2==0 else ('double','single')
