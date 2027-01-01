import json
from pathlib import Path
import numpy as np
from experiments.knowledge_core_unification.yellow.y601.rank import rank,oracle,metric,update

def test_nominal_rank_actual_label_not_input():
    c=[dict(zone=0,current_mass_units=3),dict(zone=1,current_mass_units=1),dict(zone=2,current_mass_units=2)]
    assert rank(np.ones(6)/6,c,[True]*4)['zone']==1
    p=np.array([.01,.01,.95,.01,.01,.01]);assert rank(p,c,[True]*4)['zone']==0
    assert rank(p,c,[False,True,True,True])['zone'] in (1,2)
    assert oracle(c,(2,3))['zone']==2
    r=metric();update(r,c[0],(2,3));assert r['proposed']==1 and r['covered']==0

def test_real_archive_nominal_route_coverage_not_authority():
    d=json.loads(Path(__file__).with_name('summary.json').read_text());assert tuple(o['seed'] for o in d['owners'])==(28571,28573,28577) and d['additional_ticks']==0 and not d['physical_authority'] and not d['actual_source_acquisition']
    p=d['pooled'];assert p['gibbs']['covered']==5428 and p['markov']['covered']==5149 and p['original']['covered']==3075 and p['oracle']['covered']==6144
    assert all(o['policies']['gibbs']['covered']>o['policies']['markov']['covered'] and len(o['candidates'])==4 for o in d['owners'])
    assert p['gibbs']['nominal_mass_units']>p['markov']['nominal_mass_units']
