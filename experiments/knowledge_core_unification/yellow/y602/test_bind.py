import copy
import pytest
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y602.bind import proposals,bind_actual
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpair

def test_nominal_proposal_revalidated_only_actual_route():
    q,m,tt=fixture(60201);safe=(True,)*4;g=choose(q.packet.h()>0,(7,)*4,safe,active_cap=2);cs,p=build(q,m,g,tt,budget_multiple=1.);l=begin(q,m,60,p.budget,p.scale);ps=proposals(q,m,l,tt,safe);assert ps
    p0=ps[0];z=p0['zone'];other=next(a for a in range(4) if a!=z);root=digest('root');owner=digest('owner');d=bind_actual(q,m,l,tt,safe,(z,other),owner,root,p0)
    assert d['subset']==(z,) and d['requested']==p0['requested'] and not d['physical_authority'] and unpair(d['plan'].budget)==unpair(p.budget)
    with pytest.raises(ValueError):bind_actual(q,m,l,tt,safe,tuple(a for a in range(4) if a!=z)[:2],owner,root,p0)
    bad=copy.deepcopy(p0);bad['current_mass_units']+=1
    with pytest.raises(ValueError):bind_actual(q,m,l,tt,safe,(z,other),owner,root,bad)
