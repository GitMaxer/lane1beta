from itertools import product
from dataclasses import replace
import pytest
from .factor_episode_composition import Episode,FactorEpisodeRouter,pin

def rows():
    return tuple(Episode(str(i),v,((v[0]+2*v[1]+2*v[4])%3,(2*v[2]+v[3]+2*v[4])%3),(True,True),(i,),pin(v))for i,v in enumerate(product(range(3),repeat=5)))
def test_training_only_geometry_and_exact_rebind():
    complete=rows();held=(1,2,1,1,2);train=tuple(r for r in complete if r.visible!=held)
    a=FactorEpisodeRouter(train,source_owner='source')
    p=a.plan(held,expected_owner=a.owner,expected_generation=a.generation)
    assert p is not None and a.verify(p) and len(set(p.episodes))==2 and not p.execution_permitted
    unrelated=next(r for r in train if all(r.identity not in v for v in p.role_support))
    b=FactorEpisodeRouter(tuple(r for r in train if r!=unrelated),source_owner='source')
    assert not b.verify(p) and b.verify(b.rebind(p,old=a))
    affected=next(r for r in train if r.identity in p.role_support[0])
    c=FactorEpisodeRouter(tuple(r for r in train if r!=affected),source_owner='source')
    with pytest.raises(ValueError):c.rebind(p,old=a)
    with pytest.raises(AttributeError):a.models=(None,None)
    with pytest.raises(AttributeError):del a.rows
    assert not a.verify(replace(p,execution_permitted=True))
def test_no_observed_skill_is_not_a_valid_episode_plan():
    complete=rows()
    unsupported=tuple(replace(r,observed_roles=(r.labels[0]!=2,True))for r in complete)
    a=FactorEpisodeRouter(unsupported,source_owner='source')
    assert a.plan((2,0,1,0,0),expected_owner=a.owner,expected_generation=a.generation) is None
    with pytest.raises(ValueError):FactorEpisodeRouter(complete+(complete[0],),source_owner='source')
