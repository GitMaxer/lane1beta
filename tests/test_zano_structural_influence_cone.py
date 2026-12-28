"""Pure graph-local support proof, never a native skip qualification."""
import itertools
import random
from dataclasses import FrozenInstanceError
import pytest
from tools.probes.zano_research.structural_influence_cone import certify_structural_influence as certify

def numeric(rows,weights,start,tape):
    """Independent integer local max/clipped additive recurrence; no support logic."""
    x=list(start)
    for u in tape:
        y=x[:]
        for s,row in enumerate(rows):
            for k,t in enumerate(row):
                y[t]+=x[s]*weights[s][k]
        x=[min(19,max(0,max(a,b))) for a,b in zip(y,u)]
    return x

def check(a,b,wa,wb,start,tape,keys):
    changed=tuple(i for i in range(len(a)) if (a[i],wa[i])!=(b[i],wb[i]))
    support=lambda x:tuple(i for i,v in enumerate(x) if v)
    c=certify(old_rows=a,new_rows=b,changed_sources=changed,
              initial_support=support(start),external_support_by_tick=tuple(map(support,tape)),
              terminal_read_support=keys)
    x=numeric(a,wa,start,tape);y=numeric(b,wb,start,tape)
    actual={i for i in range(len(a)) if x[i]!=y[i]}
    assert actual<=set(c.final_possible_difference)
    assert set(support(x))|set(support(y))<=set(c.final_reachable)
    if c.no_terminal_read_influence: assert all(x[i]==y[i] for i in keys)
    return c,actual

def test_exhaustive_two_node_topology_initial_and_tick_support():
    subsets=[(),(0,),(1,),(0,1)]
    graphs=list(itertools.product(subsets,repeat=2))
    supports=list(itertools.product((0,1),repeat=2))
    total=0;zero=0
    for a,b,start,p0,p1 in itertools.product(graphs,graphs,supports,supports,supports):
        wa=tuple(tuple(1 for _ in row) for row in a);wb=tuple(tuple(2 if i==0 else 1 for _ in row) for i,row in enumerate(b))
        c,_=check(a,b,wa,wb,start,(p0,p1),(1,));total+=1;zero+=c.no_terminal_read_influence
    assert total==16384 and zero>0

def test_random_local_numeric_oracle_nonzero_prefix_and_sparse_zero_credit():
    rng=random.Random(5103);zero=0;different=0
    for _ in range(1200):
        n=rng.randrange(2,20)
        a=tuple(tuple(i for i in range(n) if rng.random()<.16) for _ in range(n))
        b=list(a)
        for i in rng.sample(range(n),rng.randrange(1,min(4,n)+1)):
            b[i]=tuple(j for j in range(n) if rng.random()<.16)
        b=tuple(b);wa=tuple(tuple(rng.randint(1,3) for _ in row) for row in a)
        wb=tuple(wa[i] if a[i]==b[i] and rng.random()<.7 else tuple(rng.randint(1,3) for _ in row) for i,row in enumerate(b))
        start=tuple(rng.randint(1,4) if rng.random()<.2 else 0 for _ in range(n))
        tape=tuple(tuple(rng.randint(1,4) if rng.random()<.1 else 0 for _ in range(n)) for _ in range(rng.randrange(1,9)))
        keys=tuple(i for i in range(n) if rng.random()<.14)
        c,actual=check(a,b,wa,wb,start,tape,keys);zero+=c.no_terminal_read_influence;different+=bool(actual)
    assert zero>0 and different>0

def test_late_origin_old_only_path_and_nonzero_prefix():
    a=((1,),(),()); b=((2,),(),()); kw=dict(old_rows=a,new_rows=b,changed_sources=(0,),terminal_read_support=(1,))
    first=certify(**kw,initial_support=(),external_support_by_tick=((0,),))
    second=certify(**kw,initial_support=(),external_support_by_tick=((0,),()))
    prefix=certify(**kw,initial_support=(0,),external_support_by_tick=((),))
    assert first.no_terminal_read_influence and first.final_possible_difference==()
    assert not second.no_terminal_read_influence and second.final_possible_difference==(1,2)
    assert prefix==type(prefix)(3,1,(0,1,2),(1,2),(1,),False)
    with pytest.raises(FrozenInstanceError):prefix.no_terminal_read_influence=True

def test_weight_only_declared_even_equal_graph_and_whole_state_not_certified():
    a=((1,),(),()); c=certify(old_rows=a,new_rows=a,changed_sources=(0,),initial_support=(0,),external_support_by_tick=((),),terminal_read_support=(2,))
    assert c.final_possible_difference==(1,) and c.no_terminal_read_influence

@pytest.mark.parametrize('bad',[dict(changed_sources=()),dict(changed_sources=(True,)),dict(old_rows=((1,1),(),())),dict(new_rows=((3,),(),())),dict(initial_support=(1,0)),dict(external_support_by_tick=()),dict(external_support_by_tick=(None,)),dict(terminal_read_support=[1])])
def test_invalid_or_missing_support_fails_closed(bad):
    kw=dict(old_rows=((1,),(),()),new_rows=((2,),(),()),changed_sources=(0,),initial_support=(0,),external_support_by_tick=((),),terminal_read_support=(1,));kw.update(bad)
    with pytest.raises(ValueError):certify(**kw)

def test_limits_are_explicit_before_propagation():
    n=4096;a=tuple(() for _ in range(n))
    with pytest.raises(ValueError,match='horizon'):
        certify(old_rows=a,new_rows=a,changed_sources=(),initial_support=(),external_support_by_tick=((),)*513,terminal_read_support=())
    a=tuple(tuple(range(16)) for _ in range(n))
    with pytest.raises(ValueError,match='edge budget'):
        certify(old_rows=a,new_rows=a,changed_sources=(),initial_support=(),external_support_by_tick=((),),terminal_read_support=())

def test_graph_horizon_work_bound_separate_from_edge_and_tick_bounds():
    n=4096;a=tuple((0,1,2,3) for _ in range(n))
    with pytest.raises(ValueError,match='work budget'):
        certify(old_rows=a,new_rows=a,changed_sources=(),initial_support=(),external_support_by_tick=((),)*512,terminal_read_support=())
