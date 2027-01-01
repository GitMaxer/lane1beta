import numpy as np,pytest
from dataclasses import replace
from experiments.knowledge_core_unification.yellow.y556.map import choose,bind,inverse_numeric,bound,bins
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
def test_bound_whole_facet_and_global_active_cap():
 assert bins((0,0,0,3),7)==3
 x=np.zeros((64,4),dtype=bool);x[[1,8,17,33]]=True
 g=choose(x,(7,7,7,7),(True,)*4,active_cap=2)
 assert g.lower_ticks==2 and g.total_events==4 and g.optimal and len(set(zip(g.facet_zone,g.facet_offset)))==64
 assert all(sum(z==i for z in g.facet_zone)<=32 for i in range(4))
def test_unsafe_control_changes_geometry_not_h():
 w=world(55711,12);m=Memory.acquire(w.body,('sense',),width=512,seed=55711);name=sorted(w.states)[0];q=QualifiedPacket.issue(m,(*HOME,'sense','agent',name,'patient'));before=q.packet.payload
 a=choose(q.packet.h()>0,(7,6,5,7),(True,)*4,active_cap=3);b=choose(q.packet.h()>0,(7,6,5,7),(False,True,True,True),active_cap=3)
 for g in (a,b):
  v=bind(q,m,g);o=inverse_numeric(q,m,g,v,v>0);assert np.array_equal(o['values'],q.packet.h()) and not o['physical_authority']
 assert not np.any(bind(q,m,b)[0]>0) and q.validate(m).payload==before
 with pytest.raises(ValueError):bind(q,m,replace(a,facet_zone=b.facet_zone))
def test_missing_support_refusal():
 w=world(55713,12);m=Memory.acquire(w.body,('sense',),width=256,seed=55713);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));g=choose(q.packet.h()>0,(7,7,7),(True,)*3,active_cap=2);v=bind(q,m,g);o=v>0;o.flat[np.flatnonzero(o)[0]]=False
 with pytest.raises(ValueError):inverse_numeric(q,m,g,v,o)
 with pytest.raises(ValueError):choose(q.packet.h()>0,(7,7,7),(False,False,False),active_cap=2)
def test_same_support_different_values_no_geometry_leak():
 x=np.zeros((64,4));x[1,:]=[.1,.2,.7,.5];x[5,:]=[.2,.3,.5,.4];y=x.copy();y[1,:3]=[.7,.1,.2]
 assert choose(x>0,(7,7,7,7),(True,)*4,active_cap=3)==choose(y>0,(7,7,7,7),(True,)*4,active_cap=3)
def test_bounded_fallback_explicit():
 x=np.ones((64,4),dtype=bool)
 a=choose(x,(7,7,7,7),(True,)*4,active_cap=3)
 assert not a.optimal and a.search_states>200000 and sum(a.demand)==64 and a.lower_ticks>=22
 assert a==choose(x,(7,7,7,7),(True,)*4,active_cap=3)
