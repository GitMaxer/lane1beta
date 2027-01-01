"""Contract tests, synthetic events are not native physiology."""
from dataclasses import replace
import numpy as np
import pytest
from test_native_knowledge_coordinates import Owner,code,commit
from ziwago.memory.native_knowledge_core import NativeKnowledgeCore,HarmonicCode,Layout,ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView,DirectionExample
from ziwago.memory.native_geometric_cognition import NKB2GeometryPort,ContextMiniMap,blue_readout


@pytest.mark.parametrize('width',[256,512])
def test_existing_bank_sparse_interactions_preserve_geometry(width):
    b=NativeKnowledgeCore(1,Layout(width=width));h=code(b,42);assert commit(b,'a',h,1)
    o=Owner(1);v=CoordinateView(o,b);p=NKB2GeometryPort(o,b,v);lease=v.compose(*(v.address('a',r) for r in ROLES))
    before=b.fingerprint()
    inactive=b.plan(h,[0.],[0.],[.5]*4,1);assert p.interaction(lease,inactive)==()
    active=b.plan(h,[1.],[0.],[.5]*4,1);rr=p.interaction(lease,active)
    assert len(rr)==3 and tuple(len(x.sketch) for x in rr)==b.layout.pairs
    assert all(x.source==h.fingerprint and x.zones==(0,0) and not x.sketch.flags.writeable for x in rr)
    assert all(x.lineage==lease.lineage and x.weights==(active.weights[0],)*2 and not x.physical_delivery for x in rr)
    for x in rr:
        i,j=('object','relation','context').index(x.roles[0]),('object','relation','context').index(x.roles[1])
        assert np.array_equal(x.sketch,b.operator.pair(h.fields[i],h.fields[j],x.pair_index))
    assert b.fingerprint()==before and p.validate(lease).fingerprint==h.fingerprint
    with pytest.raises(ValueError):p.interaction(lease,b.plan(code(b,10),[1.],[0.],[.5]*4,1))


def atlas():
    b=NativeKnowledgeCore(1);o,r,c=b.layout.roles
    for i,x in enumerate((np.eye(o)[1],np.eye(o)[1]+np.eye(o)[0],np.eye(o)[2],np.eye(o)[2]+np.eye(o)[0],np.eye(o)[3],np.eye(o)[3]+np.eye(o)[0])):
        h=HarmonicCode.from_fields(b.layout,[x,np.eye(r)[0],np.eye(c)[0]]);assert commit(b,str(i),h,i+1)
    owner=Owner(1);v=CoordinateView(owner,b)
    # Retain this actual synthetic owner for the duration of the test.
    a=lambda i:v.address(str(i),'object');r=v.address('0','relation');c=v.address('0','context')
    f=v.fit_orientation([DirectionExample(a(0),a(1),r,c),DirectionExample(a(2),a(3),r,c)],rank=2)
    return owner,b,v,a,r,c,f


def test_context_mini_map_exact_inverse_and_direction():
    owner,b,v,a,r,c,f=atlas();before=b.fingerprint();m=ContextMiniMap(v,f)
    for i in range(6):
        l=v.compose(a(i),r,c);p=m.project(l);back=m.back_project(l,p)
        assert back.fingerprint==l.h.fingerprint
        assert np.array_equal(back.fields[0],l.h.fields[0])
        assert not p.coordinate.flags.writeable and not p.orthogonal_residual.flags.writeable
    assert m.navigate(a(4),r,c,candidates=[a(5)]).key=='5'
    assert m.navigate(a(5),r,c,candidates=[a(4)]) is None
    assert b.fingerprint()==before


def test_context_mini_map_rejects_mutation_and_stale():
    owner,b,v,a,r,c,f=atlas();m=ContextMiniMap(v,f);l=v.compose(a(4),r,c);p=m.project(l)
    with pytest.raises(ValueError):m.back_project(l,replace(p,coordinate=p.coordinate+1))
    with pytest.raises(ValueError):m.project(v.compose(a(4),r,v.address('1','context')))
    v.remember_context(c,100)
    with pytest.raises(ValueError):m.back_project(l,p)


def test_blue_handoff_does_not_invent_native_action():
    rx={'native_utility_qualified':False,'action':None}
    assert blue_readout(lambda a,p,**kw:rx,object(),object()) is rx
    with pytest.raises(ValueError):blue_readout(lambda a,p:{'native_utility_qualified':False,'action':'forced'},None,None)


def test_adaptive_typing_demand_budget_never_forces_dormant_zones():
    owner=Owner(2);b=NativeKnowledgeCore(2);h=code(b,8);assert commit(b,'a',h,1)
    v=CoordinateView(owner,b);p=NKB2GeometryPort(owner,b,v);l=v.compose(*(v.address('a',r) for r in ROLES))
    before=b.fingerprint();z=b.pages[0].zone
    active=[1.,1.];demand=dict(object=1.,relation=.5,context=.25)
    q=p.adapt(l,active,[0.,0.],[.5]*4,demand,max_budget=2)
    assert q.covered_mass==q.requested_mass and q.budget in (1,2) and q.planning_calls<=2
    active[z]=0.
    q=p.adapt(l,active,[0.,0.],[.5]*4,demand,max_budget=2)
    assert q.covered_mass==0 and set(q.unresolved)==set(ROLES) and z not in q.activation.zones
    assert b.fingerprint()==before and p.validate(l).fingerprint==h.fingerprint


def test_relational_evidence_does_not_average_incompatible_roles():
    owner=Owner(1);b=NativeKnowledgeCore(1);h=code(b,11);assert commit(b,'a',h,1)
    v=CoordinateView(owner,b);p=NKB2GeometryPort(owner,b,v);l=v.compose(*(v.address('a',r) for r in ROLES))
    switched=HarmonicCode(h.layout,(h.fields[0],-h.fields[1],h.fields[2]))
    a=b.plan(h,[1.],[0.],[.5]*4,1);e=p.evidence(l,switched,a)
    assert e.operator_calls==6
    assert dict(e.role_alignment)['relation']==pytest.approx(-1,abs=1e-6)
    assert dict(e.pair_alignment)[('object','relation')]==pytest.approx(-1,abs=1e-6)
    assert dict(e.pair_alignment)[('object','context')]==pytest.approx(1,abs=1e-6)
    assert dict(e.pair_alignment)[('relation','context')]==pytest.approx(-1,abs=1e-6)


def test_role_local_sham_is_not_factual_and_preserves_gram():
    from experiments.knowledge_core_unification.nkb3_unified.causal_native import rotated_lane
    from ziwago.memory.native_knowledge_port import Lane
    b=NativeKnowledgeCore(1);h=code(b,1);q=code(b,2)
    for i,r in enumerate(ROLES):
        v=np.zeros(64,dtype=np.float32);w=v.copy();sl=b.layout.slices[i];v[sl]=h.fields[i];w[sl]=q.fields[i]
        a=Lane('f',r,0,v,.5);c=Lane('g',r,0,w,.5)
        x=rotated_lane(a,b.layout);y=rotated_lane(c,b.layout)
        assert x.record=='sham:f' and x.kind==r and x.weight==a.weight
        assert np.linalg.norm(x.values)==pytest.approx(np.linalg.norm(a.values),abs=1e-7)
        assert x.values@y.values==pytest.approx(a.values@c.values,abs=1e-7)
        assert not np.array_equal(x.values,a.values)


def test_random_64d_context_map_keeps_all_canonical_fields_bit_exact():
    rng=np.random.default_rng(20270101);owner=Owner(1);b=NativeKnowledgeCore(1,Layout(width=512))
    context=rng.standard_normal(b.layout.roles[2])
    for i in range(8):
        h=HarmonicCode.from_fields(b.layout,[rng.standard_normal(b.layout.roles[0]),rng.standard_normal(b.layout.roles[1]),context])
        assert commit(b,str(i),h,i+1)
    v=CoordinateView(owner,b);c=v.address('0','context')
    examples=[DirectionExample(v.address(str(i),'object'),v.address(str(i+1),'object'),v.address(str(i),'relation'),c) for i in (0,2,4,6)]
    f=v.fit_orientation(examples,rank=4);m=ContextMiniMap(v,f);before=b.fingerprint()
    for i in range(8):
        l=v.compose(v.address(str(i),'object'),v.address(str(i),'relation'),c)
        q=m.back_project(l,m.project(l))
        assert q.fingerprint==l.h.fingerprint
        assert all(x.tobytes()==y.tobytes() for x,y in zip(q.fields,l.h.fields))
    assert b.fingerprint()==before
