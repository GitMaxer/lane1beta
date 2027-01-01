"""Pure contract regressions; synthetic Event objects are not physical proof."""
from dataclasses import replace
from types import SimpleNamespace
import json

import numpy as np
import pytest

from ziwago.memory.native_knowledge_core import NativeKnowledgeCore, Layout, HarmonicCode, Event, ROLES
from ziwago.memory.native_knowledge_coordinates import CoordinateView, DirectionExample, coordinate_session


class Owner:
    def __init__(self,zones):
        self.moe_cortex=SimpleNamespace(n_columns=zones)


def code(bank, seed):
    rng=np.random.default_rng(seed)
    return HarmonicCode.from_fields(bank.layout,[rng.normal(size=n) for n in bank.layout.roles])


def commit(bank,key,h,tick,*,role=None,revision=None,protected=False):
    p=bank.plan(h,[1.]*bank.zones,[0.]*bank.zones,[.5]*4,bank.zones)
    e=Event(h.fingerprint,tick,0,1,1,.9,True)
    return bank.acquire(key,h,p,e,role=role,expected_revision=revision,protected=protected)


@pytest.mark.parametrize('width',[256,512])
def test_structural_composition_no_new_page_or_mutation(width):
    bank=NativeKnowledgeCore(2,Layout(width=width))
    for i in range(3):assert commit(bank,str(i),code(bank,i+11),i+1)
    owner=Owner(2);v=CoordinateView(owner,bank);before=bank.fingerprint()
    refs=[v.address(str(i),r) for i,r in enumerate(ROLES)]
    lease=v.compose(*refs)
    assert lease.h.fingerprint not in {p.code.fingerprint for p in bank.pages}
    for i,f in enumerate(v.validate(lease).fields):assert f.tobytes()==bank.pages[i].code.fields[i].tobytes()
    assert bank.fingerprint()==before and bank.page_bytes==3*width*4
    assert lease.h.bind('relation',1).bind('relation',-1).fingerprint==lease.h.fingerprint
    with pytest.raises(ValueError):lease.h.fields[0][0]=42
    with pytest.raises(ValueError):v.compose(refs[1],refs[0],refs[2])
    with pytest.raises(ValueError):v.validate(replace(lease,h=code(bank,19)))
    with pytest.raises(ValueError):v.validate(replace(lease,lineage='bad'))
    with pytest.raises(ValueError):v.validate(lease,owner=Owner(2))
    with pytest.raises(ValueError):CoordinateView(Owner(2),bank)


def test_stale_revisions_aba_restore_and_unrelated_retention():
    bank=NativeKnowledgeCore(1);owner=Owner(1);v=CoordinateView(owner,bank)
    h=code(bank,1);assert commit(bank,'a',h,1)
    refs=tuple(v.address('a',r) for r in ROLES);old=v.compose(*refs)
    assert commit(bank,'b',code(bank,2),2)
    with pytest.raises(ValueError):v.validate(old)
    new=v.compose(*refs);assert new.h.fingerprint==h.fingerprint
    changed=h.bind('relation',1);assert commit(bank,'a',changed,3,role='relation',revision=0)
    assert commit(bank,'a',h,4,role='relation',revision=1)
    assert bank.pages[0].code.fingerprint==h.fingerprint
    with pytest.raises(ValueError):v.compose(*refs)
    with pytest.raises(ValueError):v.validate(new)
    now=v.compose(*(v.address('a',r) for r in ROLES))
    restored=NativeKnowledgeCore.from_state(json.loads(json.dumps(bank.state())))
    assert restored.fingerprint()==bank.fingerprint()
    other=CoordinateView(Owner(1),restored)
    with pytest.raises(ValueError):other.validate(now)
    with pytest.raises(ValueError):v.validate(now,bank=restored)
    v.close()
    with pytest.raises(ValueError):v.validate(now)


def test_context_epoch_temporal_limit_and_stale_refusal():
    b=NativeKnowledgeCore(1);h=code(b,1);assert commit(b,'a',h,1)
    v=CoordinateView(Owner(1),b,context_limit=2);refs=tuple(v.address('a',r) for r in ROLES)
    lease=v.compose(*refs)
    for t in (4,5,6):v.remember_context(refs[2],t)
    assert [t for t,_ in v.context()]==[5,6]
    with pytest.raises(ValueError):v.validate(lease)
    with pytest.raises(ValueError):v.remember_context(refs[2],6)
    changed=h.bind('context',1);assert commit(b,'a',changed,7,role='context',revision=0)
    with pytest.raises(ValueError):v.context()
    v.reset_context();assert not v.context()
    with pytest.raises(ValueError):v.remember_context(v.address('a','context'),6)


def test_inference_ambiguity_and_threshold():
    b=NativeKnowledgeCore(1);h=code(b,1);assert commit(b,'a',h,1)
    v=CoordinateView(Owner(1),b)
    assert v.infer_address('object',h.fields[0]).key=='a'
    assert v.infer_coordinate(h).h.fingerprint==h.fingerprint
    assert v.infer_address('object',-h.fields[0]) is None
    assert commit(b,'b',h.bind('relation',1),2)
    assert v.infer_address('object',h.fields[0]) is None # distinct provenance even equal vector
    assert v.infer_coordinate(h) is None
    with pytest.raises(ValueError):v.infer_address('object',np.ones(3))
    with pytest.raises(ValueError):v.infer_address('object',np.full(24,np.nan))


def test_directional_fit_reverse_context_and_epoch_refusal():
    b=NativeKnowledgeCore(1);rng=np.random.default_rng(42)
    o,r,c=b.layout.roles
    context=rng.normal(size=c);relation=np.eye(r)[0]
    for i,vec in enumerate((np.eye(o)[1],np.eye(o)[1]+np.eye(o)[0],np.eye(o)[2],np.eye(o)[2]+np.eye(o)[0],np.eye(o)[3],np.eye(o)[3]+np.eye(o)[0])):
        h=HarmonicCode.from_fields(b.layout,[vec,relation,context]);assert commit(b,str(i),h,i+1)
    v=CoordinateView(Owner(1),b);a=lambda i:v.address(str(i),'object');r=v.address('0','relation');c=v.address('0','context')
    frame=v.fit_orientation([DirectionExample(a(0),a(1),r,c),DirectionExample(a(2),a(3),r,c)],rank=2)
    assert v.orientation_score(frame,a(4),a(5),r,c)>.8
    assert v.orientation_score(frame,a(5),a(4),r,c)<-.8
    assert frame.operator_bytes<24*24*4
    assert v.navigate(frame,a(4),r,c,candidates=[a(5)]).key=='5'
    assert v.navigate(frame,a(5),r,c,candidates=[a(4)]) is None
    with pytest.raises(ValueError):v.orientation_score(replace(frame,context=v.address('1','context')),a(4),a(5),r,v.address('1','context'))
    with pytest.raises(ValueError):v.orientation_score(replace(frame,object_basis=-frame.object_basis),a(4),a(5),r,c)
    with pytest.raises(ValueError):v.orientation_score(frame,a(4),a(5),r,v.address('1','context'))
    v.remember_context(c,100)
    with pytest.raises(ValueError):v.orientation_score(frame,a(4),a(5),r,c)


def test_coordinate_session_no_learning_authority():
    b=NativeKnowledgeCore(1);h=code(b,1);assert commit(b,'a',h,1)
    owner=Owner(1);v=CoordinateView(owner,b);lease=v.compose(*(v.address('a',r) for r in ROLES));before=b.fingerprint()
    with coordinate_session(owner,b,v,lease,mode='observe',budget=1) as receipt:
        assert receipt==[]
    assert len(receipt)==1 and not hasattr(receipt[0],'learn_observed') and not receipt[0].windows
    assert receipt[0].source==h.fingerprint and b.fingerprint()==before
    with pytest.raises(ValueError):
        with coordinate_session(Owner(1),b,v,lease):pass


def test_mapping_drift_refusal_and_invalid_binding_atomicity():
    from ziwago.memory.native_knowledge_core import CountSketchInteraction
    b=NativeKnowledgeCore(1);first=Owner(1);second=Owner(1)
    with pytest.raises(ValueError):CoordinateView(first,b,context_limit=0)
    v=CoordinateView(second,b)
    h=code(b,1);assert commit(b,'a',h,1)
    lease=v.compose(*(v.address('a',r) for r in ROLES))
    b.operator=CountSketchInteraction(b.layout,b.seed+1)
    with pytest.raises(ValueError):v.validate(lease)


def test_incompatible_context_and_no_cross_owner_restored_authority():
    a=NativeKnowledgeCore(1);b=NativeKnowledgeCore(1)
    h=code(a,1);assert commit(a,'p',h,1) and commit(b,'p',h,1)
    x,y=CoordinateView(Owner(1),a),CoordinateView(Owner(1),b)
    refs=tuple(x.address('p',r) for r in ROLES)
    with pytest.raises(ValueError):y.compose(*refs)
    assert a.fingerprint()==b.fingerprint()


def test_role_local_plan_does_not_force_inactive_zones_or_invent_delivery():
    from ziwago.memory.native_knowledge_coordinates import plan_role_read
    b=NativeKnowledgeCore(2);h=code(b,1);j=code(b,2)
    assert commit(b,'a',h,1)
    p=b.plan(j,[1.,1.],[0.,0.],[.5]*4,2)
    assert b.acquire('b',j,p,Event(j.fingerprint,2,1,1,1,.9,True))
    v=CoordinateView(Owner(2),b);lease=v.compose(v.address('a','object'),v.address('b','relation'),v.address('a','context'));before=b.fingerprint()
    inactive=b.plan(lease.h,[1.,0.],[0.,0.],[.5]*4,2)
    r=plan_role_read(v,lease,inactive)
    assert [x.address.role for x in r.routes]==['object','context']
    assert [x.role for x in r.deferred]==['relation'] and r.interaction_indices==(1,) and r.operator_calls==0
    assert all(x.zone==0 and x.lane.record=='a' for x in r.routes)
    both=b.plan(lease.h,[1.,1.],[0.,0.],[.5]*4,2);r=plan_role_read(v,lease,both)
    assert len(r.routes)==3 and not r.deferred and r.interaction_indices==(0,1,2)
    for i,x in enumerate(r.routes):
        field=b.layout.slices[i];assert x.lane.values[field].tobytes()==lease.h.fields[i].tobytes()
        assert np.count_nonzero(x.lane.values)==np.count_nonzero(lease.h.fields[i])
    assert b.fingerprint()==before and r.operator_calls==0
    with pytest.raises(ValueError):plan_role_read(v,lease,b.plan(h,[1.,1.],[0.,0.],[.5]*4,2))
