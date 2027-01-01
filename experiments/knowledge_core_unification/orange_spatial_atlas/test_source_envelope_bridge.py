from hashlib import sha256
import numpy as np
import pytest
from .geometry import make_geometry,Geometry
from .weighted_spectrum import WeightedGeometry
from .source_atlas import SourceAtlas,Observation
from .source_envelope_bridge import SourceEnvelopeBridge
from .atlas_envelope import AtlasEnvelope

def p(x):return sha256(str(x).encode()).hexdigest()
def obs(name,x):return Observation(name,p((name,x)),tuple(map(float,x)))
def owner():
    a=make_geometry(8,'local')
    b=make_geometry(9,'dense',dimension=512)
    # 448D separate observation, same canonical 32-plane band scale.
    x=SourceAtlas(WeightedGeometry(a,np.full(32,1/32)),Geometry(b.axes,b.omega[32:],base_planes=32))
    return x,x.base_chart

def test_exact_source_content_and_expiry():
    a,base=owner();bridge=SourceEnvelopeBridge(a,scope='s',context='c',base_chart_pin=base,topology_pin=p('top'))
    l=a.register('id',obs('base',[.2,.3,.4,.5,.6]),extra=obs('ext',[.1,.2,.3,.4,.5]))
    views=[bridge.issue(a.lease('id',n))for n in [64,256,512]]
    assert views[0].prefix_matches(views[1]) and views[1].prefix_matches(views[2])
    for v in views:
        r=bridge.verify(v.wire(),a.lease('id',v.width))
        assert not r.authority and not r.execution_permitted and r.width==v.width
    v=views[0];kw={k:getattr(v,k)for k in ('scope','context','identity','epoch','source_pin','chart_pin','base_chart_pin','topology_pin','kind','state','factors','dtype')}
    wrong=v.values.copy();wrong[0]+=.01
    forged=AtlasEnvelope(**kw,values=wrong).wire()
    assert AtlasEnvelope.parse(forged).source_pin==l.source
    with pytest.raises(ValueError):bridge.verify(forged,l)
    nxt,_=a.revise_base(l,obs('corrected',[.21,.3,.4,.5,.6]))
    with pytest.raises(ValueError):bridge.verify(v.wire(),l)
    with pytest.raises(ValueError):bridge.verify(v.wire(),nxt)
    with pytest.raises(ValueError):a.lease('id',512)
    new=bridge.issue(nxt);assert new.epoch==1 and new.source_pin!=v.source_pin
    assert bridge.verify(new.wire(),nxt).epoch==1
    a.retire(nxt)
    with pytest.raises(ValueError):bridge.verify(new.wire(),nxt)

def test_foreign_owner_and_scope_refusal():
    a,base=owner();b,_=owner();x=obs('base',[.2,.3,.4,.5,.6])
    la=a.register('id',x);lb=b.register('id',x)
    br=SourceEnvelopeBridge(a,scope='s',context='c',base_chart_pin=base,topology_pin=p('top'))
    other=SourceEnvelopeBridge(a,scope='other',context='c',base_chart_pin=base,topology_pin=p('top'))
    with pytest.raises(ValueError):SourceEnvelopeBridge(a,scope='s',context='c',base_chart_pin=p('wrong'),topology_pin=p('top'))
    v=br.issue(la)
    with pytest.raises(ValueError):br.verify(v.wire(),lb)
    with pytest.raises(ValueError):other.verify(v.wire(),la)
