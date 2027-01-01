from hashlib import sha256
import numpy as np
import pytest
from .atlas_envelope import AtlasEnvelope,validate_current,inspect_hkb_reference
from experiments.knowledge_core_unification.hkb.contract import Query,QUERY,encode

def pin(x):return sha256(str(x).encode()).hexdigest()

def packet(w):
    return AtlasEnvelope(scope="scope",context="context",identity="opaque",epoch=1,source_pin=pin("source"),chart_pin=pin(w),base_chart_pin=pin(64),topology_pin=pin("topology"),kind="role_bundle",state="candidate_geometry",factors=(64,)if w==64 else (64,w-64),values=np.arange(w,dtype=float)/512)

def test_wire_prefix_and_stale():
    a=packet(64);b=packet(512);assert a.prefix_matches(b)
    c=AtlasEnvelope.parse(a.wire());assert np.array_equal(a.values,c.values)and not c.authority and not c.execution_permitted
    q=a.wire()
    with pytest.raises(ValueError):AtlasEnvelope.parse(q[:-1]+bytes([q[-1]^1]))
    with pytest.raises(ValueError):validate_current(a,scope=a.scope,context=a.context,identity=a.identity,epoch=2,source_pin=a.source_pin,chart_pin=a.chart_pin)

def test_actual_hkb_contract_separate_coordinates():
    a=packet(64)
    obj=dict(version=QUERY,scope=a.scope,context=a.context,time=1,provenance=a.source_pin,cue64=[0.]*64,micro={},uncertain=False,orientations=[dict(predicate="p",from_role="r1",identity="observed",to_role="r2",confidence=1.)])
    raw=encode(obj);Query.parse(raw)
    kw=dict(expected_query_sha=sha256(raw).hexdigest(),scope=a.scope,context=a.context,identity=a.identity,epoch=a.epoch,source_pin=a.source_pin,chart_pin=a.chart_pin)
    r=inspect_hkb_reference(a,raw,**kw);assert r.status=="separate_geometry_only"and not r.execution_permitted
    obj["uncertain"]=True;bad=encode(obj);kw["expected_query_sha"]=sha256(bad).hexdigest()
    with pytest.raises(ValueError):inspect_hkb_reference(a,bad,**kw)
