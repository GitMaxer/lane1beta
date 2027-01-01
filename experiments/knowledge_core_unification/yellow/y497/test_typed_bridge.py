"""Synthetic measured receipt fixtures over actual typed HKB/chart authority.
No native observation or speech claim from these tests.
"""
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import numpy as np
import pytest
from experiments.knowledge_core_unification.yellow.y466.capture import fixture,make_core,key
from experiments.knowledge_core_unification.yellow.y464.append_chart import start as cs,append as ca,transmit as lexical
from experiments.knowledge_core_unification.yellow.y495.append_bridge import start,extend
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y478.support_lane import SupportObservation,coords
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.hkb.bound_world import record
from .typed_bridge import transmit,protect_history

@pytest.fixture(scope='module')
def fx():
 seed=27571;body,m,states,src,_,_=fixture(seed);assets=next(p for p in Path(__file__).parents if (p/'data/gpt2/vocab.json').exists());core,lex,_=make_core(seed,assets,m,src)
 try:
  c0=cs(core,lex,m);b0=start(c0,core,lex,m);c=ca(c0,core,lex,m,key(src[0]['id']));b,_=extend(b0,c,core,lex,m);q=QualifiedPacket.issue(m,key(src[0]['id']));p=q.validate(m);h=p.h().ravel();mask=h>0;v=h.copy();rec=SupportObservation('qualified_support_assisted','synthetic_fixture_only',p.source_pin,p.h_sha,q.generation,'a'*64,'b'*64,coords(q,m),int(mask.sum()),int(mask.sum()),int((~mask).sum()),sha256((~mask.reshape(2,128)).tobytes()).hexdigest(),0.,v.astype('<f8').tobytes());pole=np.random.default_rng(42).normal(size=64).astype('f4');yield body,m,states,src,core,lex,c,b,q,rec,pole
 finally:core.close()

def test_exact_field_chart_geometry_no_identity_shortcut(fx):
 _,m,_,src,core,lex,c,b,q,r,x=fx;pin=PacketPin.capture(q,m);h=q.packet.payload;y,meta=transmit(b,c,core,lex,m,q,pin,r,x,x);z,_=lexical(c,core,lex,m,src[0]['fit'][0],q.address,x);assert np.max(abs(y-z))<=1e-6 and q.validate(m).payload==h and meta['context_delta']==0
 mask,_=transmit(b,c,core,lex,m,q,pin,r,x,x,control='mask_only');assert np.isfinite(mask).all();p=protect_history(b,c,core,lex,m,q,pin,r);assert p.kind=='detached_observed_numeric'

def test_wrong_current_source_or_mask_refusal(fx):
 _,m,_,_,core,lex,c,b,q,r,x=fx;pin=PacketPin.capture(q,m)
 for bad in (replace(r,source_pin='0'*64),replace(r,generation='stale'),replace(r,positive=((),())),replace(r,observed=r.observed-1),replace(r,declared_zero_count=0),replace(r,max_error=.01)):
  with pytest.raises(ValueError):transmit(b,c,core,lex,m,q,pin,bad,x,x)

def test_online_observation_status_explicit(fx):
 from experiments.knowledge_core_unification.yellow.y488.carrier import OnlineSupportObservation
 _,m,_,_,core,lex,c,b,q,r,x=fx
 # synthetic receipt fixture checks correct type/status, no actual native claim
 o=OnlineSupportObservation('qualified_online_support','synthetic_fixture_only',r.source_pin,r.field_sha,r.generation,'a'*64,r.native_sha,r.observed,r.assigned,r.declared_zero_count,r.zero_mask_sha,r.max_error,r.values)
 y,meta=transmit(b,c,core,lex,m,q,PacketPin.capture(q,m),o,x,x);assert meta['scope']=='support_assisted' and np.isfinite(y).all()
 with pytest.raises(ValueError):transmit(b,c,core,lex,m,q,PacketPin.capture(q,m),replace(o,status='qualified_support_assisted'),x,x)

def test_old_receipt_not_current_after_real_append(fx):
 body,m,states,src,core,lex,c,b,q,r,x=fx;pin=PacketPin.capture(q,m);protected=protect_history(b,c,core,lex,m,q,pin,r);record(body,'obs-'+src[1]['id'],src[1]['id'],states[src[1]['id']]);m2=m.refresh();c2=ca(c,core,lex,m2,key(src[1]['id']));b2,_=extend(b,c2,core,lex,m2,extra_protected=(protected,));assert b.factors==b2.factors[:-1];q2=QualifiedPacket.issue(m2,q.address)
 with pytest.raises(ValueError):transmit(b2,c2,core,lex,m2,q2,PacketPin.capture(q2,m2),r,x,x)

