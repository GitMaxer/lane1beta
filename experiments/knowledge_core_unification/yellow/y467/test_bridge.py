"""Synthetic chart/receipt mechanics, actual HKB API packet; no physical claim."""
from dataclasses import replace
from hashlib import sha256
from types import SimpleNamespace
import numpy as np
import torch
import pytest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import PacketPin
from experiments.knowledge_core_unification.yellow.y456.lane import Receipt
from experiments.knowledge_core_unification.yellow.y458.chart import SourceChart
if __package__:
 from .bridge import Bridge
else:
 from bridge import Bridge

@pytest.fixture(scope='module')
def fx():
 w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501);names=tuple(sorted(w.states));qs=[QualifiedPacket.issue(m,(*HOME,'sense','agent',n,'patient')) for n in names];pins=tuple(PacketPin.capture(q,m) for q in qs)
 Q=np.eye(64,len(names),dtype='<f8');blob=Q.tobytes();lex=SimpleNamespace(tokenizer_sha='lex');digest=sha256(blob+lex.tokenizer_sha.encode()+str(names).encode()+m.generation.encode()).hexdigest()
 chart=SourceChart(names,blob,m.generation,lex.tokenizer_sha,pins,digest);bridge=Bridge.fit(chart,lex,m);x=torch.zeros(64);x[-1]=1
 return m,qs,pins,lex,chart,bridge,x

def receipt(q,v):
 return Receipt('qualified_observation','complete_current_event_geometry',q.packet.source_pin,q.generation,'map',q.packet.h_sha,'synthetic',32,32,int((q.packet.h()>0).sum()),int((q.packet.h()>0).sum()),float(np.max(abs(v-q.packet.h().ravel()))),v.astype('<f8').tobytes(),(1,4,7))


def test_continuous_measured_field_not_identity_lookup(fx):
 m,qs,pins,lex,chart,b,x=fx;q=qs[0];v=q.packet.h().ravel().copy();exact,meta=b.transmit(x,receipt(q,v),chart,lex,m,q,pins[0],x.numpy());assert np.allclose(exact[:12].numpy(),np.eye(12)[0]*np.sqrt(.5),atol=1e-7)
 r=v+1e-5*qs[1].packet.h().ravel();y,meta=b.transmit(x,receipt(q,r),chart,lex,m,q,pins[0],x.numpy())
 assert 0<y[1]<2e-5 and meta['coefficient'][1]>0 and y[-1]==exact[-1] and not torch.equal(y,exact)


def test_neutral_constant_no_source_index(fx):
 m,qs,pins,lex,chart,b,x=fx;ys=[]
 for q,pi in zip(qs[:2],pins[:2]):ys.append(b.transmit(x,receipt(q,q.packet.h().ravel()),chart,lex,m,q,pi,x.numpy(),neutral=True)[0])
 assert torch.equal(*ys)


def test_refuse_source_event_context_and_forged_field(fx):
 m,qs,pins,lex,chart,b,x=fx;q=qs[0];r=receipt(q,q.packet.h().ravel())
 for broken in (replace(r,status='refused'),replace(r,observed_slots=31),replace(r,source_pin='wrong'),replace(r,values=qs[1].packet.payload)):
  with pytest.raises(ValueError):b.transmit(x,broken,chart,lex,m,q,pins[0],x.numpy())
 reference=x.numpy().copy();reference[-2]=1
 with pytest.raises(ValueError):b.transmit(x,r,chart,lex,m,q,pins[0],reference)
 with pytest.raises(ValueError):b.transmit(x,r,chart,lex,m,q,pins[1],x.numpy())
