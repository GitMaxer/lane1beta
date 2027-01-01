"""Synthetic geometry/event fixtures; factual packet from actual HKB API."""
from dataclasses import replace
from fractions import Fraction
from hashlib import sha256
import numpy as np
import pytest
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME,FACETS
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
from experiments.knowledge_core_unification.yellow.y431.branch_codec import BranchCodec
from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import plan,PacketPin
from experiments.knowledge_core_unification.yellow.y451.event import opportunities
if __package__:
 from .weighted_event import schedule_event
else:
 from weighted_event import schedule_event

def qsum(a):return sum(Fraction(float(v)) for v in a.ravel())

def packed(a):
 a=np.asarray(a);raw=a.tobytes();return dict(shape=list(a.shape),dtype=a.dtype.str,data=raw.hex(),sha=sha256(raw).hexdigest())

@pytest.fixture(scope='module')
def fx():
 cs=tuple(BranchCodec(tuple(4*(i-32*z)+j for i in FACETS if 32*z<=i<32*(z+1) for j in range(4)),tuple(range(7)),(.4,.8,.2,.9,.3,.5,.6),128,7,str(z+1)*64) for z in range(2));op=np.zeros((8,2,7),bool);op[[1,4,7]]=True
 mp=plan(cs,op,support_version='synthetic-event-mask',method='facet',min_active_facets=4)
 w=world(37501,12);m=Memory.acquire(w.body,('sense',),seed=27501);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));pi=PacketPin.capture(q,m)
 return cs,op,mp,w,m,q,pi


def test_exact_slot_mass_across_gain_and_sham(fx):
 cs,op,mp,w,m,q,pi=fx;h=q.packet.payload;g1=np.full(8,1/8);g2=np.arange(1,9,dtype=float);g2/=g2.sum()
 a,s,u=schedule_event(mp,q,m,pi,g1,op);b,_,u2=schedule_event(mp,q,m,pi,g2,op);c,_,u3=schedule_event(mp,q,m,pi,g2,op,sham=True)
 assert u==u2==u3 and h==q.packet.payload
 assert any(not np.array_equal(x,y) for x,y in zip(a,b))
 for z in range(2):
  for i in range(8):
   assert qsum(a[z][i])==qsum(b[z][i])==qsum(c[z][i])==Fraction(u[z][i],2**22)
   if i not in (1,4,7):assert not np.any(a[z][i])


def test_missing_event_slot_invalid_map_and_partial_g(fx):
 cs,op,mp,w,m,q,pi=fx;g=np.full(8,1/8);bad=op.copy();_,t,b=mp.assignments[0][0];bad[t,0,b]=False
 with pytest.raises(ValueError):schedule_event(mp,q,m,pi,g,bad)
 with pytest.raises(ValueError):schedule_event(replace(mp,map_sha='f'*64),q,m,pi,g,op)
 z=int(np.flatnonzero(q.packet.h().reshape(-1)>0)[0])//32;g[z]=0;g/=g.sum()
 with pytest.raises(ValueError):schedule_event(mp,q,m,pi,g,op)


def test_prospective_full_window_not_retroactive_neutral0(fx):
 cs,_,_,w,m,q,pi=fx;op=np.zeros((8,2,7),bool);op[[0,3,6]]=True
 mp=plan(cs,op,support_version='prospective-full8',method='facet',min_active_facets=4);g=np.full(8,1/8)
 with pytest.raises(ValueError):schedule_event(mp,q,m,pi,g,op,neutral_first=True)
 a,_,u=schedule_event(mp,q,m,pi,g,op,neutral_first=False);assert any(np.any(x[0]) for x in a)
 assert all(not np.any(x[[1,2,4,5,7]]) for x in a)


def test_own_zone_winner_and_actual_spike_required():
 s=np.zeros((2,1,128),'f4');s[0,0,0]=1;s[1,0,0]=1;src=np.full((1,128),-1,'i8');src[0,0]=0
 frame=dict(active=[0,1],spikes=packed(s),source=packed(src));x=opportunities([frame]);assert x[0,0].all() and not x[0,1].any()
 src[0,1]=1;s[1]*=0;frame['spikes']=packed(s);frame['source']=packed(src);x=opportunities([frame]);assert x[0,0].all() and not x[0,1].any()


def test_event_inverse_missing_own_winner_never_imputes(fx,monkeypatch):
 from types import SimpleNamespace
 from experiments.knowledge_core_unification.yellow.y436.minimax_schedule import TemporalMap
 if __package__:
  from . import weighted_event as mod
 else:
  import weighted_event as mod
 cs,op,mp,w,m,q,pi=fx;g=np.full(8,1/8);ds,sc,_=schedule_event(mp,q,m,pi,g,op)
 # Synthetic only: isolate event mask gate; native branch voltage inverse is
 # independently evaluated on real rows by audit.py, not this fixture.
 monkeypatch.setattr(TemporalMap,'verify_trees',lambda self,trees:None)
 monkeypatch.setattr(mod,'branch_increment',lambda tree,row:row['increment'])
 trees=[SimpleNamespace(k=7),SimpleNamespace(k=7)];rows=[[{'increment':ds[z][t,list(cs[z].electrodes)]*np.asarray(cs[z].gains)} for t in range(8)] for z in range(2)]
 frames=[]
 for t in range(8):
  sp=np.zeros((2,1,128),'f4');src=np.full((1,128),-1,'i8')
  if t in (1,4,7):sp[:,0,0]=1;src[0,:2]=[0,1]
  frames.append(dict(active=[0,1],spikes=packed(sp),source=packed(src)))
 f=q.packet.h().reshape(2,128);r=mod.recover_event(mp,trees,rows,frames,sc,g,f);assert r['event_complete'] and r['qualified_slots']==32 and r['event_error']<1e-5
 # Remove actual own-column winner at an occupied positive factual slot.
 pp,t,b=next((p,t,b) for p,t,b in mp.assignments[0] if f[0,p]>0);src=np.frombuffer(bytes.fromhex(frames[t]['source']['data']),dtype='i8').copy().reshape(1,128);src[src==0]=-1;frames[t]['source']=packed(src)
 r=mod.recover_event(mp,trees,rows,frames,sc,g,f);assert not r['event_complete'] and r['observed_support']<r['required_support']
