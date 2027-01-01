from dataclasses import replace
from fractions import Fraction as F
import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y473.test_sparse_codec import tree
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices,propose,transition
from experiments.knowledge_core_unification.yellow.y485.online import pack,unpack,deliver,unpair,pair
from experiments.knowledge_core_unification.yellow.y562.epoch import begin,remaining,append_epoch,finish,validate,replay
from experiments.knowledge_core_unification.yellow.y562.residual_plan import build_residual,verify_current_residual
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket

def fixture(seed):
 w=world(seed,12);m=Memory.acquire(w.body,('sense',),width=512,seed=seed);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[1],'patient'));tt=[tree(set()) for _ in range(4)]
 return q,m,tt

def synthetic(p,s,ss,mode='correct',events=True):
 d=propose(p,s,(True,)*4,ss,mode);ds=[deliver(v,np.zeros(p.width[z],'f4')) if z in ss else None for z,v in enumerate(d['targets'])]
 sp=np.zeros((4,1,128),'f4');src=np.full((1,128),-1,'i8')
 read=[None]*4
 for z in ss:
  if events:
   sp[z,0,z]=1;src[0,z]=z;read[z]=(unpack(ds[z]['realized'])[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z])).tolist()
 return transition(p,s,d,ds,dict(tick=s.next_tick,active=list(ss),spikes=pack(sp),source=pack(src)),read)

@pytest.mark.parametrize('seed',[56221,56223,56227])
def test_midroute_remap(seed):
 q,m,tt=fixture(seed);h=q.packet.h();original=q.packet.payload
 g=choose(h>0,(7,)*4,(True,)*4,active_cap=2);cs,p=build(q,m,g,tt)
 l=begin(q,m,100,p.budget,p.scale);s=start(p,100)
 z=choices(p,s,(True,)*4)[0]['subset'];ns,r=synthetic(p,s,z)
 l1=append_epoch(q,m,l,g,p,[r]);v,seen=validate(q,m,l1)
 assert l1.next_tick==102 and l1.spent==ns.spent and seen.any() and not np.array_equal(seen,h>0)
 pending=remaining(q,m,l1,(7,)*4,(False,True,True,True));gg=pending['geometry'];assert gg.demand[0]==0
 cc,pp=build_residual(q,m,l1,gg,tt);assert verify_current_residual(q,m,l1,gg,tt,cc,pp)
 assert pp.scale==p.scale and unpair(pp.budget)+unpair(l1.spent)==unpair(l.budget)
 s=start(pp,l1.next_tick-1);rs=[]
 while s.status=='running':
  ss=max(choices(pp,s,(False,True,True,True)),key=lambda a:len(a['subset']))['subset']
  s,rr=synthetic(pp,s,ss);rs.append(rr)
 l2=append_epoch(q,m,l1,gg,pp,rs);f=finish(q,m,l2)
 assert not f['physical_authority'] and f['max_error']<1e-4 and np.array_equal(f['values'][seen],v[seen]) and q.validate(m).payload==original
 assert l2.next_tick==l1.next_tick+len(rs) and unpair(l2.spent)==unpair(l1.spent)+unpair(s.spent)
 assert replay(q,m,100,p.budget,p.scale,[(g,p,[r]),(gg,pp,rs)])==l2
 with pytest.raises(ValueError):validate(q,m,replace(l2,spent=(0,1)))
 with pytest.raises(ValueError):append_epoch(q,m,l1,g,p,[r])
 with pytest.raises(ValueError):append_epoch(q,m,l1,gg,replace(pp,scale=pp.scale*2),rs)
 with pytest.raises(ValueError):finish(q,m,l1)

def test_failed_read_consumes_dose_and_clock():
 q,m,tt=fixture(56229);g=choose(q.packet.h()>0,(7,)*4,(True,)*4,active_cap=2);cs,p=build(q,m,g,tt);l=begin(q,m,20,p.budget,p.scale);s=start(p,20)
 ss=choices(p,s,(True,)*4)[0]['subset'];ns,r=synthetic(p,s,ss,events=False)
 l1=append_epoch(q,m,l,g,p,[r]);assert l1.next_tick==22 and unpair(l1.spent)>0 and not unpack(l1.seen).any()
 assert remaining(q,m,l1,(7,)*4,(False,)*4)['status']=='geometry_refusal'
 with pytest.raises(ValueError):build_residual(q,m,replace(l1,budget=l1.spent),g,tt)
 ns,r=synthetic(p,s,ss,mode='sham')
 with pytest.raises(ValueError):append_epoch(q,m,l,g,p,[r])
