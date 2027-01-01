import numpy as np,pytest
from experiments.knowledge_core_unification.yellow.y473.test_sparse_codec import tree
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,verify,start,choices,propose,events,transition
from experiments.knowledge_core_unification.yellow.y485.online import pack,deliver,unpack
from experiments.knowledge_core_unification.hkb.bound_world import world,HOME
from experiments.knowledge_core_unification.hkb.superposition import Memory
from experiments.knowledge_core_unification.yellow.y427.authority import QualifiedPacket
def test_four_zone_plan_and_current_event():
 w=world(55721,12);m=Memory.acquire(w.body,('sense',),width=512,seed=55721);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));g=choose(q.packet.h()>0,(7,7,7,7),(True,)*4,active_cap=2)
 cs,p=build(q,m,g,[tree(set()) for _ in range(4)]);assert verify(p)
 s=start(p,10);safe=(True,)*4;spec=choices(p,s,safe);assert spec and max(len(x['subset']) for x in spec)<=2
 ss=spec[0]['subset'];d=propose(p,s,safe,ss);deliveries=[deliver(t,np.zeros(c.width if c else p.width[z],dtype='f4')) for z,(t,c) in enumerate(zip(d['targets'],cs))]
 z=ss[0];deliveries=[v if i==z else None for i,v in enumerate(deliveries)];sp=np.zeros((4,1,128),'f4');sp[z,0,0]=1;src=np.full((1,128),-1,'i8');src[0,0]=z;frame=dict(tick=11,active=[z],spikes=pack(sp),source=pack(src))
 read=[None]*4;u=unpack(deliveries[z]['realized']);read[z]=(u[list(p.electrodes[z])].astype('f8')*np.asarray(p.gains[z])).tolist()
 ns,r=transition(p,s,d,deliveries,frame,read);assert r['qualified'][z] and ns.cursor[z]==1
 frame['spikes']=pack(np.zeros_like(sp));ns,r=transition(p,s,d,deliveries,frame,read);assert not r['qualified'][z] and ns.cursor[z]==0

def test_four_zone_budget_and_lazy():
 from experiments.knowledge_core_unification.yellow.y557.plan import verify_current,pending,lazy
 from fractions import Fraction
 w=world(55723,12);m=Memory.acquire(w.body,('sense',),width=512,seed=55723);q=QualifiedPacket.issue(m,(*HOME,'sense','agent',sorted(w.states)[0],'patient'));g=choose(q.packet.h()>0,(7,7,7,7),(True,)*4,active_cap=2)
 trees=[tree(set()) for _ in range(4)];cs,p=build(q,m,g,trees)
 assert verify_current(q,m,g,trees,cs,p);s=start(p,10);assert not pending(p,s)['terminal']
 spec=choices(p,s,(True,)*4)
 q0=min(spec,key=lambda x:(-len(x['subset']),Fraction(*x['mass']),x['subset']))
 win,proof=lazy(spec,lambda a:dict(subset=a['subset'],status='qualified',cost_branch=a['mass']))
 assert win['subset']==q0['subset'] and len(proof['tested'])==1 and len(proof['skipped'])==len(spec)-1
 with pytest.raises(ValueError):propose(p,s,(True,True),())
 trees[0].w_syn[0,0]=4.
 with pytest.raises(ValueError):verify_current(q,m,g,trees,cs,p)

def test_invalid_native_frame_and_current_tamper():
 s=pack(np.zeros((4,1,128),'f4'));src=pack(np.full((1,128),-1,'i8'));f=dict(tick=1,active=[0,1,2],spikes=s,source=src)
 with pytest.raises(ValueError):events(f,1,4,2)
 f['active']=[0,1];assert events(f,1,4,2)==(False,)*4
 with pytest.raises(ValueError):events(f,2,4,2)
