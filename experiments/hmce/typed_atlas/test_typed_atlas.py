"""Independent adversarial tests for detached typed HMCE atlas."""
import asyncio,dataclasses,threading,unittest
import numpy as np
from typed_atlas import *


def sp(raw,s):
 b=s.encode() if type(s)is str else s;i=raw.index(b);return Span(i,i+len(b),b)

def fixture(limits=None):
 o=Owner('HMCE:test');a=Atlas(o,categories=(CategorySpec('species',False),CategorySpec('region',False),CategorySpec('state',True)),parameters=(ParameterSpec('mass','float64','kg',0.,1000.),ParameterSpec('count','int64','items',0,100)),events=(EventSpec('transfer',('giver','receiver'),('region',)),),limits=limits);return o,a,a.mint(o,'opaque-a'),a.mint(o,'opaque-b'),a.mint(o,'opaque-c')

def simple(a,source_id,group,revision=0,labels=('mammal',),positive=True,mass=None,unit='kg',axis='species',name='Alice'):
 text=name+' '+(' '.join(labels))+(f' mass {mass}' if mass is not None else '');raw=text.encode();obs=[Category(a,axis,l,positive,sp(raw,l))for l in labels]
 if mass is not None:obs.append(Parameter(a,'mass',unit,mass[0],mass[1],sp(raw,'mass')))
 return Source(source_id,revision,group,raw,(IdentityWitness(a,sp(raw,name)),),tuple(obs))

def ev(a,b,source_id,group,event_id,context='north',present=True,reverse=False,revision=0):
 raw=(f'Alice sent Bob at {context}').encode();x=sp(raw,'Alice');y=sp(raw,'Bob');roles=(Role('giver',b,y),Role('receiver',a,x))if reverse else(Role('giver',a,x),Role('receiver',b,y));e=Event(event_id,'transfer',roles,present,sp(raw,'sent'),(Context('region',context,sp(raw,context)),));return Source(source_id,revision,group,raw,(IdentityWitness(a,x),IdentityWitness(b,y)),(e,))

class AtlasTests(unittest.TestCase):
 def test_anchor_immutable_owner_identity_and_explicit_alias(self):
  o,h,a,b,c=fixture();self.assertIs(h.mint(o,'opaque-a'),a);self.assertNotEqual(a.digest,b.digest);self.assertEqual(h.identity_evidence(o,a),())
  with self.assertRaises(dataclasses.FrozenInstanceError):a.opaque_id='bad'
  p=h.register(o,simple(a,'x','g1',name='Ålice'));q=h.register(o,simple(a,'y','g2',name='Alicia'));self.assertEqual({e.observation.span.literal for e in h.identity_evidence(o,a)},{b'\xc3\x85lice',b'Alicia'});self.assertIs(h.mint(o,'opaque-a'),a)
  other=Owner(o.namespace);h2=Atlas(other);a2=h2.mint(other,'opaque-a');self.assertEqual(a2.digest,a.digest)
  with self.assertRaises(ValueError):h.identity_evidence(o,a2)
  with self.assertRaises(ValueError):h.category(other,a,'species')
  self.assertFalse(h2.current(other,p));self.assertTrue(h.current(o,q))
 def test_B_overlapping_labels_independent_axes_and_no_unknown_false(self):
  o,h,a,b,c=fixture();h.register(o,simple(a,'s1','independent-1',labels=('mammal','aquatic')));h.register(o,simple(a,'s2','independent-1',labels=('mammal',)));h.register(o,simple(a,'s3','independent-2',labels=('mammal',)));h.register(o,simple(a,'s4','region-source',labels=('north',),axis='region'))
  r=h.category(o,a,'species');self.assertEqual(r.status,'observed');self.assertEqual(r.label('mammal').present_groups,('independent-1','independent-2'));self.assertEqual(r.label('aquatic').status,'observed');self.assertEqual(r.label('reptile').status,'unknown');self.assertEqual(h.category(o,a,'region').label('north').status,'observed');self.assertEqual(h.category(o,a,'species').label('north').status,'unknown')
  self.assertEqual(h.category(o,b,'species').status,'unknown');self.assertEqual(h.category(o,a,'missing').status,'unknown_schema')
  h.register(o,simple(a,'s5','independent-3',labels=('mammal',),positive=False));r=h.category(o,a,'species');self.assertEqual(r.status,'conflict');self.assertEqual(r.label('mammal').status,'conflict');self.assertEqual(r.label('mammal').absent_groups,('independent-3',));self.assertEqual(r.label('reptile').status,'unknown')
  h.register(o,simple(b,'s6','g',labels=('mammal',),positive=False));self.assertEqual(h.category(o,b,'species').status,'explicit_absence');self.assertEqual(h.category(o,b,'species').label('aquatic').status,'unknown')
 def test_exclusive_conflict_does_not_infer_absent(self):
  o,h,a,b,c=fixture();h.register(o,simple(a,'s1','g1',labels=('open',),axis='state'));r=h.category(o,a,'state');self.assertEqual(r.label('closed').status,'unknown');h.register(o,simple(a,'s2','g2',labels=('closed',),axis='state'));r=h.category(o,a,'state');self.assertEqual(r.status,'conflict');self.assertEqual(r.label('open').status,'conflict');self.assertEqual(r.label('closed').status,'conflict');self.assertEqual(r.label('unknown-label').status,'unknown')
 def test_A_parameter_type_unit_compatible_interval_conflict(self):
  o,h,a,b,c=fixture();h.register(o,simple(a,'p1','g1',labels=(),mass=(5.,7.)));h.register(o,simple(a,'p2','g2',labels=(),mass=(6.,8.)));r=h.parameter(o,a,'mass');self.assertEqual((r.status,r.compatible_interval,r.unit,r.dtype),('observed',(6.,7.),'kg','float64'));self.assertEqual(r.independent_groups,('g1','g2'))
  h.register(o,simple(a,'p3','g3',labels=(),mass=(9.,10.)));r=h.parameter(o,a,'mass');self.assertEqual(r.status,'conflict');self.assertIsNone(r.compatible_interval);self.assertEqual(len(r.evidence),3);self.assertEqual(h.parameter(o,b,'mass').status,'unknown')
  before=h.allocation(o)
  for bad in [simple(a,'bad','g',labels=(),mass=(1.,2.),unit='lb'),simple(a,'bad','g',labels=(),mass=(1,2)),simple(a,'bad','g',labels=(),mass=(float('nan'),2.)),simple(a,'bad','g',labels=(),mass=(3.,2.))]:
   with self.assertRaises(ValueError):h.register(o,bad)
   self.assertEqual(h.allocation(o),before)
  raw=b'Alice count';r=Source('int',0,'g',raw,(IdentityWitness(a,sp(raw,'Alice')),),(Parameter(a,'count','items',2,3,sp(raw,'count')),));h.register(o,r);self.assertEqual(h.parameter(o,a,'count').compatible_interval,(2,3));self.assertIs(type(h.parameter(o,a,'count').compatible_interval[0]),int)
 def test_event_roles_context_and_source_contradiction(self):
  o,h,a,b,c=fixture();p=h.register(o,ev(a,b,'e1','g1','event-1'));h.register(o,ev(a,b,'e2','g2','event-2','south',reverse=True));v=h.edge(o,'transfer','giver',a,'receiver',contexts=(('region','north'),));self.assertEqual(v.status,'observed');self.assertIs(v.candidates[0].target,b);self.assertEqual(v.candidates[0].contexts,(('region','north'),));self.assertEqual(h.edge(o,'transfer','giver',a,'receiver',contexts=(('region','south'),)).status,'unknown');self.assertEqual(h.edge(o,'transfer','giver',b,'receiver',contexts=(('region','north'),)).status,'unknown');self.assertIs(h.edge(o,'transfer','receiver',a,'giver',contexts=(('region','south'),)).candidates[0].target,b)
  h.register(o,ev(a,b,'e3','g3','event-1','north',reverse=True));self.assertEqual(h.event(o,'event-1').status,'conflict');self.assertEqual(len(h.event(o,'event-1').variants),2);self.assertEqual(h.edge(o,'transfer','giver',a,'receiver',contexts=(('region','north'),)).status,'conflict')
  h.register(o,ev(a,b,'e4','g4','event-3','west',present=False));self.assertEqual(h.event(o,'event-3').status,'explicit_absence');self.assertEqual(h.edge(o,'transfer','giver',a,'receiver',contexts=(('region','west'),)).status,'explicit_absence');self.assertEqual(h.event(o,'not-observed').status,'unknown');self.assertEqual(h.edge(o,'transfer','giver',c,'receiver').status,'unknown');self.assertTrue(h.current(o,p))
 def test_malformed_role_order_and_unicode_literal_refuse_atomically(self):
  o,h,a,b,c=fixture();r=ev(a,b,'e','g','event-1');e=r.observations[0];before=h.allocation(o)
  for bad in [dataclasses.replace(r,observations=(dataclasses.replace(e,roles=e.roles[::-1]),)),dataclasses.replace(r,observations=(dataclasses.replace(e,roles=(Role('giver',b,e.roles[0].span),e.roles[1])),)),dataclasses.replace(r,identities=r.identities+(IdentityWitness(b,r.identities[0].span),)),dataclasses.replace(r,observations=(dataclasses.replace(e,contexts=()),))]:
   with self.assertRaises(ValueError):h.register(o,bad)
   self.assertEqual(h.allocation(o),before)
  raw='Ålice mammal'.encode();bad=Source('bad',0,'g',raw,(IdentityWitness(a,Span(0,1,raw[:1])),),(Category(a,'species','mammal',True,sp(raw,'mammal')),))
  with self.assertRaises(ValueError):h.register(o,bad)
  self.assertEqual(h.allocation(o),before)
 def test_source_revision_revoke_replay_exact_unaffected_block(self):
  o,h,a,b,c=fixture();r=simple(a,'s1','g1',mass=(5.,7.));p=h.register(o,r);q=h.register(o,simple(b,'s2','g2',labels=('bird',)));x=h.set_block(o,a,'category','species',p,np.array([1.,2.,3.],np.float32));other=h.set_block(o,b,'category','species',q,np.array([4.,5.],np.float32));before=h.allocation(o);self.assertIs(h.register(o,r,expected_prior=0),p);self.assertEqual(h.allocation(o),before)
  for bad,prior in [(dataclasses.replace(r,revision=1,group='new-independent'),0),(dataclasses.replace(r,revision=2),0),(dataclasses.replace(r,revision=1),99)]:
   with self.assertRaises(ValueError):h.register(o,bad,expected_prior=prior)
   self.assertEqual(h.allocation(o),before)
  p1=h.register(o,simple(a,'s1','g1',revision=1,labels=('terrestrial',),mass=(8.,9.)),expected_prior=0);self.assertFalse(h.current(o,p));self.assertEqual(h.category(o,a,'species').label('mammal').status,'unknown');self.assertEqual(h.category(o,a,'species').label('terrestrial').status,'observed');self.assertEqual(h.block(o,a,'category','species').status,'stale');self.assertIs(h.block(o,b,'category','species').block,other);self.assertEqual(other.digest,h.block(o,b,'category','species').block.digest)
  y=h.set_block(o,a,'category','species',p1,np.array([3.],np.float32),expected_version=x.version);self.assertEqual(y.width,1);self.assertEqual(h.allocation(o)['coordinates'],3);h.revoke(o,p1);self.assertEqual(h.parameter(o,a,'mass').status,'unknown');self.assertEqual(h.block(o,a,'category','species').status,'stale');self.assertEqual([current for _,current in h.source_history(o,'s1')],[False,False])
  with self.assertRaises(ValueError):h.revoke(o,p1)
  p2=h.register(o,simple(a,'s1','g1',revision=2,labels=('mammal',)),expected_prior=1);self.assertTrue(h.current(o,p2));self.assertEqual(h.category(o,a,'species').label('terrestrial').status,'unknown')
 def test_source_local_variable_blocks_exact_transform_and_ambiguity(self):
  o,h,a,b,c=fixture();p=h.register(o,simple(a,'s1','g1',mass=(5.,7.)));q=h.register(o,simple(a,'s2','g2',labels=('aquatic',)));x=h.set_block(o,a,'category','species',p,np.array([1.,2.,3.],np.float32));y=h.set_block(o,a,'category','species',q,np.array([3.,4.],np.float32));z=h.set_block(o,a,'parameter','mass',p,np.array([6.],np.float32));self.assertEqual(h.block(o,a,'category','species').status,'ambiguous');self.assertEqual(h.allocation(o)['coordinates'],6)
  with self.assertRaises(ValueError):h.transform(o,a,'category','species',np.eye(3),expected_version=0)
  E=h.category(o,a,'species');pin=a.digest
  R=np.array([[0.,-1.,0.],[1.,0.,0.],[0.,0.,1.]],np.float64);x1=h.transform(o,a,'category','species',R,expected_version=0,source_id='s1');np.testing.assert_array_equal(x1.vector(),np.array([-2.,1.,3.],np.float32));self.assertEqual(x1.version,1);self.assertEqual(a.digest,pin);self.assertEqual(h.category(o,a,'species'),E);self.assertIs(h.block(o,a,'category','species',source_id='s2').block,y);self.assertIs(h.block(o,a,'parameter','mass').block,z);self.assertEqual(y.values,np.array([3.,4.],dtype='<f4').tobytes());self.assertEqual(z.digest,h.block(o,a,'parameter','mass').block.digest)
  with self.assertRaises(ValueError):x1.vector()[0]=8
  before=h.allocation(o)
  for Rbad,V in [(2.*np.eye(3),1),(np.eye(3),0),(np.eye(2),1)]:
   with self.assertRaises(ValueError):h.transform(o,a,'category','species',Rbad,expected_version=V,source_id='s1')
   self.assertEqual(h.allocation(o),before)
  with self.assertRaises(ValueError):h.set_block(o,a,'parameter','mass',q,np.array([9.],np.float32))
  h.revoke(o,p);self.assertIs(h.block(o,a,'category','species').block,y);self.assertEqual(h.block(o,a,'parameter','mass').status,'stale')
 def test_caps_atomicity_and_no_dense_allocation(self):
  o,h,a,b,c=fixture(Limits(identities=3,sources=2,revisions=3,source_bytes=1000,evidence_per_source=4,active_evidence=4,index_keys=4,index_refs=4,blocks=2,coordinates=4,block_width=3));before=h.allocation(o)
  with self.assertRaises(ValueError):h.mint(o,'fourth')
  self.assertEqual(h.allocation(o),before);p=h.register(o,simple(a,'s1','g1'));q=h.register(o,simple(b,'s2','g2'));before=h.allocation(o)
  with self.assertRaises(ValueError):h.register(o,simple(c,'s3','g3'))
  self.assertEqual(h.allocation(o),before);self.assertEqual(h.identity_evidence(o,c),());x=h.set_block(o,a,'category','species',p,np.array([1.,2.,3.],np.float32));before=h.allocation(o)
  with self.assertRaises(ValueError):h.set_block(o,b,'category','species',q,np.array([2.,3.],np.float32))
  self.assertEqual(h.allocation(o),before);self.assertIs(h.block(o,a,'category','species').block,x);h.set_block(o,b,'category','species',q,np.array([2.],np.float32));self.assertEqual(h.allocation(o)['coordinates'],4);p1=h.register(o,simple(a,'s1','g1',revision=1),expected_prior=0);before=h.allocation(o)
  with self.assertRaises(ValueError):h.register(o,simple(a,'s1','g1',revision=2),expected_prior=1)
  self.assertEqual(h.allocation(o),before);self.assertTrue(h.current(o,p1))
 def test_typed_claim_digest_binds_raw_and_explicit_assertions(self):
  o,h,a,b,c=fixture();r=simple(a,'s1','g1',labels=('mammal',));p=h.register(o,r);self.assertEqual(len(p.raw_sha),64);self.assertEqual(len(p.claim_sha),64)
  changed=dataclasses.replace(r,observations=(dataclasses.replace(r.observations[0],present=False),));before=h.allocation(o)
  with self.assertRaises(ValueError):h.register(o,changed,expected_prior=0)
  self.assertEqual(h.allocation(o),before);p1=h.register(o,dataclasses.replace(changed,revision=1),expected_prior=0);self.assertEqual(p.raw_sha,p1.raw_sha);self.assertNotEqual(p.claim_sha,p1.claim_sha);self.assertFalse(h.current(o,p));self.assertEqual(h.category(o,a,'species').label('mammal').status,'explicit_absence')
 def test_binary_source_and_stale_only_capacity_reclamation(self):
  o,h,a,b,c=fixture();raw=b'\x00\xff\x10\x02\x03';r=Source('sensor',0,'sensor-g',raw,(IdentityWitness(a,Span(0,2,raw[:2])),),(Parameter(a,'mass','kg',4.,5.,Span(2,5,raw[2:])),),'bytes');p=h.register(o,r);self.assertEqual(h.parameter(o,a,'mass').compatible_interval,(4.,5.));block=h.set_block(o,a,'parameter','mass',p,np.array([4.5,1.],np.float32));before=h.allocation(o)
  with self.assertRaises(ValueError):h.reclaim_stale_block(o,a,'parameter','mass','sensor',expected_version=0)
  self.assertEqual(h.allocation(o),before);h.revoke(o,p);self.assertEqual(h.block(o,a,'parameter','mass').status,'stale');self.assertEqual(h.reclaim_stale_block(o,a,'parameter','mass','sensor',expected_version=block.version),2);self.assertEqual(h.block(o,a,'parameter','mass').status,'reclaimed');self.assertEqual(h.block(o,a,'parameter','mass',source_id='sensor').version,block.version);self.assertEqual(h.allocation(o)['coordinates'],0);self.assertEqual(len(h.source_history(o,'sensor')),1)
  p1=h.register(o,dataclasses.replace(r,revision=1),expected_prior=0)
  with self.assertRaises(ValueError):h.set_block(o,a,'parameter','mass',p1,np.array([4.5],np.float32))
  new=h.set_block(o,a,'parameter','mass',p1,np.array([4.5],np.float32),expected_version=block.version);self.assertEqual(new.version,block.version+1)
  with self.assertRaises(ValueError):h.transform(o,a,'parameter','mass',np.eye(1),expected_version=block.version,source_id='sensor')
 def test_cross_thread_async_owner_and_closed_refuse(self):
  o,h,a,b,c=fixture();err=[]
  def other():
   try:h.category(o,a,'species')
   except ValueError:err.append(True)
  t=threading.Thread(target=other);t.start();t.join();self.assertEqual(err,[True])
  async def scenario():
   o2,h2,a2,*_=fixture()
   async def foreign():
    with self.assertRaises(ValueError):h2.category(o2,a2,'species')
   await asyncio.create_task(foreign());self.assertEqual(h2.category(o2,a2,'species').status,'unknown')
  asyncio.run(scenario());h.close(o)
  with self.assertRaises(ValueError):h.mint(o,'after-close')
if __name__=='__main__':unittest.main(verbosity=2)
