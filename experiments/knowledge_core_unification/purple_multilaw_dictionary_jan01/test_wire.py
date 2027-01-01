import json,unittest,copy
from ..hkb.body import KnowledgeBody,_receipt
from ..hkb.contract import encode,decode
from ..purple_hkb_deep_law_jan01.histories import request
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
from ..purple_hkb_fast_tape_jan01.fixture import ops
from ..purple_persistent_shared_jan01.tape_panel import setup
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_shared_law_jan01.benchmark import target_ops
from ..purple_shared_law_cache_jan01.cache import MetadataCache
from ..purple_multilaw_batch_jan01.exchange import issue as base,split as base_split,MAX_WIRE
from .wire import issue,pack,unpack,split,verify,_Intern,digest
from .compression import MODES,frame,expand
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w,cls.a=setup(25331,'integer',fit=3,cal=2);cls.raw=export(cls.a)
 def setUp(self):self.z=restore(self.raw,h(self.raw));self.c=MetadataCache(self.z);r=request(self.w.fit[0]);self.q=((r,17),(r,8),(r,35));self.laws={8:None,17:None,35:None}
 def eq(self,q=None):
  q=q or self.q;raw,_=base(self.c,self.laws,q);z,st=issue(self.c,self.laws,q);self.assertEqual(unpack(z),raw);self.assertEqual(split(z),base_split(raw));self.assertTrue(verify(z,self.c,self.laws,q));return z,st
 def bad(self,d):
  z=encode(d);self.assertFalse(verify(z,self.c,self.laws,self.q));
  with self.assertRaises((ValueError,TypeError,KeyError,IndexError)):unpack(z)
 def test_actual_roundtrip(self):
  z,s=self.eq();self.assertLess(s['dictionary_bytes'],s['original_bytes']);d=decode(z,MAX_WIRE);self.assertEqual(len(d['tables']['factual']),1);self.assertEqual(len(d['tables']['receipt']),2)
 def test_typed_refs(self):
  z,_=self.eq();d=decode(z,MAX_WIRE)
  for i in (-1,True,10000):
   x=copy.deepcopy(d);x['rows'][0]['factual']=i;self.bad(x)
 def test_missing_and_duplicate_entries(self):
  z,_=self.eq();d=decode(z,MAX_WIRE);x=copy.deepcopy(d);x['tables']['receipt'].pop();self.bad(x);x=copy.deepcopy(d);x['tables']['receipt'].append(x['tables']['receipt'][0]);self.bad(x)
 def test_hash_and_unused_entry(self):
  z,_=self.eq();d=decode(z,MAX_WIRE);x=copy.deepcopy(d);x['tables']['receipt'][0][0]='0'*64;self.bad(x);x=copy.deepcopy(d);k=['lab','ctx-0',999,'act-0-0','agent','new','patient'];x['tables']['address'].append([digest('address',encode(k)),k]);x['tables']['address'].sort();self.bad(x)
 def test_authority_refusal(self):
  z,_=self.eq();d=decode(z,MAX_WIRE);x=copy.deepcopy(d);x['source_authority']=True;self.bad(x);x=copy.deepcopy(d);x['rows'][0]['blue']['execution_permitted']=True;self.bad(x)
 def test_rehashed_forged_source_missing_proof(self):
  z,_=self.eq();raw=unpack(z);d=decode(raw,MAX_WIRE)
  for field in ('foreign','missing','numeric'):
   x=copy.deepcopy(d)
   if field=='foreign':x['binding']['owner']='foreign'
   elif field=='missing':x['results'][0]['result']['source_pins']=[]
   else:x['results'][0]['result']['weights']=[1.,0.,0.];x['results'][0]['blue']['weights']=[1.,0.,0.]
   p=pack(encode(x));self.assertEqual(unpack(p),encode(x));self.assertFalse(verify(p,self.c,self.laws,self.q))
 def test_same_m_source_epoch_stale(self):
  old,_=self.eq();s=self.z.state();self.c.transact(target_ops(self.w.fit[3])[:1]);n=self.z.state();self.assertEqual(s['generation'],n['generation']);self.assertGreater(n['epoch'],s['epoch']);self.assertFalse(verify(old,self.c,self.laws,self.q));self.eq()
 def test_pending_memory(self):
  owner=KnowledgeBody.loads(self.z.owner.dumps());self.z=Body.open(owner,self.z.gate.policy,self.z.gate.allocation()['combined'],tape=True,share_metadata=True);self.c=MetadataCache(self.z);self.assertEqual(self.c.transact(tuple(ops([self.w.fit[3]]))).status,'source_committed_memory_pending');z,_=self.eq();self.assertTrue(all(x['result']['status']=='pending_memory'for x in json.loads(unpack(z))['results']))
 def test_transient_aba(self):
  s=self.w.fit[3];q=tuple((request(s),f)for f in (17,8,35));old,_=self.eq(q);ws=target_ops(s);tmp=KnowledgeBody.loads(self.z.owner.dumps());
  for op in ws:tmp.write(op.packet,expected_prior=op.expected_prior)
  self.c.transact(ws+tuple(Revoke(_receipt(p))for p,r in tmp._active.values()if r.event==s.tag+'-event-2'));self.assertFalse(verify(old,self.c,self.laws,q));z,_=self.eq(q);self.assertTrue(all(x['result']['status']=='revoked_disputed_or_unknown_exception'for x in json.loads(unpack(z))['results']))
 def test_collision_fail_closed(self):
  x=_Intern(lambda k,r:'a'*64);x.add('receipt',['a']);self.assertEqual(x.add('receipt',['a']),'a'*64)
  with self.assertRaises(ValueError):x.add('receipt',['b'])
  self.assertNotEqual(digest('receipt',b'a'),digest('address',b'a'))
 def test_ordinary_local_compression(self):
  z,_=self.eq();raw=unpack(z)
  for m in MODES:
   p=frame(raw,m);self.assertEqual(expand(p),raw)
   x=bytearray(p);x[8]^=1
   with self.assertRaises(ValueError):expand(bytes(x))

 def test_expanded_reference_budget(self):
  z,_=self.eq();d=decode(z,MAX_WIRE);d['rows'][0]['result']['source_pins']=[0]*4096
  with self.assertRaisesRegex(ValueError,'expanded row budget'):unpack(encode(d))
  d=decode(z,MAX_WIRE);d['tables']['factual'][0][1]['pins']=[0]*4096
  with self.assertRaisesRegex(ValueError,'expanded factual proof budget'):unpack(encode(d))
