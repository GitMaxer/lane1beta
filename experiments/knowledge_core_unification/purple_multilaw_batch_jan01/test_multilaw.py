import json,unittest
from dataclasses import replace
from ..hkb.contract import encode,decode
from ..hkb.body import KnowledgeBody,_receipt
from ..purple_hkb_deep_law_jan01.histories import request
from ..purple_hkb_delta_issuance_jan01.issuance import Revoke
from ..purple_hkb_fast_tape_jan01.fixture import ops
from ..purple_persistent_shared_jan01.tape_panel import setup
from ..purple_persistent_shared_jan01.body import Body
from ..purple_persistent_shared_jan01.checkpoint import export,restore,h
from ..purple_shared_law_jan01.benchmark import prefix_ops,target_ops
from ..purple_shared_law_jan01.exchange import issue as baseline
from ..purple_shared_law_cache_jan01.cache import MetadataCache
from .exchange import issue,split,verify
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):cls.w,cls.a=setup(25231,'integer',fit=3,cal=2);cls.raw=export(cls.a)
 def setUp(self):self.z=restore(self.raw,h(self.raw));self.c=MetadataCache(self.z);r=request(self.w.fit[0]);self.q=((r,17),(r,8),(r,35),(r,17));self.laws={8:None,17:None,35:None}
 def eq(self,q=None,laws=None):
  q=q or self.q;laws=laws or self.laws;raw,stats=issue(self.c,laws,q);parts=split(raw);self.assertTrue(verify(raw,self.c,laws,q));self.assertEqual(parts,{f:baseline(self.z,l,tuple(x for x in q if x[1]==f))for f,l in laws.items()});return raw,stats
 def test_union_grouped_exact(self):
  raw,s=self.eq();self.assertEqual(s['unique_source_keys'],3);self.assertEqual(s['numeric_calls'],1);self.assertEqual(s['components'],3);r=json.loads(raw)['results'];self.assertEqual([x['result']['feature']for x in r],[17,8,35,17]);self.assertEqual([x['result']['status']for x in r],['observed_fact']*4);self.assertNotEqual(r[0]['result']['weights'],r[1]['result']['weights'])
 def test_feature_map_exact(self):
  for l in ({8:None,17:None},{8:None,17:None,35:None,27:None},{8:object(),17:None,35:None}):
   with self.assertRaises(ValueError):issue(self.c,l,self.q)
 def test_tampered_partition(self):
  raw,s=self.eq();x=decode(raw,8<<20);x['components'][0]['positions'].append(x['components'][1]['positions'][0]);z=encode(x);self.assertFalse(verify(z,self.c,self.laws,self.q));
  with self.assertRaises(ValueError):split(z)
 def test_tampered_authority(self):
  raw,s=self.eq();x=decode(raw,8<<20);x['results'][0]['blue']['execution_permitted']=True;z=encode(x);self.assertFalse(verify(z,self.c,self.laws,self.q));
  with self.assertRaises(ValueError):split(z)
 def test_stale_epoch_same_m(self):
  raw,s=self.eq();old=self.z.state();self.c.transact(target_ops(self.w.fit[3])[:1]);new=self.z.state();self.assertEqual(new['generation'],old['generation']);self.assertGreater(new['epoch'],old['epoch']);self.assertFalse(verify(raw,self.c,self.laws,self.q));self.eq()
 def test_tombstones_all_features(self):
  s=self.w.fit[0];self.c.transact(tuple(Revoke(_receipt(p))for p,r in self.z.owner._active.values()if r.event==s.tag+'-event-2'));raw,_=self.eq();self.assertTrue(all(x['result']['status']=='revoked_disputed_or_unknown_exception'and x['result']['weights']is None for x in json.loads(raw)['results']))
 def test_pending_memory(self):
  owner=KnowledgeBody.loads(self.z.owner.dumps());self.z=Body.open(owner,self.z.gate.policy,self.z.gate.allocation()['combined'],tape=True,share_metadata=True);self.c=MetadataCache(self.z);self.assertEqual(self.c.transact(tuple(ops([self.w.fit[3]]))).status,'source_committed_memory_pending');raw,s=self.eq();self.assertEqual(s['numeric_calls'],0);self.assertTrue(all(x['result']['status']=='pending_memory'for x in json.loads(raw)['results']))
 def test_budget_fallback(self):
  self.c=MetadataCache(self.z,0);self.eq();self.assertIsNone(self.c.current_pin)
 def test_fixture_metadata_not_used(self):
  raw,_=self.eq();q=tuple((replace(r,cell=(9,)*6,tag='forged'),f)for r,f in self.q);self.assertEqual(raw,issue(self.c,self.laws,q)[0])
 def test_partial_feature_observation(self):
  s=self.w.fit[3];self.c.transact(prefix_ops(s)+target_ops(s,states={17:s.states[3][17]}));q=((request(s),8),(request(s),17));raw,_=self.eq(q,{8:None,17:None});r=json.loads(raw)['results'];self.assertEqual([x['result']['status']for x in r],['revoked_disputed_or_unknown_exception','observed_fact']);self.assertIsNone(r[0]['result']['weights']);self.assertIsNotNone(r[1]['result']['weights'])
