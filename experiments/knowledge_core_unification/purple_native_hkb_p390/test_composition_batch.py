"""Exact per-route reconstructed proof equality and epoch/budget refusal."""
import unittest
from unittest.mock import patch
from . import composed_palette as cp
from . import composition_batch as cb
from .composed_detached import QUERIES,V
from .source_calibration import fit
class TestBatch(unittest.TestCase):
 def initial(self,w=256):
  m=cp.ComposedMemory.initial(w);return m,fit(m,cp.FIXTURES,V.__getitem__)
 def check(self,m,t):
  h=t.fingerprint
  for fl,gs in ((False,'source_index'),(True,'flat')):
   baseline=tuple(cp.compose(m,t,h,s,c,k,flat=fl,uncertain=u)for s,c,k,u in QUERIES)
   b=cb.compose_many(m,t,h,QUERIES,flat_fields=fl,graph_strategy=gs)
   self.assertEqual(b['status'],'complete_current')
   self.assertEqual(b['receipts'],baseline)
   self.assertFalse(b['source_authority']);self.assertFalse(b['execution_permitted'])
 def test_full_lifecycle_exact(self):
  for w in (256,512):
   m,t=self.initial(w);self.check(m,t)
   m.aliases(cp.ALIAS_ACQUIRE);self.check(m,t)
   m.aliases(cp.ALIAS_REVISE);self.check(m,t)
   m.revoke_alias('violet','visible');self.check(m,t)
   m.conflict_alias('cobalt','visible','amber');self.check(m,t)
 def test_repeated_and_shared_reads(self):
  m,t=self.initial();m.aliases(cp.ALIAS_ACQUIRE)
  requests=(('silver','visible',2,False),)*4+(('cobalt','visible',1,False),)*4
  b=cb.compose_many(m,t,t.fingerprint,requests);self.assertEqual(len(b['receipts']),8)
  self.assertEqual(b['receipts'][:4],(b['receipts'][0],)*4)
  self.assertGreater(b['metrics']['field_cache_hits'],b['metrics']['field_reads'])
  self.assertGreater(b['metrics']['source_probes_used'],b['metrics']['source_probes_computed'])
 def test_ambiguity_full_inventory(self):
  m,t=self.initial();m.aliases(cp.ALIAS_ACQUIRE)
  b=cb.compose_many(m,t,t.fingerprint,(('teal','visible',1,False),('cobalt','visible',1,False)))
  r=b['receipts'][0];self.assertEqual(r['status'],'dag_ambiguous');self.assertEqual(len(r['dag']['outcomes'][0]['complete']),3);self.assertIsNone(r['vector'])
 def test_budget_no_partial(self):
  m,t=self.initial();m.aliases(cp.ALIAS_ACQUIRE)
  b=cb.compose_many(m,t,t.fingerprint,QUERIES,max_probes=1)
  self.assertEqual(b['status'],'global_dag_budget_or_epoch_refusal');self.assertEqual(b['receipts'],())
 def test_epoch_change_discards_all(self):
  m,t=self.initial();m.aliases(cp.ALIAS_ACQUIRE);original=cp.hybrid_field;changed=False
  def mutate(mm,s,c,p):
   nonlocal changed
   r=original(mm,s,c,p)
   if not changed:changed=True;mm.aliases(cp.ALIAS_REVISE)
   return r
  with patch.object(cp,'hybrid_field',mutate):
   b=cb.compose_many(m,t,t.fingerprint,QUERIES)
   self.assertEqual(b['status'],'source_epoch_changed');self.assertEqual(b['receipts'],())
  fresh=cb.compose_many(m,t,t.fingerprint,QUERIES)
  self.assertEqual(fresh['receipts'][0]['value'],'low')
 def test_same_index_flat_semantic(self):
  m,t=self.initial();m.aliases(cp.ALIAS_ACQUIRE)
  a=cb.compose_many(m,t,t.fingerprint,QUERIES,flat_fields=True,graph_strategy='source_index')
  b=cb.compose_many(m,t,t.fingerprint,QUERIES,flat_fields=True,graph_strategy='flat')
  for x,y in zip(a['receipts'],b['receipts']):
   self.assertEqual((x['status'],x['value'],x['vector'],x.get('ordered_endpoints')),(y['status'],y['value'],y['vector'],y.get('ordered_endpoints')))
   if x['dag']is not None:self.assertEqual(x['dag']['outcomes'],y['dag']['outcomes']);self.assertEqual(x['dag']['edges'],y['dag']['edges'])
