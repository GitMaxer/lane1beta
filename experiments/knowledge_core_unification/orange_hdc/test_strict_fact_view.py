import unittest,dataclasses
from benchmark_prepared_fact_view import actual
from strict_fact_view import StrictFactView
class StrictFact(unittest.TestCase):
 def test_actual_equal_and_adversarial_private_same_epoch(self):
    for mutation in ('equal_receipt_replace','source_revision','revoke_same_epoch','receipt_role','fact_status','fact_group'):
     q,f,queries=actual();w=StrictFactView.build(f,q);self.assertTrue(all(w.qualify(*r)==f._qualify(q,*r)for r in queries))
     r=next(iter(f.sources._occ.values()));o=next(iter(f._obs.values()));epoch=f.sources.epoch;fact_epoch=f.epoch
     if mutation=='equal_receipt_replace':f.sources._occ[r.occurrence_id]=dataclasses.replace(r)
     elif mutation=='source_revision':f.sources._source[(r.scope,r.source_id)]=(r.revision+1,r.raw_sha)
     elif mutation=='revoke_same_epoch':f.sources._revoked.add(r.occurrence_id)
     elif mutation=='receipt_role':object.__setattr__(r,'role','other')
     elif mutation=='fact_status':object.__setattr__(o,'status','negative')
     else:object.__setattr__(o,'group','new group')
     self.assertEqual(f.sources.epoch,epoch);self.assertEqual(f.epoch,fact_epoch)
     with self.assertRaises((ValueError,RuntimeError)):w.qualify(*queries[0])
