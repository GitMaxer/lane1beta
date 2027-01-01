import unittest,dataclasses
from benchmark_prepared_fact_view import actual,synthetic
from strict_fact_view import reg_pin,fact_pin
from memo_fact_pin import pins,MemoStrictFactView
class MemoFactPin(unittest.TestCase):
 def test_native_digest_and_view_exact(self):
    for fixture in (actual(),synthetic(64,16101),synthetic(128,16103)):
     q,f,queries=fixture;self.assertEqual(pins(f,q),(reg_pin(f.sources),reg_pin(q),fact_pin(f)))
     w=MemoStrictFactView.build(f,q);self.assertTrue(all(w.qualify(*r)==f._qualify(q,*r)for r in queries))
     r=next(iter(f.sources._occ.values()));f.sources.revoke(r.occurrence_id)
     with self.assertRaises((ValueError,RuntimeError)):w.qualify(*queries[0])
     self.assertEqual(pins(f,q),(reg_pin(f.sources),reg_pin(q),fact_pin(f)))
 def test_memo_direct_mutations_reject(self):
    for m in('equal_identity','raw_revision','revoke','role','fact_status','fact_group'):
     q,f,queries=actual();w=MemoStrictFactView.build(f,q);r=next(iter(f.sources._occ.values()));o=next(iter(f._obs.values()))
     if m=='equal_identity':f.sources._occ[r.occurrence_id]=dataclasses.replace(r)
     elif m=='raw_revision':f.sources._source[(r.scope,r.source_id)]=(r.revision+1,r.raw_sha)
     elif m=='revoke':f.sources._revoked.add(r.occurrence_id)
     elif m=='role':object.__setattr__(r,'role','other')
     elif m=='fact_status':object.__setattr__(o,'status','negative')
     else:object.__setattr__(o,'group','new group')
     self.assertEqual(pins(f,q),(reg_pin(f.sources),reg_pin(q),fact_pin(f)))
     with self.assertRaises((ValueError,RuntimeError)):w.qualify(*queries[0])
