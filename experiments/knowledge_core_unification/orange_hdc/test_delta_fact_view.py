import unittest,dataclasses
from benchmark_prepared_fact_view import actual,synthetic
from benchmark_delta_fact_view import events,compare
from delta_fact_view import DeltaFactView
class DeltaFact(unittest.TestCase):
 def test_actual_lifecycle_and_exact_all_queries(self):
    for fixture in (actual(),synthetic(64,16201)):
     q,f,queries=fixture;a=DeltaFactView(f,q);b=DeltaFactView(f,q,incremental=False);root_source=f.sources.epoch;root_fact=f.epoch;root_query=q.epoch
     for op,v in events(f,queries):
        self.assertEqual(a.apply(op,v),b.apply(op,v));compare(a,b,queries)
     self.assertEqual((root_source,root_fact,root_query),(f.sources.epoch,f.epoch,q.epoch))
 def test_rollback_unknown_duplicate_and_same_epoch_tamper(self):
    q,f,queries=actual();a=DeltaFactView(f,q);old=a.snapshot;r=next(iter(f.sources._occ.values()));value=dataclasses.replace(r,occurrence_id='fresh-conflicting-row',role='receiver')
    with self.assertRaises(RuntimeError):a.apply('fact_add',value,fault=True)
    self.assertIs(a.snapshot,old);old.check()
    for op,v in [('fact_revoke','not-present'),('fact_add',r),('not-supported',r)]:
     with self.assertRaises((ValueError,RuntimeError)):a.apply(op,v)
     self.assertIs(a.snapshot,old);old.check()
    old.facts.sources._occ[r.occurrence_id]=dataclasses.replace(r)
    with self.assertRaises((ValueError,RuntimeError)):a.apply('fact_add',value)
    self.assertIs(a.snapshot,old)
