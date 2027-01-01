import gc,unittest,weakref
from ..hkb.body import KnowledgeBody,_receipt
from ..purple_hkb_deep_law_jan01.histories import World,SCHEMA
from ..purple_hkb_training_enrollment_jan01.bench_consolidation import make,member
from ..purple_hkb_training_enrollment_jan01.consolidation import Guard
from ..purple_hkb_public_interface_jan01.interface import Revoke
from .enrolled import GuardLease

class Lease(unittest.TestCase):
 def fixture(self):
  w=World(288077);ss=w.held[:12];o=KnowledgeBody('independent-guard-lease',sorted({i for s in ss for i in s.ids}),SCHEMA,deep_limit=4096);w.install(o,ss,(0,1,2),'independent-guard');obs=make(o,288077,'flat');g=Guard.make(obs,tuple(sorted(map(member,ss))),17);return o,obs,g
 def test_actual_guard_source_revision_and_weak_ownership(self):
  o,obs,g=self.fixture();l=GuardLease.issue(g);self.assertTrue(l.current());self.assertIsInstance(l.observer_ref,weakref.ReferenceType);self.assertNotIn('atlas',l.__slots__);self.assertNotIn('body',l.__slots__)
  s=next(iter(o._active.values()))[0];obs.write((Revoke(_receipt(s)),));self.assertFalse(l.current())
  # The guard is externally owned; no previous full source/observer graph is
  # retained by the lease after dropping the last explicit reference.
  ref=weakref.ref(obs);del g,obs;gc.collect();self.assertIsNone(ref());self.assertFalse(l.current())
if __name__=='__main__':unittest.main()
