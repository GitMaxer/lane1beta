import unittest
from .strict import issue,StrictSession
from .complete import CompleteSeal
from .test_complete import fixture,substitute
from ..hkb.body import _id
from ..hkb.bound_world import HOME,record
from ..hkb.sealed_read import SealedMemory

class Tests(unittest.TestCase):
 def setUp(self):self.w,self.m,self.q=fixture(18553)
 def test_partial_atlas_index_can_hide_real_duplicate(self):
  owner=self.w.body;key=('event',_id('lab','dup'));index=owner._atlas._index
  index[key]=index[key][:1]
  forged=substitute(self.m,(*HOME,'sense','agent','duplicate','patient'),True)
  # Historical posting-only issuance accepts this self-consistent omission.
  self.assertTrue(CompleteSeal.issue(forged,owner).current())
  with self.assertRaisesRegex(ValueError,'incomplete Atlas event witness inventory'):
   issue(forged,owner)
  with self.assertRaisesRegex(ValueError,'incomplete Atlas event witness inventory'):
   StrictSession(SealedMemory(forged),owner)
 def test_no_hidden_candidate_and_readonly(self):
  owner=self.w.body;before=owner._atlas.epoch;source=tuple(owner._journal)
  issued,metrics=issue(self.m,owner);s=StrictSession(SealedMemory(self.m),owner)
  self.assertEqual(s.query(self.q,top_k=1).status,'ambiguous')
  self.assertEqual(metrics['source_rows'],26);self.assertEqual(s.metrics,metrics)
  self.assertEqual(owner._atlas.epoch,before);self.assertEqual(tuple(owner._journal),source)
  self.assertTrue(issued.current())
 def test_retired_after_new_source(self):
  owner=self.w.body;s=StrictSession(SealedMemory(self.m),owner)
  record(owner,'obs-held-1','held-1',self.w.states['held-2'],revision=1)
  self.assertFalse(s.current())
  with self.assertRaises(ValueError):s.query(self.q)
  self.assertTrue(StrictSession(SealedMemory(self.m.refresh()),owner).current())
