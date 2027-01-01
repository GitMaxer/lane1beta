import unittest
import numpy as np
from ziwago.core import harmonic_microzones as h
from .source_index import SourceIndex
from .versioned_source_index import create,append,append_coalesced,fast_rank,LifecycleIndex
class Tests(unittest.TestCase):
 def test_no_mutable_backdoor_and_exact_atomic_append(self):
  rng=np.random.default_rng(42);b=np.stack([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(96)]).astype(np.uint8)
  def t(i,j):return h.NativeMicrozoneTable(tuple(range(i,j)),b[i:j],h.encode(b[i:j]))
  base=create('owner',2,t(0,64));pin=base.pin;new=append(base,t(64,96),owner='owner',epoch=2,expected_generation=0)
  assert base.pin==pin and base.count==64 and new.count==96 and new.generation==1 and new.compact().pin==new.pin
  with self.assertRaises(ValueError):base.parts[0].bins.setflags(write=True)
  for q in b[::3]:
   ref=h.sparse_overlap(q,b).sum(-1);self.assertTrue(np.array_equal(new.score(q),ref));self.assertTrue(np.array_equal(new.compact().score(q),ref));self.assertTrue(np.array_equal(new.rank(q,10)[0],new.compact().rank(q,10)[0]))
  with self.assertRaisesRegex(ValueError,'stale'):append(new,t(0,32),owner='owner',epoch=2,expected_generation=0)
  with self.assertRaisesRegex(ValueError,'foreign'):append(new,t(0,32),owner='other',epoch=2,expected_generation=1)
  with self.assertRaisesRegex(ValueError,'registered'):append(new,t(0,32),owner='owner',epoch=2,expected_generation=1)
 def test_epochs_cannot_be_relabelled(self):
  b=np.tile(np.arange(5,dtype=np.uint8)[None,None,:],(2,8,1));t=h.NativeMicrozoneTable((1,2),b,h.encode(b));s=create('o',5,t)
  with self.assertRaisesRegex(ValueError,'epoch'):append(s,h.NativeMicrozoneTable((3,4),b,h.encode(b)),owner='o',epoch=6,expected_generation=0)
 def test_overlay_coalesces_and_retains_logical_pin_of_chunked_history(self):
  rng=np.random.default_rng(42);b=np.stack([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(128)]).astype(np.uint8)
  def t(i,j):return h.NativeMicrozoneTable(tuple(range(i,j)),b[i:j],h.encode(b[i:j]))
  base=create('o',0,t(0,64));x=y=base
  for wave in range(8):
   t0=t(64+8*wave,72+8*wave);x=append(x,t0,owner='o',epoch=0,expected_generation=wave);y=append_coalesced(y,t0,owner='o',epoch=0,expected_generation=wave,max_overlay_ratio=.5)
   self.assertEqual(x.pin,y.pin);self.assertLessEqual(len(y.parts),2);self.assertTrue(np.array_equal(x.score(b[11]),y.score(b[11])))
 def test_fast_rank_all_ties_and_random_scores(self):
  rng=np.random.default_rng(9);ids=rng.permutation(16384)
  for scores in [np.zeros(len(ids)),rng.integers(0,41,len(ids)),rng.normal(size=len(ids))]:
   for k in (1,10,1024,len(ids)):
    ref=np.lexsort((ids,-scores))[:k];self.assertTrue(np.array_equal(ref,fast_rank(ids,scores,k)))
 def test_read_budget_compaction_never_changes_generation_or_scores(self):
  b=np.tile(np.arange(5,dtype=np.uint8)[None,None,:],(16,8,1));def_table=lambda i,j:h.NativeMicrozoneTable(tuple(range(i,j)),b[i:j],h.encode(b[i:j]));s=create('o',0,def_table(0,8));live=LifecycleIndex(s,read_budget=2,max_overlay_ratio=1.);live.append(def_table(8,16),owner='o',epoch=0,expected_generation=0);pin=live.snapshot.pin;ref=live.snapshot.score(b[0]);
  for _ in range(4):self.assertTrue(np.array_equal(ref,live.score(b[0])))
  self.assertEqual(live.compactions,1);self.assertEqual(live.snapshot.pin,pin);self.assertEqual(live.snapshot.generation,1)

class IssuedSnapshot(unittest.TestCase):
 def test_forged_reconstruction_and_public_owner_reassignment(self):
  from dataclasses import replace
  b=np.tile(np.arange(5,dtype=np.uint8)[None,None,:],(2,8,1))
  table=h.NativeMicrozoneTable((1,2),b,h.encode(b));s=create("owner",0,table)
  forged=replace(s,parts=s.parts)
  with self.assertRaisesRegex(ValueError,'unissued'):forged.score(b[0])
  with self.assertRaises(ValueError):append(forged,table,owner='owner',epoch=0,expected_generation=0)
  live=LifecycleIndex(s)
  with self.assertRaises(AttributeError):live.snapshot=forged
  self.assertEqual(live.score(b[0]).tolist(),[40,40])
 def test_fast_rank_extreme_integer_scores(self):
  ids=np.array([9,1,7],np.int64)
  for scores in [np.array([np.iinfo(np.int64).min,7,0],np.int64),np.array([0,2**64-1,4],np.uint64)]:
   self.assertEqual(fast_rank(ids,scores,3).tolist(),[1,2,0])

if __name__=='__main__':unittest.main()
