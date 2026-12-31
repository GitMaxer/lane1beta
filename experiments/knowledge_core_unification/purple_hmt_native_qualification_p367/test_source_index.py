import unittest
import numpy as np
from ziwago.core import harmonic_microzones as h
from .source_index import SourceIndex
class Tests(unittest.TestCase):
 def test_exact_overlap_on_all_scores_and_ties(self):
  rng=np.random.default_rng(42);n=256;b=np.stack([[rng.choice(256,5,replace=False)for _ in range(8)]for _ in range(n)]).astype(np.uint8);ids=rng.permutation(n);table=h.NativeMicrozoneTable(tuple(ids),b,h.encode(b));index=SourceIndex.build(table)
  for q in b[::7]:
   ref=h.sparse_overlap(q,b).sum(-1);self.assertTrue(np.array_equal(ref,index.score(q)));self.assertTrue(np.array_equal(index.rank(ref,10),index.rank(index.score(q),10)))
 def test_identical_canonical_rows_remain_distinct_token_identity(self):
  b=np.tile(np.arange(5,dtype=np.uint8)[None,None,:],(4,8,1));table=h.NativeMicrozoneTable((40,9,12,1),b,h.encode(b));idx=SourceIndex.build(table);self.assertEqual(idx.ids[idx.rank(idx.score(b[0]),4)].tolist(),[1,9,12,40]);self.assertEqual(idx.score(b[0]).tolist(),[40]*4)
 def test_duplicate_identity_refused(self):
  b=np.tile(np.arange(5,dtype=np.uint8)[None,None,:],(2,8,1));table=h.NativeMicrozoneTable((1,1),b,h.encode(b));
  with self.assertRaisesRegex(ValueError,'unique'):SourceIndex.build(table)
if __name__=='__main__':unittest.main()
