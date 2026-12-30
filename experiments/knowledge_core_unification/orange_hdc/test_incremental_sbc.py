import os,unittest,numpy as np
from incremental_sbc import incremental_peel
from priority_peeling import priority_peel
from sparse_block_bundle import SparseBlockBundle
from benchmark_shard import make_key
@unittest.skipUnless(os.environ.get('ORANGE_SBC_BINARY'),'compile explicit native binary')
class IncrementalTests(unittest.TestCase):
 def test_exact_shadow(self):
  for block,width in((8,32),(16,64),(9,17)):
   s=SparseBlockBundle(42,block,width,32,shards=2)
   for i in range(143):s.insert(make_key(i),0,i%32)
   s.replace(make_key(2),0,2,1,7);s.retract(make_key(5),0,5,1)
   s.bundles[0]=s.bundles[0].astype(np.int32)-2
   for mode in('all','priority'):
    a=priority_peel(s,mode);b=incremental_peel(s,mode,os.environ['ORANGE_SBC_BINARY'],shadow=True)
    for key in ('epoch','verified','unresolved','proof_tests','reports'):self.assertEqual(a[key],b[key])
if __name__=='__main__':unittest.main()
