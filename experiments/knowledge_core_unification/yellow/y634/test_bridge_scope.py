import unittest,copy
from hashlib import sha256
from experiments.knowledge_core_unification.yellow.y634.bridge_scope import h,provenance,verify_preimage
class Scope(unittest.TestCase):
 def test_no_live_replacement(self):
  ar=dict(native_sha='old',source_pin='source',generation='g',values='000102');br={**ar,'native_sha':'new'};p=['owner','generation','chart',['entry'],[['factor1','factor2']],[[sha256(bytes.fromhex(br['values'])).hexdigest(),provenance(br,'oldchart'),'detached_observed_numeric']]];q=copy.deepcopy(p);q[5][0][1]=provenance(ar,'oldchart');a=copy.deepcopy(p);r=verify_preimage(p,ar,br,'oldchart',h(q),h(p));self.assertEqual(a,p);self.assertFalse(r['live_bridge_replacement']);self.assertFalse(r['physical_authority'])
  with self.assertRaises(ValueError):verify_preimage(p,ar,br,'oldchart','wrong',h(p))
  bad=copy.deepcopy(p);bad[4][0][0]='changed'
  with self.assertRaises(ValueError):verify_preimage(bad,ar,br,'oldchart',h(q),h(bad))
if __name__=='__main__':unittest.main()
