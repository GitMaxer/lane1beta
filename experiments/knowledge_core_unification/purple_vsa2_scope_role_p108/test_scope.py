import unittest
import numpy as np
from .bpe import byte_codes
from .run import Names,features,stats

class ScopeTests(unittest.TestCase):
    def test_byte_map_and_candidate_inventory(self):
        self.assertEqual(len(byte_codes()),256)
        self.assertEqual(len(set(byte_codes().values())),256)
        class Codec:
            def encode(self,x):return tuple(map(ord,x.strip()))
        empty=Names();known=empty.acquire(Codec(),["A","B"])
        tok=(ord("A"),33,ord("B"))
        self.assertIsNone(empty.read(tok))
        self.assertEqual(len(known.read(tok)),2)
        self.assertIsNone(known.read(tok+(ord("A"),)))
        self.assertNotEqual(empty.digest,known.digest)
    def test_identity_removed_before_role_features(self):
        a,b=((0,1,"a"),(3,4,"b"))
        for model in ("hv","hash"):
            x=features((1,9,8,2),(a,b),64,123,model)
            y=features((11,9,8,22),(a,b),64,123,model)
            np.testing.assert_array_equal(x,y)
    def test_scope_and_margin_gate(self):
        x=np.array([[.9,.05,.05],[.6,.59,.0],[.9,.05,.05]])
        y=np.array([0,2,2])
        r=stats(x,y,.1,.4,np.array([1.,1.,.1]),.5)
        self.assertEqual(r["correct"],1)
        self.assertEqual(r["unknown_refused"],2)
        self.assertFalse(r["unknown_false_accept"])

if __name__=="__main__":unittest.main()
