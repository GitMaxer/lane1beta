import unittest,hashlib,base64
import numpy as np
import torch
from frozen_risk import FrozenMarginBank,window_probabilities
def evidence(sid,y,feature,i=0):
    a=np.asarray(feature,dtype=np.float32);raw=a.tobytes();lesson=f"wave1-{i}-{sid}"
    return dict(role="ONSET",lesson_id=lesson,target=y,feature=dict(shape=list(a.shape),dtype="float32",sha256=hashlib.sha256(raw).hexdigest(),b64=base64.b64encode(raw).decode())),dict(lesson_id=lesson,pair_id=str(i),actual=[dict(loss_status="scored",pair_id=str(i),target_position=0,prefix_ids=[],target_token_id=y)])
class Tests(unittest.TestCase):
    def test_exact_current_margin_read_and_no_weight_mutation(self):
        b=FrozenMarginBank(width=2);b.observe(*evidence("a",1,[1,0]));b.observe(*evidence("b",2,[0,1],1));b.seal()
        W=torch.tensor([[3.,0.,1.],[2.,1.,0.]]);before=W.clone()
        r=b.risk(W,[1,2,50256],["a","b","absent"])
        self.assertEqual(r["a"]["margin"],2.);self.assertEqual(r["b"]["margin"],-1.);self.assertGreater(r["b"]["risk"],r["a"]["risk"])
        self.assertNotIn("absent",r);self.assertTrue(torch.equal(before,W));self.assertEqual(b.feature_bytes,16)
    def test_no_postseal_observe(self):
        b=FrozenMarginBank(2);b.seal()
        with self.assertRaises(ValueError):b.observe(*evidence("a",1,[1,0]))
    def test_invalid_source_credit(self):
        b=FrozenMarginBank(2);g,p=evidence("a",1,[1,0]);p["actual"][0]["target_token_id"]=2
        with self.assertRaises(ValueError):b.observe(g,p)
    def test_window_risk_keeps_native_support(self):
        p=[.25,.25,.25,.25];w=[["a","b"],["b","c"],["c","d"],["d","a"]];r={"a":{"risk":10.},"b":{"risk":1.},"d":{"risk":99.}}
        out=window_probabilities(p,w,r,["a","b"])
        self.assertGreater(out[0],out[1]);self.assertGreater(out[0],out[3]);self.assertGreater(min(out),0.)
        np.testing.assert_allclose(window_probabilities(p,w,r,[]),p)
        self.assertAlmostEqual(sum(out),1.)
        with self.assertRaises(ValueError):window_probabilities(p,w,r,["a"],mixture=1.)
if __name__=="__main__":unittest.main()
