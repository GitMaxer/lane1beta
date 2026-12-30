import hashlib,inspect,textwrap,unittest,torch
from ziwago.organism.flat import ZiwagoPureSynapticDialogueOrganismV14 as Flat
from native_weight_adapter import NativeWeightPlan,compile_native_weighted,stock_weights
class Core:
 def __init__(self):self.calls=[];self.vecs={1:torch.nn.functional.one_hot(torch.tensor(0),64).float(),2:torch.nn.functional.one_hot(torch.tensor(1),64).float(),3:torch.nn.functional.one_hot(torch.tensor(2),64).float()}
 def decode_token(self,t):return {1:' mass',2:' 7',3:' ref'}[t]
 def get_vec64(self,t):return self.vecs[t].clone()
 def _transmit_temporal_vector(self,x):self.calls.append(x.clone());return x
class Tests(unittest.TestCase):
 def test_exact_stock_and_one_temporal_call(self):
  fn=Flat.compute_stimulus_vec64;pin=hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).encode()).hexdigest();c=Core();ids=[1,2,3];w=stock_weights(c,ids);p=NativeWeightPlan(ids,w,w,'a'*64);cl,receipt=compile_native_weighted(fn,p,pin);y=cl(c,ids);self.assertEqual(len(c.calls),1);self.assertTrue(p.consumed());z=fn(Core(),ids);self.assertTrue(torch.equal(y,z))
 def test_positive_dose_changes_only_weights(self):
  fn=Flat.compute_stimulus_vec64;pin=hashlib.sha256(textwrap.dedent(inspect.getsource(fn)).encode()).hexdigest();c=Core();ids=[1,2,3];w=stock_weights(c,ids);v=[w[0]-.2,w[1]+.2,w[2]];p=NativeWeightPlan(ids,w,v,'b'*64);cl,_=compile_native_weighted(fn,p,pin);y=cl(c,ids);self.assertEqual(len(c.calls),1);self.assertTrue(p.consumed());self.assertGreater(float(y[1]),float(fn(Core(),ids)[1]));self.assertAlmostEqual(float(y.norm()),1.,places=6)
 def test_bad_evidence_dose_and_order(self):
  self.assertRaises(RuntimeError,NativeWeightPlan,[1],[1.],[2.],'a'*64);p=NativeWeightPlan([1,2],[1.,1.],[1.,1.],'a'*64);self.assertRaises(RuntimeError,p.choose,0,2,1.);self.assertRaises(RuntimeError,compile_native_weighted,Flat.compute_stimulus_vec64,p,'c'*64)
if __name__=='__main__':unittest.main(verbosity=2)
