import copy,unittest
from audit_v14_stock import *
class Tests(unittest.TestCase):
 def setUp(self):
  self.a=dict(actual={'answer':[1]},ranks=[{'score':1}],receipts=[{'tick':1}],events=[dict(stage='stimulus_vector',caller=['compute_clause_attractor_poles',1],vector={'sha256':'x'}),dict(stage='physical',tick=1)])
  self.b=copy.deepcopy(self.a);self.b['events'][0]['caller']=['vec',2]
 def test_chronology_only(self):
  raw=dict(raw_exact=False,normalized_exact=True,caller_only_differences=[dict(event=0,stock_caller=self.a['events'][0]['caller'],monitor_caller=self.b['events'][0]['caller'])],raw_bare_sha=signature(self.a),raw_monitor_sha=signature(self.b),normalized_sha=signature(self.b,True))
  self.assertEqual(parity(self.a,self.b,{'kind':'chronology'},'v14_observe',raw),raw)
  with self.assertRaises(RuntimeError):parity(self.a,self.b,{'kind':'v7'},'v14_observe',raw)
  with self.assertRaises(RuntimeError):parity(self.a,self.b,{'kind':'chronology'},'v14_default',raw)
 def test_other_field_never_waived(self):
  self.b['events'][0]['vector']['sha256']='y'
  with self.assertRaises(RuntimeError):parity(self.a,self.b,{'kind':'chronology'},'v14_observe',{})
 def test_ledger_tamper(self):
  a=dict(stage='owner_end',index=0,previous='0'*64,fixture=False);a['receipt_sha']=sha(canon(a));ledger_row(a);a['fixture']=True
  with self.assertRaises(RuntimeError):ledger_row(a)
 def test_actual_tensor_corruption(self):
  b=np.asarray([1.,2.],dtype='<f4').tobytes();r=dict(b64=base64.b64encode(b).decode(),dtype='float32',shape=[2],sha256=sha(b));self.assertEqual(tensor(r),b)
  r['shape']=[4]
  with self.assertRaises(RuntimeError):tensor(r)
 def test_typed_vocabulary_digest(self):
  self.assertEqual(native_sha(list(range(50257))),'fb4797e1d0df6c4abe57194b37b89d779c1e13427a43a9679786dd7da403a47d')
if __name__=='__main__':unittest.main()
