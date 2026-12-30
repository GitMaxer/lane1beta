import unittest,base64,hashlib,numpy as np
from audit_width import tensor,rate_profile,require,BLOCKS,verify_rank

def receipt(a):
 b=a.tobytes();return dict(b64=base64.b64encode(b).decode(),dtype=str(a.dtype),shape=list(a.shape),sha256=hashlib.sha256(b).hexdigest())
class Test(unittest.TestCase):
 def test_valid(self):np.testing.assert_equal(tensor(receipt(np.array([1.,2.],np.float32)),'float32',(2,)),[1,2])
 def test_tamper(self):
  r=receipt(np.array([1.],np.float32));r['sha256']='x'*64
  with self.assertRaises(ValueError):tensor(r)
 def test_bool_shape(self):
  r=receipt(np.array([1.],np.float32));r['shape']=[True]
  with self.assertRaises(ValueError):tensor(r)
 def test_final_source_gate(self):
  a={'mesh':receipt(np.ones((1,256),np.float32)),'final':receipt(np.full((1,256),-2,np.int64))};b={'mesh':receipt(np.ones((1,256),np.float32)),'final':receipt(np.zeros((1,256),np.int64))};np.testing.assert_equal(rate_profile([a,b],256),[0,0,.25,.25])
 def test_block_partition(self):self.assertEqual(sum(j-i for i,j in BLOCKS.values()),516);self.assertEqual(BLOCKS['binding'],(128,384))
 def test_wrong_score_winner(self):
  a=np.zeros(50257,dtype='<f4');a[5]=1;b=a.tobytes();r=dict(eventful=True,score_f32_b64=base64.b64encode(b).decode(),score_f32_sha256=hashlib.sha256(b).hexdigest(),winner=4)
  with self.assertRaises(ValueError):verify_rank(r)
if __name__=='__main__':unittest.main()
