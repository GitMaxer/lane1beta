import copy, unittest
from verify import verify_row, paired
def row():
 def cell(i,j,s):
  margins=[s[0]-s[1],s[0]-s[2]]
  return dict(read_stage=i,W_stage=j,scores=s,margins=margins,blocks=[s]+[[0]*4 for _ in range(4)],garden_rank=2,quiet_rank=1,argmax=5897)
 return dict(fresh=[True,True],argmax=[5897,5897],cross=[cell(0,0,[1,2,3,4]),cell(0,1,[2,4,6,8]),cell(1,0,[3,6,9,12]),cell(1,1,[6,12,18,24])],terms=[dict(W_only=-1,read_only=-2,interaction=-2,total=-5),dict(W_only=-2,read_only=-4,interaction=-4,total=-10)],history=[])
class TestVerifer(unittest.TestCase):
 def test_closure(self):self.assertTrue(verify_row(row()))
 def test_pair_zero(self):self.assertEqual(paired(row(),row())[0]['cross_delta'],[0]*4)
 def test_tampered_margin(self):
  r=row();r['cross'][1]['margins'][0]+=0.01
  with self.assertRaises(AssertionError):verify_row(r)
 def test_tampered_block(self):
  r=row();r['cross'][1]['blocks'][0][0]+=0.01
  with self.assertRaises(AssertionError):verify_row(r)
 def test_tampered_interaction(self):
  r=row();r['terms'][0]['interaction']+=0.01
  with self.assertRaises(AssertionError):verify_row(r)
 def test_non_event(self):
  self.assertFalse(verify_row({'fresh':[False,True]}))
  r=row();r['fresh'][0]=False
  with self.assertRaises(AssertionError):verify_row(r)
 def test_actual_diagonal_argmax(self):
  r=row();r['argmax'][0]=11376
  with self.assertRaises(AssertionError):verify_row(r)
if __name__=='__main__':unittest.main()
