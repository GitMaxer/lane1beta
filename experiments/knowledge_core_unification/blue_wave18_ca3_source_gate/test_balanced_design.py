import unittest,collections
from .balanced_design import partition
def source(sign):
 return dict(source_rows=[dict(cue={'a':i,'b':j},posterior=[float(k==(i+sign*j)%3)for k in range(3)],observed_held_label=99)for i in range(3)for j in range(3)])
class TestBalanced(unittest.TestCase):
 def test_both_laws(self):
  for sign in (-1,1):
   h=partition(source(sign),56);self.assertEqual({i for i,j in h},{0,1,2});self.assertEqual({j for i,j in h},{0,1,2});self.assertEqual({(i+sign*j)%3 for i,j in h},{0,1,2})
 def test_hidden_label_not_used(self):
  x=source(-1);h=partition(x,21)
  for r in x['source_rows']:r['observed_held_label']=-100
  self.assertEqual(h,partition(x,21))
 def test_unqualified(self):
  x=source(1);x['source_rows'][0]['posterior']=[1/3]*3
  self.assertRaises(RuntimeError,partition,x,1)
if __name__=='__main__':unittest.main()
