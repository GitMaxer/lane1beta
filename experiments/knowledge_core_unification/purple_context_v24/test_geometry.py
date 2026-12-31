import unittest, numpy as np
from geometry import measure
class Tests(unittest.TestCase):
 def fixture(self):
  out=[]
  for i in range(40):
   j=i%4;x=np.eye(4)[j]
   out.append(dict(key=str(i),split="train"if i<24 else "held_wrapper"if i<36 else "held_inverse_combo",role="giver",identity=str(i%4),context=str(i%2),labels=[1,2,3,4],target=j+1,read=x.tolist(),eventful=True,winner=j+1,four=x.tolist()))
  return out
 def test_perfect_separable(self):
  q=measure(self.fixture())
  self.assertEqual(q["train_rank"],4)
  self.assertTrue(all(x["held_correct"]==16 for x in q["results"].values()))
 def test_actual_silence_counted(self):
  a=self.fixture();a[-1]["eventful"]=False
  q=measure(a);self.assertEqual(q["held_eventful"],15);self.assertEqual(q["held_total"],16)
 def test_held_label_not_fitted(self):
  a=self.fixture();a[-1]["target"]=1
  q=measure(a)
  self.assertEqual(q["results"]["ridge_0.001"]["held_correct"],15)
if __name__=="__main__":unittest.main()
