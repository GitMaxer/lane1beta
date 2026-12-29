import unittest,copy
from summary import validate_score,pair,G,Q,P,EOS
def row(t,m,short):
 return dict(track=[G,Q,P,EOS],scores=[m,0.,-.5,-.6],top2=[[G,m],[Q,0.]],argmax=G,target=t,target_score=m if short else 0.,rival=Q if short else G,rival_score=0. if short else m,margin=m if short else -m,rank=1 if (m>=0)==short else 2,pos=0,prefix=[],fresh=True)
class SummaryTests(unittest.TestCase):
 def test_pair_decomposition(self):
  p=pair(row(G,.2,True),row(Q,-.3,False))
  self.assertAlmostEqual(p['D'],.5);self.assertAlmostEqual(p['B'],-.05);self.assertAlmostEqual(p['clearance'],.2)
 def test_tamper_rank(self):
  r=row(G,.2,True);r['rank']=2
  with self.assertRaises(AssertionError):validate_score(r)
 def test_tamper_margin(self):
  r=row(G,.2,True);r['margin']+=.01
  with self.assertRaises(AssertionError):validate_score(r)
 def test_tamper_prefix(self):
  a,b=row(G,.2,True),row(Q,-.3,False);b['prefix']=[1]
  with self.assertRaises(AssertionError):pair(a,b)
if __name__=='__main__':unittest.main()
