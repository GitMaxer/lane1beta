import unittest
import numpy as np
from scoped_charts import ScopedCharts,check_rows,disjoint
from benchmark import world,N,NEW,C,K
class Test(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  p,s=world(1,'shared');cls.p=p;cls.s=s;cls.old=ScopedCharts.fit(N,C,K,p[:N],*sum(([x,y]for x,y in s['old'][:3]),[]),1)
 def test_old_frozen_and_expansion(self):
  S=self.old;d=S.base_digest();self.assertEqual(S.predict((N,0,0))['status'],'UNKNOWN');parts=[]
  for x,y in self.s['new'][:3]:m=x[:,0]==N;parts.extend((x[m],y[m]))
  R=S.extend(N,int(self.p[N]),*parts);self.assertEqual(R.base_digest(),d);self.assertIs(R.shared,S.shared);self.assertEqual(S.extensions,());self.assertEqual(R.predict((1,1,1)),S.predict((1,1,1)))
  with self.assertRaises(ValueError):R.extend(N,int(self.p[N]),*parts)
  with self.assertRaises(ValueError):R.shared.U.setflags(write=True)
 def test_no_evidence_and_foreign(self):
  x=np.empty((0,3),int);y=np.empty(0);R=self.old.extend(N,int(self.p[N]),x,y,x,y,x,y);self.assertEqual(R.predict((N,0,0))['status'],'UNKNOWN')
  with self.assertRaises(ValueError):self.old.extend(N,99,x,y,x,y,x,y)
  with self.assertRaises(ValueError):self.old.extend(N,int(self.p[N]),np.array([[0,0,0]]),np.array([1.]),x,y,x,y)
 def test_invalid(self):
  x=np.array([[0,0,0]])
  with self.assertRaises(ValueError):check_rows(x.astype(float),[1.],2,2,2)
  with self.assertRaises(ValueError):check_rows(x,[float('nan')],2,2,2)
  with self.assertRaises(ValueError):disjoint(x,x)
  with self.assertRaises(ValueError):self.old.predict((True,0,0))
  with self.assertRaises(ValueError):self.old.raw((-1,0,0),'shared')
  with self.assertRaises(ValueError):check_rows(x,[1e7],2,2,2)
if __name__=='__main__':unittest.main()
