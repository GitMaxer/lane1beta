import unittest,numpy as np
from experiment_a10 import sanitize,split,calibrate,hybrid_cut,choice
class Tests(unittest.TestCase):
    def test_sanitize(self):
        x=sanitize(b'Subject: HEADER\n\nBody example a@b.com http://a.example/secret\n> QUOTED\n')
        self.assertNotIn('HEADER',x);self.assertNotIn('a@b.com',x);self.assertNotIn('http',x);self.assertNotIn('QUOTED',x)
    def test_split(self):
        y=np.repeat(np.arange(20),500);s=np.tile(np.r_[np.repeat('train',400),np.repeat('test',100)],20)
        tr,rt,va,te,old,rare,known,uv,ut=split(y,s,353);self.assertEqual(len(rt),12);self.assertEqual(len(tr),3600);self.assertTrue(set(uv).isdisjoint(ut));self.assertTrue(np.all(s[te]=='test'))
    def test_overlay(self):
        base=np.array([False,False,True,False,False]);p=np.array([2,2,2,2,2]);m=np.array([4.,4.,5.,1.,0.]);y=np.array([2,2,2,1,3]);cut,tp,fp,fa=hybrid_cut(base,m,p,y,[2],[1,2]);self.assertEqual(tp,2);self.assertEqual(fp,0);self.assertEqual(fa,0.)
if __name__=='__main__':unittest.main()
