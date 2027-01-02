import unittest
import numpy as np
from .progressive_model_precision import *
class TestProgressive(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);self.t=np.r_[r.normal(size=D*D),r.random(D)];self.x=r.normal(size=D);self.y=r.normal(size=(17,D))
    def test_roundtrip(self):
        self.assertTrue(np.array_equal(unpack4(pack4(np.arange(16))),np.arange(16)))
        for layout in ('block','column'):
            p=encode(self.t,layout)
            for k in (8,12,16):
                a,r=p.decode(np.full(D+1,k));delta=np.vstack(((a[:-D]-self.t[:-D]).reshape(D,D).T,a[-D:]-self.t[-D:]))
                self.assertTrue(np.all(abs(delta)<=r[:,None]+1e-14))
            a,r=p.decode(np.full(D+1,16));b,s,n=direct(self.t,layout,16);self.assertTrue(np.array_equal(a,b))
            self.assertEqual(p.bytes,n)
    def test_progressive(self):
        W=self.t[:-D].reshape(D,D);E=(-2*self.x@W@self.y.T+self.y**2@self.t[-D:])/D
        for layout in ('block','column'):
            p=encode(self.t,layout)
            for policy in ('global','selective1','selective3','selective6','scale3'):
                for k in (1,3):
                    s,o,ok,lb,rd,rounds,tiers,trace=progressive(self.x,self.y,p,k,policy)
                    self.assertLessEqual(rd,p.bytes);self.assertLessEqual(lb,np.min(E[np.setdiff1d(np.arange(len(E)),o)])-np.max(E[o]))
                    if ok:self.assertTrue(np.array_equal(np.sort(o),np.sort(np.argsort(E)[:k])))
                    for i in range(len(trace)-1):self.assertTrue(np.all(trace[i][0]<=trace[i+1][0]))
    def test_ties(self):
        p=encode(np.zeros_like(self.t),'block')
        for k in (1,3):
            s,o,ok,lb,rd,rounds,tiers,trace=progressive(self.x,self.y,p,k,'selective1')
            self.assertFalse(ok);self.assertEqual(rd,p.bytes);self.assertEqual(rounds,27)
    def test_extreme(self):
        for power in (-200,-50,-15,-5,0,3,5):
            t=self.t*10.**min(power,5);x=self.x*10.**power;y=self.y*10.**power
            p=encode(t,'column');E=(-2*x@t[:-D].reshape(D,D)@y.T+y**2@t[-D:])/D
            s,o,ok,lb,*_=progressive(x,y,p,3,'selective3')
            self.assertLessEqual(lb,np.min(E[np.setdiff1d(np.arange(len(E)),o)])-np.max(E[o]))
    def test_ownership(self):
        p=encode(self.t,'block')
        with self.assertRaises(ValueError):p.middle[0,0]=0
        with self.assertRaises(ValueError):p.scales[0]=0
    def test_direct(self):
        for bits in (12,16):
            a,r,n=direct(self.t,'column',bits);s,o,ok,lb,_=gap(self.x,self.y,a,r,max(abs(self.t)),3)
            E=(-2*self.x@self.t[:-D].reshape(D,D)@self.y.T+self.y**2@self.t[-D:])/D
            self.assertLessEqual(lb,np.min(E[np.setdiff1d(np.arange(len(E)),o)])-np.max(E[o]))
    def test_exact_payload_accounting(self):
        for layout,scale in (('block',16),('column',104)):
            p=encode(self.t,layout);self.assertEqual(p.bytes,312+scale+9);self.assertEqual(p.base_bytes,156+scale+9)
            t=np.full(D+1,8);t[0]=12;t[1]=16
            self.assertEqual(p.read_bytes(t),p.base_bytes+18)
            for k in (8,12,16):self.assertEqual(p.read_bytes(np.full(D+1,k)),156+78*((k-8)//4)+scale+9)
    def test_invalid(self):
        p=encode(self.t,'block')
        with self.assertRaises(ValueError):p.decode(np.full(D+1,10))
        with self.assertRaises(ValueError):gap(self.x*1e8,self.y,self.t,np.zeros(D+1),max(abs(self.t)),1)
        with self.assertRaises(ValueError):pack4([1,17])
