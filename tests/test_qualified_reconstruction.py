import unittest
import numpy as np
from ziwago.scco.qualified_reconstruction import ObservedEpisode,ExternalRepeat,ExternalCalibration
from ziwago.scco.context_recovery import OriginTrace

class QualifiedTests(unittest.TestCase):
    def pair(self,k,stream='a',gen=0,masked=False):
        x=np.zeros((48,8),np.uint8);x[3,0]=1;x[24,1]=1;q=np.zeros((12,8),np.uint8);q[3,[0,2]]=1
        if masked:x[3,0]=0
        t=ObservedEpisode.seal(stream,gen,k,k*100,x,np.full(8,-1,np.int64),((0,12),(24,36)))
        return t,ExternalRepeat.seal(t,0,t.end+1,q)
    def fitted(self):
        c=ExternalCalibration('a',0,8,max_pairs=4,threshold=.5)
        for k in range(4):c.observe(*self.pair(k))
        return c
    def test_roundtrip_sparse_and_dense(self):
        for x in (np.eye(8,dtype=np.uint8),np.ones((8,8),np.uint8)):
            t=ObservedEpisode.seal('a',0,0,10,x,np.full(8,-1,np.int64),((0,8),));np.testing.assert_array_equal(t.events(),x);self.assertLessEqual(len(t.payload),x.nbytes)
            a=t.events();a[:]=0;np.testing.assert_array_equal(t.events(),x)
    def test_qualified_not_self_confirmation(self):
        c=self.fitted();m=c.freeze();t,r=self.pair(4,masked=True);h=m.reconstruct(t,r);self.assertEqual((h.proposed,h.admitted),(2,1));self.assertTrue(h.admitted_mask[3,0]);self.assertFalse(h.admitted_mask[3,2]);self.assertEqual(h.age[2,0],1)
        before=c.freeze()
        for _ in range(10):
            m.reconstruct(t,r)
            with self.assertRaises(ValueError):c.observe(t,h)
        self.assertEqual(before,c.freeze());self.assertEqual(t.events().sum(),1)
        with self.assertRaises(ValueError):h.age.setflags(write=True)
    def test_duplicate_budget(self):
        c=ExternalCalibration('a',0,8,max_pairs=1);p=self.pair(0);c.observe(*p);m=c.freeze()
        for pair in (p,self.pair(1)):
            with self.assertRaises(ValueError):c.observe(*pair)
        self.assertEqual(m,c.freeze())
    def test_namespace_and_future(self):
        m=self.fitted().freeze()
        for pair in (self.pair(3),self.pair(4,'b'),self.pair(4,gen=1)):
            with self.assertRaises(ValueError):m.reconstruct(*pair)
    def test_no_support(self):
        m=ExternalCalibration('a',0,8).freeze();t,r=self.pair(1,masked=True);h=m.reconstruct(t,r);self.assertEqual(h.admitted,0);np.testing.assert_array_equal(h.age,t.original())
    def test_oracle(self):
        m=self.fitted().freeze();t,r=self.pair(4,masked=True);h=m.reconstruct(t,r);x=t.events();x[:12]|=h.admitted_mask
        ref=OriginTrace.seal(t.episode,t.start,x,np.frombuffer(t.prior,dtype=np.int64),t.segments);np.testing.assert_array_equal(h.age,ref.original())
