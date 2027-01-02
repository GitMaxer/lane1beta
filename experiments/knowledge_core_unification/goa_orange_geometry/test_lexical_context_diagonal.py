import unittest
import numpy as np
from .lexical_context_diagonal import *

class TestLexicalContextDiagonal(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);g=np.repeat([4,8,20,23,28],16)
        x=r.normal(size=(len(g),DIM))*.05
        for i,k in enumerate(np.unique(g)):x[g==k,i]+=1
        x/=np.linalg.norm(x,axis=1,keepdims=True)
        y=x+r.normal(size=x.shape)*.1
        y/=np.linalg.norm(y,axis=1,keepdims=True)
        self.x=x;self.y=y;self.g=g;self.stats=fit_stats(x,y,g);self.book,self.err=make_book(self.stats,True)
        self.q=x[::5];self.delta=(self.q[:,None]-y[:8][None])**2
    def test_book_bytes_and_quantization(self):
        book=self.book;self.assertEqual(book.nbytes,2354)
        self.assertEqual(retained_bytes(book,'hard'),2379)
        self.assertLess(retained_bytes(book,'static_pool'),retained_bytes(book,'hard'))
        exact,_=make_book(self.stats,False);self.assertEqual(exact.nbytes,11274)
        v,c=book.decode();self.assertTrue(np.all(v>0))
        self.assertGreater(self.err['centroid_min_cos'],.999)
        self.assertEqual(c.shape,(5,DIM))
    def test_source_gate_structure(self):
        _,c=self.book.decode()
        for mode,count in [('hard',1),('top2',2),('soft',5)]:
            w=gate(self.q,c,mode,.2);np.testing.assert_allclose(w.sum(1),1)
            self.assertTrue(np.all(np.sum(w>0,axis=1)==count))
        # Query-only gate, no candidate or held label parameter.
        np.testing.assert_array_equal(gate(self.q,c,'hard'),gate(self.q,c,'hard'))
    def test_positive_local_and_static_scores(self):
        for mode in ('global','hard','top2','soft','wrong_hard','wrong_top2','static_pool','static_best','static_min'):
            w,g=weights(self.book,self.q,mode,.1,.5,.2,1);s=score_delta(self.delta,w,mode)
            self.assertTrue(np.all(w>0));self.assertTrue(np.all(s<=0));self.assertEqual(s.shape,self.delta.shape[:2])
    def test_revision_exact_protected(self):
        orig=self.book;v,_=orig.decode();u=orig.revise(4,v[0]*2)
        np.testing.assert_array_equal(orig.local[1:],u.local[1:])
        np.testing.assert_array_equal(orig.base,u.base)
        np.testing.assert_array_equal(orig.centroids,u.centroids)
        for mode in ('hard','top2','soft'):
            w,g=weights(orig,self.q,mode,.1,.5,.2);w2,g2=weights(u,self.q,mode,.1,.5,.2)
            np.testing.assert_array_equal(g,g2);protected=g[:,0]==0
            s=score_delta(self.delta,w,mode);s2=score_delta(self.delta,w2,mode)
            np.testing.assert_array_equal(s[protected],s2[protected])
            if mode!='soft':self.assertTrue(protected.any())
            else:self.assertFalse(protected.any())
    def test_balanced_shared_pooling(self):
        sub=np.tile(np.repeat([0,1],8),5)
        st=fit_stats(self.x,self.y,self.g,sub)
        k=(self.g==4)&(sub==0)
        q=fit_stats(np.r_[self.x,self.x[k]],np.r_[self.y,self.y[k]],np.r_[self.g,self.g[k]],np.r_[sub,sub[k]])
        np.testing.assert_allclose(st[0],q[0],atol=1e-15)
        np.testing.assert_allclose(st[1],q[1],atol=1e-15)
    def test_quantized_exact_gate(self):
        exact,_=make_book(self.stats,False)
        w,g=weights(self.book,self.q,'hard',.1,.5,.2);v,h=weights(exact,self.q,'hard',.1,.5,.2)
        self.assertTrue(np.all(np.argmax(g,axis=1)==np.argmax(h,axis=1)))
        self.assertLess(float(np.max(abs(w-v))),.1)
    def test_invalid(self):
        with self.assertRaises(ValueError):self.book.revise(99,np.ones(DIM))
        with self.assertRaises(ValueError):weights(self.book,self.q,'hard',0.)
        with self.assertRaises(ValueError):fit_stats(self.x,self.y[:-1],self.g)
