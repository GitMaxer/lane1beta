import struct,unittest
from fractions import Fraction as F
import numpy as np
from .adaptive_simplex_partition import (ROOT,Codebook,Envelope,PreparedBounds,area2,split,contains,ball_extrema,fit_codebook,encode,decode,normalized_point,triangle_cells,bary)


class AdaptiveSimplexTest(unittest.TestCase):
    def test_exact_split_area_and_boundary(self):
        for d in range(8):
            from .adaptive_simplex_partition import DIRECTIONS,dot2
            n=DIRECTIONS[d];vals=[dot2(p,n)for p in ROOT];t=(min(vals)+max(vals))/2
            a,b=split(ROOT,d,t);self.assertEqual(area2(a)+area2(b),area2(ROOT))
            common=set(a)&set(b)
            self.assertTrue(common);self.assertTrue(all(contains(a,p)and contains(b,p)for p in common))
        with self.assertRaises(ValueError):split(ROOT,0,F(0))

    def test_fraction_ball_projection_edge_and_vertex(self):
        a,b=split(ROOT,0,F(1,2))
        lo,hi=ball_extrema(a,(F(1),F(0),F(0)))
        self.assertEqual(lo,F(3,8));self.assertEqual(hi,F(2))
        p=(F(1,4),F(1,4),F(1,2))
        lo,hi=ball_extrema(a,p);self.assertEqual(lo,0);self.assertGreater(hi,0)
        self.assertTrue(contains(a,p[:2]))

    def test_adaptive_exact_encoding_and_stale_refusal(self):
        rng=np.random.default_rng(42);p=rng.dirichlet([.5,2,4],size=(120,2));book=fit_codebook(p,3)
        self.assertEqual(book.nbytes,2+2*7*3)
        for row in p[:12]:
            for bits in (0,1,6,12,24):
                e=encode(row,[bits,bits],book);cells=decode(e,book)
                self.assertEqual(e.logical_bits,bits*2)
                for q,v in zip(row,cells):self.assertTrue(contains(v,normalized_point(q)))
        bad=fit_codebook(p,1)
        with self.assertRaises(ValueError):decode(e,bad)
        with self.assertRaises(ValueError):Codebook(1,1,struct.pack('<Bh',0,0))
        with self.assertRaises(ValueError):Codebook(1,1,struct.pack('<Bh',255,1))
        with self.assertRaises(ValueError):encode([[np.nan]*3,[1.,0.,0.]],[1,1],book)
        near=np.array([[.3,.3,.4+5e-11],[.5,.2,.3]])
        cell=decode(encode(near,[10,10],book),book)
        self.assertTrue(contains(cell[0],normalized_point(near[0])))

    def test_exact_bound_contains_near_simplex_and_triangle(self):
        rng=np.random.default_rng(17);p=rng.dirichlet([1,1,1],size=(20,2));book=fit_codebook(p,2)
        A=np.array([[1.,-2.,.5,.7],[-.2,.3,1.,2.]])
        basis=np.array([[1.,0.],[0.,1.],[0.,0.]])
        center=rng.dirichlet([1,1,1],size=(1,2));r=np.array([.3])
        prep=PreparedBounds(A,[-.3,-.4],[.8,1.],center,r,basis)
        for row in p:
            a=row.copy();a[0,2]+=5e-11
            e=encode(a,[12,12],book);d=prep.evaluate(decode(e,book),e.logical_bits)
            v=A@(a@basis).ravel();l=np.ravel(np.c_[v-[.8,1.],[-.3,-.4]-v]);b=np.sum((a-center[0])**2)-r[0]
            self.assertTrue(np.all(np.array(d.linear_lower)<=l));self.assertTrue(np.all(np.array(d.linear_upper)>=l))
            self.assertLessEqual(d.ball_lower[0],b);self.assertGreaterEqual(d.ball_upper[0],b)
            if d.state==-1:self.assertTrue(np.any(l>0)or b>0)
            if d.state==1:self.assertTrue(np.all(l<0)and b<0)
            self.assertFalse(d.execution_permitted)
        c=triangle_cells(np.array([[[1.,0.,0.],[0.,0.,1.],[0.,1.,0.]]]))
        self.assertEqual(area2(c[0]),1)

    def test_large_operand_cancellation_and_missing_whole_facet(self):
        src=np.array([[[.5,.5,0.],[.2,.3,.5]],[[.2,.4,.4],[.4,.4,.2]]])
        book=fit_codebook(src,1)
        p=np.array([[.5,.5+5e-11,0.],[np.nan,np.nan,np.nan]])
        e=encode(p,[24,0],book);cells=decode(e,book)
        self.assertEqual(cells[1],ROOT)
        center=np.array([[[.5,.5,0.],[.2,.3,.5]]])
        prep=PreparedBounds(np.array([[1e6,-1e6,0.,0.]]),[-1e-4],[1e-4],center,[0.],np.array([[1.,0.],[0.,1.],[0.,0.]]))
        d=prep.evaluate(cells,e.logical_bits)
        self.assertEqual(d.state,0)
        actual=np.array([[.5,.5+5e-11,0.],[.2,.3,.5]])
        v=1e6*(actual[0,0]-actual[0,1]);b=float(np.sum((center[0]-actual)**2))
        self.assertLessEqual(d.linear_lower[0],v-1e-4);self.assertGreaterEqual(d.linear_upper[0],v-1e-4)
        self.assertLessEqual(d.ball_lower[0],b);self.assertGreaterEqual(d.ball_upper[0],b)
