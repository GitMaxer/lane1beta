import unittest
import numpy as np
from .lexical_relation_geometry import MODES,INPUT_DIM,dist_and_gradient,fit_metric,LexicalMetric
from .benchmark_lexical_relation_geometry import Node,parse_noun,lexical,make_inventory,verify_disjoint,rank_stats


class LexicalRelationGeometryTests(unittest.TestCase):
    def test_exact_self_symmetry_and_gradient(self):
        rng=np.random.default_rng(42);x=rng.normal(size=(5,16))*.7;y=rng.normal(size=(5,16))*.7;x[0]=0;y[1]=0
        for m in MODES:
            with self.subTest(mode=m):
                d,gx,gy=dist_and_gradient(x,y,m);rev,ry,rx=dist_and_gradient(y,x,m)
                np.testing.assert_allclose(d,rev,atol=2e-13,rtol=0);np.testing.assert_allclose(gx,rx,atol=2e-13,rtol=0);np.testing.assert_allclose(gy,ry,atol=2e-13,rtol=0)
                np.testing.assert_array_equal(dist_and_gradient(x,x,m)[0],np.zeros(len(x)))
                # Nonzero radii for finite differences; chord has explicit near-zero floor.
                a=x[2:];b=y[2:];_,g,_=dist_and_gradient(a,b,m)
                approx=np.empty_like(a)
                for i in range(16):
                    e=np.zeros_like(a);e[:,i]=1e-6;approx[:,i]=(dist_and_gradient(a+e,b,m)[0]-dist_and_gradient(a-e,b,m)[0])/(2e-6)
                np.testing.assert_allclose(g,approx,atol=2e-7,rtol=2e-7)
        with self.assertRaises(ValueError):dist_and_gradient(x,y*np.nan,'hyperbolic_1')
        with self.assertRaises(ValueError):dist_and_gradient(x*1e9,y,'hyperbolic_1')

    def test_parser_direct_semantic_pointer(self):
        data=b' WordNet header\n00000001 04 n 01 one 0 002 @ 00000002 n 0000 %p 00000003 n 0101 | first\n00000002 04 n 01 two 0 000 | second\n00000003 04 n 01 three 0 000 | third\n'
        nodes,edges=parse_noun(data);self.assertEqual(edges,((1,2,'@'),));self.assertEqual(nodes[1].lemmas,('one',));self.assertEqual(nodes[1].group,4)
        with self.assertRaises(ValueError):parse_noun(data.replace(b'00000002 n',b'00000009 n'))

    def test_source_disjoint_gold_filter_and_digest(self):
        nodes={};edges=[]
        for g in (4,5):
            for i in range(50):
                n=g*100+i;nodes[n]=Node(n,g,(f'name{i}',),f'definition word {i}')
                edges.append((n,g*100+(i+1)%50,'@'))
                edges.append((n,g*100+(i+2)%50,'@'))
        features={i:lexical(n) for i,n in nodes.items()}
        a=make_inventory(nodes,edges,features,[4],'@',13,cap=10);b=make_inventory(nodes,edges,features,[5],'@',13,cap=10)
        self.assertTrue(verify_disjoint(a,b));self.assertEqual(a.sha,make_inventory(nodes,edges,features,[4],'@',13,cap=10).sha)
        self.assertNotEqual(a.sha,make_inventory(nodes,edges,features,[4],'@',14,cap=10).sha)
        with self.assertRaises(ValueError):verify_disjoint(a,a)
        for si,ci,pi in zip(a.source_ids,a.candidate_ids,a.positives):
            known={b for u,b,r in edges if u==si and r=='@'};self.assertIn(ci[pi],known);self.assertFalse(any(c in known for j,c in enumerate(ci) if j!=pi))
        scores=np.zeros_like(a.candidate_ids,dtype=float);self.assertEqual(rank_stats(scores,a)['top1'],0);self.assertEqual(rank_stats(scores,a)['mrr'],1/32)

    def test_fixed_orientation_metric_swap(self):
        w=np.zeros((INPUT_DIM,16));w[:16]=np.eye(16);b=np.zeros(16);b[0]=1
        q=np.zeros((1,INPUT_DIM));q[0,0]=1;c=np.zeros((1,1,INPUT_DIM));c[0,0,0]=2
        e=LexicalMetric('euclidean_full',w,b,'a'*64);h=LexicalMetric('hyperbolic_1',w,b,'a'*64)
        np.testing.assert_array_equal(e.projection,h.projection);np.testing.assert_array_equal(e.query_bias,h.query_bias)
        self.assertNotEqual(e.state_digest,h.state_digest)
        for model in (e,h):
            self.assertEqual(model.score_list(q,c)[0,0],0)
            self.assertLess(model.score_list(c[:,0,:],q[:,None,:])[0,0],0)

    def test_same_memory_and_frozen_projection(self):
        rng=np.random.default_rng(8);q=rng.normal(size=(16,INPUT_DIM))*.05;c=rng.normal(size=(16,5,INPUT_DIM))*.05;p=np.arange(16)%5;digest='a'*64
        expected=(INPUT_DIM*16+16+1)*8
        for m in MODES:
            with self.subTest(mode=m):
                a,loss=fit_metric(q,c,p,m,16,digest,seed=3,epochs=2,batch_size=8);b,loss2=fit_metric(q,c,p,m,16,digest,seed=3,epochs=2,batch_size=8)
                self.assertEqual(expected,a.retained_numeric_bytes);self.assertEqual(a.state_digest,b.state_digest);self.assertEqual(loss,loss2)
                self.assertEqual(a.score_list(q,c).shape,(16,5));self.assertTrue(np.all(np.isfinite(a.score_list(q,c))))
                with self.assertRaises(ValueError):a.projection.flags.writeable=True
                with self.assertRaises(ValueError):a.score_list(q,c[:,:,:10])
                self.assertNotEqual(a.state_digest,LexicalMetric(m,a.projection,a.query_bias,'b'*64).state_digest)

if __name__=='__main__':unittest.main()
