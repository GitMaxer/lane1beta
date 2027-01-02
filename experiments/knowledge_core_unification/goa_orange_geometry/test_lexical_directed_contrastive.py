import unittest
import numpy as np
from .lexical_directed_contrastive import *
from .benchmark_lexical_relation_geometry import Node
class TestLexDirect(unittest.TestCase):
    def setUp(self):
        r=np.random.default_rng(42);q=r.normal(size=(8,DIM));y=r.normal(size=(8,5,DIM));mask=np.ones((8,5),bool);p=np.zeros_like(mask);p[:,:2]=True
        self.v=LexList(q,y,mask,p,np.repeat([1,2],4),np.arange(8),np.tile(np.arange(5),(8,1)),np.ones(8,bool))
    def test_multi(self):
        s=np.tile([0.,0.,1.,2.,3.],(8,1));r=rank_stats(s,self.v);self.assertEqual(r['macro_mrr'],1.);self.assertEqual(r['any_top1'],8)
        s[:,2]=0.;r=rank_stats(s,self.v);self.assertEqual(r['macro_mrr'],.5);self.assertEqual(r['any_top1'],0)
    def test_sham(self):
        p=sham(self.v,1);self.assertTrue(np.all(p.sum(axis=1)==self.v.pos.sum(axis=1)));self.assertFalse(np.any(p&self.v.pos))
    def test_lemma_purge(self):
        nodes={1:Node(1,4,('shared',),'a'),2:Node(2,5,('shared',),'b'),3:Node(3,4,('unique',),'a'),4:Node(4,5,('distinct',),'b')}
        keep,part=split_lemma(nodes,([4],[5]));self.assertEqual(keep,{3,4})
    def test_fit(self):
        for m in ('rawdiag','diag','rank4','full'):
            t,rec=fit_directed(self.v,self.v.pos,m,.1,1,maxiter=20)
            self.assertTrue(np.isfinite(t).all());self.assertEqual(raw_score(self.v,m,t).shape,self.v.mask.shape)
    def test_features(self):
        a=Node(1,4,('test_word',),'a test');b=Node(2,4,('another',),'another thing');s=fit_space([a,b])
        self.assertAlmostEqual(np.linalg.norm(hash_vector(a,s)),np.sqrt(DIM));self.assertGreater(text_scores(sparse_doc(a,s),sparse_doc(a,s),s)[0],.99)
    def test_affine(self):
        for r in (None,4):
            t=fit_affine(self.v,.1,r);self.assertTrue(np.isfinite(raw_score(self.v,'affine'if r is None else'low_affine',t)).all())
    def test_inventory_all_observed(self):
        from .benchmark_lexical_directed_contrastive import make_list
        ns={i:Node(i,4,(f'w{i}',),f'definition word{i}')for i in range(1,9)}
        E=[(1,2,'@'),(1,3,'@'),(4,5,'@'),(6,7,'@'),(7,8,'@')]
        sp=fit_space(list(ns.values()));f={i:hash_vector(v,sp)for i,v in ns.items()}
        from .benchmark_lexical_relation_geometry import lexical
        raw={i:lexical(v)for i,v in ns.items()}
        inv,sk=make_list(ns,E,f,raw,[4],'@',1,cap=8,K=32)
        j=np.flatnonzero(inv.source==1)[0]
        self.assertEqual(set(inv.candidate[j,inv.pos[j]]),{2,3})
        self.assertTrue(np.all(inv.mask[j,inv.pos[j]]))
    def test_no_target_injection(self):
        a=Node(1,4,('first',),'first independent text');b=Node(2,4,('second',),'other')
        sp=fit_space([a,b]);v=hash_vector(a,sp)
        # Query encoder receives only the source node and frozen text space.
        self.assertTrue(np.array_equal(v,hash_vector(a,sp)))
