import unittest,numpy as np
from .paired_physical_embedding import fit_embedding,mismatch,mutual_information,choose_clusters,nearest
class TestPairedEmbedding(unittest.TestCase):
    def test_paired_model(self):
        r=np.random.default_rng(124);axes=r.normal(size=(3,24));latent=r.normal(size=(24,3));g=np.repeat(np.arange(6),4);offset=r.normal(size=(6,24))*2
        x=latent@axes+offset[g]+r.normal(size=(24,24))*.02;y=latent@axes+offset[g]+r.normal(size=(24,24))*.02
        model=fit_embedding(x,y,g,'within');self.assertEqual(model.transform(x,3).shape,(24,3))
        p=mismatch(g,1);self.assertTrue(np.all(p!=np.arange(len(g))));self.assertTrue(np.array_equal(g[p],g))
        self.assertAlmostEqual(mutual_information(np.array([0,0,1,1]),np.array([0,0,1,1]),2),np.log(2.))
        out=choose_clusters(model,x,y,x,y,g,124,dims=(3,),ks=(2,3));self.assertTrue(np.isfinite(out[0]))
