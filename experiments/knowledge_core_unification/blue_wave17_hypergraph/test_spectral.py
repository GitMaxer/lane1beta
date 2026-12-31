import unittest
from dataclasses import replace
from itertools import combinations
import numpy as np
from .benchmark import fixture,FACETS
from .hypergraph import fit,observations
from .spectral import fit_spectral,joint,candidate

class SpectralTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.owner,cls.fq,cls.cq,cls.held,cls.hq,cls.order=fixture(11003,'parity',72,36,36)
        cls.model,_,_=fit(cls.owner,cls.fq,cls.cq,FACETS);cls.plan=fit_spectral(cls.owner,cls.model,cls.fq,cls.cq)
        cls.row=observations(cls.held,cls.hq,FACETS,'validate')[0];cls.location=cls.row.location
    def test_exact_all_frequency_roundtrip(self):
        for b in self.model.blocks:
            full=candidate(b,self.model.alpha,(3**len(b.axes)-1)//2)
            np.testing.assert_allclose(full.dense(),b.array(self.model.alpha),rtol=0,atol=1e-14)
    def test_direct_contraction_vs_explicit_dense(self):
        for n in range(0,len(FACETS)):
            for observed in combinations(FACETS,n):
                cue={i:self.row.labels[FACETS.index(i)] for i in observed};targets=tuple(i for i in FACETS[::-1] if i not in cue)
                status,j=joint(self.owner,self.model,self.plan,cue,targets,location=self.location)
                self.assertEqual(status,'inferred_candidate_only');out=np.ones((3,)*len(targets))
                for b,s in zip(self.model.blocks,self.plan.spectra):
                    axes=tuple(FACETS[i] for i in b.axes);selection=tuple(cue.get(i,slice(None)) for i in axes);dense=s.dense()[selection];missing=tuple(i for i in axes if i not in cue);keep=tuple(i for i in targets if i in missing)
                    if not keep:continue
                    dense=dense/dense.sum();dense=dense.transpose(tuple(missing.index(i) for i in keep));out*=dense.reshape(tuple(3 if i in keep else 1 for i in targets))
                np.testing.assert_allclose(j,out,atol=1e-12,rtol=0);self.assertAlmostEqual(j.sum(),1.)
    def test_plan_reject_forged_and_wrong_scope(self):
        forged=replace(self.plan,spectra=self.plan.spectra[::-1]);self.assertEqual(joint(self.owner,self.model,forged,{},FACETS,location=self.location)[0],'stale')
        self.assertEqual(joint(self.owner,self.model,self.plan,{},FACETS,location=('other',*self.location[1:]))[0],'wrong_scope')
    def test_spectral_sparse_parity_is_not_pairwise(self):
        axes=tuple(FACETS[i] for i in self.order[:3]);_,p=joint(self.owner,self.model,self.plan,{},axes,location=self.location)
        self.assertGreater(sum(p[a,b,(a+b)%3] for a in range(3) for b in range(3)),.97)
        self.assertLess(sum(len(s.terms) for s in self.plan.spectra),sum((3**len(b.axes)-1)//2 for b in self.model.blocks))

if __name__=='__main__':unittest.main()
