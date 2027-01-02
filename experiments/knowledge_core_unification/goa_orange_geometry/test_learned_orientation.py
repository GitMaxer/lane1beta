import unittest
import numpy as np
from .geometry import EffectBatch,assert_independent_batches
from .learned_orientation import fit_basis,OrientedMetric
from .benchmark_orientation import _latent,_law,world_batch,predict
from .benchmark import rmse


class OrientationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rank=4; cls.width=18; cls.true,cls.nuisance=_latent(31209,cls.width,cls.rank); cls.law=_law(cls.rank)
        cls.fit=world_batch(35201,'fit','nuisance',cls.true,cls.nuisance,1080,cls.law)
        cls.held=world_batch(35207,'held','nuisance',cls.true,cls.nuisance,360,cls.law)
        cls.frames={m:fit_basis(cls.fit,cls.rank,m,seed=35201) for m in ('random','pca','effect','effect_shuffled','effect_no_joint')}
        cls.models={m:OrientedMetric.fit(f,cls.fit,ridge=.01) for m,f in cls.frames.items()}

    def test_equal_budget_and_orthogonal_residual(self):
        sizes={m.numeric_nbytes for m in self.models.values()}; self.assertEqual(len(sizes),1)
        for f in self.frames.values(): np.testing.assert_allclose(f.basis.T@f.basis,np.eye(self.rank),atol=2e-14)
        model=OrientedMetric(self.frames['effect'],np.ones((3,self.rank+1)),self.fit.evidence_ids)
        np.testing.assert_allclose(predict(model,self.held),np.sum((self.held.left-self.held.right)**2,axis=-1),atol=2e-14)
        with self.assertRaises(ValueError): model.frame.basis.setflags(write=True)
        with self.assertRaises(ValueError): model.weights.setflags(write=True)

    def test_effect_orientation_on_independent_hidden_context(self):
        assert_independent_batches(self.fit,self.held)
        effect=self.frames['effect']; random=self.frames['random'];pca=self.frames['pca']; sham=self.frames['effect_shuffled']
        def overlap(f): return np.sum((f.basis.T@self.true[:,:self.rank])**2)/self.rank
        self.assertGreater(overlap(effect),max(overlap(random),overlap(pca),overlap(sham))+.25)
        err={m:rmse(predict(v,self.held),self.held.effect_squared,self.held) for m,v in self.models.items()}
        self.assertLess(err['effect'],.9*min(err['random'],err['pca'],err['effect_shuffled']))

    def test_joint_diagonalization_preserves_span(self):
        f=self.frames['effect'];g=self.frames['effect_no_joint']
        self.assertLessEqual(f.joint_energy_after,f.joint_energy_before+1e-10)
        np.testing.assert_allclose(f.basis@f.basis.T,g.basis@g.basis.T,atol=2e-14)

    def test_digest_source_and_stale_refusal(self):
        changed=EffectBatch(self.fit.left,self.fit.right,self.fit.context,self.fit.effect_squared+.02,self.fit.evidence_ids,self.fit.source_groups,self.fit.source_version)
        with self.assertRaises(ValueError): OrientedMetric.fit(self.frames['effect'],changed)
        with self.assertRaises(ValueError): self.models['effect'].squared_distance(self.held.left,self.held.right,self.held.context,source_version='obsolete')
        with self.assertRaises(ValueError): fit_basis(self.fit,0,'effect')
        with self.assertRaises(ValueError): fit_basis(self.fit,self.width,'effect')
        with self.assertRaises(ValueError): fit_basis(self.fit,True,'effect')

    def test_fixed_frame_local_revision_retains_old(self):
        law=self.law.copy();law[1]*=2
        n=world_batch(36501,'fit','nuisance',self.true,self.nuisance,360,law,anchor=1)
        held=world_batch(36507,'held','nuisance',self.true,self.nuisance,360,law,anchor=1)
        old=world_batch(36511,'held','nuisance',self.true,self.nuisance,360,self.law,anchor=0)
        before=self.models['effect']; after=before.revise_anchor(1,n,ridge=.01)
        self.assertIs(before.frame,after.frame)
        np.testing.assert_array_equal(predict(before,old),predict(after,old))
        self.assertLess(rmse(predict(after,held),held.effect_squared),rmse(predict(before,held),held.effect_squared))
        with self.assertRaises(ValueError): after.revise_anchor(1,n)
        with self.assertRaises(ValueError): before.revise_anchor(1,self.held)

    def test_metric_for_fixed_context(self):
        m=self.models['effect'];a,b=self.held.left[:30],self.held.right[:30];c=self.held.right[30:60];ctx=np.array([.3,.5,.2])
        dist=lambda x,y:np.sqrt(m.squared_distance(x,y,ctx,source_version=self.fit.source_version))
        np.testing.assert_allclose(dist(a,b),dist(b,a),atol=1e-14)
        np.testing.assert_array_equal(dist(a,a),np.zeros(len(a)))
        self.assertTrue(np.all(dist(a,c)<=dist(a,b)+dist(b,c)+1e-13))
        with self.assertRaises(ValueError): m.squared_distance(a,b,[.5,.4,.2],source_version=self.fit.source_version)

if __name__=='__main__': unittest.main()
