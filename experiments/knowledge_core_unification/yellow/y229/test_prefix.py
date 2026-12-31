import unittest
import numpy as np
from experiments.knowledge_core_unification.hmce.vsa2_residual.benchmark import orthogonal,sample,act,pairs
from experiments.knowledge_core_unification.hmce.vsa2_residual.residual_operator import Pair,Memory,learn_theta
from .recurrence import Program
from .prefix import PrefixProgram


def fixture(seed,width,noise=0.):
    rng=np.random.default_rng(seed+width);u=np.linalg.qr(rng.normal(size=(width,8)))[0]
    cal=pairs(rng,u,orthogonal(rng,8),'basis','rotate','cal',48,noise=noise/10)
    t=learn_theta(width,8,cal);m=Memory(t);truth={}
    for role in ('A','B'):
        mat=orthogonal(rng,8) if not noise else np.eye(8)+.2*orthogonal(rng,8);truth[role]=mat
        for row in pairs(rng,u,mat,'context',role,'fit-'+role,40,noise=noise):assert m.acquire(row)
        assert m.certify('context',role,pairs(rng,u,mat,'context',role,'val-'+role,24,noise=noise)).passed
    return rng,u,m,truth


def validate(test,ref,got):
    test.assertEqual([r.status for r in ref],[r.status for r in got.steps]);test.assertEqual([r.memory_pin for r in ref],[r.memory_pin for r in got.steps]);test.assertEqual([r.cue_origin for r in ref],[r.origin for r in got.steps]);test.assertFalse(got.execution_permitted)
    if got.trace:
        for r,v in zip(ref,got.trace,strict=True):
            if r.vector is None:test.assertIsNone(v)
            else:np.testing.assert_allclose(r.vector,v,atol=1e-10,rtol=0)
    if ref[-1].vector is None:test.assertIsNone(got.vector)
    else:np.testing.assert_allclose(ref[-1].vector,got.vector,atol=1e-10,rtol=0)


class PrefixTests(unittest.TestCase):
    def test_long_ordered_actual_operators(self):
        for w in (256,512):
            for noise in (0.,.01):
                rng,u,m,truth=fixture(10103,w,noise)
                for n in (1,2,8,32,64):
                    roles=tuple('AB'[i%2] for i in range(n));a=Program.compile(m,'context',roles);b=PrefixProgram.compile(m,'context',roles)
                    for _ in range(5):
                        x=sample(rng,u);ref=m.compose(x,'context',roles)
                        validate(self,ref,a.run(x,trace=True));validate(self,ref,b.run(x,trace=True));validate(self,ref,b.run(x))
    def test_revisions_and_wrong_context(self):
        rng,u,m,truth=fixture(10111,256);roles=('A','B','A');p=PrefixProgram.compile(m,'context',roles);keep=PrefixProgram.compile(m,'context',('B',));x=sample(rng,u);old=p.run(x);other=keep.run(x);theta=m.theta.pin
        self.assertIsNone(PrefixProgram.compile(m,'wrong',roles))
        rows=m.active('context','A');mat=orthogonal(rng,8)
        for row in rows:self.assertTrue(m.revoke(row.pin));self.assertTrue(m.acquire(Pair(row.context,row.role,row.group,row.source,row.revision+1,row.x,act(row.x,u,mat))))
        self.assertEqual(p.run(x).status,'stale');self.assertIsNone(p.run(x).vector)
        self.assertTrue(m.certify('context','A',pairs(rng,u,mat,'context','A','rev-val',24)).passed)
        self.assertEqual(m.theta.pin,theta);np.testing.assert_array_equal(other.vector,keep.run(x).vector)
        new=PrefixProgram.compile(m,'context',roles).run(x);validate(self,m.compose(x,'context',roles),new)
        self.assertGreater(np.linalg.norm(new.vector-old.vector),.1)

    def test_support_boundary_and_large_refusal(self):
        rng,u,m,_=fixture(10133,512);p=PrefixProgram.compile(m,'context',('A','B'));x=sample(rng,u)
        c=m._cert['context','A'];factor=min(c.max_norm/np.linalg.norm(x),np.sqrt(c.max_leverage/((x@m.theta.basis@c.inv_gram)@(x@m.theta.basis))))
        for scale in (factor,factor*(1-1e-12),factor*(1+1e-12),100.):
            got=p.run(x*scale,trace=True);validate(self,m.compose(x*scale,'context',('A','B')),got)
            if scale<10:self.assertEqual(got.mode,'stock_fallback')
        self.assertEqual(p.run(x*100).status,'outside_support')

if __name__=='__main__':unittest.main()
