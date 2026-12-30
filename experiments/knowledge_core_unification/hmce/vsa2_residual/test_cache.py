"""Prove cached owner pins equal exhaustive witness digests."""
import unittest
import numpy as np
from .residual_operator import Memory, Pair, hashparts, learn_theta
from .benchmark import orthogonal, sample, pairs, act


class ExhaustiveReference(Memory):
    """Same model/read arithmetic, independent exhaustive owner digest path."""
    def active(self,context,role):
        return tuple(self._events[p] for p in sorted(self._events)
                     if p not in self._revoked and
                        (self._events[p].context,self._events[p].role)==(context,role))

    def memory_pin(self,context,role):
        rows=self.active(context,role)
        revoked=tuple(sorted(p for p in self._revoked if
                             (self._events[p].context,self._events[p].role)==(context,role)))
        return hashparts('residual-memory.v1',self.theta.pin,context,role,
                         tuple(p.pin for p in rows),revoked)


class CacheTests(unittest.TestCase):
    def test_digest_and_reads_match_exhaustive_after_revisions(self):
        rng=np.random.default_rng(814109);u=np.linalg.qr(rng.normal(size=(256,4)))[0]
        m=orthogonal(rng,4);theta=learn_theta(256,4,pairs(rng,u,m,'a','b','basis',24))
        a,b=Memory(theta),ExhaustiveReference(theta)
        keys=[('c0','A'),('c0','B'),('c1','A'),('c1','B'),('unknown','A')]
        def compare():
            for k in keys:
                self.assertEqual(a.memory_pin(*k),b.memory_pin(*k))
                self.assertEqual(tuple(p.pin for p in a.active(*k)),tuple(p.pin for p in b.active(*k)))
        compare()
        for k in keys[:-1]:
            for p in pairs(rng,u,m,*k,'fit-'+''.join(k),16):
                self.assertEqual(a.acquire(p),b.acquire(p));compare()
            v=pairs(rng,u,m,*k,'val-'+''.join(k),12)
            self.assertTrue(a.certify(*k,v).passed and b.certify(*k,v).passed)
        q=sample(rng,u)
        def read_compare():
            for k in keys:
                x,y=a.read(q,*k),b.read(q,*k)
                self.assertEqual((x.status,x.memory_pin,x.support),(y.status,y.memory_pin,y.support))
                self.assertTrue(np.array_equal(x.vector,y.vector))
        read_compare()
        for p in a.active('c0','A')[:4]:
            self.assertEqual(a.revoke(p.pin),b.revoke(p.pin));compare()
            self.assertIsNone(a.acquire(p));self.assertIsNone(b.acquire(p));compare()
            r=Pair(p.context,p.role,p.group,p.source,p.revision+1,p.x,p.y)
            self.assertEqual(a.acquire(r),b.acquire(r));compare()
        read_compare()
        v=pairs(rng,u,m,'c0','A','rev-val',12)
        self.assertTrue(a.certify('c0','A',v).passed and b.certify('c0','A',v).passed)
        read_compare()


if __name__=='__main__':unittest.main()
