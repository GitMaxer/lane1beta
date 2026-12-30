"""Entry-point, isolation and negative controls for detached residual memory."""
import unittest
import numpy as np
from .residual_operator import Pair, Memory, learn_theta, vector
from .benchmark import evaluate, stress, orthogonal, pairs, sample, act


class ResidualTests(unittest.TestCase):
    def make(self):
        rng=np.random.default_rng(814073);w=256;r=4
        u=np.linalg.qr(rng.normal(size=(w,r)))[0];m=orthogonal(rng,r)
        cal=pairs(rng,u,m,'c','r','basis',24)
        theta=learn_theta(w,r,cal);mem=Memory(theta)
        fit=pairs(rng,u,m,'c','r','fit',16)
        val=pairs(rng,u,m,'c','r','val',12)
        for p in fit:self.assertIsNotNone(mem.acquire(p))
        return rng,u,m,theta,mem,cal,fit,val

    def test_driver_controls(self):
        for s in (814051,814069):
            for w in (256,512):
                row=evaluate(s,w)
                self.assertEqual((row['correct'],row['wrong'],row['refused']),(96,0,0))
                self.assertEqual((row['direct_correct'],row['reverse_correct'],row['dense_correct']),(96,0,0))
                self.assertLess(row['direct_max_difference'],1e-12)
                self.assertEqual(row['sham_admitted']+row['shuffle_admitted'],0)
                self.assertFalse(row['foreign_admitted'])
                self.assertLess(row['revision_error'],1e-6)
                self.assertEqual(row['revision_support'],32)
                self.assertTrue(row['unknown_refused'] and row['large_refused'])
                noisy=stress(s,w)
                self.assertEqual((noisy['correct'],noisy['wrong'],noisy['refused']),(48,0,0))
                self.assertFalse(noisy['nonlinear_admitted'])
                self.assertLess(noisy['mean_relative'],noisy['reverse_relative'])

    def test_provenance_overlap_and_revision(self):
        rng,u,m,theta,mem,cal,fit,val=self.make()
        self.assertIsNone(mem.acquire(cal[0]))
        self.assertIsNone(mem.acquire(fit[0]))
        self.assertIsNone(mem.certify('c','r',fit[:12]))
        # Same vector under a new ID is still leakage.
        v=fit[0]
        alias=Pair('c','r','new-group','new-source',0,v.x,v.y)
        self.assertIsNone(mem.acquire(alias))
        self.assertIsNone(mem.certify('c','r',[alias]+val[1:]))
        self.assertTrue(mem.certify('c','r',val).passed)
        q=sample(rng,u)
        row=mem.read(q,'c','r')
        self.assertEqual(row.status,'inferred')
        self.assertFalse(row.execution_permitted)
        self.assertIsNone(row.witnessed)
        self.assertIsNone(mem.acquire(val[0]))
        with self.assertRaises(ValueError):
            mem.acquire(Pair('c','r','other-g','other-s',0,v.x,v.y,'inferred'))
        pin=mem.active('c','r')[0].pin;old=mem.active('c','r')[0]
        self.assertTrue(mem.revoke(pin))
        self.assertIsNone(mem.read(q,'c','r').vector)
        self.assertIsNone(mem.acquire(old))
        # Same source and group, monotone revision, only after old is revoked.
        repl=Pair('c','r',old.group,old.source,old.revision+1,old.x,old.y)
        self.assertIsNotNone(mem.acquire(repl))
        self.assertEqual(len(mem.active('c','r')),16)
        self.assertEqual(mem.theta.pin,theta.pin)
        self.assertTrue(mem.certify('c','r',val).passed)
        self.assertIsNone(mem.certify('c','r',val[:1]))
        self.assertIsNone(mem.read(q,'c','r').vector)
        with self.assertRaises(AttributeError): mem.theta=theta
        with self.assertRaises(ValueError): theta.basis[0,0]=0.

    def test_rank_and_numeric_envelope(self):
        rng,u,m,theta,mem,cal,fit,val=self.make()
        other=Memory(theta)
        # Hundreds of coordinates occupied, only one projected direction.
        a=theta.basis[:,0]
        # Distinct bounded amplitudes give independent cue bytes but rank 1.
        for i in range(16):
            x=(i+1)*a;y=x+(i+1)*theta.basis[:,1]
            self.assertIsNotNone(other.acquire(Pair('z','A',f'g{i}',f's{i}',0,x,y)))
        vs=[Pair('z','A',f'vg{i}',f'vs{i}',0,(i+20)*a,
                 (i+20)*(a+theta.basis[:,1])) for i in range(12)]
        self.assertIsNone(other.certify('z','A',vs))
        self.assertIsNone(other.read(a,'z','A').vector)
        x=np.zeros(256,dtype=np.int64);x[0]=np.iinfo(np.int64).min
        with self.assertRaises(ValueError):vector(x,256)
        x=x.astype(float);x[0]=np.inf
        with self.assertRaises(ValueError):vector(x,256)


if __name__=='__main__':unittest.main()
