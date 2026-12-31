import unittest
from dataclasses import replace
from hashlib import sha256
import numpy as np
from ziwago.core import harmonic_microzones as h
from .source_bound_harmonic_transport import observe,SourceBoundHarmonicTransport
def make(prefix,n,seed,shifts,mask):
    rng=np.random.default_rng(seed);result=[]
    for i in range(n):
        a=np.argsort(rng.random((8,256)),axis=-1)[:,:5];s=f'{prefix}:{i}';result.append(observe(s,s,sha256(s.encode()).hexdigest(),a,h.shift_bins(a,shifts),mask))
    return result
class TestSourceBoundHMT(unittest.TestCase):
    def setUp(self):
        self.shift=np.arange(8)+1;self.f=make('fit',3,406,self.shift,np.ones(8,bool));self.c=make('cal',3,407,self.shift,np.ones(8,bool))
    def test_selective_alias_and_revoke(self):
        # Same local pair under different row name/group; other blocks
        # genuinely differ. Exactly module 0 remains unqualified.
        a=self.c[0].before.copy();b=self.c[0].after.copy();a[0]=self.f[0].before[0];b[0]=self.f[0].after[0]
        c=list(self.c);c[0]=observe(c[0].source,c[0].group,c[0].provenance,a,b,np.ones(8,bool))
        o=SourceBoundHarmonicTransport(self.f,c);p=o.pin();self.assertEqual(o.status(0),'alias_refused');self.assertTrue(all(o.status(m)=='qualified'for m in range(1,8)))
        r=o.receipt(1,expected_owner=p);r2=o.receipt(2,expected_owner=p);x=self.f[0].before;frame=o.transport(x,[r,r2],expected_owner=p)
        self.assertTrue(o.verify(frame,x,[r,r2],expected_owner=p));self.assertFalse(o.verify(frame,x,[replace(r,execution_permitted=0),r2],expected_owner=p))
        # Isolated module-only observation, not all modules.
        mask=np.zeros(8,bool);mask[3]=True;extra=make('local',1,408,self.shift,mask)[0];o=SourceBoundHarmonicTransport(self.f+[extra],self.c);p=o.pin();r=o.receipt(2,expected_owner=p);q=o.receipt(3,expected_owner=p);frame=o.transport(x,[r],expected_owner=p)
        o.withdraw(extra.source,expected_owner=p,expected_source=extra.pin());self.assertTrue(o.verify(frame,x,[r],expected_owner=p));self.assertFalse(o.verify_receipt(q,expected_owner=p))
    def test_duplicate_group_and_approximate_refused(self):
        o=SourceBoundHarmonicTransport(self.f,self.c);p=o.pin();r=o.receipt(0,expected_owner=p)
        with self.assertRaises(ValueError):o.transport(self.f[0].before,[r,r],expected_owner=p)
        with self.assertRaises(ValueError):SourceBoundHarmonicTransport(self.f,self.f)
