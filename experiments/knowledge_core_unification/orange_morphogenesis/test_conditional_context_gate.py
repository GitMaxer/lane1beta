import unittest
import numpy as np
from .conditional_chart import ConditionalOwner
from .revision_intervention import Pair
from .conditional_context_gate import fit,issue_registry
class StateGateTest(unittest.TestCase):
    def test_numeric_context_and_trusted_groups(self):
        def rows(prefix,state):
            out=[]
            for i in range(8):
                b=np.zeros(256);b[0]=state+i*.01;a=b.copy();a[1]=1.;out.append(Pair(f'{prefix}:{i}',tuple(map(float,b)),tuple(map(float,a))))
            return out
        f=rows('f',0);c=rows('c',0);g=rows('g',1);h=rows('h',1);o=ConditionalOwner(256);o=o.acquire(f,c,expected_digest=o.digest());o=o.acquire(g,h,expected_digest=o.digest());p=o.digest();reg=issue_registry('a'*64,tuple((r.group,r.digest(),s) for rows,s in ((f,'a'),(g,'b'),(c,'a'),(h,'b')) for r in rows),(((7,),'a'),((8,),'b')));m=fit(o,reg,tuple(f+g),tuple(c+h),expected_owner=p,expected_registry=reg.digest());self.assertTrue(m.qualify('a',f[0].before));self.assertFalse(m.qualify('a',g[0].before));self.assertFalse(m.qualify('unknown',f[0].before))
        bad=Pair(f[0].group,g[0].before,g[0].after)
        with self.assertRaises(ValueError):fit(o,reg,tuple([bad]+f[1:]+g),tuple(c+h),expected_owner=p,expected_registry=reg.digest())
