import unittest
import numpy as np
from dataclasses import replace
from .coupled_sensor_state import frame_pin,issue_registry,fit,read
from .benchmark_hapt_effects import vector
from .conditional_chart import ConditionalOwner
from .revision_intervention import Pair

class TestCoupled(unittest.TestCase):
    def test_same_frame_and_current_receipt(self):
        def rows(prefix,state):
            out=[]
            for i in range(8):
                x=np.zeros((32,6));x[:,state]=1.;x[:,3]=.002*i
                b=vector(x,x,256,'boundary_state');a=np.asarray(b).copy();a[150+state]=1.
                out.append((Pair(f'{prefix}:{i}',b,tuple(map(float,a))),x))
            return out
        f,g,c,h=rows('f',0),rows('g',1),rows('c',0),rows('h',1)
        o=ConditionalOwner(256);o=o.acquire([r for r,x in f],[r for r,x in c],expected_digest=o.digest());o=o.acquire([r for r,x in g],[r for r,x in h],expected_digest=o.digest());p=o.digest()
        reg=issue_registry('a'*64,tuple((r.group,r.digest(),frame_pin(x),s) for group,s in ((f,'a'),(g,'b'),(c,'a'),(h,'b')) for r,x in group),(((7,),'a'),((8,),'b')))
        m=fit(o,reg,tuple(f+g),tuple(c+h),'boundary_state',expected_owner=p,expected_registry=reg.digest())
        self.assertTrue(m.current());self.assertEqual({x[0] for x in m.models},{'a','b'})
        self.assertFalse(replace(m,mode='relative_motion').current())
        bad=(f[0][0],g[0][1])
        with self.assertRaises(ValueError):fit(o,reg,tuple([bad]+f[1:]+g),tuple(c+h),'boundary_state',expected_owner=p,expected_registry=reg.digest())
        with self.assertRaises(ValueError):fit(o,reg,tuple(f+g),tuple(c+h),'relative_motion',expected_owner=p,expected_registry=reg.digest())
        revoked=o.revoke(f[0][0].group,expected_digest=p)
        with self.assertRaises(ValueError):fit(revoked,reg,tuple(f+g),tuple(c+h),'boundary_state',expected_owner=revoked.digest(),expected_registry=reg.digest())
