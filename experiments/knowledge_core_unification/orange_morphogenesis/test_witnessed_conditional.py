import unittest
import numpy as np
from .conditional_chart import ConditionalOwner
from .witnessed_conditional import issue_registry,acquire_witnessed
from .revision_intervention import Pair
from .intervention_geometry import Observation
class WitnessTest(unittest.TestCase):
    def test_external_type_overlap_and_source_revoke(self):
        def rows(prefix,key=None):
            out=[]
            for i in range(8):
                b=np.zeros(256);b[0]=i/8.;a=b.copy();a[1]=.5+b[0];v=tuple(map(float,b));w=tuple(map(float,a));g=f'{prefix}:{i}';out.append(Pair(g,v,w) if key is None else Observation(g,key,v,w))
            return out
        groups=[];records=[]
        for k in ((7,),(8,)):
            r=(rows(f'{k}f'),rows(f'{k}c'),rows(f'{k}lf',k),rows(f'{k}lc',k));groups.append(r);records.extend((x.group,x.digest(),k) for part in r for x in part)
        reg=issue_registry('a'*64,records);o=ConditionalOwner(256);o,status,novel=acquire_witnessed(o,reg,*groups[0],expected_owner=o.digest(),expected_registry=reg.digest());self.assertEqual(status,'source_witnessed');self.assertTrue(novel)
        before=tuple([.25]+[0.]*255);p=o.predict((7,),before,expected_digest=o.digest());n,status,novel=acquire_witnessed(o,reg,*groups[1],expected_owner=o.digest(),expected_registry=reg.digest());self.assertEqual(status,'source_witnessed');self.assertFalse(novel);self.assertEqual(n.predict((7,),before,expected_digest=n.digest()),p)
        rev=n.revoke(groups[0][0][0].group,expected_digest=n.digest());self.assertIsNone(rev.predict((7,),before,expected_digest=rev.digest()).vector);self.assertIsNotNone(rev.predict((8,),before,expected_digest=rev.digest()).vector)
        with self.assertRaises(ValueError):acquire_witnessed(ConditionalOwner(256),reg,*groups[0][:2],*groups[1][2:],expected_owner=ConditionalOwner(256).digest(),expected_registry=reg.digest())
