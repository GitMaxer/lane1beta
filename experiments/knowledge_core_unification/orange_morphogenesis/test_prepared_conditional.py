import unittest
import numpy as np
from dataclasses import replace
from .conditional_chart import ConditionalOwner
from .conditional_cue import fit
from .cue_intervention import CueObservation
from .prepared_conditional import prepare
from .revision_intervention import Pair
from .intervention_geometry import Observation
class PreparedConditionalTest(unittest.TestCase):
    def test_numeric_exact_and_stale(self):
        def rows(prefix,key=None):
            out=[]
            for i in range(8):
                b=np.zeros(256);b[0]=i/8.;a=b.copy();a[1]=.5+b[0];v=tuple(map(float,b));w=tuple(map(float,a));g=f'{prefix}:{i}';out.append(Pair(g,v,w) if key is None else Observation(g,key,v,w))
            return out
        o=ConditionalOwner(256);o=o.acquire(rows('f'),rows('c'),expected_digest=o.digest());o=o.bind((7,),rows('lf',(7,)),rows('lc',(7,)),expected_digest=o.digest());p=o.digest();x=tuple([1.]+[0.]*63);z=tuple([0.,1.]+[0.]*62);before=tuple([.25]+[0.]*255)
        fr=[CueObservation(f'f{i}',x,(7,)) for i in range(3)];cr=[CueObservation(f'c{i}',x,(7,)) for i in range(3)]+[CueObservation('neg',z,None)];r=fit(o,fr,cr,expected_owner=p);rp=r.digest();plan=prepare(o,r,expected_owner=p,expected_cue=rp);pp=plan.digest();q=((x,before),(z,before),(x,tuple([10.]+[0.]*255)))
        self.assertEqual(plan.read_many(q,expected_owner=p,expected_cue=rp,expected_plan=pp),tuple(r.read(o,a,b,expected_owner=p,expected_digest=rp) for a,b in q))
        rev=o.revoke('f:0',expected_digest=p);self.assertEqual(plan.read_many(q,expected_owner=rev.digest(),expected_cue=rp,expected_plan=pp)[0].status,'foreign_generation');bad=replace(plan,aliases=());self.assertEqual(bad.read_many(q,expected_owner=p,expected_cue=rp,expected_plan=bad.digest())[0].status,'foreign_generation')
