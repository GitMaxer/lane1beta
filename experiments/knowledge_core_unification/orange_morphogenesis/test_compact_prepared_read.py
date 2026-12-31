import unittest
from dataclasses import replace
from . import test_revision_intervention as fixtures
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .banked_cue import BankedCue
from .prepared_banked_read import prepare
from .compact_prepared_read import compact

class CompactTest(unittest.TestCase):
    def test_exact_union_and_seal(self):
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();x=tuple([1.]+[0.]*63);y=tuple([0.,1.]+[0.]*62);z=tuple([0.,0.,1.]+[0.]*61)
        def make(p,k,v,count=3):return [CueObservation(f'{p}-{i}',v,k) for i in range(count)]
        a=fit_support(owner,make('f1',(7,),x),make('c1',(7,),x)+make('c1n',None,y),expected_owner=pin);s=BankedCue.start(a,expected_digest=a.digest());s=s.extend(owner,make('f2',(8,),y),make('c2',(8,),y)+make('cross',(7,),x),expected_owner=pin,expected_digest=s.digest());sp=s.digest();q=((x,),(y,),(x,y,x),(z,),(x,z))
        p=prepare(owner,s,expected_owner=pin,expected_cue=sp);c=compact(p,expected_plan=p.digest(),expected_owner=pin,expected_cue=sp);pp=c.digest();self.assertEqual(c.read_many(q,expected_owner=pin,expected_cue=sp,expected_plan=pp),p.read_many(q,expected_owner=pin,expected_cue=sp,expected_plan=p.digest()))
        bad=replace(c,pins=c.pins[::-1]);self.assertEqual(bad.read_many(q,expected_owner=pin,expected_cue=sp,expected_plan=bad.digest())[0].status,'foreign_generation')
        rev=owner.revoke('af-0',expected_digest=pin);self.assertEqual(c.read_many(q,expected_owner=rev.digest(),expected_cue=sp,expected_plan=pp)[0].status,'foreign_generation')
        with self.assertRaises(ValueError):compact(p,expected_plan='fake',expected_owner=pin,expected_cue=sp)
