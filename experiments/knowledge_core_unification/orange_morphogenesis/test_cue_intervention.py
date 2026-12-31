import unittest
from . import test_revision_intervention as fixtures
from .cue_intervention import CueObservation,fit

class CueTest(unittest.TestCase):
    def test_numeric_only_and_generation(self):
        fixture=fixtures.RevisionTest();fixture.setUp();owner=fixture.build();pin=owner.digest()
        x=tuple([1.]+[0.]*63);y=tuple([0.,1.]+[0.]*62);z=tuple([0.,0.,1.]+[0.]*61)
        def make(p,k,v,count=3):return [CueObservation(f'{p}-{i}',v,k) for i in range(count)]
        fr=make('fitx',(7,),x)+make('fity',(8,),y);cr=make('calx',(7,),x)+make('caly',(8,),y)+make('calz',None,z)
        m=fit(owner,fr,cr,expected_owner=pin);p=m.digest()
        self.assertEqual(m.read(owner,(x,y),expected_owner=pin,expected_digest=p).vector,tuple(a+b for a,b in zip(fixture.a,fixture.b)))
        self.assertEqual(m.read(owner,(z,),expected_owner=pin,expected_digest=p).status,'unknown')
        old=owner.revoke('af-0',expected_digest=pin)
        self.assertEqual(m.read(old,(x,),expected_owner=old.digest(),expected_digest=p).status,'foreign_generation')
        refreshed=m.refresh(owner,old,expected_old=pin,expected_new=old.digest(),expected_digest=p)
        self.assertEqual(refreshed.theta(),m.theta());self.assertEqual(refreshed.read(old,(x,),expected_owner=old.digest(),expected_digest=refreshed.digest()).status,'unknown')
        self.assertEqual(refreshed.read(old,(y,),expected_owner=old.digest(),expected_digest=refreshed.digest()).vector,fixture.b)
        with self.assertRaises(ValueError):fit(owner,fr,cr+[fr[0]],expected_owner=pin)
    def test_collision_refusal(self):
        fixture=fixtures.RevisionTest();fixture.setUp();owner=fixture.build();pin=owner.digest();x=tuple([1.]+[0.]*63)
        fr=[CueObservation(f'f{i}',x,(7 if i<3 else 8,)) for i in range(6)];cr=[CueObservation(f'c{i}',x,(7 if i<3 else 8,)) for i in range(6)]
        m=fit(owner,fr,cr,expected_owner=pin);self.assertEqual(m.read(owner,(x,),expected_owner=pin,expected_digest=m.digest()).status,'unknown')
