import unittest
from dataclasses import replace
from . import test_revision_intervention as fixtures
from .cue_intervention import CueObservation,fit
from .cue_support import fit_support

class SupportTest(unittest.TestCase):
    def test_tighten_only_and_rebind(self):
        fixture=fixtures.RevisionTest();fixture.setUp();owner=fixture.build();pin=owner.digest()
        x=tuple([1.]+[0.]*63);y=tuple([0.,1.]+[0.]*62);near=tuple([.9,0.,.435889894]+[0.]*61);z=tuple([0.,0.,1.]+[0.]*61)
        def make(p,k,v,count=3):return [CueObservation(f'{p}-{i}',v,k) for i in range(count)]
        fr=make('fitx',(7,),x)+make('fity',(8,),y);cr=make('calx',(7,),x)+make('caly',(8,),y)+make('calz',None,z)
        base=fit(owner,fr,cr,expected_owner=pin);m=fit_support(owner,fr,cr,expected_owner=pin)
        self.assertEqual(base.route(near),(7,));self.assertIsNone(m.route(near));self.assertEqual(m.route(x),(7,));self.assertEqual(m.route(y),(8,))
        forged=replace(m,gates=base.gates);self.assertFalse(forged.current());self.assertIsNone(forged.route(x))
        new=owner.revoke('af-0',expected_digest=pin);re=m.refresh(owner,new,expected_old=pin,expected_new=new.digest(),expected_digest=m.digest());self.assertEqual(re.theta(),m.theta());self.assertEqual(re.read(new,(x,),expected_owner=new.digest(),expected_digest=re.digest()).status,'unknown')
        with self.assertRaises(ValueError):fit_support(owner,fr,cr,expected_owner=pin,slack=float('nan'))
