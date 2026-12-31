import unittest
from . import test_revision_intervention as fixtures
from .cue_intervention import CueObservation,fit
from .cue_support import fit_support
from .banked_cue import BankedCue

class BankTest(unittest.TestCase):
    def test_exact_old_proof_and_conflict_quarantine(self):
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();x=tuple([1.]+[0.]*63);y=tuple([0.,1.]+[0.]*62)
        def make(p,k,v,count=3):return [CueObservation(f'{p}-{i}',v,k) for i in range(count)]
        base=fit_support(owner,make('f1',(7,),x),make('c1',(7,),x)+make('c1n',None,y),expected_owner=pin);stack=BankedCue.start(base,expected_digest=base.digest());before=stack.read(owner,(x,),expected_owner=pin,expected_digest=stack.digest())
        n=stack.extend(owner,make('f2',(8,),y),make('c2',(8,),y)+make('c2old',(7,),x),expected_owner=pin,expected_digest=stack.digest())
        self.assertEqual(n.banks[0].theta(),base.theta());self.assertEqual(n.read(owner,(x,),expected_owner=pin,expected_digest=n.digest()),before);self.assertEqual(n.read(owner,(y,),expected_owner=pin,expected_digest=n.digest()).vector,f.b)
        collision=stack.extend(owner,make('f3',(8,),x),make('c3',(8,),x)+make('c3old',(7,),x),expected_owner=pin,expected_digest=stack.digest());self.assertEqual(collision.read(owner,(x,),expected_owner=pin,expected_digest=collision.digest()).status,'unknown')
        with self.assertRaises(ValueError):stack.extend(owner,make('f1',(8,),y),make('c3',(8,),y),expected_owner=pin,expected_digest=stack.digest())
    def test_owner_type_and_derived_seal(self):
        from dataclasses import replace
        from .revision_intervention import Owner
        from .local_chart_revision import LocalChartOwner
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();x=tuple([1.]+[0.]*63)
        fr=[CueObservation(f'f{i}',x,(7,)) for i in range(3)];cr=[CueObservation(f'c{i}',x,(7,)) for i in range(3)]
        base=fit_support(owner,fr,cr,expected_owner=pin);stack=BankedCue.start(base,expected_digest=base.digest());bad=replace(stack,vetoes=((x,'fake'),));self.assertFalse(bad.current());self.assertEqual(bad.read(owner,(x,),expected_owner=pin,expected_digest=bad.digest()).status,'foreign_generation')
        class Unsupported(Owner):pass
        u=Unsupported(256)
        with self.assertRaises(ValueError):fit_support(u,fr,cr,expected_owner=u.digest())
        local=LocalChartOwner(256)
        with self.assertRaises(ValueError):stack.refresh(owner,local,expected_old=pin,expected_new=local.digest(),expected_digest=stack.digest())
