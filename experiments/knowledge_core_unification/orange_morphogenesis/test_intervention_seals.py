import unittest
from dataclasses import replace
from . import test_revision_intervention as fixtures
from .cue_intervention import CueObservation,fit
from .intervention_geometry import fit as simple
from .lowrank_intervention import fit as lowrank
from . import test_intervention_geometry as simple_fixture

class DerivedSealTests(unittest.TestCase):
    def test_owner_replace_rehash(self):
        f=fixtures.RevisionTest();f.setUp();o=f.build()
        bad=replace(o,aliases=(replace(o.aliases[0],sign=-o.aliases[0].sign),)+o.aliases[1:]);self.assertFalse(bad.current())
        self.assertEqual(bad.predict(((7,),),expected_digest=bad.digest()).status,'foreign_generation')
        with self.assertRaises(ValueError):bad.revoke('af-0',expected_digest=bad.digest())
    def test_cue_replace_rehash(self):
        f=fixtures.RevisionTest();f.setUp();o=f.build();x=tuple([1.]+[0.]*63);y=tuple([0.,1.]+[0.]*62)
        fr=[CueObservation(f'f{i}',x if i<3 else y,(7 if i<3 else 8,)) for i in range(6)];cr=[CueObservation(f'c{i}',x if i<3 else y,(7 if i<3 else 8,)) for i in range(6)]
        router=fit(o,fr,cr,expected_owner=o.digest());bad=replace(router,anchors=tuple((k,v) for (k,_),(_,v) in zip(router.anchors,reversed(router.anchors))))
        self.assertFalse(bad.current());self.assertEqual(bad.read(o,(x,),expected_owner=o.digest(),expected_digest=bad.digest()).status,'foreign_generation')
    def test_simple_rehash(self):
        f,c,a,b=simple_fixture.InterventionTests().build();o=simple(f,c);o.rows=tuple(reversed(o.rows));self.assertFalse(o.current());self.assertEqual(o.predict(((7,),),expected_digest=o.digest()).status,'foreign_generation')
    def test_lowrank_replace(self):
        f,c,a,b=simple_fixture.InterventionTests().build();o=lowrank(f,c);bad=replace(o,evidence=('forged',));self.assertFalse(bad.current());self.assertEqual(bad.predict(((7,),),expected_digest=bad.digest()).status,'foreign_generation')
