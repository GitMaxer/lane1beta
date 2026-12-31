import unittest
from dataclasses import replace
from . import test_revision_intervention as fixtures
from .cue_intervention import CueObservation
from .cue_support import fit_support
from .banked_cue import BankedCue
from .prepared_banked_read import prepare

class PrepareTest(unittest.TestCase):
    def test_exact_and_forged_stale(self):
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();x=tuple([1.]+[0.]*63);y=tuple([0.,1.]+[0.]*62);z=tuple([0.,0.,1.]+[0.]*61)
        def make(p,k,v,count=3):return [CueObservation(f'{p}-{i}',v,k) for i in range(count)]
        b=fit_support(owner,make('f1',(7,),x),make('c1',(7,),x)+make('c1n',None,y),expected_owner=pin);s=BankedCue.start(b,expected_digest=b.digest());s=s.extend(owner,make('f2',(8,),y),make('c2',(8,),y)+make('cross',(7,),x),expected_owner=pin,expected_digest=s.digest());sp=s.digest();q=((x,),(y,),(x,y,x),(z,),(x,z))
        p=prepare(owner,s,expected_owner=pin,expected_cue=sp);pp=p.digest();self.assertEqual(p.read_many(q,expected_owner=pin,expected_cue=sp,expected_plan=pp),tuple(s.read(owner,r,expected_owner=pin,expected_digest=sp) for r in q))
        new=owner.revoke('af-0',expected_digest=pin);self.assertEqual(p.read_many(q,expected_owner=new.digest(),expected_cue=sp,expected_plan=pp)[0].status,'foreign_generation')
        forged=replace(p,aliases=p.aliases[::-1]);self.assertEqual(forged.read_many(q,expected_owner=pin,expected_cue=sp,expected_plan=forged.digest())[0].status,'foreign_generation')
        with self.assertRaises(ValueError):prepare(new,s,expected_owner=new.digest(),expected_cue=sp)
        with self.assertRaises(ValueError):p.read_many(((z[:63],),),expected_owner=pin,expected_cue=sp,expected_plan=pp)

    def test_conflict_veto_exact(self):
        f=fixtures.RevisionTest();f.setUp();owner=f.build();pin=owner.digest();x=tuple([1.]+[0.]*63)
        def make(p,k,v,count=3):return [CueObservation(f'{p}-{i}',v,k) for i in range(count)]
        base=fit_support(owner,make('f1',(7,),x),make('c1',(7,),x),expected_owner=pin);s=BankedCue.start(base,expected_digest=base.digest());s=s.extend(owner,make('f3',(8,),x),make('c3',(8,),x)+make('c3old',(7,),x),expected_owner=pin,expected_digest=s.digest());assert s.vetoes
        p=prepare(owner,s,expected_owner=pin,expected_cue=s.digest());r=p.read_many(((x,),),expected_owner=pin,expected_cue=s.digest(),expected_plan=p.digest());self.assertEqual(r,(s.read(owner,(x,),expected_owner=pin,expected_digest=s.digest()),));self.assertEqual(r[0].status,'unknown')
