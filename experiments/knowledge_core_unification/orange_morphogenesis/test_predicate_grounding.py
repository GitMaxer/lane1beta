import unittest
from dataclasses import replace
import numpy as np
from ..hkb.bound_world import paired
from .predicate_grounding import Owner,code,fingerprint,FACET

def packet(who,g,v,r=0):
    return paired("obs-"+who,g,"fit",who,"affordance","sensor",{},
                  {FACET:(0.,0.,1.) if v else (1.,0.,0.)},revision=r)

class PredicateGroundingTests(unittest.TestCase):
    def test_source_update_fixed_lexical_cue_and_flat_parity(self):
        for width in (256,512):
            o=Owner(("p","q"),width=width)
            rng=np.random.default_rng(width)
            cue=rng.normal(size=(2,64));other=rng.normal(size=(1,64))
            self.assertEqual(o.read(cue).status,"unknown")
            p=o.write(packet("p","red",True),cue)
            self.assertEqual(o.read(cue).status,"insufficient_evidence")
            p=o.write(packet("p","blue",True),cue)
            self.assertEqual(o.read(cue).status,"qualified")
            self.assertEqual(o.read(cue).status,o.read(cue,flat=True).status)
            self.assertEqual(o.read(other).status,"unknown")
            prev=o.entries["p"]
            o.write(packet("p","red",False,1),cue,expected_prior=0)
            self.assertEqual(o.read(cue).status,"disputed")
            o.write(packet("p","blue",False,1),cue,expected_prior=0)
            self.assertEqual(o.read(cue).status,"unsupported")
            self.assertEqual(o.entries["p"].code,prev.code)
            o.revoke(o.entries["p"].pins[0])
            self.assertEqual(o.read(cue).status,"insufficient_evidence")

    def test_lexical_alias_and_forged_binding_refused(self):
        o=Owner(("p","q"))
        rng=np.random.default_rng(42);a=rng.normal(size=(1,64));b=rng.normal(size=(1,64))
        for g in ("r","b"):o.write(packet("p",g,True),a)
        state=o.body.dumps()
        with self.assertRaises(ValueError):o.write(packet("q","r",True),a)
        with self.assertRaises(ValueError):o.write(packet("p","r",False,1),b,expected_prior=0)
        self.assertEqual(state,o.body.dumps())
        e=o.entries["p"]
        o.entries["p"]=replace(e,lexical=fingerprint(b),code=code(b,o.width,o.seed))
        self.assertEqual(o.read(b).status,"foreign_binding")
        self.assertEqual(o.read(a).status,"unknown")

if __name__=="__main__":
    unittest.main()
