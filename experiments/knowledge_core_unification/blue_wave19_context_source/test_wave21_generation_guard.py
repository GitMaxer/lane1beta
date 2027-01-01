"""Wave21 stale source generation/axes and support-policy controls."""
import unittest
from unittest.mock import patch
from .fixture import design, source_fixture
from . import wave23_local_state as slow, wave23_local_state_fast as fast, wave23_direct_tuple as direct
from .wave23_prior_locality_v2 import compile_carry

class LocalGeneration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _,cls.source,_,_=design(11809)
        _,cls.cohorts,_,_=source_fixture(11809+17000)
    def test_exact_slow_fast(self):
        a=slow.compile(self.source,self.cohorts);b=fast.compile_fast(self.source,self.cohorts)
        self.assertEqual(a.digest(),b.digest())
        self.assertEqual(a.support_policy,(6,2,.85))
        other=fast.compile_fast(self.source,self.cohorts,min_fit=7)
        self.assertNotEqual(b.digest(),other.digest())
        self.assertNotEqual(b.support_policy,other.support_policy)
    def test_derived_authority_refuses_carrier_change(self):
        source=self.source;axes=source.axes
        # The source carrier is mutable; capture original axes during the
        # actual verified read. Change only carrier identity, not its owner.
        for module,fn in ((fast,fast.compile_fast),(direct,direct.compile)):
            old=module.read
            def swap(*args,**kw):
                result=old(*args,**kw);source.axes=tuple(reversed(axes));return result
            try:
                with patch.object(module,'read',swap), self.assertRaises(ValueError):
                    fn(source,self.cohorts)
            finally:source.axes=axes
        old=slow.evidence
        def swap_slow(*args,**kw):
            result=old(*args,**kw);source.axes=tuple(reversed(axes));return result
        try:
            with patch.object(slow,'evidence',swap_slow), self.assertRaises(ValueError):
                slow.compile(source,self.cohorts)
        finally:source.axes=axes
