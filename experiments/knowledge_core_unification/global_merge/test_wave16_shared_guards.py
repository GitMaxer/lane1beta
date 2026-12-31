"""Cross-donor shared contract guards and output-only bound."""
import unittest
from dataclasses import replace
from ..hkb.contract import MAX_BYTES,MAX_READ_BYTES,encode,decode
from ..hkb.bound_world import world,calibration,HOME
from ..hkb.trajectory import freeze
from ..hkb.superposition import Memory
from .unified_read import UnifiedFrame
from .experience_core import CandidateFrame

class SharedGuards(unittest.TestCase):
    def test_large_generated_nested_output_not_input(self):
        raw=encode({"auth":"candidate_only","values":["x"*256]*300})
        self.assertGreater(len(raw),MAX_BYTES)
        with self.assertRaises(ValueError):decode(raw)
        self.assertEqual(decode(raw,MAX_READ_BYTES)["auth"],"candidate_only")
        f=UnifiedFrame("q","a","m","t","candidate",raw,raw)
        self.assertFalse(decode(f.wire(),MAX_READ_BYTES)["execution_permitted"])
        c=CandidateFrame("g","a",raw,"candidate",None)
        self.assertFalse(decode(c.wire(),MAX_READ_BYTES)["execution_permitted"])
        over=encode({"values":"x"*MAX_READ_BYTES})
        with self.assertRaises(ValueError):replace(f,navigation=over).wire()
        # Each nested part is valid but the aggregate must still be bounded.
        half=encode({"values":"x"*(MAX_READ_BYTES//2)})
        self.assertIsNotNone(decode(half,MAX_READ_BYTES))
        with self.assertRaisesRegex(ValueError,"generated unified frame budget"):
            replace(f,navigation=half,trajectory=half).wire()
    def test_program_content_and_stale_generation(self):
        cal,_,_=calibration(10219);t=freeze(cal,HOME,("a","b"))
        self.assertTrue(t.current() and t.content_current())
        self.assertFalse(replace(t,digest="0"*64).content_current())
        w=world(10223,12);m=Memory.acquire(w.body,("sense",))
        self.assertTrue(m.content_current())
        with self.assertRaises(ValueError):replace(m,epoch=-2).refresh()
