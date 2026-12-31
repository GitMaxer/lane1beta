"""Exact source-only Frontier lexical boundary controls."""
import unittest
import numpy as np
from source_only import cue_in, distinctive, rows, separate

class SourceOnlyTests(unittest.TestCase):
    def test_source_frequency_and_ambiguity(self):
        docs=[(0,w,t)for w in range(1,10)for t in(10,11)]
        found=distinctive(docs+docs+docs[:4])
        self.assertEqual(found,set(range(1,10)))
        self.assertEqual(cue_in([10,1,1],found),1)
        self.assertIsNone(cue_in([1,2],found))
        self.assertIsNone(cue_in([10,11],found))
    def test_norm_angle_and_direction(self):
        v,cue=np.eye(64)[:2]
        q=separate(2*v,cue)
        self.assertAlmostEqual(np.linalg.norm(q),2)
        self.assertAlmostEqual(q@cue,2*.85)
        self.assertGreater(q@v,0)
        self.assertIsNone(separate(cue,cue))
        self.assertIsNone(separate(-cue,cue))
    def test_invalid_source_vectors_and_bounds(self):
        v,cue=np.eye(64)[:2]
        for x in(np.zeros(64),np.full(64,np.nan),np.ones(63),np.full(64,1e308)):
            with np.errstate(over="ignore"),self.assertRaises(ValueError):
                separate(x,cue)
        for floor in(-1,0,1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):separate(v,cue,floor)
if __name__=="__main__":unittest.main()
