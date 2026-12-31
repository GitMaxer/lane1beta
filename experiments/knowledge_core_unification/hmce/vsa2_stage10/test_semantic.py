import unittest
import numpy as np
from .factors import corpus,field,combine,NAMES,AXES,equal
from .axis_geometry import WINDOWS,feature
class Semantic(unittest.TestCase):
    def test_combinations_unseen_and_masks(self):
        rows=corpus();self.assertEqual(len(rows),90)
        split={k:{tuple(f.rows for f in fs) for g,p,t,fs in rows if p==k} for k in ('fit','cal','held')}
        for k in split:self.assertEqual(len(split[k]),18)
        self.assertTrue(split['held'].isdisjoint(split['fit']|split['cal']))
        self.assertEqual(split['held'],{tuple(f.rows for f in fs) for g,p,t,fs in rows if p=='held_synonym'})
        self.assertEqual(len({t for g,p,t,fs in rows}),90)
        for g,p,t,fs in rows:
            f=combine(fs)
            if p.endswith('unknown'):self.assertIsNone(f)
            else:self.assertEqual(f.mask.bit_count(),4)
    def test_refuse_missing_conflicting_axes(self):
        f=field(0,0);self.assertIsNone(combine([f,None,field(2,0),field(3,0)]))
        self.assertIsNone(combine([f,f,field(2,0),field(3,0)]))
        self.assertTrue(equal(f,field(0,0)));self.assertFalse(equal(f,field(0,1)))
    def test_feature_mode_unknown_is_not_hybrid_alias(self):
        with self.assertRaises(ValueError):feature((np.zeros(64),np.zeros(768)),'not-a-mode')
if __name__=='__main__':unittest.main()
