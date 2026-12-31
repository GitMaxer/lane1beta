"""Regression: a changed label does not make a new experimental panel."""
import unittest
from .native_panel import CUES,WAVE16_SEEDS,WAVE16_CUES,panel_identity

class PanelTest(unittest.TestCase):
    def test_existing_replay_not_replication(self):
        x=panel_identity(WAVE16_SEEDS,WAVE16_CUES)
        self.assertEqual(x,panel_identity(WAVE16_SEEDS,WAVE16_CUES))
        self.assertFalse(x['replication_requested'])
        self.assertEqual(x['ingress'],'post_temporal_codec_direct_cortical_step')
        with self.assertRaises(ValueError):panel_identity(WAVE16_SEEDS,WAVE16_CUES,True)
    def test_fresh_panel_requires_both(self):
        fresh=(11003,11027,11047)
        cues=('Read the calibration.','What is the sample condition?','State the latest observation.','Which value was measured?')
        for s,c in ((fresh,WAVE16_CUES),(WAVE16_SEEDS,cues),(fresh,CUES),(fresh[:2],cues)):
            with self.assertRaises(ValueError):panel_identity(s,c,True)
        r=panel_identity(fresh,cues,True)
        self.assertTrue(r['replication_requested'])
        self.assertNotEqual(r['panel_sha256'],panel_identity(fresh,cues[::-1],True)['panel_sha256'])
    def test_duplicates_invalid(self):
        for s in ((1,1),(True,),(0,),(-1,)):
            with self.assertRaises(ValueError):panel_identity(s,WAVE16_CUES)
        with self.assertRaises(ValueError):panel_identity((1,),('a','b','c',' a '))
        with self.assertRaises(ValueError):panel_identity((1,),('a','b','c',None))
