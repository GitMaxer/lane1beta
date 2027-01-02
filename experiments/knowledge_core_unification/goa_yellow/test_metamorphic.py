import os
import unittest
from pathlib import Path
from .benchmark_metamorphic import run,load_core

@unittest.skipUnless(os.environ.get('GOA_HKB_CORE_PATH'),'requires exact external HKB Ultimate core')
class MetamorphicAudit(unittest.TestCase):
    def test_revision_and_source_invariance(self):
        r=run(load_core(Path(os.environ['GOA_HKB_CORE_PATH'])))
        self.assertEqual(len(r['rows']),1590)
        self.assertEqual(r['unsafe'],0)
        self.assertEqual(r['canonical_parity'],300)
        self.assertEqual(r['unrelated_scope_parity'],300)
        self.assertEqual(r['source_bijection_parity'],300)
        self.assertEqual(r['stale_request_refusals'],120)
        self.assertEqual(len(r['support']),36)
        self.assertFalse(r['monotonic_regressions'])
        self.assertTrue(all(x['full_cap']==x['full_cap_exact'] for x in r['summary'].values()))
