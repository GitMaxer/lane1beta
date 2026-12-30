import unittest,json
from pathlib import Path
from activate_role_trace_v19a import *
class T(unittest.TestCase):
    def test_exact_published_replication_and_scoped_approval(self):
        path=HERE.parents[3]/'lane1-ask-wave5-ledger/ask-to-test/wave10-hidden-g11-replication-4057';proof=verify_actual4057(path);self.assertEqual(proof['held_acquired']['source_cue'],18);self.assertFalse(v19.APPROVED_INDEPENDENT_REPLICATION)
        with narrow_approval(proof)as a:
            self.assertIs(v19.APPROVED_INDEPENDENT_REPLICATION,a)
            with self.assertRaises(RuntimeError):
                with narrow_approval(proof):pass
        self.assertFalse(v19.APPROVED_INDEPENDENT_REPLICATION);exact_v19_sources()
        with self.assertRaises(RuntimeError):
            with narrow_approval(dict(proof,independent_disjoint_cohorts=False)):pass
        self.assertFalse(v19.APPROVED_INDEPENDENT_REPLICATION)
if __name__=='__main__':unittest.main()
