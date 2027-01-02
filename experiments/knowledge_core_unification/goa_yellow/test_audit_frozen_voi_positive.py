"""Small independent archive audit unit controls; fixtures are metadata only."""
import gzip,json,unittest,os
from pathlib import Path
from fractions import Fraction as F
from dataclasses import replace
try:
    from .audit_frozen_voi_positive import (audit,read_pinned,PINS,rebuild_table,frozen_policy,audit_panel,upper_cp,lower_cp)
except ImportError:
    from audit_frozen_voi_positive import (audit,read_pinned,PINS,rebuild_table,frozen_policy,audit_panel,upper_cp,lower_cp)
# Explicit environment paths for independent evidence; no default private path.
ROOT=os.environ.get('GOA_FROZEN_VOI_AUDIT_ARCHIVES')
REF=os.environ.get('GOA_U16_EXTERNAL_REFERENCE')
MANIFEST=os.environ.get('GOA_U16_EXTERNAL_MANIFEST')

class TestAudit(unittest.TestCase):
    def test_exact_conditional_zero_failures(self):
        self.assertEqual(upper_cp(42,0,F(1,320)),F(128328,10**6))
        self.assertEqual(lower_cp(42,20,F(1,320))-upper_cp(42,0,F(1,320)),F(139882,10**6))
        self.assertEqual(upper_cp(12,0,F(1,320)),F(381646,10**6))

    @unittest.skipUnless(ROOT and REF and MANIFEST,'requires independently pinned external frozen archives and HKB reference')
    def test_complete_metadata_and_source_pin_replay(self):
        z=audit(Path(ROOT),Path(REF),Path(MANIFEST))
        self.assertTrue(z['fit_table_exact'])
        self.assertFalse(z['production_admitted'])
        self.assertFalse(z['actual_row_proof_replayed'])
        self.assertEqual(z['cohort']['counts']['switches'],42)
        self.assertEqual(z['broad']['counts']['switches'],12)
        self.assertEqual(z['cohort']['counts']['shadow_parity']+z['broad']['counts']['shadow_parity'],830)

    @unittest.skipUnless(ROOT,'requires independently pinned frozen archive')
    def test_corrupted_switch_and_illegal_outcome_fail(self):
        root=Path(ROOT)
        p=json.loads(read_pinned(root,'U16_FROZEN_SWITCH_POLICY.json'))
        table={tuple(k):v for k,v in p['learned_table']}
        d=json.loads(gzip.decompress(read_pinned(root,'U16_SWITCH_COHORT_RESULTS.json.gz')))
        # Change only a throwaway in-memory copy, never the source archive.
        rows=d['cohort'];q=next(i for i,r in enumerate(rows) if r.get('switched'))
        bad=list(rows);bad[q]=dict(rows[q],switched=False)
        with self.assertRaises(AssertionError):audit_panel(bad,table,True)
        q=next(i for i,r in enumerate(rows) if r['eligible'] and not r['switched'])
        bad=list(rows);r=rows[q];actions=list(r['actions']);actions[0]=dict(actions[0],gain=0)
        bad[q]=dict(r,actions=actions)
        with self.assertRaises(AssertionError):audit_panel(bad,table,True)
        fs=tuple(a['features'] for a in rows[q]['actions'])
        self.assertEqual(frozen_policy(fs,table),(r['champion_action'],r['policy_action'],r['switched']))

if __name__=='__main__':unittest.main()
