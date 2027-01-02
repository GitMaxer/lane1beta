"""Independent frozen artifact audit checks, no new actual HKB/native."""
import gzip,json,unittest,os
from pathlib import Path
from fractions import Fraction as F
try:
    from .audit_shifted_voi_768 import audit,audit_rows,PINS_768,upper_cp
except ImportError:
    from audit_shifted_voi_768 import audit,audit_rows,PINS_768,upper_cp
ROOT=os.environ.get('GOA_FROZEN_VOI_AUDIT_ARCHIVES')
REF=os.environ.get('GOA_U16_EXTERNAL_REFERENCE')
MANIFEST=os.environ.get('GOA_U16_EXTERNAL_MANIFEST')

class Test768(unittest.TestCase):
    def test_exact_risk(self):
        self.assertEqual(upper_cp(59,0,F(1,320)),F(93141,10**6))
        self.assertEqual(upper_cp(23,0,F(1,320)),F(221820,10**6))

    @unittest.skipUnless(ROOT and REF and MANIFEST,'requires independently pinned external frozen archives and HKB reference')
    def test_independent_metadata_and_veto(self):
        x=audit(Path(ROOT),Path(REF),Path(MANIFEST))['results']
        self.assertFalse(x['diagnostic_gate_pass'])
        self.assertEqual(x['risk']['switched_owners'],59)
        self.assertEqual(x['counts']['oracle_subset_planned'],192)
        self.assertEqual(x['counts']['reveals'],1855)
        loss=x['completion_losses'][0]
        self.assertEqual((loss['seed'],loss['switched'],loss['oracle_subset']), (759031,False,False))
        self.assertFalse(loss['guard_bucket_supported'])
        self.assertEqual(loss['selected_action']['features']['upper'],0)
        self.assertEqual(loss['completion_action']['gain'],1)
        self.assertTrue(loss['third_action_unresolved'])

    @unittest.skipUnless(ROOT,'requires exact frozen metadata')
    def test_tampered_predetermined_subset_or_preaction_selection_refused(self):
        root=Path(ROOT);d=json.loads(gzip.decompress((root/'U16_SHIFTED_BROAD_VOI_RESULTS.json.gz').read_bytes()))
        p=json.loads((root/'U16_FROZEN_SWITCH_POLICY.json').read_bytes())
        table={tuple(k):v for k,v in p['learned_table']}
        rows=d['rows']
        bad=list(rows);bad[0]=dict(rows[0],oracle_subset=False)
        with self.assertRaises(AssertionError):audit_rows(bad,table)
        bad=list(rows);bad[0]=dict(rows[0],selected_before_outcome={})
        with self.assertRaises(AssertionError):audit_rows(bad,table)
        bad=list(rows);bad[0]=dict(rows[0],seed=999)
        with self.assertRaises(AssertionError):audit_rows(bad,table)

if __name__=='__main__':unittest.main()
