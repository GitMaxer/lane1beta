"""Frozen scope checks and independently rerun all exact archived component cases."""
import json,os,unittest
from pathlib import Path
from run import run

class RevisionTests(unittest.TestCase):
    def test_explicit_blocked_scope(self):
        p=json.loads(Path(__file__).with_name('RESULTS.json').read_text())
        s=p['summary']
        self.assertEqual(s['actual_revocations'],60)
        self.assertEqual(s['revoked_old_native_same_lease_refusals'],60)
        self.assertEqual(s['historical_raw_row_and_frame_bytes_exact'],60)
        self.assertEqual(s['independent_new_current_versions'],60)
        self.assertEqual(s['same_original_pilot_lineage'],60)
        self.assertEqual(s['exact_native_bank_and_dense_role'],60)
        self.assertEqual(s['active_and_historical_role_tuples'],720)
        self.assertEqual(s['negative_checks'],50)
        self.assertEqual(s['actual_same_scope_version_append_blocked'],2)
        self.assertFalse(p['release_permitted'])
        self.assertEqual(p['new_physical_ticks'],0)
        self.assertTrue(all(not r['execution_permitted'] and r['old_scope']!=r['new_scope'] and r['new_revision']==r['old_revision']+1 for r in p['cases']))
    @unittest.skipUnless(os.environ.get('P81_ARCHIVE') and os.environ.get('P81_ASSETS'),'set verified native archive and BPE assets')
    def test_actual_scope_all_cases_replay(self):
        result=run(Path(os.environ['P81_ARCHIVE']),Path(os.environ['P81_ASSETS']))
        frozen=json.loads(Path(__file__).with_name('RESULTS.json').read_text())
        self.assertEqual(json.loads(json.dumps(result)),frozen)

if __name__=='__main__':unittest.main()
