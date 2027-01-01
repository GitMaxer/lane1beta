"""Actual component qualification replay; original P58/P63/P64 and native code are immutable inputs."""
import os,json,unittest
from pathlib import Path
from run import run

class ResultTests(unittest.TestCase):
    def test_exact_frozen_scope(self):
        p=json.loads(Path(__file__).with_name('RESULTS.json').read_text())
        s=p['summary']
        self.assertEqual(s['paired_appends_and_edits'],60)
        self.assertEqual(s['exact_paired_stock_bank_and_reads'],60)
        self.assertEqual(s['exact_paired_restores'],60)
        self.assertEqual(s['same_scope_lineages'],60)
        self.assertEqual(s['total_role_read_tuples'],960)
        self.assertEqual(s['untouched_clean_trace_column_exact'],180)
        self.assertEqual(s['untouched_raw_unbound_changed'],180)
        self.assertEqual(s['negative_checks'],56)
        self.assertEqual(s['old_full_scores_changed_after_commit'],0)
        self.assertEqual(s['usage_overlap_old_rows'],0)
        self.assertEqual(s['usage_overlap_substantive_old_full_query'],0)
        self.assertFalse(p['release_permitted'])
        self.assertEqual(p['new_physical_ticks'],0)
    @unittest.skipUnless(os.environ.get('P74_ARCHIVE') and os.environ.get('P74_ASSETS'),'set pinned archive/assets')
    def test_all_actual_cases_replay(self):
        got=run(Path(os.environ['P74_ARCHIVE']),Path(os.environ['P74_ASSETS']))
        want=json.loads(Path(__file__).with_name('RESULTS.json').read_text())
        self.assertEqual(json.loads(json.dumps(got)),want)

if __name__=='__main__':unittest.main()
