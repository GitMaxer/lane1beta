"""Frozen hard-zero metadata and exact no-action oracle/refusal controls."""
import gzip,json,unittest,os
from pathlib import Path
from fractions import Fraction as F
try:
    from .audit_zero_filter_voi_768 import audit,audit_rows,filtered_choices,oracle_choice,upper_cp
except ImportError:
    from audit_zero_filter_voi_768 import audit,audit_rows,filtered_choices,oracle_choice,upper_cp
ROOT=os.environ.get('GOA_FROZEN_VOI_AUDIT_ARCHIVES')
REF=os.environ.get('GOA_U16_EXTERNAL_REFERENCE')
MANIFEST=os.environ.get('GOA_U16_EXTERNAL_MANIFEST')

class TestZero768(unittest.TestCase):
    def test_exact_conditional_loss_upper(self):
        self.assertEqual(upper_cp(60,0,F(1,320)),F(91662,10**6))
        self.assertEqual(oracle_choice({'actions':[{'gain':0,'external':17,'post_work':10}]}),None)
        self.assertEqual(oracle_choice({'actions':[{'gain':1,'external':17,'post_work':10}]}),0)
        self.assertEqual(filtered_choices((),{}),(None,None,False))

    @unittest.skipUnless(ROOT and REF and MANIFEST,'requires independently pinned external frozen archives and HKB reference')
    def test_exact_fresh_gate_and_negative_controls(self):
        d=audit(Path(ROOT),Path(REF),Path(MANIFEST))
        self.assertTrue(d['previous_gate_history_preserved'])
        self.assertFalse(d['row_proof_independently_replayed'])
        self.assertFalse(d['production_admitted'])
        z=d['results']
        self.assertTrue(z['strict_diagnostic_gate'])
        self.assertEqual((z['switch_wins'],z['switch_ties'],z['risk']['switched_loss_owners']),(29,31,0))
        self.assertLess(z['risk']['paired_mean_gain_lower'],0)
        self.assertEqual(z['max_precharged_fee'],255)
        self.assertEqual(z['filters']['positive_upper_replacement_zero_actual_gain'],3)
        self.assertEqual(z['filters']['filtered_learner_positive_upper_zero_gain'],198)
        self.assertEqual(z['filters']['oracle_no_action'],136)
        self.assertEqual(z['retrospective_signature_ceiling']['best_same_signature_hindsight'],600)

    @unittest.skipUnless(ROOT,'requires exact frozen metadata')
    def test_tampered_zero_or_extra_fee_refused(self):
        root=Path(ROOT);d=json.loads(gzip.decompress((root/'U16_ZERO_FILTER_VOI_RESULTS.json.gz').read_bytes()))
        policy=json.loads((root/'U16_FROZEN_SWITCH_POLICY.json').read_bytes())
        table={tuple(k):v for k,v in policy['learned_table']}
        rows=d['rows']
        bad=list(rows);bad[0]=dict(rows[0],cheap_fee=512)
        with self.assertRaises(AssertionError):audit_rows(bad,table)
        q=next(i for i,r in enumerate(rows) if any(a['features']['upper']==0 for a in r['actions']))
        r=rows[q];a=list(r['actions']);j=next(i for i,v in enumerate(a) if v['features']['upper']==0)
        a[j]=dict(a[j],gain=1,quality=r['base_quality']+1);bad=list(rows);bad[q]=dict(r,actions=a)
        with self.assertRaises(AssertionError):audit_rows(bad,table)

if __name__=='__main__':unittest.main()
