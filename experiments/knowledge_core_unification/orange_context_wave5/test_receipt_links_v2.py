"""Adversarial consistency and actual archived receipt fixtures."""
import copy,json,unittest
from pathlib import Path
from verify_receipt_links_v2 import phase,relation,partial_balanced
from verify_phase_acquisition import check as historical_phase
from verify_relation_acquisition import verify as historical_relation

class ReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        p=Path(__file__).parent
        cls.a=json.loads((p/'PHASE_ACQ_7611.json').read_text())
        cls.b=json.loads((p/'PHASE_ACQ_7613.json').read_text())
        cls.r=json.loads((p/'REL_ACQ_7611.json').read_text())
        cls.partial=json.loads((p/'PHASE_BALANCED_7613.json').read_text())
    def correct(self,x):
        return next(v for v in x['arms']['phase_projected']['evaluations']['2'].values()if v['correct'])
    def test_receipts(self):
        for x in (self.a,self.b):phase(x)
        relation(self.r)
        self.assertEqual(partial_balanced(self.partial,self.b),dict(status='partial_training_only',native_scored=16,train_ticks=64,witness_ticks=80,positive_balanced=8,root_restored=True,final_evaluation_complete=False))
    def test_changed_expected_token(self):
        x=copy.deepcopy(self.a);self.correct(x)['expected_ids'][0]=11;historical_phase(x)
        with self.assertRaisesRegex(ValueError,'target not tied'):phase(x)
    def test_changed_target_and_winner(self):
        x=copy.deepcopy(self.a);r=self.correct(x)['rows'][0];r['target']=r['winner']=11;historical_phase(x)
        with self.assertRaisesRegex(ValueError,'target not tied'):phase(x)
    def test_wrong_prefix(self):
        x=copy.deepcopy(self.a);self.correct(x)['rows'][1]['prefix']=[11];historical_phase(x)
        with self.assertRaisesRegex(ValueError,'committed prefix'):phase(x)
    def test_wrong_score_digest(self):
        x=copy.deepcopy(self.a);self.correct(x)['rows'][0]['scores_sha']='a'*64;historical_phase(x)
        with self.assertRaisesRegex(ValueError,'score/read/position'):phase(x)
    def test_wrong_position(self):
        x=copy.deepcopy(self.a);self.correct(x)['rows'][0]['position']=9;historical_phase(x)
        with self.assertRaisesRegex(ValueError,'score/read/position'):phase(x)
    def test_wrong_phase_summary(self):
        x=copy.deepcopy(self.a);x['arms']['phase_projected']['outcome']['train']=4;historical_phase(x)
        with self.assertRaisesRegex(ValueError,'phase outcome summary'):phase(x)
    def test_wrong_B_summary(self):
        x=copy.deepcopy(self.r);x['B_arms']['guarded_waterfill']['outcome']['B_correct']=6;historical_relation(x)
        with self.assertRaisesRegex(ValueError,'B summary'):relation(x)
    def test_wrong_teacher_pre_score(self):
        x=copy.deepcopy(self.a);x['arms']['phase_projected']['lessons'][0]['credit'][0]['local']['pre_score_sha']='a'*64;historical_phase(x)
        with self.assertRaisesRegex(ValueError,'teacher actual pre-score'):phase(x)
    def test_partial_no_final(self):
        x=copy.deepcopy(self.partial);x['arms']['phase_balanced']['evaluations']['2']=self.b['arms']['phase_projected']['evaluations']['2']
        with self.assertRaisesRegex(ValueError,'partial fixed completed'):partial_balanced(x,self.b)
    def test_partial_wrong_root(self):
        x=copy.deepcopy(self.partial);x['root_sha']='a'*64
        with self.assertRaisesRegex(ValueError,'same initial root'):partial_balanced(x,self.b)
if __name__=='__main__':unittest.main()
