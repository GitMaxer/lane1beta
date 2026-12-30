import copy,json,unittest
from pathlib import Path
from verify_phase_acquisition import check,feature_sha32
class PhaseReceiptTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw=json.loads((Path(__file__).parent/'PHASE_ACQ_7611.json').read_text())
    def test_exact_record(self):
        r=check(self.raw)
        self.assertEqual(r['arms']['phase_projected']['outcome']['held'],2)
    def test_raw_feature_corruption(self):
        x=copy.deepcopy(self.raw)
        x['arms']['phase_projected']['lessons'][0]['witnesses'][0]['feature'][0]+=.01
        with self.assertRaisesRegex(ValueError,'feature byte digest'):check(x)
    def test_teacher_feature_corruption(self):
        x=copy.deepcopy(self.raw)
        x['arms']['phase_projected']['lessons'][0]['credit'][0]['local']['feature'][0]+=.01
        with self.assertRaisesRegex(ValueError,'feature byte digest'):check(x)
    def test_duplicate_witness(self):
        x=copy.deepcopy(self.raw)
        y=x['arms']['phase_projected']['lessons'][0]['witnesses']
        y.append(copy.deepcopy(y[0]))
        with self.assertRaisesRegex(ValueError,'duplicate physical witness'):check(x)
    def test_foreign_cache_owner(self):
        x=copy.deepcopy(self.raw)
        x['arms']['phase_projected']['lessons'][0]['cache_stats']['owner_sha']='foreign'
        with self.assertRaisesRegex(ValueError,'cached current owner'):check(x)
    def test_missing_final_source(self):
        x=copy.deepcopy(self.raw)
        x['arms']['phase_projected']['evaluations']['2'].pop(x['AH'][0])
        with self.assertRaisesRegex(ValueError,'final source schedule'):check(x)
    def test_signed_zero(self):self.assertNotEqual(feature_sha32([0.]),feature_sha32([-0.]))
if __name__=='__main__':unittest.main()
