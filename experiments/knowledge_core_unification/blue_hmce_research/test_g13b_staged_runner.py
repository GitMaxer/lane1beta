import json,unittest,copy
from run_g13b_staged_native import PACKET,cohort,absence
class Tests(unittest.TestCase):
 def test_preregistered_fixed_pairs(self):
  p=json.loads(PACKET.read_text());w=cohort(p);self.assertEqual(len(w),8);self.assertEqual({r['group']for r in w},{0,1,2,4});self.assertTrue(all(r['bits'][1:]==[0,0]for r in w))
 def test_actual_absence_receipt_fixture_only(self):
  s=cohort(json.loads(PACKET.read_text()))[0];p=dict(actual=dict(physical_ticks=2),events=[dict(stage='physical')]+[dict(stage='ca3_cleanup',candidates=[],top_index=-1,no_match=True)for _ in range(4)]+[dict(stage='preparation',poles=[{}]),dict(stage='selected_query',poles=[{}])]);sc=[dict(stage='chronology_canonical',exact=True),dict(stage='chronology_full_bpe',exact=True)];self.assertTrue(absence(s,p,sc));q=copy.deepcopy(p);q['events'][1]['candidates']=[{}];self.assertFalse(absence(s,q,sc));self.assertFalse(absence(s,p,sc+[dict(stage='chronology_selected')]))
if __name__=='__main__':unittest.main()
