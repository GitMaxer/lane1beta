import copy,json,pathlib,unittest
from audit import check_panel,rank_bytes
ROOT=pathlib.Path(__file__).resolve().parents[1]
class Tests(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  cls.panels=[]
  with (ROOT/'native_pilot/stable_address/seed2947_role.jsonl').open()as f:
   for l in f:
    x=json.loads(l)
    if x['stage']=='panel' and len(x['ranks'])==1:cls.panels.append(x)
 def test_actual_prior_single_decisions(self):
  self.assertEqual(len(self.panels),26)
  for x in self.panels:self.assertTrue(check_panel(x)['eventful'])
 def test_tampered_score_or_physical_refused(self):
  x=copy.deepcopy(self.panels[0]);x['ranks'][0]['score_f32_sha256']='0'*64
  with self.assertRaises(RuntimeError):rank_bytes(x['ranks'][0])
  x=copy.deepcopy(self.panels[0]);p=next(e for e in x['events']if e['stage']=='physical'and not e['prep']);p['input']['sha256']='0'*64
  with self.assertRaises(RuntimeError):check_panel(x)
 def test_synthetic_negative_control_receipt(self):
  # This is an invented envelope on a real historical unsupported panel,
  # strictly a verifier unit control; no new native experiment is implied.
  x=copy.deepcopy(next(r for r in self.panels if r['tag']=='unsupported'));x['tag']='unsupported/context'
  d=next(e for e in x['events']if e['stage']=='decoder_component');h=d['presented']['sha256']
  x['scoped'].append(dict(stage='context_transport',mode='context',selected_row=None,actual_transmitted=h,authority_created=False,execution_permitted=False,applied=False,native_mesh=h,transported_mesh=h,context_residual=None,reason='no_selected_source_row'))
  self.assertFalse(check_panel(x)['applied']);x['scoped'][-1]['applied']=True
  with self.assertRaises(RuntimeError):check_panel(x)
if __name__=='__main__':unittest.main()
