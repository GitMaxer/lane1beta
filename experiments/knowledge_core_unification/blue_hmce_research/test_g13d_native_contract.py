import copy,unittest
from test_chronology_typed_filter import SingleFixture,PACKET,inventory
from chronology_typed_filter import EventClauseFilterScope,MODES
from audit_g13d_native import filter_audit
from run_g13d_native import SEED
class Tests(unittest.TestCase):
 def test_preregistered_modes_and_seed(self):self.assertEqual(SEED,3663);self.assertEqual(MODES,('stock','common_base','ref','ref_sham','mass','mass_sham','full_descriptive'))
 def test_independent_exact_source_delivery_fixture(self):
  event=inventory(PACKET)[0];parent=next(r for r in PACKET['rows']if r['source_id']==event['parent_source'])
  for mode in MODES:
   c=SingleFixture(parent,event);fl=[];native=c.clause_content_ids(c.full.ids)
   with EventClauseFilterScope(c,parent,mode,fl.append,event=event).scope():ids=c.encode_text(event['raw']);q=c.compute_stimulus_vec64(ids);c._prepare_language_query(event['raw'],q)
   # Explicit synthetic CAP fixture from actual method-call receipt tensors.
   # Native owner audit will use separate real observer, never this fixture.
   st=[r for r in fl if r['stage']=='g13d_actual_stimulus'];sd=[r for r in fl if r['stage']=='g13d_actual_sdr'];cap=[dict(stage='primary_filter',input=list(c.full.ids),selected=native)]+[dict(stage='stimulus_vector',ids=r['delivered_ids'],vector=r['q'])for r in st];cap.extend(dict(stage='ca3_cleanup',q=r['q'],sdr=dict(sha256=z['sdr_sha']))for r in st for z in sd if r['delivered_ids']==z['delivered_ids']);res=filter_audit(parent,event,mode,fl,cap);self.assertGreaterEqual(res['actual_plans'],3)
   corrupt=copy.deepcopy(fl);r=next(x for x in corrupt if x['stage']=='g13d_filter');r['actual_ids']=r['actual_ids'][1:]
   with self.assertRaises(RuntimeError):filter_audit(parent,event,mode,corrupt,cap)
   with self.assertRaises(RuntimeError):filter_audit(parent,event,mode,fl,[x for x in cap if x['stage']!='ca3_cleanup'])
if __name__=='__main__':unittest.main()
