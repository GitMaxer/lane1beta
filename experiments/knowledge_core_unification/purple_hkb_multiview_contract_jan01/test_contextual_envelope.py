import copy,unittest
from contextual_envelope import lanes

def evidence(s):
 return dict(result=dict(status=s,feature=17),model={'cal_max':.01}if s=='hypothesis'else None,blue=dict(ordinal=None,confidence=None,source_authority=False,execution_permitted=False),yellow=dict(source_authority=False,execution_permitted=False))
def body(status='ambiguous_regions'):
 e=evidence('hypothesis');f=evidence('hypothesis'if status=='ambiguous_regions'else'stale_or_unqualified_enrollment');x=dict(status=status,chosen=None,candidates=[dict(region=0,status=e['result']['status'],evidence=e),dict(region=1,status=f['result']['status'],evidence=f)],matched_regions=[0,1],uncertainty=dict(probability=None),source_authority=False,execution_permitted=False)
 return dict(source_state=[3,'g','d'],source_authority=False,execution_permitted=False,source_reads=[],factor_resonances=[],domain_hypotheses=None,context_regions=dict(binding=dict(owner='o',epoch=3,generation='g',source_directory='d'),source_authority=False,execution_permitted=False,results=[x]))
class Tests(unittest.TestCase):
 def test_no_collapsed_or_imputed_resolution(self):
  for s in ('ambiguous_regions','ambiguous_regions_with_unqualified_candidate'):
   v=body(s);z=lanes(v,'o');self.assertEqual(len(z['blue']),2);self.assertEqual(len(z['yellow']),2);self.assertTrue(all(x['token_id']is None and x['logit']is None for x in z['yellow']));self.assertIsNone(z['uncertainty'][0]['probability'])
   x=v['context_regions']['results'][0];x['chosen']=x['candidates'][0]['evidence'];self.assertRaises(ValueError,lanes,v,'o')
 def test_mismatch_and_forged_candidate_mask(self):
  v=body();self.assertRaises(ValueError,lanes,v,'other');v['context_regions']['results'][0]['candidates'][1]['region']=2;self.assertRaises(ValueError,lanes,v,'o')
  v=body();v['context_regions']['binding']['epoch']=4;self.assertRaises(ValueError,lanes,v,'o')
 def test_single_actual_observed_vs_hypothetical(self):
  v=body();x=v['context_regions']['results'][0];e=evidence('observed_fact');x.update(status='observed_fact',chosen=e,candidates=[]);z=lanes(v,'o');self.assertTrue(z['blue'][0]['ordinal_from_actual_source']);self.assertEqual(z['blue'][0]['kind'],'observed_geometry')
  e=evidence('hypothesis');x.update(status='hypothesis',chosen=e,candidates=[dict(region=0,status='hypothesis',evidence=e)],matched_regions=[0]);z=lanes(v,'o');self.assertFalse(z['blue'][0]['ordinal_from_actual_source']);self.assertEqual(z['blue'][0]['kind'],'hypothetical_geometry')
  x['chosen']['blue']['ordinal']=1;self.assertRaises(ValueError,lanes,v,'o')
if __name__=='__main__':unittest.main()
