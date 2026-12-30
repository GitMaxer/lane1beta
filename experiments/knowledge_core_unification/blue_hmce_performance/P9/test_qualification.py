import copy,unittest
from qualification import *
AUD='a'*64
def row(k,target=(10,EOS),got=None,*,events=None,ref=None,family=None,hidden=True,evidence=True,split='heldout'):
 expected=list(target) if target is not None else None;got=list(target if got is None else got) if target is not None else list(got or [5,EOS])
 ee=list(events)if events is not None else [True]*len(got)
 exact=expected==got and all(ee)and len(ee)==len(got) if expected is not None else None
 return dict(source=k,split=split,expected=expected,decisions=got,events=ee,learned_eos=bool(got and got[-1]==EOS),surface_exact=exact is True,reported_exact=exact,tick_dose=8,join=dict(physical=True,score=True,audit_sha=AUD)if evidence else None,hidden_teacher=hidden,direct_ref=ref,source_family=family)
def direct_rows():
 pre=[row('d1',got=(999,EOS),ref='R',family='one'),row('d2',got=(999,EOS),ref='R',family='two')]
 post=[row('d1',ref='R',family='one'),row('d2',ref='R',family='two')]
 return pre,post
def study():
 pre,post=direct_rows();p=[row('x',(10,11,EOS),(30,31,EOS)),row('y',(20,21,EOS),(30,31,EOS))]
 q=[row('x',(10,11,EOS)),row('y',(20,21,EOS))]
 identity=dict(study='synthetic',dataset_sha=AUD,seed=1,hardware='CPU',runtime=AUD,start_owner=AUD,start_W=AUD,start_tick=0,phase='learn')
 dose=dict(kind='W',lessons=1,ticks=8,positions=2,scored=2,applied=.1,tolerance=0.,planned_protocol='fixed',auxiliary={'encoder':.1})
 def arm(after):return dict(identity=dict(identity),pre=copy.deepcopy(p),post=copy.deepcopy(after),old_pre=copy.deepcopy(post),old_post=copy.deepcopy(post),role_pairs=[['x','y']],query_pairs=[['x','y']],complete=True,restored=True,teacher_authority_absent=True,strict_direct_qualified=True,source_conflicts=0,dose=copy.deepcopy(dose),coverage_match={'stock':True,'sham':True})
 return dict(schema='native-qualification-v1',study='synthetic',claim_boundary='test only',independent_seed_replication=True,direct_evidence=dict(pristine=pre,acquired=post),arms={'candidate':arm(q),'stock':arm(p),'sham':arm(p)},comparisons=[dict(candidate='candidate',controls=['stock','sham'],control_roles={'stock':'stock','sham':'sham'})])
class Tests(unittest.TestCase):
 def test_direct_two_independent_forms(self):
  p,q=direct_rows();self.assertEqual(direct_gate(unique_rows(p),unique_rows(q))['qualified'],{'R':['d1','d2']})
  p[1]['source_family']=q[1]['source_family']='one';self.assertFalse(direct_gate(unique_rows(p),unique_rows(q))['qualified'])
 def test_eos_only_not_new_hidden_component(self):
  p,q=direct_rows();p[0]=row('d1',got=(10,),ref='R',family='one');self.assertFalse(direct_gate(unique_rows(p),unique_rows(q))['qualified'])
 def test_unknown_not_target(self):
  x=checked_row(row('u',None,got=(10,EOS)));self.assertIsNone(x['exact']);self.assertEqual(summarize([x])['target_n'],0)
 def test_aggregate_retention_not_old(self):
  p=unique_rows([row('a'),row('b'),row('c',got=(9,EOS))]);q=unique_rows([row('a'),row('b',got=(9,EOS)),row('c')]);r=matched(p,q)
  self.assertEqual(len(r['old_correct']),2);self.assertEqual(r['old_lost'],['b']);self.assertEqual(r['old_retained'],['a']);self.assertEqual(r['new_exact_not_old'],['c'])
  r=matched(p,{});self.assertEqual(r['prior_missing_after'],['a','b']);self.assertFalse(r['old_retained'])
 def test_wrong_target_same_key_refuses(self):
  with self.assertRaises(ValueError):matched(unique_rows([row('a')]),unique_rows([row('a',(20,EOS))]))
 def test_eventless_not_correct(self):
  x=row('a',events=[True,False]);x['reported_exact']=False
  self.assertFalse(checked_row(x)['exact']);self.assertFalse(checked_row(x)['all_eventful'])
 def test_sham_equal_blocks(self):
  d=study();d['arms']['sham']['post']=copy.deepcopy(d['arms']['candidate']['post']);c=evaluate(d,adapter_verified=True)['comparisons'][0]
  self.assertEqual(c['tests']['sham/held_exact_strict_gain'],'FAIL');self.assertEqual(c['verdict'],'NOT_QUALIFIED')
 def test_missing_data_blocks(self):
  d=study();d['arms']['candidate']['old_post']=[];d['arms']['candidate']['post'][0]['join']=None;c=evaluate(d,adapter_verified=True)['comparisons'][0]
  self.assertEqual(c['tests']['old_instance_retention_exact'],'MISSING');self.assertEqual(c['tests']['actual_joins_all_post'],'MISSING');self.assertEqual(c['verdict'],'NOT_QUALIFIED')
 def test_hardware_owner_incomparable(self):
  d=study();d['arms']['stock']['identity']['hardware']='GPU';d['arms']['stock']['identity']['start_owner']='b'*64;c=evaluate(d,adapter_verified=True)['comparisons'][0]
  self.assertEqual(c['tests']['stock/same_context'],'FAIL');self.assertIsNone(c['deltas']['stock']);self.assertIn('hardware',c['comparison_context_missing_or_different']['stock'])
 def test_actual_dose_and_conflict(self):
  d=study();d['arms']['sham']['dose']['auxiliary']['encoder']=.11;d['arms']['candidate']['source_conflicts']=1;c=evaluate(d,adapter_verified=True)['comparisons'][0]
  self.assertEqual(c['tests']['sham/actual_dose_match'],'FAIL');self.assertEqual(c['tests']['source_teacher_conflicts_absent'],'FAIL')
 def test_control_missing_and_untrusted(self):
  d=study();d['comparisons'][0]['controls']=['stock'];d['comparisons'][0]['control_roles']={'stock':'stock'};c=evaluate(d)['comparisons'][0]
  self.assertEqual(c['tests']['stock_and_sham_controls'],'FAIL');self.assertEqual(c['tests']['verified_adapter'],'FAIL')
 def test_joint_gate_can_pass_but_never_release(self):
  c=evaluate(study(),adapter_verified=True)['comparisons'][0];self.assertEqual(c['verdict'],'RESEARCH_GATE_PASS',c['tests']);self.assertFalse(c['release_permitted'])
if __name__=='__main__':unittest.main()
