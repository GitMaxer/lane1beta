import copy,itertools,unittest
from fractions import Fraction as F
import numpy as np
from experiments.knowledge_core_unification.yellow.y562.test_epoch import fixture
from experiments.knowledge_core_unification.yellow.y562.epoch import begin
from experiments.knowledge_core_unification.yellow.y556.map import choose
from experiments.knowledge_core_unification.yellow.y557.plan import build,start,choices
from experiments.knowledge_core_unification.yellow.y485.online import digest,unpack
from experiments.knowledge_core_unification.yellow.y590.frontier import stamp,search,make_signature,canonical_sig,sig_coords
from experiments.knowledge_core_unification.yellow.y600.custody import suffix
from .rescue import structural_choices,named_obligation,nominal_region,enumerate_region,build_rescue,select_rescue
SAFE=(True,)*4;CUR=dict(owner_sha=digest('synthetic owner'),root_sha=digest('synthetic root'))

def fixture_scope(seed=60701):
 q,m,t=fixture(seed);g=choose(q.packet.h()>0,(7,)*4,SAFE,active_cap=2);cc,p=build(q,m,g,t);s=start(p,20);l=begin(q,m,20,p.budget,p.scale);mp=dict(facet_zone=g.facet_zone,facet_offset=g.facet_offset);return q,m,t,p,s,cc,mp,l

def stock(spec,ok):return stamp(dict(spec_sha=spec['sha'],id=spec['id'],owner_sha=spec['owner_sha'],root_sha=spec['root_sha'],action_sha=spec['action_sha'],tick=spec['tick'],qualified=ok,actual_mass_units=spec['current_mass_units'],actual_requested_facts_sha=spec['requested_facts_sha'] if ok else None,actual_tonic_units=0,physical_authority=False))
class Tests(unittest.TestCase):
 def test_no_rescue_if_actual_reference_exists(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();z=next(i for i,b in enumerate(p.batches) if b);route=(z,next(i for i in range(4) if i!=z));refs=structural_choices(q,m,l,t,p,s,cc,mp,CUR,SAFE,route);self.assertTrue(refs);obs=[stock(x,i==0) for i,x in enumerate(refs)]
  with self.assertRaises(ValueError):build_rescue(q,m,l,t,p,s,cc,mp,CUR,SAFE,route,refs,obs)
  with self.assertRaises(ValueError):build_rescue(q,m,l,t,p,s,cc,mp,CUR,SAFE,route,refs[1:],obs[1:])
 def test_structural_anchor_independent_of_stock_result_all_fail(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();z=next(i for i,b in enumerate(p.batches) if b);route=(z,next(i for i in range(4) if i!=z));refs=structural_choices(q,m,l,t,p,s,cc,mp,CUR,SAFE,route);prior=min(refs,key=lambda r:(-len(r['subset']),r['current_mass_units'],tuple(r['subset'])));obs=[stock(x,False) for x in refs];cs,rec,w=build_rescue(q,m,l,t,p,s,cc,mp,CUR,SAFE,route,refs,obs);self.assertEqual(rec['request']['request_spec'],prior);self.assertEqual(rec['request']['requested_facts_sha'],prior['requested_facts_sha']);self.assertTrue(rec['request']['actual_reference_observed']);self.assertFalse(rec['request']['actual_reference_qualified']);self.assertFalse(rec['physical_authority'])
  for sp,*_ in cs:self.assertEqual(sp['requested_facts_sha'],prior['requested_facts_sha']);self.assertNotEqual(sp['signature_sha'],prior['signature_sha']);self.assertLessEqual(sp['residual_nominal_units'],rec['full_pending_nominal_units'])
 def test_location_obligation_not_fake_observed_reference(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();bound=suffix(q,m,l,t,p,s,cc,mp);o=named_obligation(q,m,l,p,s,mp,bound);heads=o['all_head_facets'];self.assertEqual(o['requested'],[min(i for i,z,c in heads)]);self.assertFalse(o['actual_reference_observed']);self.assertFalse(o['physical_authority']);self.assertEqual(o['requested_coordinates'],int((q.packet.h()[o['requested'][0]]>0).sum()))
  route=(0,1);w,why=nominal_region(q,m,l,t,p,s,cc,mp,CUR,SAFE,route,o);self.assertIsNone(why);self.assertTrue(w['nominal_anchor_only']);self.assertFalse(w['actual_reference_observed']);self.assertFalse(w['physical_authority']);self.assertEqual(digest(sorted(sig_coords(w['nominal_anchor']))),o['requested_facts_sha'])
  for r in w['result']['region']:self.assertEqual(digest(sorted(sig_coords(r['current_signature']))),o['requested_facts_sha'])
  w,why=nominal_region(q,m,l,t,p,s,cc,mp,CUR,(False,False,True,True),route,o);self.assertIsNone(w);self.assertEqual(why,'no_safe_active_nominal_whole_facet_anchor')
 def test_nominal_anchor_is_search_parameter_not_preference(self):
  h=np.zeros((64,4),'f8');h[:3,:2]=1;seen=np.zeros_like(h,bool);e=tuple(tuple((i,i,g) for i in range(4)) for g in (1.,2.,4.,.5));pend=h>0;req=(0,);sigs=[]
  for z in (0,1):sigs.append(make_signature(h,pend,tuple(req if k==z else () for k in range(4)),e,.125))
  a,b=[search(h,seen,e,SAFE,(0,1),.125,F(10),64,req,s,explicit=True) for s in sigs]
  self.assertEqual([(canonical_sig(r['current_signature']),[(c['forced_lower_ticks'],c['mass_units'],c['current_mass_units']) for c in r['feasible_frontier']]) for r in a['region']],[(canonical_sig(r['current_signature']),[(c['forced_lower_ticks'],c['mass_units'],c['current_mass_units']) for c in r['feasible_frontier']]) for r in b['region']])
 def test_whole_residual_nondegradation_and_exact_coverage(self):
  q,m,t,p,s,cc,mp,l=fixture_scope();bound=suffix(q,m,l,t,p,s,cc,mp);o=named_obligation(q,m,l,p,s,mp,bound);w,why=nominal_region(q,m,l,t,p,s,cc,mp,CUR,SAFE,(0,1),o);self.assertIsNone(why);cs,why=enumerate_region(w,o['requested_facts_sha'],1);self.assertEqual(cs,[]);self.assertIsNone(why)
  cs,why=enumerate_region(w,o['requested_facts_sha'],100000000);self.assertTrue(cs);self.assertIsNone(why)
  with self.assertRaises(ValueError):enumerate_region(w,'different fact',100000000)
 def test_complete_stock_selection_and_no_current_positive_authority(self):
  specs=[stamp(dict(id=str(i),owner_sha=CUR['owner_sha'],root_sha=CUR['root_sha'],tick=21,ledger_seal='L',action_sha='a'+str(i),requested_facts_sha='F',current_mass_units=6+i,residual_nominal_units=10+i,forced_lower_ticks=3-i,signature_sha=str(i))) for i in range(3)];r=stamp(dict(owner_sha=CUR['owner_sha'],root_sha=CUR['root_sha'],tick=21,ledger_seal='L',request={'requested_facts_sha':'F'},full_pending_nominal_units=12,candidates=specs))
  for mask in itertools.product((False,True),repeat=3):
   obs=[stock(s,ok) for s,ok in zip(specs,mask)];qs=[s for s,ok in zip(specs,mask) if ok];want=min(qs,key=lambda s:(s['forced_lower_ticks'],s['residual_nominal_units'],s['current_mass_units'],s['signature_sha'],s['id']))['id'] if qs else None
   for order in itertools.permutations(obs):o=select_rescue(r,list(order));self.assertEqual(o['selected_id'],want);self.assertFalse(o['physical_authority']);self.assertTrue(o['actual_commit_required'])
  with self.assertRaises(ValueError):select_rescue(r,[stock(specs[0],True)])
  bad=copy.deepcopy(specs[0]);bad['requested_facts_sha']='G';bad=stamp({k:v for k,v in bad.items() if k!='sha'});rr=stamp({**{k:v for k,v in r.items() if k not in ('sha','candidates')},'candidates':[bad]})
  with self.assertRaises(ValueError):select_rescue(rr,[stock(bad,True)])
if __name__=='__main__':unittest.main()
