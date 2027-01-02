import unittest
from dataclasses import replace
from unittest.mock import patch
from . import observed_sufficient as A
from .observed_sufficient import ObservedSufficientTask,read_observed_sufficient,OBJECTIVE,MODES
from .proofs import Query
from .extraction import SlotEvidence
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .logical_orchestration import LogicalTask
from .samecall_logical_reuse import orchestrate_reused
from .test_grouped_fact_masks import load_actual
from .benchmark_observed_sufficient import generated,independent_observation,validate,OWNER,FAMILIES

class TestObservedSufficient(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  h,o,r,b,e,v=load_actual();cls.h=h;cls.binding=bind_hkb_read(h.read)
 def fixture(self,f='observed_consistent',junk=0,seed=931173):
  c=generated(self.h,seed,junk,f);w=c['world'];p,_=caller_catalog_pin(self.binding,w,c['laws'],owner=OWNER,context=c['scope']);q=Query(c['subject'],c['head']);return w,ObservedSufficientTask(p,c['laws'],q,OBJECTIVE)
 def call(self,w,t,budget=10000,mode='slot',owner=OWNER,binding=None):return read_observed_sufficient(self.binding if binding is None else binding,w,t,owner=owner,budget=budget,mode=mode)
 def test_valid_single_objective_modes_and_static_missing(self):
  for f in FAMILIES:
   for junk in (0,16):
    w,t=self.fixture(f,junk);q=t.query;p=t.pin;obs,vals,refs=independent_observation(w,q,p.context);full=orchestrate_reused(self.binding,w,LogicalTask(p,t.laws,q),budget=10000)
    results=[self.call(w,t,mode=m) for m in MODES]
    for r in results:validate(r,w,p,q,obs,vals,refs)
    self.assertTrue(all((r.status,r.values,r.observation,r.conditional_qualified)==(results[0].status,results[0].values,results[0].observation,results[0].conditional_qualified) for r in results))
    if f=='truncated':self.assertTrue(all(r.status=='unqualified' and not r.conditional_attempted for r in results))
    elif obs=='missing':
     self.assertTrue(full.primary_qualified);self.assertTrue(all(r.conditional_qualified and r.conditional.status==full.status and r.values==full.values for r in results))
    elif obs=='conflict':self.assertEqual(results[0].status,'observed_conflict');self.assertEqual(len(results[0].observation.observations),2)
    elif obs=='observed':self.assertEqual(results[0].status,'observed_sufficient');self.assertFalse(results[0].conditional_attempted)
 def test_distinct_observed_goal_does_not_change_full_closure(self):
  w,t=self.fixture('observed_competing');with_full=orchestrate_reused(self.binding,w,LogicalTask(t.pin,t.laws,t.query),budget=10000)
  self.assertTrue(with_full.primary_qualified);self.assertEqual(with_full.status,'conflict')
  from . import samecall_logical_reuse as F
  with patch.object(F,'orchestrate_reused',side_effect=AssertionError('observed branch evaluated laws')):
   r=self.call(w,t);self.assertEqual(r.status,'observed_sufficient');self.assertFalse(r.conditional_attempted);self.assertFalse(r.conditional_qualified);self.assertFalse(r.observation.laws_evaluated);self.assertFalse(r.observation.conditional_closure_qualified)
  after=orchestrate_reused(self.binding,w,LogicalTask(t.pin,t.laws,t.query),budget=10000);self.assertEqual(after,with_full)
  # Nonfunctional observed multi-value cannot be interpreted as this objective.
  roles=tuple(replace(x,functional=False) if x.name=='head' else x for x in w.roles);nw=self.h.Map(w.entities,roles,w.facts);pin,_=caller_catalog_pin(self.binding,nw,t.laws,owner=OWNER,context=t.pin.context);nt=replace(t,pin=pin);bad=self.call(nw,nt);self.assertEqual(bad.status,'unqualified');self.assertFalse(bad.conditional_attempted)
 def test_raw_authority_only_on_verified_missing(self):
  for f in ('observed_consistent','missing_flat'):
   w,t=self.fixture(f);base=t.laws[0]
   for law in (replace(base,path=('not_current_schema',)),replace(base,fit_versions=(('absent_fit','stale'),))):
    laws=(law,);p,_=caller_catalog_pin(self.binding,w,laws,owner=OWNER,context=t.pin.context);x=replace(t,pin=p,laws=laws);r=self.call(w,x)
    if f.startswith('observed'):self.assertEqual(r.status,'observed_sufficient');self.assertFalse(r.conditional_attempted)
    else:self.assertEqual(r.status,'unqualified');self.assertTrue(r.conditional_attempted);self.assertIsNone(r.conditional)
   x=replace(t,pin=replace(t.pin,catalog_digest='0'*64));r=self.call(w,x)
   if f.startswith('observed'):self.assertEqual(r.status,'observed_sufficient')
   else:self.assertEqual(r.status,'unqualified');self.assertTrue(r.conditional_attempted)
  w,t=self.fixture();dups=(t.laws[0],t.laws[0]);p,_=caller_catalog_pin(self.binding,w,dups,owner=OWNER,context=t.pin.context);r=self.call(w,replace(t,pin=p,laws=dups));self.assertEqual(r.status,'unqualified');self.assertFalse(r.conditional_attempted)
  r=self.call(w,replace(t,laws=(object(),)));self.assertEqual(r.status,'unqualified');self.assertFalse(r.conditional_attempted)
 def test_no_escalation_unverified_conflict_or_tampered_slot(self):
  from . import samecall_logical_reuse as F
  for f in ('observed_conflict','truncated'):
   w,t=self.fixture(f)
   with patch.object(F,'orchestrate_reused',side_effect=AssertionError('forbidden fallback')):
    r=self.call(w,t);self.assertFalse(r.conditional_attempted)
  w,t=self.fixture();r=self.call(w,t);self.assertEqual(r.status,'observed_sufficient')
  with patch.object(F,'orchestrate_reused',side_effect=AssertionError('tampered missing fallback')):
   # Fake empty receipt when actual slot not empty, and wrong source row.
   fake=(SlotEvidence(t.query.subject,t.query.predicate,True,'missing',()),())
   with patch.object(A,'_observe',return_value=fake):r0=self.call(w,t);self.assertEqual(r0.status,'unqualified');self.assertIsNone(r0.observation)
   wrong=(r.observation.slot,(replace(r.observation.observations[0],source='foreign'),)+r.observation.observations[1:])
   with patch.object(A,'_observe',return_value=wrong):r1=self.call(w,t);self.assertEqual(r1.status,'unqualified');self.assertIsNone(r1.observation)
  for cap in (0,1,r.work-1,r.work):
   x=self.call(w,t,budget=cap);self.assertLessEqual(x.work,cap);self.assertEqual(x.status=='observed_sufficient',cap==r.work);self.assertFalse(x.conditional_attempted)
 def test_stale_owner_scope_binding_and_objective(self):
  w,t=self.fixture();good=self.call(w,t)
  for p in (replace(t.pin,generation='stale'),replace(t.pin,scope_version='stale'),replace(t.pin,context='absent',scope_version=''),replace(t.pin,catalog_digest='bad')):
   r=self.call(w,replace(t,pin=p));self.assertEqual(r.status,'unqualified');self.assertIsNone(r.observation)
  self.assertEqual(self.call(w,t,owner='foreign').reason,'foreign_caller_owner')
  self.assertEqual(self.call(w,t,binding=replace(self.binding)).status,'unqualified')
  for obj in ('complete_conditional_closure','observed_fact_only','auto',''):
   with self.assertRaises(ValueError):replace(t,objective=obj)
  with self.assertRaises(ValueError):replace(t,query=Query(t.query.subject,t.query.predicate,'b'))
  with patch.object(A,'_binding_current',return_value=False):r=self.call(w,t)
  self.assertEqual(r.reason,'final_current_pin_changed');self.assertIsNone(r.observation);self.assertEqual(r.work,good.work)

if __name__=='__main__':unittest.main()
