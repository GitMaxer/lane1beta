import pickle,unittest
from dataclasses import replace
from unittest.mock import patch
from . import cognitive_types as types,fast_menu as fast,cognitive_menu as full,observed_sufficient as A
from .proofs import Query
from .hkb_direct import bind_hkb_read
from .law_catalog import caller_catalog_pin
from .test_grouped_fact_masks import load_actual
from .benchmark_observed_sufficient import generated,OWNER
from .logical_orchestration import LogicalTask
from .samecall_logical_reuse import orchestrate_reused

class TestObservedSufficientPublic(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  h,o,r,b,e,v=load_actual();cls.h=h;cls.binding=bind_hkb_read(h.read)
 def fixture(self,f='observed_consistent',junk=0):
  c=generated(self.h,941137,junk,f);w=c['world'];p,_=caller_catalog_pin(self.binding,w,c['laws'],owner=OWNER,context=c['scope']);q=Query(c['subject'],c['head']);return w,fast.ObservedSufficientTask(p,c['laws'],q,fast.OBSERVED_SUFFICIENT_OBJECTIVE)
 def compare(self,w,t,budget=10000,**opts):
  kwargs={'hkb_binding':self.binding}|opts
  a=fast.dispatch(w,t,budget=budget,**kwargs);b=full.dispatch(w,t,budget=budget,**kwargs);self.assertEqual(a,b);self.assertFalse(a.execution_permitted);self.assertIsNone(a.query_view);self.assertIsNone(a.view_digest);self.assertIsNone(a.pair_evidence);self.assertLessEqual(a.charged,a.effective_budget)
  return a
 def test_class_alias_objective_pickle_native_unadmitted(self):
  self.assertIs(fast.ObservedSufficientTask,full.ObservedSufficientTask);self.assertIs(A.ObservedSufficientTask,types.ObservedSufficientTask);self.assertIs(fast.ObservedSufficientTask,A.ObservedSufficientTask)
  w,t=self.fixture();self.assertEqual(t.__class__.__module__,A.__name__);self.assertEqual(pickle.loads(pickle.dumps(t)),t);self.assertIs(type(pickle.loads(pickle.dumps(t))),type(t))
  for obj in ('auto','observed_fact_only','complete_conditional_closure',None):
   with self.assertRaises(ValueError):replace(t,objective=obj)
  from .stock_resource import intent_fingerprint
  with self.assertRaises(ValueError):intent_fingerprint(t)
  class Child(A.ObservedSufficientTask):pass
  with self.assertRaises(ValueError):fast.dispatch(w,Child(t.pin,t.laws,t.query,t.objective),budget=10000,hkb_binding=self.binding)
 def test_full_fast_standalone_exact_result(self):
  for f in ('observed_consistent','observed_competing','observed_conflict','missing_flat','missing_nested','missing_conflict','missing_unknown','missing_no_laws','truncated'):
   w,t=self.fixture(f,16);r=A.read_observed_sufficient(self.binding,w,t,owner=t.pin.owner,budget=10000);pub=self.compare(w,t)
   self.assertEqual((pub.status,pub.reason,pub.relation_work),(r.status,r.reason,r.work))
   if r.status=='unqualified':self.assertIsNone(pub.result)
   else:self.assertEqual(pub.result,r)
   if r.observation is not None and r.observation.status=='observed':self.assertFalse(r.conditional_qualified);self.assertFalse(r.observation.laws_evaluated)
  w,t=self.fixture('observed_competing');with_full=orchestrate_reused(self.binding,w,LogicalTask(t.pin,t.laws,t.query),budget=10000);self.assertEqual(with_full.status,'conflict')
  pub=self.compare(w,t);self.assertEqual(pub.status,'observed_sufficient')
  # Existing caller complete LogicalTask dispatch remains full conditional.
  ordinary=full.dispatch(w,LogicalTask(t.pin,t.laws,t.query),budget=10000,hkb_binding=self.binding);self.assertEqual(ordinary.status,'conflict')
 def test_public_cap_stale_malformed_no_partial(self):
  w,t=self.fixture('missing_flat');ref=self.compare(w,t);self.assertEqual(ref.status,'conditional_derived')
  # Find a verified missing probe whose fallback is unqualified; standalone
  # retains a verified diagnostic missing receipt, public suppresses it.
  candidate=None
  for cap in range(1,ref.charged):
   r=A.read_observed_sufficient(self.binding,w,t,owner=t.pin.owner,budget=cap)
   if r.status=='unqualified' and r.observation is not None and r.conditional_attempted:candidate=cap;break
  self.assertIsNotNone(candidate);out=self.compare(w,t,candidate);self.assertEqual(out.status,'unqualified');self.assertIsNone(out.result)
  for opts in ({'hkb_binding':None},{'hkb_binding':replace(self.binding)},{'navigation':object()},{'audit_mode':'legacy_shape'},{'build_mode':'grouped'},{'resources':fast.ResourceHint(t.pin.owner,t.pin.generation,0,0)}):
   r=self.compare(w,t,**opts);self.assertIsNone(r.result)
  for p in (replace(t.pin,generation='stale'),replace(t.pin,scope_version='stale'),replace(t.pin,catalog_digest='bad')):
   r=self.compare(w,replace(t,pin=p));self.assertIsNone(r.result)
  bad=replace(t,laws=(object(),));r=self.compare(w,bad);self.assertIsNone(r.result)
  w,t=self.fixture();good=self.compare(w,t)
  # Malformed producer metadata or claimed outcome cannot leak a receipt.
  for bad in (replace(good.result,generation='foreign'),replace(good.result,status='observed_sufficient',values=()),replace(good.result,observation=replace(good.result.observation,execution_permitted=True))):
   with patch.object(A,'read_observed_sufficient',return_value=bad):
    r=self.compare(w,t);self.assertEqual(r.status,'refused');self.assertIsNone(r.result);self.assertEqual(r.charged,good.charged)
 def test_public_resource_cap_exact(self):
  w,t=self.fixture();r=self.compare(w,t,resources=fast.ResourceHint(t.pin.owner,t.pin.generation,255,1));raw=A.read_observed_sufficient(self.binding,w,t,owner=t.pin.owner,budget=r.effective_budget)
  self.assertEqual(r.relation_work,raw.work);self.assertEqual(r.status,raw.status);self.assertEqual(r.result,raw if raw.status!='unqualified' else None)

if __name__=='__main__':unittest.main()
