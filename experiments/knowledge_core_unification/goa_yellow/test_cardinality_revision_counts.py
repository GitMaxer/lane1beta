import unittest,random
from dataclasses import replace
from itertools import combinations
from unittest.mock import patch
from . import cardinality_revision_counts as C,fact_compatibility,operators
from .hkb_direct import bind_hkb_read
from .test_grouped_fact_masks import load_actual
from .benchmark_cardinality_revision_counts import sequence,oracle,FAMILIES

class TestCardinalityRevisionCounts(unittest.TestCase):
 @classmethod
 def setUpClass(cls):
  h,o,r,b,e,v=load_actual();cls.h=h;cls.oracle=staticmethod(o);cls.Request=r;cls.Budget=b;cls.extract=staticmethod(e);cls.verify=staticmethod(v);cls.binding=bind_hkb_read(h.read)
 def seq(self,n,f,seed=981137):return sequence(self.h,self.Request,self.Budget,self.extract,n,f,seed)
 def steps(self,seq,cap=10**8):return tuple(C.CardinalityRevisionInput(w,q,v,eb,cap) for name,w,q,v,eb in seq)
 def call(self,steps,rows,mode='count_delta',binding=None):return C.cardinality_revision_chain(steps,binding=self.binding if binding is None else binding,owner='owner',max_local_rows=rows,mode=mode)
 def test_actual_fresh_revision_full_parity(self):
  for n in (16,128,1024,4096):
   for f in FAMILIES:
    seq=self.seq(n,f);steps=self.steps(seq);truth=[oracle(w,v,self.oracle) for name,w,q,v,eb in seq]
    with patch.object(fact_compatibility,'classify_fact_pairs',side_effect=AssertionError('pair classification')),patch.object(operators.CompatibilityGraph,'__post_init__',side_effect=AssertionError('pair graph')):
     for m in ('full_large','count_rebuild','count_delta')+(('full_legacy',) if n<=512 else ()):
      result=self.call(steps,n,m);self.assertEqual([x.cardinality for x in result],truth);self.assertTrue(all(x.ok for x in result));self.assertTrue(all(x.work<=x.budget for x in result))
      if m=='full_large':reference=result
      else:self.assertEqual([r.witness for r in reference],[r.witness for r in result])
      if m=='count_delta':self.assertEqual([r.winner_reused for r in result[1:4]],[True,True,True]);self.assertFalse(any(r.winner_reused for r in result[4:]))
 def test_same_count_current_id_changes_and_empty_slots(self):
  h=self.h;entities={'a':'T','b':'T','z':'T','empty':'T'};roles=(h.Role('f','T','T',True),)
  facts=(h.Fact('old','C','a','f','b','s'),h.Fact('stay','C','a','f','b','s'),h.Fact('outside','C','z','f','b','t'))
  def make(rows):
   w=h.Map(entities,roles,rows);q=self.Request('owner',w.version,'C',('f',),1,subjects=('a','empty'),expected_scope_version=w.scope_versions['C']);eb=self.Budget(max_work_units=10000,max_edges=8,max_rows=8,max_nodes=8);v=self.extract(w,q,eb,owner='owner');self.assertTrue(v.complete);return C.CardinalityRevisionInput(w,q,v,eb,10000)
  a=make(facts);b=make((replace(facts[0],key='new'),facts[1],facts[2]));z=make((facts[2],));r=self.call((a,b,z,b),8);self.assertEqual([x.cardinality for x in r],[2,2,0,2]);self.assertEqual(r[0].witness,('old','stay'));self.assertEqual(r[1].witness,('new','stay'));self.assertTrue(r[1].winner_reused);self.assertFalse(r[2].witness);self.assertFalse(r[3].winner_reused)
  # Valid request metadata but omitted demanded closed missing slot must fail.
  bad=replace(z,view=replace(z.view,slots=tuple(x for x in z.view.slots if x.subject!='empty')));out=self.call((a,bad,b),8);self.assertFalse(out[1].ok);self.assertIsNone(out[1].result);self.assertFalse(out[2].previous_certified);self.assertTrue(out[2].ok)
 def test_small_random_actual_exact_subset_oracle(self):
  h=self.h;rng=random.Random(981143);entities={x:'T' for x in 'abcdz'};roles=(h.Role('f','T','T',True),h.Role('r','T','T',False));eb=self.Budget(max_work_units=100000,max_edges=16,max_rows=16,max_nodes=16)
  for i in range(64):
   n=rng.randrange(1,11);facts=[h.Fact(f'k{j}','C',rng.choice('abcd'),rng.choice(('f','r')),rng.choice('abcd'),rng.choice(('s','t','u'))) for j in range(n)];subjects=tuple(sorted({x.subject for x in facts}));steps=[];truth=[]
   for t in range(3):
    if t:idx=rng.randrange(n);facts[idx]=replace(facts[idx],obj=rng.choice('abcd'),source=rng.choice(('s','t','u')))
    w=h.Map(entities,roles,tuple(facts));q=self.Request('owner',w.version,'C',('f','r'),1,subjects=subjects,expected_scope_version=w.scope_versions['C']);v=self.extract(w,q,eb,owner='owner');self.assertTrue(v.complete);steps.append(C.CardinalityRevisionInput(w,q,v,eb,100000))
    keys=tuple(x.id for x in v.edges);p=self.oracle(w,scope='C',version=w.version,scope_version=w.scope_versions['C'],keys=keys,budget=len(keys)+len(keys)*(len(keys)-1)//2);allowed={frozenset(x) for x in p.compatible};truth.append(max(len(ids) for k in range(len(keys)+1) for ids in combinations(keys,k) if all(frozenset(pair) in allowed for pair in combinations(ids,2))))
   r=self.call(tuple(steps),16);self.assertEqual([x.cardinality for x in r],truth);self.assertTrue(all(x.ok for x in r))
 def test_cap_foreign_current_and_prior_reset(self):
  seq=self.seq(128,'source_rich');steps=self.steps(seq);reference=self.call(steps[:2],128);self.assertTrue(all(x.ok for x in reference))
  for cap in (0,32,reference[1].work-1,reference[1].work):
   r=self.call((steps[0],replace(steps[1],total_budget=cap),steps[2]),128);self.assertLessEqual(r[1].work,cap);self.assertEqual(r[1].ok,cap==reference[1].work);self.assertEqual(r[2].previous_certified,r[1].ok)
  # Current valid foreign direct view for another seed cannot substitute.
  w=steps[1].world;q=steps[1].request;eb=steps[1].verification_budget;foreign_q=replace(q,subjects=('empty',));foreign=self.extract(w,foreign_q,eb,owner='owner');self.assertTrue(foreign.complete);self.assertTrue(self.verify(w,foreign,eb,owner='owner').ok)
  r=self.call((steps[0],replace(steps[1],view=foreign),steps[2]),128);self.assertFalse(r[1].ok);self.assertFalse(r[2].previous_certified);self.assertIsNone(r[1].result)
  stale=self.call((steps[0],replace(steps[1],view=steps[0].view),steps[2]),128);self.assertFalse(stale[1].ok);self.assertFalse(stale[2].previous_certified)
  dirty_query=self.call((steps[0],replace(steps[1],request=foreign_q,view=foreign),steps[2]),128);self.assertEqual(dirty_query[1].reason,'foreign_revision_query');self.assertFalse(dirty_query[2].previous_certified)
  self.assertFalse(self.call(steps[:1],128,binding=replace(self.binding))[0].ok)
  with self.assertRaises(ValueError):self.call(steps[:1],4097)
  with self.assertRaises(ValueError):self.call(steps+steps,128)
  # Late loss of trusted current binding cannot leak prior result, and does
  # not erase incurred work from independent audit.
  normal=self.call(steps[:1],128)[0]
  with patch.object(C,'_binding_current',side_effect=(True,False)):
   bad=self.call(steps[:1],128)[0]
  self.assertFalse(bad.ok);self.assertIsNone(bad.result);self.assertEqual(bad.work,normal.work);self.assertEqual(bad.reason,'final_snapshot_changed')

if __name__=='__main__':unittest.main()
