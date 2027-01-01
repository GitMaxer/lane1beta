import unittest
from hashlib import sha256
import numpy as np
from experiments.knowledge_core_unification.yellow.y485.online import pack
from .gate import classify,candidate_preserves,incremental

def rows(name,selected,event=True):
 return [dict(id=name,position=i,x=pack(np.ones(4,dtype=np.float32)),selected=t,winner=t,event=event,native_eventful=event,scores_sha='a'*64) for i,t in enumerate(selected)]
def report(name,complete):return dict(case_id=name,completed_correct=complete,learned_eos=True)
class Gate(unittest.TestCase):
 def test_noop_and_precise_prefix(self):
  cases=[dict(id='a'),dict(id='b')];goal=[3,4];r=rows('a',[3,4,50256])+rows('b',[3,4,50256]);q=classify(r,cases,goal,[report('a',True),report('b',True)]);self.assertEqual(q['mode'],'baseline_noop')
  r=rows('a',[3,4,50256])+rows('b',[3,50256]);q=classify(r,cases,goal,[report('a',True),report('b',False)]);self.assertEqual(q['mode'],'fit_replacement_candidate');self.assertEqual(q['protected_ids'],('a',));self.assertEqual(q['stats'][1]['evidence'],2)
  r=rows('a',[3,4,50256])+rows('b',[3],False);q=classify(r,cases,goal,[report('a',True),report('b',False)]);self.assertEqual(q['mode'],'missing_actual_prefix_refusal')
 def test_incremental_strict(self):
  a=[report('x',True),report('y',False)];c=[report('x',True),report('y',True)];s=[report('x',True),report('y',False)];self.assertTrue(incremental(a,c,s)['incremental_success']);self.assertFalse(incremental(a,c,c)['incremental_success']);self.assertFalse(incremental(a,[report('x',False),report('y',True)],s)['incremental_success'])
