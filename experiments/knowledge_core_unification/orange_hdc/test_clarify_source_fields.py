import unittest,random
from clarify_source_fields import planner,explicit_context_alternatives
class Clarify(unittest.TestCase):
 def test_typed_field_and_ambiguity(self):
    a=('giver','Mia','north archive','partner');b=('giver','Mia','east archive','partner');p=planner([a,b,a]);self.assertEqual(p['field'],2);self.assertEqual(p['choices'],['east archive','north archive']);self.assertEqual(p['expected_questions'],1);self.assertEqual(p['information_gain'],1.)
    self.assertEqual(explicit_context_alternatives('north or east archive',['north archive','east archive','reserve archive']),('east archive','north archive'));self.assertEqual(explicit_context_alternatives('north or west archive',['north archive','east archive']),())
    self.assertEqual(planner([])['status'],'no_candidates');self.assertEqual(planner([a])['status'],'resolved')
 def test_exact_expected_and_worst_no_worse(self):
    r=random.Random(17701)
    for _ in range(32):
     rows=tuple(sorted(set(tuple(str(r.randrange(n))for n in(2,3,5,4))for _ in range(20))))
     a=planner(rows,'expected');b=planner(rows,'minimax');c=planner(rows,'entropy');d=planner(rows,'fixed')
     self.assertLessEqual(a['expected_questions'],min(b['expected_questions'],c['expected_questions'],d['expected_questions'])+1e-10)
     self.assertLessEqual(b['worst_questions'],min(a['worst_questions'],c['worst_questions'],d['worst_questions']))
